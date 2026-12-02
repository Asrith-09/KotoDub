"""Best-quality episode preparation with Qwen3-TTS (Apache-2.0). Runs in its own venv (voicelab/venv-qwen),
started by the engine, at low priority. It pauses (and frees the graphics card) whenever the engine says a
dub is playing.

Per show, once:   design each character's voice from a written description (Qwen 1.7B VoiceDesign):
                  a calm reference clip plus mood versions (angry, scared, happy, sad, surprised, whisper).
Per episode:      every line is spoken by Qwen 1.7B Base copying the character's reference clip whose mood
                  fits the line, so a character keeps one voice. Lines that come out too long for the time
                  before the same character speaks again are reworded shorter by the engine (text only).

Usage: python prepare_worker.py <job.json>
"""
import json, os, sys, time, pathlib, traceback
import numpy as np, requests, soundfile as sf

ENGINE = "http://127.0.0.1:8765"
job_path = pathlib.Path(sys.argv[1])
JOB = json.loads(job_path.read_text(encoding="utf-8"))
OUT = pathlib.Path(JOB["out_dir"]); OUT.mkdir(parents=True, exist_ok=True)
DESIGN_DIR = pathlib.Path(JOB["design_dir"]); DESIGN_DIR.mkdir(parents=True, exist_ok=True)
PROGRESS = OUT / "progress.json"
MANIFEST = OUT / "manifest.json"

if os.name == "nt":   # not throttled to efficiency cores, but below normal priority so playback always wins
    import ctypes
    from ctypes import wintypes

    class PPT(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    h = k32.GetCurrentProcess()
    s = PPT(1, 0x1, 0)
    k32.SetProcessInformation(h, 4, ctypes.byref(s), ctypes.sizeof(s))
    k32.SetPriorityClass(h, 0x4000)  # BELOW_NORMAL_PRIORITY_CLASS

import torch
from qwen_tts import Qwen3TTSModel

MOOD_OF = {"neutral": "calm", "serious": "calm", "tender": "calm", "confused": "calm", "smug": "calm",
           "angry": "angry", "shouting": "angry", "scared": "scared", "happy": "happy", "excited": "happy",
           "laughing": "happy", "sad": "sad", "crying": "sad", "surprised": "surprised", "whisper": "whisper"}
MOOD_STYLE = {
    "calm": ("Speaking naturally and relaxed, steady energy.",
             "Honestly, I think we should head out early tomorrow. The weather looks fine, and the market opens at nine, so we will have plenty of time."),
    "angry": ("Now angry and shouting with force, but the same voice.",
              "Get back here right now! Do you hear me? I am not going to tell you again, so stop wasting my time!"),
    "scared": ("Now frightened and nervous, voice shaking, but the same voice.",
               "Wait, wait, please. I did not see anything, I swear. I just want to go home, okay? Please let me go."),
    "happy": ("Now happy and excited, bright energy, a little laugh in the voice, but the same voice.",
              "Look at this! We actually did it, all by ourselves! I can't believe it, this is the best day ever!"),
    "sad": ("Now sad and quiet, close to tears, but the same voice.",
            "I really thought things would be different this time. I tried so hard, and still, it was not enough."),
    "surprised": ("Now shocked and surprised, but the same voice.",
                  "What? No way, are you serious? Two million a month? That can't be right, can it? Show me that again!"),
    "whisper": ("Now whispering very quietly, breathy and tense, but the same voice.",
                "Shh, keep your voice down. They are right behind that door. Stay close to me and do not make a sound."),
}

t_start = time.time()
state = {"phase": "starting", "done": 0, "total": len(JOB["lines"]), "designed": 0, "to_design": 0,
         "paused": False, "error": None, "speech_s": 0.0, "work_s": 0.0}


def save_progress():
    state["elapsed_s"] = round(time.time() - t_start)
    PROGRESS.write_text(json.dumps(state), encoding="utf-8")


def gate():
    """True when the graphics card is free for us (no dub playing)."""
    try:
        return requests.get(f"{ENGINE}/prepare/gate", timeout=5).json().get("go", False)
    except Exception:
        return False


model = None
model_name = None


NEED_GB = 2.6 if bool(JOB.get("low_memory", False)) else 4.6   # weights (3.8 GB, or 1.8 GB in 4-bit) + codec + working memory


def other_gpu_workers():
    """Another preparing program of ours already on the graphics card (never run two side by side)."""
    if os.name != "nt":
        return 0
    try:
        import subprocess
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like '*prepare_worker*' -and $_.ProcessId -ne " + str(os.getpid()) + " -and $_.ParentProcessId -ne " + str(os.getpid()) + " }).Count"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return max(0, int(out or 0) - 1)   # our own launcher process counts once
    except Exception:
        return 0


def wait_for_memory():
    """Load only when the graphics card has room (measured: the card filled up and spilled 0.6 GB into system memory)."""
    while True:
        free, total = torch.cuda.mem_get_info()
        if free / 2 ** 30 >= NEED_GB and other_gpu_workers() == 0:
            return
        state["paused"] = True
        state["waiting_for_memory_gb"] = round(free / 2 ** 30, 2)
        save_progress()
        time.sleep(15)


def load(name):
    global model, model_name
    if model_name == name:
        return model
    unload()
    wait_for_memory()
    state["paused"] = False
    state.pop("waiting_for_memory_gb", None)
    kw = {}
    if LOW_MEMORY:   # measured: 2.3 GB on the card instead of 4.9 GB, about 14 s per line
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                                                       llm_int8_skip_modules=["speech_tokenizer", "lm_head", "codec_head", "embed_tokens",
                                                                              "codec_embedding", "text_embedding"])
    model = Qwen3TTSModel.from_pretrained(name, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa", **kw)
    model_name = name
    return model


def unload():
    global model, model_name, prompts
    model = None; model_name = None; prompts = {}
    globals()["m"] = None    # the loops keep a module-level reference too; without this the old model stayed on the card
                              # and the free-memory wait never ended (measured: REEZE re-voice stuck at 1.0 GB free)
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def wait_gpu():
    """Pause while a dub plays: free the graphics card, then wait."""
    if gate():
        return
    name = model_name
    unload()
    state["paused"] = True; save_progress()
    while not gate():
        time.sleep(10)
    state["paused"] = False; save_progress()
    if name:
        load(name)


def norm(y):
    y = np.asarray(y, dtype=np.float32)
    return y / (np.abs(y).max() + 1e-9) * 0.9


# ---------------------------------------------------------------- 1. voice design (cached per show)
DESIGN = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
BASE = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
needed = []   # (char_key, mood)
for ck, c in JOB["characters"].items():
    # (design method: only the calm anchor clip is needed, for the consistency gate)
    for mood in ["calm"] + ([] if JOB.get("method", "design") == "design" else sorted(set(c.get("moods", [])) - {"calm"})):
        d = DESIGN_DIR / c["folder"]
        if not (d / f"{mood}.wav").exists():
            needed.append((ck, mood))
state["to_design"] = len(needed); state["phase"] = "designing voices"; save_progress()
try:
    for ck, mood in needed:
        wait_gpu()
        m = load(DESIGN)
        c = JOB["characters"][ck]
        d = DESIGN_DIR / c["folder"]; d.mkdir(parents=True, exist_ok=True)
        style, text = MOOD_STYLE[mood]
        best = None
        for _ in range(2):   # the reference must be long enough for the voice copy (> 6 s)
            w, sr = m.generate_voice_design(text=text, language="English", instruct=c["description"] + " " + style)
            y = norm(w[0])
            if best is None or len(y) > len(best[0]):
                best = (y, sr)
            if len(y) / sr >= 6.0:
                break
        sf.write(d / f"{mood}.wav", best[0], best[1])
        (d / f"{mood}.txt").write_text(text, encoding="utf-8")
        (d / "description.txt").write_text(c["description"], encoding="utf-8")
        state["designed"] += 1; save_progress()
except Exception as e:
    state["error"] = f"voice design failed: {e}"; save_progress(); traceback.print_exc(); sys.exit(1)

# ---------------------------------------------------------------- 2. speak every line
prompts = {}
manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
def reusable(l):
    """A clip already made for this line can be kept if its source wording is unchanged (redo after a script change
    only re-speaks the lines whose words changed)."""
    m = manifest.get(str(l["i"]))
    return m is not None and m.get("src", l["text"]) == l["text"] and (OUT / f"{l['i']}.wav").exists()


state["done"] = sum(1 for l in JOB["lines"] if reusable(l))
state["phase"] = "speaking lines"; save_progress()


def ref_for(ck, mood):
    d = DESIGN_DIR / JOB["characters"][ck]["folder"]
    if not (d / f"{mood}.wav").exists():
        mood = "calm"
    return d / f"{mood}.wav", (d / f"{mood}.txt").read_text(encoding="utf-8")


METHOD = JOB.get("method", "design")
EMO_STYLE = {"neutral": "Speaking naturally.", "serious": "Speaking seriously and firmly.", "tender": "Speaking gently and warmly.",
             "confused": "Sounding puzzled and unsure.", "smug": "Sounding smug and self-satisfied.",
             "angry": "Angry, raising the voice.", "shouting": "Shouting angrily at full volume.",
             "scared": "Frightened, voice shaking.", "happy": "Happy and cheerful.", "excited": "Excited and energetic.",
             "laughing": "Laughing out loud while speaking.", "sad": "Sad and quiet.", "crying": "Crying, voice breaking.",
             "surprised": "Shocked and surprised.", "whisper": "Whispering very quietly."}
SAME_VOICE = "Same voice, same age and timbre; only the emotion changes: "
EMO_STYLE = {k: (v if k == "neutral" else SAME_VOICE + v[0].lower() + v[1:]) for k, v in EMO_STYLE.items()}
# v2 (rated 2 Dec: Seiji same person 3 -> 5, sounds human stays 5): keep the take closest to the calm anchor instead of
# the liveliest, up to 4 takes, gate 0.83, copy the calm voice below 0.80 (test lines: average 0.838 -> 0.885)
GATE_SIM = float(JOB.get("gate_sim", 0.83))
FALLBACK_SIM = float(JOB.get("fallback_sim", 0.80))
ROUNDS = tuple(JOB.get("take_rounds", (2, 2)))
PICK = JOB.get("pick", "closest")
LOW_MEMORY = bool(JOB.get("low_memory", False))   # opt-in 4-bit mode for 4-5 GB cards (rated 3.3 vs 4.6 of 5)
FALLBACK_COPY = bool(JOB.get("fallback_copy", True)) and not bool(JOB.get("low_memory", False))   # the copy model is not tested in 4-bit
line_sim = {}                                     # line -> best similarity to the character's anchor
# measured (Shigeru, 2 Dec): his designed lines and his copied lines were two different voices (rated same person 1 of 5);
# all lines from his calm voice: 0.884 between lines vs 0.824. So a character whose first 10 lines need the copied voice
# more than a third of the time is copied for every line.
COPY_ALL_AFTER = int(JOB.get("copy_all_after", 10))
COPY_ALL_SHARE = float(JOB.get("copy_all_share", 1 / 3))
char_seen = {}                                    # character -> [lines, lines below the fallback]
copy_all = set()
DELIVERY = JOB.get("delivery", "Expressive, animated acting with clear rises and falls in pitch, at a relaxed, unhurried pace, "
                               "taking short natural breaths between phrases.")
BATCH = 1 if LOW_MEMORY else int(JOB.get("batch_takes", 2))
gate_stats = {"lines": 0, "takes": 0, "sims": []}


def pitch_movement(y, sr):
    """Spread of the voice's pitch in semitones (higher = livelier)."""
    try:
        import librosa
        y16 = librosa.resample(np.asarray(y, dtype=np.float32), orig_sr=sr, target_sr=16000)
        f0 = librosa.yin(y16, fmin=70, fmax=500, sr=16000, frame_length=1024)
        rms = librosa.feature.rms(y=y16, frame_length=1024, hop_length=256)[0][:len(f0)]
        f0 = f0[:len(rms)][rms > 0.02 * (rms.max() + 1e-9) * 5]
        return float(np.std(12 * np.log2(f0 / np.median(f0)))) if len(f0) > 10 else 0.0
    except Exception:
        return 0.0


def similarity(wav_path, anchor_path):
    try:
        return requests.post(f"{ENGINE}/prepare/similarity", json={"wav": str(wav_path), "anchor": str(anchor_path)},
                             timeout=60).json().get("sim")
    except Exception:
        return None


def speak_design(text, ck, emotion, i, pace=None):
    """Qwen designs the line from the character's fixed description + the line's emotion (most human sound).
    Consistency gate: up to 3 takes (fixed seeds per character), keep the one closest to the character's calm
    anchor clip, stop early once it is close enough."""
    m = load(DESIGN)
    c = JOB["characters"][ck]
    anchor = DESIGN_DIR / c["folder"] / "calm.wav"
    seed0 = sum(ord(ch) for ch in ck) * 97
    best = None
    tmp = OUT / f"_take_{i}.wav"
    # measured against a professional dub: ours was flatter (3.8 vs 5.3 semitones), faster (4.15 vs 3.7 syllables/s)
    # and ran through phrases without breathing (1% vs 6% pauses inside lines)
    instruct = c["description"] + " " + EMO_STYLE.get(emotion, "Speaking naturally.") + " " + DELIVERY + (
        {"slow": " Speaking at a slow, unhurried pace with natural pauses.", "quick": " Speaking at a quick pace."}.get(pace, ""))
    done = False
    takes = []
    rounds = [1] * sum(ROUNDS) if BATCH == 1 else list(ROUNDS)
    for rnd, n in enumerate(rounds):
        torch.manual_seed(seed0 + rnd)
        torch.cuda.manual_seed_all(seed0 + rnd)
        if n == 1:
            ws, sr = m.generate_voice_design(text=text, language="English", instruct=instruct)
        else:
            ws, sr = m.generate_voice_design(text=[text] * n, language=["English"] * n, instruct=[instruct] * n)
        for w in ws[:n]:
            y = np.asarray(w, dtype=np.float32)
            gate_stats["takes"] += 1
            if not anchor.exists():
                best, done = (1.0, y, sr), True
                break
            sf.write(tmp, y, sr)
            sim = similarity(tmp, anchor)
            if sim is None:
                best, done = best or (0.0, y, sr), True
                break
            takes.append((sim, y, sr))
            if best is None or sim > best[0]:
                best = (sim, y, sr)
        if done or best[0] >= GATE_SIM:
            break
    # among the takes that keep the character's voice, the liveliest (most pitch movement) wins
    # (measured: "animated delivery" in the instruction alone barely changed the pitch movement)
    good = [t for t in takes if t[0] >= GATE_SIM]
    if not done and len(good) > 1 and PICK == "lively":
        best = max(good, key=lambda t: pitch_movement(t[1], t[2]))
    try:
        tmp.unlink()
    except OSError:
        pass
    gate_stats["lines"] += 1
    gate_stats["sims"].append(best[0])
    line_sim[i] = best[0]
    cs = char_seen.setdefault(ck, [0, 0])
    cs[0] += 1; cs[1] += best[0] < FALLBACK_SIM
    if FALLBACK_COPY and cs[0] >= COPY_ALL_AFTER and cs[1] / cs[0] > COPY_ALL_SHARE and ck not in copy_all:
        copy_all.add(ck)
        state.setdefault("copy_all", []).append(ck)
    state["gate"] = {"mean_sim": round(float(np.mean(gate_stats["sims"])), 3),
                     "takes_per_line": round(gate_stats["takes"] / gate_stats["lines"], 2),
                     "below_gate": int(sum(s < GATE_SIM for s in gate_stats["sims"]))}
    return best[1], best[2]


def speak(text, ck, mood, emotion="neutral", i=0, pace=None):
    if METHOD == "design":
        return speak_design(text, ck, emotion, i, pace)
    m = load(BASE)
    key = (ck, mood)
    if key not in prompts:
        wav, rtext = ref_for(ck, mood)
        prompts[key] = m.create_voice_clone_prompt(ref_audio=str(wav), ref_text=rtext, x_vector_only_mode=False)
    w, sr = m.generate_voice_clone(text=text, language="English", voice_clone_prompt=prompts[key])
    return np.asarray(w[0], dtype=np.float32), sr


def trimmed_len(y, sr):
    nz = np.where(np.abs(y) > 0.01 * (np.abs(y).max() + 1e-9) * 1.1)[0]
    return (nz[-1] - nz[0]) / sr if len(nz) else 0.0


def engine_reword(kind, text, words):
    try:
        r = requests.post(f"{ENGINE}/prepare/reword", json={"kind": kind, "text": text, "words": int(words)}, timeout=60)
        return r.json().get("text")
    except Exception:
        return None


try:
    for l in JOB["lines"]:
        if reusable(l):
            continue
        wait_gpu()
        t0 = time.time()
        ck, mood, text = l["char"], MOOD_OF.get(l["emotion"], "calm"), l["text"]
        y, sr = speak(text, ck, mood, l["emotion"], l["i"])
        d = trimmed_len(y, sr)
        # too long for the time before this character speaks again: shorter wording (max 2 tries)
        for _ in range(3):   # (first run: 2 tries at 0.95 left 12% of lines too long, which then fell back to the live voice)
            if l.get("budget") is None or d <= l["budget"] + 0.15:
                break
            shorter = engine_reword("shorten", text, len(text.split()) * l["budget"] / max(d, 0.3) * 0.85)
            if not shorter or len(shorter) >= len(text):
                break
            text = shorter
            y, sr = speak(text, ck, mood, l["emotion"], l["i"]); d = trimmed_len(y, sr)
        # clearly shorter than the subtitle's time and there is room: a slightly longer wording (one try)
        sub = l["end"] - l["start"]
        if d < 0.7 * sub and sub - d > 0.4 and l.get("room", 99) - d > 0.4:
            longer = engine_reword("lengthen", text, len(text.split()) * min(0.9 * sub, l.get("room", 99)) / max(d, 0.3))
            if longer and len(longer) > len(text):
                y2, sr2 = speak(longer, ck, mood, l["emotion"], l["i"]); d2 = trimmed_len(y2, sr2)
                if d2 <= min(l.get("room", 99), (l.get("budget") or 99) + 0.15):
                    y, sr, text, d = y2, sr2, longer, d2
        tgt = l.get("target")
        if tgt:
            room = min(l.get("room", 99), (l.get("budget") or 99) + 0.15, tgt * 1.05 + 0.1)
            for attempt in range(3):
                if d >= tgt - 0.3:
                    break
                if attempt < 2:
                    cand = engine_reword("lengthen", text, len(text.split()) * tgt * 0.97 / max(d, 0.3))
                    if not cand or len(cand) <= len(text):
                        continue
                    y2, sr2 = speak(cand, ck, mood, l["emotion"], l["i"])
                else:   # wording did not get there: same words, slower delivery
                    cand = text
                    y2, sr2 = speak(text, ck, mood, l["emotion"], l["i"], pace="slow")
                d2 = trimmed_len(y2, sr2)
                if d < d2 <= room:
                    y, sr, text, d = y2, sr2, cand, d2
        sf.write(OUT / f"{l['i']}.wav", y, sr)
        manifest[str(l["i"])] = {"text": text, "src": l["text"], "secs": round(len(y) / sr, 2), "mood": mood, "char": ck}
        MANIFEST.write_text(json.dumps(manifest), encoding="utf-8")
        state["done"] += 1; state["speech_s"] += len(y) / sr; state["work_s"] += time.time() - t0
        torch.cuda.empty_cache()     # give back working memory after every line, so it never builds up and spills
        save_progress()
    # measured on test lines: Shigeru line-to-line voice match 0.70 -> 0.82, Seiji 0.66 -> 0.79 with this pass
    if METHOD == "design" and FALLBACK_COPY:
        far = [l for l in JOB["lines"] if (line_sim.get(l["i"], 1.0) < FALLBACK_SIM or l["char"] in copy_all) and str(l["i"]) in manifest]
        state["phase"] = f"keeping voices consistent ({len(far)} lines)"; save_progress()
        for l in far:
            wait_gpu()
            m = load(BASE)
            ck = l["char"]
            d = DESIGN_DIR / JOB["characters"][ck]["folder"]
            anchor = d / "calm.wav"
            if not anchor.exists():
                continue
            key = (ck, "calm")
            if key not in prompts:
                prompts[key] = m.create_voice_clone_prompt(ref_audio=str(anchor), ref_text=(d / "calm.txt").read_text(encoding="utf-8"),
                                                           x_vector_only_mode=False)
            text = manifest[str(l["i"])]["text"]
            w, sr = m.generate_voice_clone(text=text, language="English", voice_clone_prompt=prompts[key])
            y = np.asarray(w[0], dtype=np.float32)
            tmp = OUT / f"_copy_{l['i']}.wav"
            sf.write(tmp, y, sr)
            sim = similarity(tmp, anchor)
            better = sim is not None and (sim > line_sim.get(l["i"], 1.0) or (ck in copy_all and sim >= FALLBACK_SIM - 0.05))
            if better and trimmed_len(y, sr) <= (l.get("budget") or 99) + 0.15:   # copy-all characters: the copy wins when it is close
                tmp.replace(OUT / f"{l['i']}.wav")
                manifest[str(l["i"])].update(secs=round(len(y) / sr, 2), kind="copied voice", sim=round(sim, 3))
                MANIFEST.write_text(json.dumps(manifest), encoding="utf-8")
            else:
                tmp.unlink(missing_ok=True)
    state["phase"] = "done"; save_progress()
except Exception as e:
    state["error"] = f"line {l.get('i')}: {e}"; save_progress(); traceback.print_exc(); sys.exit(1)
