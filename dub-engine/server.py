"""
Anime Dub Engine: a small local server that turns an episode's English
subtitle lines into an expressive English voice track, ahead of time.

  extension --(subtitle lines + video position)--> this server
  this server --(Ollama)--> who is speaking, emotion, natural dub wording
  this server --(Chatterbox, on the NVIDIA GPU)--> voice clip per line
  extension <--(clip + timing)-- plays it exactly when the line starts

Everything runs on this PC. Start it with start-engine.bat.
"""
import io
import json
import os
import re
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

ROOT = Path(__file__).parent
VOICES = ROOT / "voices"
CONFIG = json.loads((ROOT / "config.json").read_text()) if (ROOT / "config.json").exists() else {}

OLLAMA = CONFIG.get("ollama_url", "http://127.0.0.1:11434")
OLLAMA_MODEL = CONFIG.get("ollama_model", "qwen2.5:1.5b")   # Apache-2.0 (qwen2.5:3b is a research licence)
# 0 = run the labelling LLM on the CPU so the 6 GB GPU has room for the voice model + voice remover
OLLAMA_NUM_GPU = int(CONFIG.get("ollama_num_gpu", 0))
# CPU threads for the labelling LLM; the rest stay free for the voice model's per-token loop
OLLAMA_THREADS = int(CONFIG.get("ollama_threads", 6))
TTS_MODEL = CONFIG.get("tts_model", "standard")  # 'standard' (emotion control) | 'turbo' (faster)
LOOKAHEAD = float(CONFIG.get("lookahead_seconds", 120))
ANNOTATE_BATCH = int(CONFIG.get("annotate_batch", 10))
DIALOGUE_DB = float(CONFIG.get("dialogue_db", -29.0))   # default speech level; with look-ahead each line copies the
# Japanese actor's own measured level, so the voice/background balance matches the original mix   # speech level of every English line (dBFS, voiced parts)
SEPARATE_CHUNK = float(CONFIG.get("separate_chunk", 1.0))   # seconds per live voice-removal chunk
# extra playback delay on top of the chunk to absorb processing time (measured p95 442 ms, max 489 ms
# for 1 s chunks while TTS runs on an RTX 4050)
SEPARATE_MARGIN = float(CONFIG.get("separate_margin", 0.55))

SKIP_NAME = re.compile(r"^\s*(sign|song|lyrics?|title|caption|note|insert|typeset)\b", re.I)
LOG_FILE = ROOT / "engine.log"


def log(msg):
    print(msg, flush=True)
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(time.strftime("%H:%M:%S ") + msg + "\n")
    except OSError:
        pass


CHARACTERS = ["kid", "girl", "woman", "boy", "young_man", "man", "old_man", "villain"]
MALE_FIX = {"girl": "boy", "woman": "young_man", "kid": "boy"}
FEMALE_FIX = {"boy": "girl", "young_man": "woman", "man": "woman", "old_man": "woman", "villain": "woman"}
EMOTIONS = ["neutral", "happy", "excited", "sad", "crying", "angry", "shouting", "scared",
            "surprised", "whisper", "tender", "laughing", "smug", "confused", "serious"]

# emotion -> (preferred Expresso styles in order, exaggeration 0..1, speed)
EMOTION_STYLE = {
    "neutral":   (["default"], 0.45, 1.0),
    "serious":   (["default", "enunciated"], 0.5, 0.97),
    "happy":     (["happy", "default"], 0.6, 1.03),
    "excited":   (["happy", "laughing"], 0.8, 1.08),
    "sad":       (["sad", "default"], 0.55, 0.95),
    "crying":    (["sad"], 0.85, 0.92),
    "angry":     (["enunciated", "default"], 0.85, 1.05),
    "shouting":  (["enunciated", "happy", "default"], 1.0, 1.08),
    "scared":    (["scared", "confused", "whisper", "sad"], 0.75, 1.08),   # "scared" exists only in the open per-type set
    "surprised": (["confused", "happy"], 0.75, 1.05),
    "whisper":   (["whisper"], 0.4, 0.95),
    "tender":    (["whisper", "default"], 0.45, 0.95),
    "laughing":  (["laughing", "happy"], 0.8, 1.03),
    "smug":      (["happy", "default"], 0.6, 0.98),
    "confused":  (["confused", "default"], 0.55, 1.0),
}
TAG_FOR = {"laughing": "[chuckle]", "crying": "[sniff]", "scared": "[gasp]", "surprised": "[gasp]", "sad": "[sigh]"}

app = FastAPI(title="Anime Dub Engine")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ------------------------------------------------------------------ state
lock = threading.Lock()
episodes = {}          # id -> Episode
current_id = None


class Episode:
    def __init__(self, eid, lines):
        self.id = eid
        self.lines = lines                 # list of dicts: i, start, end, text, name, style
        self.ann = {}                      # i -> annotation dict
        self.audio = {}                    # i -> (wav bytes, seconds)
        self.failed = set()
        self.position = 0.0
        self.cast = {}                     # speaker name -> character type (kept consistent)
        self.series = f"episode-{eid}"
        self.voices = {}                   # speaker -> {"voice", "character", "gender"} (per show, saved)
        import scout as _scout
        self.scout = _scout.ScoutStore()   # look-ahead audio from the scout tab (memory only)
        self.feat = {}                     # i -> measurements of the original performance
        self.clusters = []                 # [centroid, count, key] voice fingerprints of unnamed speakers
        self.loud = {}                     # speaker key -> running mean loudness of the original
        self.offset = {}                   # i -> seconds from subtitle start to the actor's real speech start
        self.votes = {}                    # speaker -> {"male": n, "female": n} from the text labels
        self.jp_pitch = {}                 # speaker -> measured pitch of the Japanese actor (look-ahead)
        self.compare = {}                  # 'ja' / 'en' -> ScoutStore of a recorded scene (comparison tool, memory only)
        self.reactions = []                # (t0, t1) original laughs/gasps/... kept in the background
        self.retakes = 0                   # clips regenerated by the quality gate
        self.shortened = 0                 # clips regenerated with a shorter rewrite
        self.lengthened = 0                # clips regenerated with a longer rewrite (fill the actor's time)
        self.lead = {}                     # i -> silence before the first word in our clip
        self.speech_len = {}               # i -> first-to-last audible speech in our clip
        self.react_scanned = set()
        self.updated = time.time()


class EpisodeIn(BaseModel):
    id: str
    lines: list
    title: str | None = None
    series: str | None = None
    versions: list | None = None
    audioLocale: str | None = None


class PositionIn(BaseModel):
    id: str
    t: float


# ------------------------------------------------------------------ TTS model
tts = None
tts_lock = threading.Lock()
cond_key = None
status = {"tts": "loading", "ollama": "unknown", "error": None, "device": None}


def load_tts():
    global tts
    device = "cuda" if torch.cuda.is_available() else "cpu"
    status["device"] = torch.cuda.get_device_name(0) if device == "cuda" else "CPU (no NVIDIA GPU found, will be slow)"
    try:
        if TTS_MODEL == "turbo":
            from chatterbox.tts_turbo import ChatterboxTurboTTS
            tts = ChatterboxTurboTTS.from_pretrained(device=device)
        else:
            from chatterbox.tts import ChatterboxTTS
            tts = ChatterboxTTS.from_pretrained(device=device)
        status["tts"] = "ready"
    except Exception as e:
        status["tts"] = "error"
        status["error"] = f"TTS load failed: {e}"
        traceback.print_exc()


# where the mood clips (the delivery of strong emotions) come from: the open per-type clips made with Qwen3-TTS
# VoiceDesign (voices_open, Apache-2.0) by default; a personal config.json may point style_dir at another set
OPEN_STYLES = ROOT / "voices_open"
STYLE_ROOT = {"dir": Path(CONFIG["style_dir"]) if CONFIG.get("style_dir") else (OPEN_STYLES if OPEN_STYLES.exists() else VOICES)}


def reference_for(character, emotion):
    styles, _, _ = EMOTION_STYLE.get(emotion, EMOTION_STYLE["neutral"])
    root = STYLE_ROOT["dir"]
    folder = root / character
    if not folder.exists():
        folder = next((f for f in (root / "woman", OPEN_STYLES / character, OPEN_STYLES / "woman", VOICES / "woman")
                       if (f / "default.wav").exists()), root / "woman")
    for st in styles + ["default"]:
        p = folder / f"{st}.wav"
        if p.exists():
            return p
    any_wav = sorted(folder.glob("*.wav"))
    if not any_wav:
        raise RuntimeError(f"No voice clips in {folder}. Run voice_bank.py first.")
    return any_wav[0]


# ------------------------------------------------------------------ voice pool: one voice per character
POOL_DIR = VOICES / "pool"
CASTS_DIR = ROOT / "casts"
POOL = {}
if (POOL_DIR / "pool.json").exists():
    POOL = {k: v for k, v in json.loads((POOL_DIR / "pool.json").read_text())["voices"].items()
            if (POOL_DIR / f"{k}.wav").exists()}
MALE_TYPES = {"boy", "young_man", "man", "old_man", "villain"}
SHIFT_FOR = {"kid": 2.0, "boy": 1.0}          # light pitch-up for young voices (boys max 1 semitone)
cast_lock = threading.Lock()


def series_key(ep_id, title, series=None):
    """Cast files are per show, so a character keeps its voice across episodes."""
    if series:   # e.g. "/series/GXXXX/show-name" from the page's series link
        m = re.search(r"/series/([A-Z0-9]+)(?:/([a-z0-9-]+))?", series)
        if m:
            return (m.group(2) or m.group(1)).lower()[:60]
    t = (title or "").strip()
    if re.search(r"(?i)watch popular anime|play games|shop online", t):
        t = ""   # Crunchyroll's generic page title says nothing about the show
    t = re.sub(r"(?i)^watch\s+", "", t).split(" - ")[0]
    t = re.sub(r"(?i)\s*(season \d+|episode \d+|ep\.? ?\d+|e\d+)\b.*$", "", t).strip(" -|:")
    t = re.sub(r"(?i)\s*\|?\s*crunchyroll\s*$", "", t).strip()
    key = re.sub(r"[^a-z0-9]+", "-", t.lower()).strip("-")[:60]
    return key or f"episode-{re.sub(r'[^A-Za-z0-9]+', '', ep_id)}"


def load_cast(key):
    p = CASTS_DIR / f"{key}.json"
    try:
        return json.loads(p.read_text()) if p.exists() else {}
    except Exception:
        return {}


def save_cast(key, cast):
    CASTS_DIR.mkdir(exist_ok=True)
    (CASTS_DIR / f"{key}.json").write_text(json.dumps(cast, indent=2))


# pitch band (rank within the gender, 0 = lowest, 1 = highest) for each voice type
TYPE_BAND = {"boy": (0.55, 1.0), "young_man": (0.4, 0.9), "man": (0.15, 0.7), "old_man": (0.0, 0.35),
             "villain": (0.0, 0.35), "kid": (0.65, 1.0), "girl": (0.45, 1.0), "woman": (0.0, 0.65)}
_pool_emb = {}


def pool_embeddings():
    """Voice fingerprint of every pool voice (cached in voices/pool/emb.npz)."""
    global _pool_emb
    if _pool_emb and set(_pool_emb) >= set(POOL):
        return _pool_emb
    cache = POOL_DIR / "emb.npz"
    d = dict(np.load(cache)) if cache.exists() else {}
    missing = [k for k in POOL if k not in d]
    if missing and tts is not None:
        for k in missing:
            y, sr = sf.read(POOL_DIR / f"{k}.wav", dtype="float32")
            import librosa
            e = tts.ve.embeds_from_wavs([librosa.resample(y, orig_sr=sr, target_sr=16000)], sample_rate=16000).mean(0)
            d[k] = (e / (np.linalg.norm(e) + 1e-9)).astype(np.float32)
        np.savez(cache, **d)
    _pool_emb = d
    return d


def pick_distinct(ep, free, g, character, band=None):
    """Within the voice type's pitch band, pick the free voice that is furthest from every voice
    already cast in this show (maximise the minimum fingerprint distance)."""
    same = sorted([k for k, v in POOL.items() if v["gender"] == g], key=lambda k: POOL[k]["pitch_hz"])
    rank = {k: i / max(1, len(same) - 1) for i, k in enumerate(same)}
    lo, hi = band or TYPE_BAND.get(character, (0.0, 1.0))
    band = [k for k in free if lo <= rank.get(k, 0.5) <= hi]
    if character == "boy":   # very high male voices pitched up sound female
        band = [k for k in band if POOL[k]["pitch_hz"] <= 145] or band
    cands = band or free
    emb = pool_embeddings()
    cast = [e["voice"] for e in ep.voices.values() if e.get("voice") in emb]
    if not cast or not all(k in emb for k in cands):
        mid = (lo + hi) / 2
        return min(cands, key=lambda k: abs(rank.get(k, 0.5) - mid))
    def score(k):
        sims = [float(emb[k] @ emb[c]) for c in cast]
        return max(sims)          # lower = more distinct from the closest cast member
    return min(cands, key=score)


def assign_voice(ep, speaker, character, gender, band=None):
    """Give each named speaker a pool voice no other character in this show uses."""
    if not POOL or not speaker or speaker == "?":
        return None
    with cast_lock:
        entry = ep.voices.get(speaker)
        if entry:
            return entry["voice"]
        g = {"male": "M", "female": "F"}.get(gender) or ("M" if character in MALE_TYPES else "F")
        used = {e["voice"] for e in ep.voices.values()}
        free = [k for k, v in POOL.items() if v["gender"] == g and k not in used]
        if not free:  # pool exhausted: reuse the least-used voice of that gender
            free = [k for k, v in POOL.items() if v["gender"] == g] or list(POOL)
        pick = pick_distinct(ep, free, g, character, band)
        ep.voices[speaker] = {"voice": pick, "character": character, "gender": g, "v2": True}
        save_cast(ep.series, ep.voices)
        log(f"voice for {speaker} ({g}, {character}): {pick} {POOL[pick]['pitch_hz']:.0f} Hz")
        return pick


def pool_reference(voice, character):
    shift = SHIFT_FOR.get(character, 0.0)
    src = POOL_DIR / f"{voice}.wav"
    if not shift:
        return src
    out = POOL_DIR / "_shift" / f"{voice}_{shift:+.1f}.wav"
    if not out.exists():
        import librosa
        out.parent.mkdir(exist_ok=True)
        y, sr = sf.read(src, dtype="float32")
        sf.write(out, librosa.effects.pitch_shift(y, sr=sr, n_steps=shift), sr)
    return out


cond_cache = {}  # (ref path, exaggeration) -> prepared Conditionals, so switching speakers is instant


STYLE_VARIANT = CONFIG.get("style_variant", "keep")   # 'keep' = character's speaker embedding, 'style' = actor's
# Expresso actor (unshifted) used for the *delivery* of each voice type
STYLE_SOURCE = {"kid": "woman", "girl": "woman", "woman": "woman",
                "boy": "young_man", "young_man": "young_man", "man": "man", "old_man": "man", "villain": "man"}
# turbo paralinguistic tags, used only when the emotion is strong
TURBO_TAG = {"angry": "[angry]", "shouting": "[angry]", "crying": "[crying]", "sad": "[sigh]",
             "laughing": "[laugh]", "happy": "[happy]", "excited": "[happy]", "scared": "[fear]",
             "surprised": "[surprised]", "whisper": "[whispering]", "smug": "[sarcastic]"}
# (no tag for "serious": measured, "[dramatic]" made all male voices sound more alike)
GAIN_DB = {"shouting": 4.0, "angry": 3.0, "excited": 2.0, "surprised": 1.5, "laughing": 1.0,
           "whisper": -5.0, "sad": -3.0, "crying": -2.0, "tender": -3.0, "scared": -1.0}
_base_conds = {}   # ref path -> Conditionals prepared from that clip alone


def _prepared(ref):
    """Conditionals for one reference clip (cached). Caller holds tts_lock."""
    key = str(ref)
    if key not in _base_conds:
        if len(_base_conds) > 160:
            _base_conds.clear()
        tts.prepare_conditionals(key, exaggeration=0.5)
        _base_conds[key] = tts.conds
    return _base_conds[key]


STRONG_EMOTIONS = {"angry", "shouting", "crying", "scared", "surprised", "laughing", "whisper", "excited", "sad"}


def conds_for(voice, character, emotion, variant=None, intensity=1.0):
    """Timbre from the character's pool voice; for strong emotions only, the delivery (prompt speech
    tokens) from an emotional clip. Measured: borrowing the delivery for every line made all male
    voices converge (pair similarity 0.716 -> 0.773), so mild lines keep the character's own prompt."""
    from chatterbox.tts_turbo import Conditionals
    from chatterbox.models.t3.modules.cond_enc import T3Cond
    variant = variant or STYLE_VARIANT
    pool = _prepared(pool_reference(voice, character))
    if emotion not in STRONG_EMOTIONS or intensity < 0.6 or variant == "plain":
        return pool
    # a per-type open set (open_styles_v2) has a folder for every voice type: the delivery comes from a voice of the same
    # age and kind; the older sets have only man / woman / young_man (STYLE_SOURCE)
    root = STYLE_ROOT["dir"]
    src = character if (root.resolve() != VOICES.resolve() and (root / character / "default.wav").exists()) else STYLE_SOURCE.get(character, "woman")
    style_ref = reference_for(src, emotion)
    key = ("hybrid", voice, character, str(style_ref), variant)
    if key not in cond_cache:
        style = _prepared(style_ref)
        spk = pool.t3.speaker_emb if variant == "keep" else style.t3.speaker_emb
        t3 = T3Cond(speaker_emb=spk, cond_prompt_speech_tokens=style.t3.cond_prompt_speech_tokens,
                    emotion_adv=pool.t3.emotion_adv)
        if len(cond_cache) > 160:
            cond_cache.clear()
        cond_cache[key] = Conditionals(t3, pool.gen)
    return cond_cache[key]


def emotional_text(text, emotion, intensity):
    tag = TURBO_TAG.get(emotion)
    strong = intensity >= 0.6 or emotion in ("whisper", "laughing", "crying")
    if TTS_MODEL == "turbo" and tag and strong and not text.startswith("["):
        return f"{tag} {text}"
    return text


def apply_gain(y, emotion, intensity):
    db = GAIN_DB.get(emotion, 0.0) * (0.5 + 0.5 * min(1.0, intensity / 0.8))
    if db:
        y = y * (10 ** (db / 20))
        peak = float(np.max(np.abs(y))) if len(y) else 0
        if peak > 0.97:  # soft limiter
            y = np.tanh(y / peak * 1.5) / np.tanh(1.5) * 0.97
    return y.astype(np.float32)


def synthesize(text, character, emotion, intensity, voice=None, variant=None, target_db=None):
    """Returns (float32 numpy audio at tts.sr, sample rate, speed)."""
    global cond_key
    _, base_ex, speed = EMOTION_STYLE.get(emotion, EMOTION_STYLE["neutral"])
    exaggeration = float(np.clip(base_ex * (0.7 + 0.5 * intensity), 0.25, 1.0))
    with tts_lock, torch.inference_mode():
        if voice:
            tts.conds = conds_for(voice, character, emotion, variant, intensity)
            cond_key = None
        else:
            ref = reference_for(character, emotion)
            key = (str(ref), round(exaggeration, 1))
            if key != cond_key:
                if key in cond_cache:
                    tts.conds = cond_cache[key]
                else:
                    tts.prepare_conditionals(str(ref), exaggeration=exaggeration)
                    if len(cond_cache) > 160:
                        cond_cache.clear()
                    cond_cache[key] = tts.conds
                cond_key = key
        if TTS_MODEL == "turbo":
            wav = tts.generate(emotional_text(text, emotion, intensity), temperature=0.8)
        else:
            cfg = 0.3 if exaggeration > 0.7 else 0.5
            wav = tts.generate(text, exaggeration=exaggeration, cfg_weight=cfg, temperature=0.8)
    y = wav.squeeze().cpu().numpy().astype(np.float32)
    # trim leading/trailing silence so the line starts right on cue
    nz = np.where(np.abs(y) > 0.01)[0]
    sr_lead = int(tts.sr * 0.01)  # keep <= 10 ms of lead-in so the voice starts on cue
    if len(nz):
        y = y[max(0, nz[0] - sr_lead): nz[-1] + int(tts.sr * 0.03)]  # 30 ms tail
    # every line at the same speech level first (the emotion gain then makes shouts louder, whispers softer)
    voiced = y[np.abs(y) > 0.01]
    if len(voiced):
        rms_db = 20 * np.log10(np.sqrt(np.mean(voiced ** 2)) + 1e-9)
        y = y * (10 ** (((target_db if target_db is not None else DIALOGUE_DB) - rms_db) / 20))
    if target_db is None:   # (a measured level already includes how loud the actor shouted or whispered)
        y = apply_gain(y, emotion, intensity)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 0.89:   # keep 1 dB of headroom
        y = (y / peak * 0.89).astype(np.float32)
    return y, tts.sr, speed


# ------------------------------------------------------------------ fit each clip to its subtitle
def compress_pauses(y, sr, longer=0.20, keep=0.12):
    """Shorten silent gaps inside a line (over 200 ms) to 120 ms."""
    fr = int(0.01 * sr)
    if len(y) < fr * 10:
        return y
    e = np.sqrt(np.convolve(y ** 2, np.ones(fr) / fr, mode="same"))
    quiet = e < 0.008
    out, k, n = [], 0, len(y)
    while k < n:
        if quiet[k]:
            j = k
            while j < n and quiet[j]:
                j += 1
            if (j - k) / sr > longer and k > 0 and j < n:
                half = int(keep * sr / 2)
                out.append(y[k:k + half]); out.append(y[j - half:j])
            else:
                out.append(y[k:j])
            k = j
        else:
            j = k
            while j < n and not quiet[j]:
                j += 1
            out.append(y[k:j]); k = j
    return np.concatenate(out) if out else y


def stretch(y, sr, rate):
    """Pitch-preserving tempo change (WSOLA); rate > 1 = faster."""
    if abs(rate - 1) < 0.02:
        return y
    from audiotsm import wsola
    from audiotsm.io.array import ArrayReader, ArrayWriter
    reader = ArrayReader(y[None, :].astype(np.float32))
    writer = ArrayWriter(channels=1)
    wsola(channels=1, speed=rate).run(reader, writer)
    return writer.data[0].astype(np.float32)


def place_pause(y, sr, text, at, length, spoken=None):
    """Mirror a clear pause in the Japanese line: if the English text has a break (, . ... ! ? -), find the
    English gap nearest the same relative position and make it as long as the Japanese pause (max 1 s)."""
    if not re.search(r"[.!?…]\s+\S", text) or not spoken:   # only between sentences
        return y
    fr = int(0.01 * sr)
    e = np.sqrt(np.convolve(y ** 2, np.ones(fr) / fr, mode="same"))
    quiet = e < 0.008
    gaps, k, n = [], 0, len(y)
    while k < n:
        if quiet[k]:
            j = k
            while j < n and quiet[j]:
                j += 1
            if k > 0 and j < n and (j - k) / sr >= 0.06:
                gaps.append((k, j))
            k = j
        else:
            k += 1
    if not gaps:
        return y
    target = at / spoken * n
    g0, g1 = min(gaps, key=lambda g: abs((g[0] + g[1]) / 2 - target))
    want = int(min(0.25, length) * sr)   # capped: longer added pauses make speech sound spread out
    have = g1 - g0
    if want <= have:
        return np.concatenate([y[:g0 + want // 2], y[g1 - want // 2:]])
    return np.concatenate([y[:g0], np.zeros(want, np.float32), y[g1:]])


def fill_pauses(y, sr, extra):
    """Lengthen existing short silences inside the clip (natural breaks) to add up to `extra` seconds."""
    fr = int(0.01 * sr)
    e = np.sqrt(np.convolve(y ** 2, np.ones(fr) / fr, mode="same"))
    quiet = e < 0.008
    gaps, k, n = [], 0, len(y)
    while k < n:
        if quiet[k]:
            j = k
            while j < n and quiet[j]:
                j += 1
            if k > 0 and j < n and (j - k) / sr >= 0.05:
                gaps.append((k, j))
            k = j
        else:
            k += 1
    if not gaps:
        return y
    gaps = sorted(gaps, key=lambda g: g[1] - g[0], reverse=True)[:3]   # the clearest breaks
    add = int(extra * sr / len(gaps))
    out, last = [], 0
    for g0, g1 in sorted(gaps):
        mid = (g0 + g1) // 2
        out += [y[last:mid], np.zeros(min(add, int(0.35 * sr)), np.float32)]
        last = mid
    out.append(y[last:])
    return np.concatenate(out)


def natural_clip(y, sr):
    """Keep the voice model's own timing. Only an unnaturally long silence inside a line (> 0.8 s)
    is shortened to 0.5 s. Never stretched, never sped up, no padding."""
    return compress_pauses(y, sr, longer=0.8, keep=0.5)


def speech_rate(y, sr, text):
    """Syllables per second over the whole clip. The voice model's natural pace is ~4.2-6;
    a dragged clip falls below ~3, a rushed one goes above ~6.5."""
    import compare as _c
    return _c.syllables(text) / max(0.3, len(y) / sr)


def speech_extent(y, sr):
    """(seconds of silence/breath before the first word, seconds from first to last audible speech)."""
    fr = int(0.01 * sr)
    n = len(y) // fr
    if n < 3:
        return 0.0, len(y) / sr
    e = np.sqrt(np.mean(y[: n * fr].reshape(n, fr) ** 2, 1))
    on = np.where(e > max(0.003, 0.15 * float(np.percentile(e, 95))))[0]
    if not len(on):
        return 0.0, len(y) / sr
    return on[0] * 0.01, (on[-1] - on[0] + 1) * 0.01


def api_lengthen(text, words):
    """Ask the text model for a slightly longer natural version (same meaning) so the line fills the
    actor's speaking time without stretching the audio."""
    api = api_config()
    if not api:
        return None
    try:
        r = requests.post(f"{api['base']}/chat/completions", headers={"Authorization": f"Bearer {api['key']}"}, json={
            "model": api["model"], "temperature": 0.3, "max_tokens": 90,
            "messages": [{"role": "system", "content": "Rewrite this English dub line with about the given number of words. "
                          "Same meaning and natural spoken style; expand naturally (a name, a short reaction, spelling out "
                          "what is implied), never add new facts. Reply with the line only."},
                         {"role": "user", "content": f"<{max(1, words)} words> {text}"}]}, timeout=30)
        if r.status_code != 200:
            return None
        return r.json()["choices"][0]["message"]["content"].strip().strip('"') or None
    except Exception:
        return None


def gated_synth(ep, text, a, tdb):
    """Generate a line and check it: a take far from the voice's natural pace (rushed or cut short
    above 6.5 syllables/s, dragged below 3) is regenerated, up to 3 takes; the most natural one is kept."""
    best = None
    for take in range(3):
        y, sr, _ = synthesize(text, a["character"], a["emotion"], a["intensity"], a.get("voice"), target_db=tdb)
        sps = speech_rate(y, sr, text)
        score = abs(sps - 4.8) if sps else 0.0
        if best is None or score < best[0]:
            best = (score, y, sr)
        import compare as _c
        if not sps or _c.syllables(text) < 5 or 3.0 <= sps <= 6.5:   # fine (very short lines are not judged)
            break
        ep.retakes += 1
    return best[1], best[2]


def api_shorten(text, words):
    """Ask the text model for a shorter natural line with the same meaning (text only)."""
    api = api_config()
    if not api:
        return None
    try:
        r = requests.post(f"{api['base']}/chat/completions", headers={"Authorization": f"Bearer {api['key']}"}, json={
            "model": api["model"], "temperature": 0.3, "max_tokens": 80,
            "messages": [{"role": "system", "content": "Shorten this English dub line to about the given number of words. "
                          "Keep the meaning and natural spoken style. Reply with the line only."},
                         {"role": "user", "content": f"<{max(1, words)} words> {text}"}]}, timeout=30)
        if r.status_code != 200:
            return None
        out = r.json()["choices"][0]["message"]["content"].strip().strip('"')
        return out or None
    except Exception:
        return None


# ------------------------------------------------------------------ Ollama annotation
SYSTEM_PROMPT = f"""You are the voice director of an English anime dub.
You get English subtitle lines from a Japanese anime, with timing and the speaker name when known.
For EACH line decide:
- speaker: the character's name if known or you can tell from context, else a short description like "red-haired girl" (keep the same label for the same person).
- gender: male or female. Judge from the name, pronouns, how others address them (-kun, -chan, bro, sis, mister, miss), and speech style (rough or boastful "ore"/"boku"-style lines, "dude", "bro" suggest male).
- character: one of {CHARACTERS} (voice type: kid = small child, girl = teen/young woman, boy = young teen boy, villain = menacing deep voice). It must match the gender.
- emotion: one of {EMOTIONS}.
- intensity: 0.0 (calm) to 1.0 (extreme).
Use the FULL range of emotions; anime dialogue is rarely neutral. Read the cues: exclamation marks (!, !!, ?!),
CAPITALS, stutters (W-What), ellipses (...), insults, apologies, pleading, teasing, laughter (haha), questions, and the
previous lines' emotions (scenes stay emotional for a while). Use "neutral" only for calm, plain statements.
Reply with compact JSON only, short keys: {{"l": [{{"i": line number, "s": speaker, "g": "m" or "f", "c": character, "e": emotion, "n": intensity 0-9}}]}}"""

ANN_SCHEMA = {
    "type": "object",
    "properties": {"l": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "i": {"type": "integer"}, "s": {"type": "string"},
            "g": {"type": "string", "enum": ["m", "f"]},
            "c": {"type": "string", "enum": CHARACTERS},
            "e": {"type": "string", "enum": EMOTIONS},
            "n": {"type": "integer", "minimum": 0, "maximum": 9},
        },
        "required": ["i", "s", "g", "c", "e", "n"],
    }}},
    "required": ["l"],
}


def fix_gender(char, gender):
    if gender == "male":
        return MALE_FIX.get(char, char)
    if gender == "female":
        return FEMALE_FIX.get(char, char)
    return char


# ------------------------------------------------------------------ optional paid API (OpenAI-compatible)
API_FILE = ROOT / "api_key.txt"   # line 1: base URL (e.g. https://openrouter.ai/api/v1), line 2: key, line 3: model
API_REWRITE = bool(CONFIG.get("api_rewrite", True))
API_DEFAULT_MODEL = CONFIG.get("api_model", "deepseek/deepseek-chat-v3-0324")   # strong and cheap on OpenRouter   # with a strong model, also write natural spoken dub lines
_api_cache = {"mtime": None, "cfg": None}


TRANSLATION_FILE = ROOT / "translation.json"


def translation_mode():
    try:
        m = json.loads(TRANSLATION_FILE.read_text(encoding="utf-8")).get("mode")
    except Exception:
        m = None
    return m if m in ("api", "local") else ("api" if API_FILE.exists() else "local")


def rewrite_enabled():
    return API_REWRITE and api_config() is not None


def api_config():
    """Returns {base, key, model} when the translation mode is "api" and dub-engine/api_key.txt exists, else None
    (then Ollama on this PC is used). Only subtitle text is ever sent; the key is never logged."""
    if translation_mode() != "api":
        return None
    try:
        st = API_FILE.stat()
    except OSError:
        return None
    if _api_cache["mtime"] != st.st_mtime:
        parts = [x.strip() for x in API_FILE.read_text(encoding="utf-8").splitlines() if x.strip()]
        # accept the lines in any order: a URL, a key (sk-...), and an optional model name
        base = next((x for x in parts if x.startswith("http")), None)
        key = next((x for x in parts if x.startswith("sk-") or (len(x) > 30 and " " not in x and "/" not in x)), None)
        model = next((x for x in parts if x not in (base, key)), None)
        if key and not base:
            base = "https://openrouter.ai/api/v1" if key.startswith("sk-or-") else "https://api.deepseek.com/v1"
        if key and not model:
            model = API_DEFAULT_MODEL if "openrouter" in base else "deepseek-chat"
        _api_cache["cfg"] = {"base": base.rstrip("/"), "key": key, "model": model} if key else None
        _api_cache["mtime"] = st.st_mtime
        if _api_cache["cfg"]:
            log(f"labelling with API model {_api_cache['cfg']['model']} at {_api_cache['cfg']['base']}")
    return _api_cache["cfg"]


API_EXTRA = """
Also add "d" INSIDE each line object: the line as it would appear in a professional English DUB SCRIPT (not a subtitle). Each line shows a TARGET
WORD COUNT in angle brackets: write about that many words (within 1-2), so it fills the character's mouth time.
How good English dubs are written (measured on a professional dub: about half of its lines are 3+ words longer than the
subtitle, and almost none are left word-for-word):
- Rewrite EVERY line longer than 3 words into how an American actor would naturally say it, unless it already
  sounds exactly like natural speech. Never just copy the subtitle.
- When the same speaker's sentence runs over several lines, rephrase the whole sentence naturally and split it across
  those lines (each line's "d" is the part spoken in that line's time).
- Write the breaths: commas, dashes and ellipses where an actor would pause or breathe in a longer line.
- Follow the character voice sheet for attitude and word choice. Mild language only, unless the subtitle itself swears.
- Drop Japanese honorifics (-san, -kun, -chan, -sama, -dono; keep senpai/sensei only if they matter). "Yura-san" -> "Yura".
- Turn translated phrasing into speech: "It's said that...", "As for...", "As proof...", "there are said to be" -> say it
  the way people talk ("Word is...", "Look...", "Here's the proof!").
- Give each character a voice: cocky characters brag and tease, announcers sound like TV hosts (sign-offs, "folks"),
  old or formal characters stay formal, rough characters use casual slang. Mild attitude ("Too bad, buddy") is good;
  keep strong swearing only where the original is clearly rude.
- Prefer vivid, idiomatic English over literal wording.
- Stutters only for real fear or shock ("H-His sword!" -> "He... he drew his sword!" is fine; plain lines lose the stutter).
- Short reactions stay short and natural ("Huh?", "What?!", "Hmm...", "No way."). Long explanations can be split
  into two quick sentences.
- Keep every fact, name and plot point; never invent new facts.
Examples (style only, made-up lines):
<10 words> 'It's said that the north gate is dangerous at night.' -> 'Word is, the north gate's a death trap after dark.'
<8 words> 'What do you think, Kenta-kun?' -> 'Kenta, come on, what do you think?'
<5 words> 'As expected...' -> 'Called it. Of course.'
<9 words> 'So you just depend on your sword, huh?' -> 'So without that sword, you're nothing, huh?'
"""


def api_annotate(api, user, batch):
    prompt = SYSTEM_PROMPT + (API_EXTRA if API_REWRITE else "")
    t0 = time.time()
    r = requests.post(f"{api['base']}/chat/completions", headers={"Authorization": f"Bearer {api['key']}"}, json={
        "model": api["model"], "temperature": 0.3, "max_tokens": 90 * len(batch) + 100,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": user}],
    }, timeout=120)
    if r.status_code != 200:
        raise RuntimeError(f"API error {r.status_code}")   # no response body: it could echo request details
    j = r.json()
    txt = j["choices"][0]["message"]["content"].strip()
    if txt.startswith("```"):
        txt = txt.strip("`").split(chr(10), 1)[-1]
    u = j.get("usage") or {}
    api_usage["in"] += u.get("prompt_tokens", 0); api_usage["out"] += u.get("completion_tokens", 0)
    log(f"API labelled {len(batch)} lines in {time.time() - t0:.1f}s (tokens so far: {api_usage['in']} in, {api_usage['out']} out)")
    return json.loads(txt)


api_usage = {"in": 0, "out": 0}


def fitted_rewrite(new, original):
    """Use the API's spoken rewrite only if it is about as long as the original (it must fit the same time)."""
    if not new or not isinstance(new, str):
        return original
    new = new.replace(chr(0xFFFD), '').strip().strip('"')
    if not new or len(new) > len(original) * 1.9 + 10 or len(new) < len(original) * 0.5:
        return original
    return new


_sheet_lock = threading.Lock()


def voice_sheet(ep):
    """One line per character: attitude and vocabulary (cocky, formal, host, rude, shy...), written once per show
    by the text model from the subtitles (text only) and kept in casts/<show>.voicesheet.json."""
    if getattr(ep, "sheet", None) is not None:
        return ep.sheet
    with _sheet_lock:
        if getattr(ep, "sheet", None) is not None:
            return ep.sheet
        path = CASTS_DIR / f"{ep.series}.voicesheet.json"
        sheet = {}
        try:
            sheet = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        except Exception:
            sheet = {}
        api = api_config()
        if not sheet and api:
            sample = "\n".join(f"[{l.get('name') or '?'}] {l['text']}" for l in ep.lines[:220])
            try:
                r = requests.post(f"{api['base']}/chat/completions", headers={"Authorization": f"Bearer {api['key']}"}, json={
                    "model": api["model"], "temperature": 0.3, "max_tokens": 900, "response_format": {"type": "json_object"},
                    "messages": [{"role": "user", "content":
                        "These are English subtitles of an anime episode (speaker in brackets when known). For an English dub "
                        "script, write a short voice sheet: for each recurring character (also unnamed roles like 'host'), one "
                        "phrase on how they talk: attitude (cocky, formal, teasing, rude, shy, hyper, calm...), typical "
                        "vocabulary or verbal habits. Keep it under 20 words each. Reply as JSON {\"name\": \"how they talk\"}.\n\n" + sample}]},
                    timeout=120)
                if r.status_code == 200:
                    sheet = json.loads(r.json()["choices"][0]["message"]["content"])
                    CASTS_DIR.mkdir(exist_ok=True)
                    path.write_text(json.dumps(sheet, indent=2), encoding="utf-8")
                    log(f"voice sheet for '{ep.series}': {len(sheet)} characters")
            except Exception as e:
                log(f"voice sheet failed: {e}")
        ep.sheet = sheet if isinstance(sheet, dict) else {}
        return ep.sheet


def annotate(ep, batch):
    idx = [l["i"] for l in batch]
    first = idx[0]
    context = [l for l in ep.lines if first - 6 <= l["i"] < first][-6:]
    cast = ", ".join(f"{k}={v}" for k, v in list(ep.cast.items())[-15:]) or "unknown yet"

    def fmt(l):
        who = f" [{l['name']}]" if l.get("name") else ""
        style = f" (style {l['style']})" if l.get("style") and l["style"].lower() not in ("default", "main") else ""
        prev = ep.ann.get(l["i"])
        emo = f" <was {prev['emotion']}>" if prev else ""
        # word target from the voice model's own steady pace (~4.5 syllables/s, ~1.35 syllables per word),
        # filling the whole line (a professional dub measured 4.0 syllables per subtitle second, we were at 3.6)
        words = f" <{max(1, round((l['end'] - l['start']) * 1.0 * 4.5 / 1.35))} words>" if rewrite_enabled() else ""
        return f"{l['i']} @{l['start']:.1f}s ({l['end'] - l['start']:.1f}s){words}{who}{style}{emo}: {l['text']}"

    sheet = voice_sheet(ep) if api_config() and API_REWRITE else {}
    sheet_txt = ("Character voice sheet (keep each character's attitude and vocabulary consistent):\n"
                 + "\n".join(f"- {k}: {v}" for k, v in list(sheet.items())[:25]) + "\n\n") if sheet else ""
    user = (sheet_txt + f"Known cast so far: {cast}\n\n"
            + ("Previous lines (context only):\n" + "\n".join(fmt(l) for l in context) + "\n\n" if context else "")
            + "Lines to direct:\n" + "\n".join(fmt(l) for l in batch))
    t0 = time.time()
    # When Ollama shares the GPU it must take turns with the voice model (running both at once
    # slows the voice model ~8x). On the CPU (ollama_num_gpu = 0) it runs alongside freely.
    import contextlib
    api = api_config()
    if api:
        data = api_annotate(api, user, batch)
    elif not ollama_ready():
        raise RuntimeError("no translation yet: install Ollama or add an API key in the extension")
    else:
        with (tts_lock if OLLAMA_NUM_GPU else contextlib.nullcontext()):
            r = requests.post(f"{OLLAMA}/api/chat", json={
                "model": OLLAMA_MODEL, "stream": False, "think": False, "keep_alive": "60m",
                "format": ANN_SCHEMA,
                "options": {"temperature": 0.3, "num_ctx": 3072, "num_predict": 48 * len(batch) + 60, "num_gpu": OLLAMA_NUM_GPU,
                            "num_thread": OLLAMA_THREADS},
                "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
            }, timeout=240)
        r.raise_for_status()
        data = json.loads(r.json()["message"]["content"])
    got = {}
    # the dub line may come inside each line object ("d") or as a separate list {"d": [{"i", "d"}]}
    dmap = {int(x["i"]): x.get("d") for x in data.get("d", []) if isinstance(x, dict) and "i" in x} if isinstance(data.get("d"), list) else {}
    for c in data.get("l", []):
        if "i" in c and not c.get("d") and int(c["i"]) in dmap:
            c["d"] = dmap[int(c["i"])]
        if "i" in c:
            got[int(c["i"])] = {"speaker": c.get("s"), "gender": {"m": "male", "f": "female"}.get(c.get("g"), ""),
                                "character": c.get("c"), "emotion": c.get("e"), "intensity": (c.get("n", 4) or 0) / 9,
                                "dub": c.get("d")}
    for l in batch:
        a = got.get(l["i"]) or {"speaker": "?", "gender": "", "character": "woman", "emotion": "neutral", "intensity": 0.3}
        # a speaker name from the subtitle file beats the LLM's guess
        spk = (l.get("name") or a.get("speaker") or "?").strip()
        char = a.get("character") if a.get("character") in CHARACTERS else "woman"
        char = fix_gender(char, a.get("gender"))
        if spk and spk != "?" and a.get("gender") in ("male", "female"):
            ep.votes.setdefault(spk, {"male": 0, "female": 0})[a["gender"]] += 1
        # keep a character's voice consistent once we've decided it
        if spk and spk != "?":
            char = ep.cast.setdefault(spk, char)
        emo = a.get("emotion") if a.get("emotion") in EMOTIONS else "neutral"
        voice = assign_voice(ep, spk, char, a.get("gender"))
        ep.ann[l["i"]] = {"speaker": spk, "gender": a.get("gender", ""), "character": char, "emotion": emo,
                          "intensity": float(np.clip(a.get("intensity", 0.4), 0, 1)), "dub": fitted_rewrite(a.get("dub"), l["text"]),
                          "voice": voice}
    # second pass: lines of 4+ words the model left word-for-word get a dedicated dub rewrite (measured: a professional
    # dub leaves none word-for-word; with one pass we still left ~30% unchanged)
    api = api_config()
    if api and API_REWRITE:
        norm = lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()
        same = [l for l in batch if len(l["text"].split()) > 3 and norm(ep.ann[l["i"]]["dub"]) == norm(l["text"])]
        if same:
            try:
                fixed = api_restyle(api, ep, same)
                for l in same:
                    d = fitted_rewrite(fixed.get(l["i"]), l["text"])
                    if norm(d) != norm(l["text"]):
                        ep.ann[l["i"]]["dub"] = d
            except Exception as e:
                log(f"dub rewrite pass failed: {e}")
    status["ollama"] = "ok"
    log(f"annotated {len(batch)} lines ({idx[0]}-{idx[-1]}) in {time.time() - t0:.1f}s")


def api_restyle(api, ep, lines):
    """Rewrite subtitle lines as English dub lines (text only), using the show's voice sheet."""
    sheet = getattr(ep, "sheet", None) or {}
    who = lambda l: ep.ann.get(l["i"], {}).get("speaker") or l.get("name") or "?"
    user = ("Rewrite each subtitle line as a line from a professional English anime DUB script: natural spoken American "
            "English, how this character would really say it (see the voice sheet), same meaning and facts, no Japanese "
            "honorifics, about the target number of words, commas or dashes where the actor breathes. Do NOT return the "
            "subtitle unchanged. Mild language only unless the subtitle swears. Reply as JSON {\"d\": [{\"i\": n, \"d\": \"line\"}]}.\n\n"
            + ("Voice sheet:\n" + "\n".join(f"- {k}: {v}" for k, v in list(sheet.items())[:25]) + "\n\n" if sheet else "")
            + "\n".join(f"{l['i']} [{who(l)}] <{max(1, round((l['end'] - l['start']) * 1.0 * 4.5 / 1.35))} words>: {l['text']}" for l in lines))
    r = requests.post(f"{api['base']}/chat/completions", headers={"Authorization": f"Bearer {api['key']}"}, json={
        "model": api["model"], "temperature": 0.5, "max_tokens": 60 * len(lines) + 80, "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": user}]}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"API error {r.status_code}")
    u = r.json().get("usage") or {}
    api_usage["in"] += u.get("prompt_tokens", 0); api_usage["out"] += u.get("completion_tokens", 0)
    data = json.loads(r.json()["choices"][0]["message"]["content"])
    return {int(x["i"]): x.get("d") for x in data.get("d", []) if isinstance(x, dict) and "i" in x}


def fallback_annotation(ep, batch):
    for l in batch:
        t = l["text"]
        emo = "shouting" if t.count("!") >= 2 or (t.isupper() and len(t) > 3) else ("surprised" if t.endswith("?!") else "neutral")
        spk = l.get("name") or "?"
        # keep the same voice per named speaker (gender unknown without the LLM)
        char = ep.cast.get(spk) or ("young_man" if sum(map(ord, spk)) % 2 else "woman")
        ep.ann[l["i"]] = {"speaker": spk, "character": char, "voice": assign_voice(ep, spk, char, None),
                          "emotion": emo, "intensity": 0.6 if emo != "neutral" else 0.3, "dub": t}


# ------------------------------------------------------------------ background workers
def window(ep):
    lo, hi = ep.position - 3, ep.position + LOOKAHEAD
    return [l for l in ep.lines if l["end"] >= lo and l["start"] <= hi]


AGE_TO_CHAR = {("male", "kid"): "boy", ("male", "young"): "young_man", ("male", "adult"): "man", ("male", "old"): "old_man",
               ("female", "kid"): "kid", ("female", "young"): "girl", ("female", "adult"): "woman", ("female", "old"): "woman"}


def recast(ep, spk, gender, character, manual=False):
    """Give a speaker a new voice of the right gender/type and re-voice their lines not yet played."""
    with cast_lock:
        old = ep.voices.pop(spk, None)
    ep.cast[spk] = character
    voice = assign_voice(ep, spk, character, gender)
    if manual and spk in ep.voices:
        ep.voices[spk]["manual"] = True
        save_cast(ep.series, ep.voices)
    redo = 0
    for l in ep.lines:
        a = ep.ann.get(l["i"])
        if not a or a.get("speaker") != spk:
            continue
        a["gender"], a["character"], a["voice"] = gender, character, voice
        if l["start"] > ep.position + 1.5 and l["i"] in ep.audio:
            ep.audio.pop(l["i"], None)
            redo += 1
    save_labels(ep)
    log(f"recast {spk}: {old and old.get('gender')}/{old and old.get('character')} -> {gender}/{character}, "
        f"voice {voice}, re-voicing {redo} upcoming lines{' (set by you)' if manual else ''}")
    return voice


def reconcile_genders(ep):
    """Decide each character's gender by majority over all their labelled lines (not just the first)."""
    for spk, v in list(ep.votes.items()):
        total = v["male"] + v["female"]
        if total < 3 or spk == "?":
            continue
        maj = "male" if v["male"] > v["female"] else "female"
        if max(v["male"], v["female"]) / total < 0.6:
            continue
        entry = ep.voices.get(spk)
        if entry and entry.get("manual"):
            continue
        cur = (entry or {}).get("gender")
        if cur and cur != maj[0].upper():
            char = fix_gender(ep.cast.get(spk, "woman" if maj == "female" else "young_man"), maj)
            recast(ep, spk, maj, char)


LABELS_DIR = ROOT / "labels"


def save_labels(ep):
    """Labels are cached per episode, so replaying or reloading an episode is instant."""
    try:
        LABELS_DIR.mkdir(exist_ok=True)
        key = re.sub(r"[^A-Za-z0-9_-]+", "", ep.id)[:80]
        (LABELS_DIR / f"{key}.json").write_text(json.dumps({"n": len(ep.lines), "ann": ep.ann}))
    except OSError:
        pass


def load_labels(ep):
    key = re.sub(r"[^A-Za-z0-9_-]+", "", ep.id)[:80]
    p = LABELS_DIR / f"{key}.json"
    try:
        d = json.loads(p.read_text()) if p.exists() else None
        if d and d.get("n") == len(ep.lines):
            ep.ann = {int(k): v for k, v in d["ann"].items()}
            # the saved cast (possibly corrected since) wins over voices stored with old labels
            for a in ep.ann.values():
                e = ep.voices.get(a.get("speaker"))
                if e:
                    a["voice"], a["character"] = e["voice"], e["character"]
                    a["gender"] = {"M": "male", "F": "female"}.get(e.get("gender"), a.get("gender", ""))
    except Exception:
        pass


def annotator_loop():
    while True:
        try:
            ep = episodes.get(current_id)
            win = window(ep) if ep else []
            todo = [l for l in win if l["i"] not in ep.ann] if ep else []
            if ep and not todo:
                # all subtitle lines are known up front: keep labelling ahead to the end of the episode
                todo = [l for l in ep.lines if l["start"] > ep.position and l["i"] not in ep.ann]
            if not todo:
                time.sleep(0.3)
                continue
            soon = [l for l in win if ep.position - 1 <= l["start"] <= ep.position + 10]
            cold = not any(l["i"] in ep.ann for l in soon)  # new episode or a seek
            # never let voicing starve: keep at least 30 s ahead labelled no matter what
            short = any(l["i"] not in ep.ann for l in win if l["start"] <= ep.position + 30)
            pending = sum(1 for l in win if l["i"] in ep.ann and l["i"] not in ep.audio and l["i"] not in ep.failed)
            # otherwise the voice model has priority: only annotate when its queue runs short
            if OLLAMA_NUM_GPU and not cold and not short and pending >= 8:
                time.sleep(0.2)
                continue
            todo = todo[:4 if cold else ANNOTATE_BATCH]
            try:
                annotate(ep, todo)
                reconcile_genders(ep)
                save_labels(ep)
            except Exception as e:
                status["ollama"] = f"error: {e}"
                log(f"Ollama annotation failed, using simple rules: {e}")
                fallback_annotation(ep, todo)
        except Exception:
            traceback.print_exc()
            time.sleep(1)


# ------------------------------------------------------------------ look-ahead measurements
def scout_active(ep):
    return ep is not None and time.time() - ep.scout.updated < 15


# ------------------------------------------------------------------ keep laughs, gasps and other reactions
# Reactions (laughs, gasps, sighs, screams, groans) are not in the subtitles. In look-ahead mode we keep
# the original ones: short voiced snippets in the separated vocals that fall outside every subtitle line
# and that a small CPU sound classifier (PANNs CNN14) recognises as a reaction rather than speech.
# Measured offline: 0 of 16 speech samples passed this rule. This is the stream's own audio left in place.
KEEP_REACTIONS = bool(CONFIG.get("keep_reactions", True))
REACT_LABELS = ["Laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle", "Gasp", "Sigh", "Screaming", "Grunt",
                "Crying, sobbing", "Whimper", "Groan", "Breathing", "Wail, moan", "Shout", "Yell", "Battle cry", "Pant"]
SPEECH_LABELS = ["Speech", "Male speech, man speaking", "Female speech, woman speaking", "Child speech, kid speaking",
                 "Conversation", "Narration, monologue", "Singing", "Song"]
_tagger = {"m": None, "ri": None, "si": None, "failed": False}
react_stats = {"candidates": 0, "kept": 0, "cpu_s": 0.0, "audio_s": 0.0}


def tagger():
    if _tagger["m"] is None and not _tagger["failed"]:
        try:
            torch.set_num_threads(max(2, torch.get_num_threads() // 2))
            from panns_inference import AudioTagging, labels
            _tagger["m"] = AudioTagging(checkpoint_path=None, device="cpu")
            _tagger["ri"] = [labels.index(x) for x in REACT_LABELS if x in labels]
            _tagger["si"] = [labels.index(x) for x in SPEECH_LABELS if x in labels]
        except Exception as e:
            _tagger["failed"] = True
            log(f"reaction classifier unavailable: {e}")
    return _tagger["m"]


def is_reaction(y16):
    """True if a 16 kHz mono snippet sounds like a reaction rather than words."""
    import librosa
    m = tagger()
    if m is None:
        return False
    y32 = librosa.resample(y16, orig_sr=16000, target_sr=32000).astype(np.float32)
    if len(y32) < 32000:
        y32 = np.pad(y32, (0, 32000 - len(y32)))
    t = time.time()
    clip, _ = m.inference(y32[None, :])
    react_stats["cpu_s"] += time.time() - t
    react_stats["audio_s"] += len(y16) / 16000
    p = clip[0]
    r, sp = float(p[_tagger["ri"]].max()), float(p[_tagger["si"]].max())
    return r > 0.1 and r > sp


def scan_reactions(ep):
    """Find reactions in newly stored look-ahead audio."""
    with ep.scout.lock:
        segs = [s for s in ep.scout.segs if s.t0 not in ep.react_scanned]
    for s in segs:
        ep.react_scanned.add(s.t0)
        voc = s.voc
        fr = 320                                             # 20 ms at 16 kHz
        n = len(voc) // fr
        if n < 10:
            continue
        db = 20 * np.log10(np.sqrt(np.mean(voc[: n * fr].reshape(n, fr) ** 2, 1)) + 1e-9)
        thr = max(-48.0, float(np.percentile(db, 95)) - 22)
        on = db > thr
        k = 0
        while k < n:
            if not on[k]:
                k += 1
                continue
            j = k
            while j < n and (on[j] or (j + 5 < n and on[j:j + 5].any())):   # bridge gaps < 100 ms
                j += 1
            t0, t1 = s.t0 + k * 0.02, s.t0 + j * 0.02
            k = j
            if not (0.15 <= t1 - t0 <= 2.5):
                continue
            if any(l["start"] - 0.3 < t1 and t0 < l["end"] + 0.3 for l in ep.lines):
                continue                                     # inside or next to a subtitle line: words, not kept
            react_stats["candidates"] += 1
            snippet = ep.scout.vocals(max(0, t0 - 0.05), t1 + 0.05)
            if snippet is not None and is_reaction(snippet):
                ep.reactions.append((t0, t1))
                react_stats["kept"] += 1
                log(f"kept reaction {t0:.1f}-{t1:.1f}s ({t1 - t0:.1f}s)")


def mix_reactions(ep, pcm, sr, a, dur):
    """Add kept reactions (original vocals, original level) into a no-vocals piece, with 30 ms fades."""
    hits = [(t0, t1) for t0, t1 in ep.reactions if t1 > a and t0 < a + dur]
    if not hits:
        return pcm
    vf, _ = ep.scout.vocals_full(a, dur)
    out = pcm.astype(np.int32)
    n = len(out)
    fade = int(0.03 * sr)
    for t0, t1 in hits:
        i0, i1 = max(0, int((t0 - a) * sr)), min(n, int((t1 - a) * sr))
        if i1 <= i0:
            continue
        g = np.ones(i1 - i0, np.float32)
        f = min(fade, (i1 - i0) // 2)
        if f > 0:
            g[:f] = np.linspace(0, 1, f); g[-f:] = np.linspace(1, 0, f)
        out[i0:i1] += (vf[i0:i1].astype(np.float32) * g[:, None]).astype(np.int32)
    return np.clip(out, -32768, 32767).astype(np.int16)


def feature_loop():
    """Measure each upcoming line from the scout's vocals track (timing, pitch, loudness, fingerprint)."""
    import scout as _scout
    while True:
        try:
            ep = episodes.get(current_id)
            if not scout_active(ep) or tts is None:
                time.sleep(0.5)
                continue
            todo = [l for l in ep.lines if l["i"] not in ep.feat and l["end"] > ep.position - 1
                    and l["start"] < ep.position + _scout.KEEP_AHEAD]
            done = 0
            for l in todo[:8]:
                a, b = l["start"] - 0.5, l["end"] + 0.5
                voc = ep.scout.vocals(a, b)
                if voc is None:
                    continue
                f = _scout.line_features(voc, 0.5, l["end"] - l["start"], getattr(tts, "ve", None))
                ep.feat[l["i"]] = f or {}
                if f and f.get("speech_start") is not None:   # kept per episode: best-quality preparation fits lines to it
                    save_measure(ep, l["i"], f)
                if f and l["i"] in ep.audio and f.get("speech_start") is not None:   # voiced early: re-time it
                    ep.offset[l["i"]] = f["speech_start"] - 0.04 - ep.lead.get(l["i"], 0.0)
                done += 1
            if KEEP_REACTIONS:
                scan_reactions(ep)
            if not done:
                time.sleep(0.3)
        except Exception:
            traceback.print_exc()
            time.sleep(1)


def cluster_key(ep, emb, thr=0.80):
    """Group unnamed speakers by voice fingerprint, so the same person keeps the same English voice."""
    best, bi = 0.0, -1
    for k, c in enumerate(ep.clusters):
        sim = float(np.dot(c[0], emb) / (np.linalg.norm(c[0]) + 1e-9))
        if sim > best:
            best, bi = sim, k
    if bi >= 0 and best >= thr:
        c = ep.clusters[bi]
        c[0] = c[0] * (c[1] / (c[1] + 1)) + emb / (c[1] + 1)
        c[1] += 1
        return c[2]
    key = f"voice {len(ep.clusters) + 1}"
    ep.clusters.append([emb.copy(), 1, key])
    return key


JP_PITCH_RANGE = {"M": (95.0, 200.0), "F": (190.0, 330.0)}   # typical anime voice pitch per gender


def match_actor(ep, spk, a, f):
    """After 3 measured lines, give the character a pool voice in the pitch band of the Japanese actor
    (deep actor -> deep voice, light actor -> light voice), still far from the rest of the cast.
    Only similar *type*: the Japanese voice itself is never cloned."""
    p = f.get("pitch_hz") or 0
    if not p or not spk or spk == "?":
        return
    lst = ep.jp_pitch.setdefault(spk, [])
    lst.append(p)
    e = ep.voices.get(spk) or {}
    if len(lst) in (3, 10, 30) and spk in ep.voices:     # kept for the type check (analysis only, never cloned)
        ep.voices[spk]["jp_hz"] = round(float(np.median(lst)))
        save_cast(ep.series, ep.voices)
    if len(lst) != 3 or e.get("manual") or e.get("matched"):
        return
    g = e.get("gender") or ("M" if a.get("gender") == "male" else "F")
    lo, hi = JP_PITCH_RANGE[g]
    r = float(np.clip((np.median(lst) - lo) / (hi - lo), 0, 1))
    band = (max(0.0, r - 0.2), min(1.0, r + 0.2))
    with cast_lock:
        ep.voices.pop(spk, None)
    voice = assign_voice(ep, spk, a["character"], {"M": "male", "F": "female"}[g], band)
    if spk in ep.voices:
        ep.voices[spk]["matched"] = True
        save_cast(ep.series, ep.voices)
    for l2 in ep.lines:
        a2 = ep.ann.get(l2["i"])
        if a2 and a2.get("speaker") == spk:
            a2["voice"] = voice
            if l2["start"] > ep.position + 1.5:
                ep.audio.pop(l2["i"], None)
    a["voice"] = voice
    log(f"matched {spk} to the Japanese actor: median {np.median(lst):.0f} Hz -> pitch rank {r:.2f}, voice {voice}")


def apply_features(ep, l, a):
    """Combine the text labels with measurements of the real performance. Returns (annotation, offset, spoken)."""
    import scout as _scout
    f = ep.feat.get(l["i"]) or {}
    if not f:
        return a, 0.0, None
    a = dict(a)
    spk0 = a.get("speaker") or "?"
    entry = ep.voices.get(spk0) or {}
    text_g = a.get("gender") or {"M": "male", "F": "female"}.get(entry.get("gender"), "")
    pitch = f.get("pitch_hz", 0) or 0
    char = a["character"]
    # The original pitch chooses the age *within* the gender; anime boys are often voiced high.
    if text_g == "male" and pitch:
        if pitch >= 190 and char in ("young_man", "man"):
            char = "young_man" if char == "man" else char
        elif pitch < 120 and char in ("boy", "young_man"):
            char = "man"
    elif text_g == "female" and pitch:
        if pitch < 170 and char in ("girl", "kid"):
            char = "woman"
        elif pitch >= 260 and char == "woman":
            char = "girl"
    elif not text_g and pitch:   # no text evidence at all: only a clear pitch decides
        if pitch < 130:
            text_g, char = "male", fix_gender(char, "male")
        elif pitch > 260:
            text_g, char = "female", fix_gender(char, "female")
    a["character"] = char
    spk = a.get("speaker") or "?"
    if (spk == "?" or not l.get("name")) and f.get("emb") is not None:
        spk = cluster_key(ep, f["emb"])
        a["speaker"] = spk
        a["voice"] = assign_voice(ep, spk, char, text_g or None)
    # loudness relative to this speaker's own average -> intensity / shout / whisper
    loud = f.get("loud_db")
    if loud is not None:
        base = ep.loud.get(spk, loud)
        ep.loud[spk] = base * 0.8 + loud * 0.2
        delta = loud - base
        a["intensity"] = float(np.clip(a.get("intensity", 0.4) + delta / 12, 0, 1))
        if a.get("emotion") in ("neutral", "serious") and delta > 7:
            a["emotion"] = "shouting"
        elif a.get("emotion") in ("neutral", "serious", "tender") and delta < -9:
            a["emotion"] = "whisper"
    pr = f.get("pitch_range_st")
    if pr:
        key = spk + "#range"
        base_r = ep.loud.get(key, pr)
        ep.loud[key] = base_r * 0.8 + pr * 0.2
        a["intensity"] = float(np.clip(a.get("intensity", 0.4) + (pr - base_r) / 15, 0, 1))
    if f.get("pause_at") is not None:
        a["pause"] = (f["pause_at"], f["pause_len"])
    match_actor(ep, spk, a, f)
    off = float(np.clip(f.get("speech_start", 0.0), -0.4, 1.0))
    spoken = f.get("speech_end", 0) - f.get("speech_start", 0)
    spoken = spoken if spoken > 0.3 else None
    return a, off, spoken


def synth_loop():
    while True:
        try:
            ep = episodes.get(current_id)
            if not ep or status["tts"] != "ready":
                time.sleep(0.3)
                continue
            todo = [l for l in window(ep) if l["i"] in ep.ann and l["i"] not in ep.audio and l["i"] not in ep.failed]
            if cloud_on():   # instant mode: lines more than 6 s away wait for the cloud clip; due lines use the live voice
                cd = PREP_DIR / _safe(ep.id) / "cloud"
                todo = [l for l in todo if (cd / f"{l['i']}.wav").exists() or (PREP_DIR / _safe(ep.id) / f"{l['i']}.wav").exists()
                        or l["start"] < ep.position + 6 or cloud_state.get("stopped")]
            if scout_active(ep):
                # look-ahead: voice a line once its original audio has been measured (or when it is urgent)
                todo = [l for l in todo if l["i"] in ep.feat or l["start"] < ep.position + 12]
            if not todo:
                time.sleep(0.15)
                continue
            if gpu_park["parked"]:   # nothing is playing and Qwen is preparing: voicing waits for playback
                time.sleep(0.5)
                continue
            l = todo[0]
            a, offset, spoken = apply_features(ep, l, ep.ann[l["i"]])
            ep.offset[l["i"]] = offset
            t0 = time.time()
            try:
                f_ = ep.feat.get(l["i"]) or {}
                # measured vs the official dub: our voice sat 10.7 dB over the background, the official dub 5.1 dB,
                # so the Japanese level minus 2.5 dB (was +3) puts ours where the official dub is
                tdb = float(np.clip(f_["loud_db"] - 2.5, -38, -16)) if f_.get("loud_db") is not None else None
                text = a["dub"]
                pre = prepared_clip(ep, l, a, offset, tdb) or (prepared_clip(ep, l, a, offset, tdb, sub="cloud") if cloud_on() else None)
                if pre is not None:   # spoken ahead of time in best quality (Qwen): no rewording or retakes here
                    y, sr, text = pre
                    spoken = None
                else:
                    y, sr = gated_synth(ep, text, a, tdb)
                # too long to fit before this speaker's next line: shorter wording, regenerated (max 2 tries)
                nxt_same = next((x for x in ep.lines if x["start"] > l["start"] + 0.05 and
                                 (ep.ann.get(x["i"], {}).get("speaker") or x.get("name")) == a.get("speaker")), None)
                budget = (nxt_same["start"] - (l["start"] + offset) - 0.1) if nxt_same else None
                for _try in range(2):
                    d = len(y) / sr
                    if pre is not None or budget is None or d <= budget:
                        break
                    shorter = api_shorten(text, int(len(text.split()) * budget / d * 0.95))
                    if not shorter or len(shorter) >= len(text):
                        break
                    text = shorter
                    y, sr = gated_synth(ep, text, a, tdb)   # shortened lines pass the same quality check
                    ep.shortened += 1
                # too short for the actor's measured speech and there is room: a slightly longer wording
                # (measured: with the old 85% trigger, 24% of lines still ended > 0.3 s before the actor)
                nxt_any = next((x for x in ep.lines if x["start"] > l["start"] + 0.05), None)
                room = (nxt_any["start"] - (l["start"] + offset) - 0.1) if nxt_any else 99
                for _try in range(2):
                    d = len(y) / sr
                    if not spoken or spoken - d <= max(0.2, 0.06 * spoken) or room - d < 0.25:
                        break
                    longer = api_lengthen(text, int(round(len(text.split()) * min(spoken, room) / max(0.3, d))))
                    if not longer or len(longer) <= len(text):
                        break
                    y2, sr2 = gated_synth(ep, longer, a, tdb)
                    d2 = len(y2) / sr2
                    if d2 <= min(room, spoken * 1.08) and (budget is None or d2 <= budget):
                        y, sr, text = y2, sr2, longer
                        ep.lengthened += 1
                    else:
                        break
                a = dict(a, dub=text)
            except Exception as e:
                print("TTS failed for line", l["i"], e)
                ep.failed.add(l["i"])
                continue
            # fit the clip to the subtitle's own duration (the player then plays it at 1.0x)
            nxt = next((x for x in ep.lines if x["start"] > l["start"] + 0.05), None)
            nxt_spk = (ep.ann.get(nxt["i"], {}).get("speaker") or nxt.get("name")) if nxt else None
            same = nxt is not None and (not nxt_spk or nxt_spk == a.get("speaker"))
            raw = len(y) / sr
            try:
                if a.get("pause"):
                    y = place_pause(y, sr, a["dub"], *a["pause"], spoken)
                y = natural_clip(y, sr)
                rate = 1.0   # always played at natural speed
            except Exception as e:
                rate = 1.0
                log(f"fit failed for line {l['i']}: {e}")
            buf = io.BytesIO()
            sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
            ep.audio[l["i"]] = (buf.getvalue(), len(y) / sr, 1.0)
            # lip sync: put the clip's first audible speech (not its file start) 40 ms before the actor's
            # measured speech onset (slightly early looks better than late)
            lead, dur_sp = speech_extent(y, sr)
            ep.lead[l["i"]], ep.speech_len[l["i"]] = lead, dur_sp
            if (ep.feat.get(l["i"]) or {}).get("speech_start") is not None:
                ep.offset[l["i"]] = ep.feat[l["i"]]["speech_start"] - 0.04 - lead
            took = time.time() - t0
            log(f"line {l['i']:4d} @{l['start']:7.1f}s {a['character']:9s} {a['emotion']:9s} "
                f"{len(y)/sr:4.1f}s audio (raw {raw:.1f}s, x{rate:.2f}, subtitle {l['end'] - l['start']:.1f}s) "
                f"in {took:4.1f}s | {a['dub'][:50]}")
        except Exception:
            traceback.print_exc()
            time.sleep(1)


# ------------------------------------------------------------------ API
@app.get("/health")
def health():
    ep = episodes.get(current_id)
    api = api_config()
    st = dict(status)
    st["llm"] = st.pop("ollama", "unknown")
    return {"ok": True, **st,
            "llm_model": f"{api['model']} (API, {api['base'].split('//')[-1].split('/')[0]})" if api else f"{OLLAMA_MODEL} (Ollama, local)",
            "tts_model": TTS_MODEL,
            "separate": True, "separate_chunk": SEPARATE_CHUNK, "separate_margin": SEPARATE_MARGIN, "separate_out_delay": 0.2,
            "episode": current_id,
            "scout_ahead": round(ep.scout.ahead(ep.position), 1) if ep else 0,
            "featured": len(ep.feat) if ep else 0,
            "reactions_kept": len(ep.reactions) if ep else 0, "reaction_stats": react_stats,
            "retakes": ep.retakes if ep else 0, "shortened": ep.shortened if ep else 0,
            "annotated": len(ep.ann) if ep else 0, "voiced": len(ep.audio) if ep else 0,
            "lines": len(ep.lines) if ep else 0}


@app.post("/episode")
def set_episode(body: EpisodeIn):
    global current_id
    gpu_unpark("episode opened")
    prune_backgrounds(body.id)
    with lock:
        if body.id not in episodes:
            lines = []
            for n, l in enumerate(sorted(body.lines, key=lambda x: x["start"])):
                text = re.sub(r"\s+", " ", str(l.get("text", ""))).strip()
                # on-screen signs/captions are not spoken
                if SKIP_NAME.search(str(l.get("name", ""))):
                    continue
                if text:
                    lines.append({"i": n, "start": float(l["start"]), "end": float(l["end"]),
                                  "text": text, "name": l.get("name", ""), "style": l.get("style", "")})
            ep = Episode(body.id, lines)
            ep.series = series_key(body.id, body.title, body.series)
            ep.voices = {k: v for k, v in load_cast(ep.series).items() if v.get("manual") or v.get("v2")}
            ep.cast = {k: v["character"] for k, v in ep.voices.items()}
            load_labels(ep)
            log(f"episode {body.id}: {len(lines)} lines, show '{ep.series}', {len(ep.voices)} known voices")
            ep.versions = body.versions or []
            en = [v for v in ep.versions if str(v.get("locale", "")).lower().startswith("en")]
            log(f"audio versions: {', '.join(v['locale'] for v in ep.versions) or 'unknown'}; "
                f"official English dub: {'yes (' + en[0]['guid'] + ')' if en else 'no'}")
            episodes[body.id] = ep
            # keep memory small: forget old episodes
            for old in list(episodes)[:-3]:
                episodes.pop(old, None)
        current_id = body.id
    ep = episodes[body.id]
    return {"ok": True, "lines": len(ep.lines)}


@app.post("/position")
def set_position(body: PositionIn):
    ep = episodes.get(body.id)
    if not ep:
        raise HTTPException(404, "unknown episode")
    if abs(body.t - ep.position) > 0.05:
        prep_state["last_play"] = time.time()   # a dub is playing: the best-quality preparation waits
        prep_state["last_series"] = ep.series
        if ep.lines and body.t > ep.lines[-1]["end"] - 20:
            j = PREP_DIR / _safe(ep.id) / "bg.json"
            if j.exists():
                try:
                    m = json.loads(j.read_text(encoding="utf-8"))
                    if not m.get("watched"):
                        m["watched"] = True
                        j.write_text(json.dumps(m), encoding="utf-8")
                except Exception:
                    pass
        gpu_unpark("playback")
    ep.position = body.t
    ready = sorted(i for i in ep.audio if any(l["i"] == i and l["end"] >= body.t - 1 for l in ep.lines))
    return {"ok": True, "ready": ready[:80]}


@app.get("/line/{eid}/{i}")
def get_line(eid: str, i: int):
    ep = episodes.get(eid)
    if not ep or i not in ep.audio:
        raise HTTPException(404, "not ready")
    wav, secs, speed = ep.audio[i]
    a = ep.ann.get(i, {})
    l = next((x for x in ep.lines if x["i"] == i), None)
    headers = {"X-Duration": f"{secs:.3f}", "X-Speed": f"{speed:.3f}",
               "X-Start": f"{l['start']:.3f}", "X-End": f"{l['end']:.3f}",
               "X-Offset": f"{ep.offset.get(i, 0.0):.3f}",
               "X-Character": a.get("character", ""), "X-Emotion": a.get("emotion", ""),
               "X-Speaker": re.sub(r"[^\x20-\x7e]", "", a.get("speaker", ""))[:60],
               "X-Text": re.sub(r"[^\x20-\x7e]", "", a.get("dub", ""))[:300],
               "Access-Control-Expose-Headers": "*"}
    return Response(content=wav, media_type="audio/wav", headers=headers)


# ------------------------------------------------------------------ live AI voice removal
from fastapi import WebSocket, WebSocketDisconnect  # noqa: E402
import asyncio  # noqa: E402
import concurrent.futures  # noqa: E402

_sep_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="separator")


@app.websocket("/ws/separate")
async def ws_separate(ws: WebSocket):
    """Stereo PCM chunks in, the same chunks with the voices removed out (see separator.py)."""
    import separator
    await ws.accept()
    stream = separator.Stream()
    scout_stream = separator.Stream()
    cmp_streams = {}
    loop = asyncio.get_running_loop()
    try:
        await loop.run_in_executor(_sep_pool, gpu_unpark, "helper audio")
        await loop.run_in_executor(_sep_pool, separator.model)   # load once (about 0.7 GB VRAM)
        await ws.send_text(json.dumps({"ready": True, "out_delay_ms": int(separator.OUT_DELAY_S * 1000)}))
        while True:
            msg = await ws.receive_bytes()
            seq, sr, frames, flags = separator.HEADER.unpack_from(msg, 0)
            pcm = np.frombuffer(msg, dtype=np.int16, offset=separator.HEADER.size, count=frames * 2)
            if flags & 4:   # comparison recording: 8 = official English, else Japanese; seq = video time ms
                ep = episodes.get(current_id)
                lang = "en" if flags & 8 else "ja"
                st = cmp_streams.setdefault(lang, separator.Stream())
                try:
                    y, ms, voc, _vf = await loop.run_in_executor(_sep_pool, lambda: st.process(
                        pcm, sr, frames, bool(flags & 1), want_vocals=True))
                    prep_capture["chunks"] = prep_capture.get("chunks", 0) + 1
                    try:
                        ep_rec = episodes.get(current_id)
                        if ep_rec is not None and not (flags & 8):
                            rd = PREP_DIR / _safe(ep_rec.id)
                            rd.mkdir(parents=True, exist_ok=True)
                            total_s = ep_rec.lines[-1]["end"] if ep_rec.lines else 0
                            (rd / "recording.json").write_text(json.dumps({"at": round(seq / 1000.0, 1), "total": round(total_s, 1),
                                                                           "updated": time.time()}), encoding="utf-8")
                    except Exception:
                        pass
                except Exception as e:
                    log(f"comparison separation error: {e}")
                    continue
                if ep is not None:
                    import scout as _scout
                    store = ep.compare.setdefault(lang, _scout.ScoutStore())
                    if flags & 1:
                        store.reset()   # a new recording replaces older attempts of this language
                    store.add(seq / 1000.0 - separator.OUT_DELAY_S, sr, y, voc, 0, keep_all=True,
                              vf_int16=_vf if KEEP_REACTIONS else None)
                await ws.send_bytes(separator.HEADER.pack(seq, sr, 0, 4))
                continue
            if flags & 2:   # scout chunk: seq = video time of the chunk start in ms
                ep = episodes.get(current_id)
                try:
                    y, ms, voc, vf = await loop.run_in_executor(_sep_pool, lambda: scout_stream.process(
                        pcm, sr, frames, bool(flags & 1), want_vocals=True))
                except Exception as e:
                    separator.stats["last_error"] = str(e)
                    log(f"scout separation error: {e}")
                    continue
                if ep is not None:
                    t0 = seq / 1000.0 - separator.OUT_DELAY_S   # output is OUT_DELAY late by design
                    ep.scout.add(t0, sr, y, voc, ep.position, vf_int16=vf if KEEP_REACTIONS else None)
                await ws.send_bytes(separator.HEADER.pack(seq, sr, 0, 2))   # ack
                continue
            try:
                y, ms = await loop.run_in_executor(_sep_pool, stream.process, pcm, sr, frames, bool(flags & 1))
            except Exception as e:
                separator.stats["last_error"] = str(e)
                log(f"separator error: {e}")
                continue
            await ws.send_bytes(separator.HEADER.pack(seq, sr, frames, 0) + y.tobytes())
    except WebSocketDisconnect:
        pass
    except Exception as e:
        log(f"separator connection closed: {e}")


@app.get("/bg/{eid}")
def background_audio(eid: str, t: float, dur: float = 2.0, react: int = 1):
    """No-vocals audio (music + effects) for [t, t + dur) from the scout's look-ahead, as WAV."""
    ep = episodes.get(eid)
    if not ep:
        raise HTTPException(404, "unknown episode")
    pcm, sr = ep.scout.no_vocals(t, min(dur, 6.0))
    if pcm is None:
        pcm, sr = prepared_bg(eid, t, min(dur, 6.0))   # made during preparation: laughs/gasps already mixed in
        if pcm is None:
            raise HTTPException(404, "not ready")
        react = 0
    if KEEP_REACTIONS and react:
        pcm = mix_reactions(ep, pcm, sr, t, min(dur, 6.0))
    buf = io.BytesIO()
    sf.write(buf, pcm, sr, format="WAV", subtype="PCM_16")
    return Response(content=buf.getvalue(), media_type="audio/wav",
                    headers={"X-T": f"{t:.3f}", "Access-Control-Expose-Headers": "*"})


@app.get("/compare/{eid}")
def compare_report(eid: str, t0: float, dur: float = 180.0):
    """Official English dub vs our dub vs the Japanese original, for a recorded scene."""
    import compare
    ep = episodes.get(eid)
    if not ep:
        raise HTTPException(404, "unknown episode")
    rep = compare.report(ep, t0, dur, getattr(tts, "ve", None))
    log("comparison: " + json.dumps({k: v for k, v in rep.items() if k != "characters"})[:1500])
    return rep


@app.get("/compare/{eid}/status")
def compare_status(eid: str):
    ep = episodes.get(eid)
    if not ep:
        raise HTTPException(404, "unknown episode")
    return {k: {"seconds": round(sum(s.t1 - s.t0 for s in v.segs), 1),
                "from": round(v.segs[0].t0, 1) if v.segs else None} for k, v in ep.compare.items()}


@app.get("/debug/sync/{eid}")
def debug_sync(eid: str):
    """Start and end error of our English speech against the actor's measured Japanese speech."""
    ep = episodes.get(eid)
    if not ep:
        raise HTTPException(404, "unknown episode")
    st, en = [], []
    for i in ep.audio:
        f = ep.feat.get(i) or {}
        if f.get("speech_start") is None or i not in ep.lead:
            continue
        ours_on = ep.offset.get(i, 0.0) + ep.lead[i]
        st.append(ours_on - f["speech_start"])
        en.append((ours_on + ep.speech_len[i]) - f["speech_end"])
    if not st:
        return {"lines": 0}
    st, en = np.array(st), np.array(en)
    return {"lines": len(st), "start_err_ms_median": round(1000 * float(np.median(st))),
            "starts_within_80ms": round(float(np.mean(np.abs(st + 0.04) <= 0.08)), 2),
            "starts_late_over_150ms": round(float(np.mean(st > 0.15)), 2),
            "end_gap_ms_median": round(1000 * float(np.median(en))), "ends_early_over_300ms": round(float(np.mean(en < -0.3)), 2),
            "lengthened": ep.lengthened, "shortened": ep.shortened, "retakes": ep.retakes}


@app.get("/separate/stats")
def separate_stats():
    import separator
    return {"loaded": separator._model is not None, **separator.stats}


EXT_DIR = ROOT.parent / "anime-live-dub"
_build = {"t": 0.0, "stamp": ""}


# ------------------------------------------------------------------ best-quality preparation (Qwen, ahead of time)
PREP_DIR = ROOT / "prepared"
DESIGNED_DIR = CASTS_DIR / "designed"
def _qwen_python():
    """The Qwen3-TTS environment: config "qwen_venv" if set, else dub-engine/venv-qwen, else ../voicelab/venv-qwen."""
    cands = ([Path(CONFIG["qwen_venv"])] if CONFIG.get("qwen_venv") else []) + [ROOT / "venv-qwen", ROOT.parent / "voicelab" / "venv-qwen"]
    for v in cands:
        py = v / "Scripts" / "python.exe"
        if py.exists():
            return py
    return cands[-1] / "Scripts" / "python.exe"


QWEN_PY = _qwen_python()
PREP_KEEP_GB = float(CONFIG.get("prepared_keep_gb", 3.0))
prep_state = {"last_play": 0.0, "proc": None, "eid": None, "step": "", "error": None}


def _safe(s):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(s))[:60] or "x"


def prepared_clip(ep, l, a, offset, tdb, sub=None):
    """A clip spoken ahead of time (Qwen, or the cloud voice with sub="cloud") for this line, levelled like a live
    clip; None when there is none or it would run into the same character's next line (then the live voice speaks it)."""
    d = PREP_DIR / _safe(ep.id) / sub if sub else PREP_DIR / _safe(ep.id)
    p = d / f"{l['i']}.wav"
    if not p.exists():
        return None
    try:
        man = json.loads((d / "manifest.json").read_text(encoding="utf-8")).get(str(l["i"]), {})
        y, sr = sf.read(p, dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        nz = np.where(np.abs(y) > 0.01)[0]
        if len(nz):
            y = y[max(0, nz[0] - int(sr * 0.01)): nz[-1] + int(sr * 0.03)]
        voiced = y[np.abs(y) > 0.01]
        if len(voiced):
            rms_db = 20 * np.log10(np.sqrt(np.mean(voiced ** 2)) + 1e-9)
            y = y * (10 ** (((tdb if tdb is not None else DIALOGUE_DB) - rms_db) / 20))
        if tdb is None:
            y = apply_gain(y, a.get("emotion", "neutral"), a.get("intensity", 0.5))
        pk = float(np.max(np.abs(y))) if len(y) else 0.0
        if pk > 0.89:
            y = y / pk * 0.89
        nxt_same = next((x for x in ep.lines if x["start"] > l["start"] + 0.05 and
                         (ep.ann.get(x["i"], {}).get("speaker") or x.get("name")) == a.get("speaker")), None)
        if nxt_same and len(y) / sr > nxt_same["start"] - (l["start"] + offset) - 0.1 + 0.3:
            return None
        # breaths: lengthen up to two existing pauses (commas, sentence ends) by 0.15-0.25 s, only while the line still
        # ends by the actor's measured speech end (measured: E7 pauses 9% -> 11%, early endings 37% -> 32%)
        m = (ep.feat.get(l["i"]) or {})
        ms, me = m.get("speech_start"), m.get("speech_end")
        if ms is None:
            try:
                md = PREP_DIR / _safe(ep.id) / "measured.json"
                mm = json.loads(md.read_text(encoding="utf-8")).get(str(l["i"])) if md.exists() else None
                ms, me = (mm["start"], mm["end"]) if mm else (None, None)
            except Exception:
                ms = me = None
        if ms is not None and me and me > ms + 0.3 and CONFIG.get("prepared_breaths", True):
            import breaths
            sp = speech_extent(y, sr)[1]
            nxt_any = next((x for x in ep.lines if x["start"] > l["start"] + 0.05), None)
            room = (nxt_any["start"] - (l["start"] + ms - 0.04) - 0.1) if nxt_any else 99
            budget = max(0.0, min((me - ms) + 0.04 - sp, room - sp))
            if budget >= 0.15:
                y, _added, _g = breaths.add_breaths(y, sr, man.get("text") or a["dub"], budget)
        if sr != tts.sr:
            import librosa
            y = librosa.resample(y, orig_sr=sr, target_sr=tts.sr)
            sr = tts.sr
        return y.astype(np.float32), sr, man.get("text") or a["dub"]
    except Exception as e:
        log(f"prepared clip {l['i']} unusable: {e}")
        return None


GENERIC_VOICE = {"kid": "A cheerful eight-year-old child with a high, clear, bouncy voice.",
                 "old_woman": "An old woman in her seventies with a soft, slightly thin, slow voice, kind and patient.",
                 "girl": "A young woman around eighteen with a bright, clear, lively medium-high voice.",
                 "woman": "An adult woman in her thirties with a warm, smooth, medium voice, calm and confident.",
                 "boy": "A twelve-year-old boy with a light, youthful, clear voice, energetic and earnest.",
                 "young_man": "A young man around twenty with a clear, medium voice, friendly and direct.",
                 "man": "An adult man in his thirties with a warm, steady, medium-low voice, calm and grounded.",
                 "old_man": "An old man in his seventies with a low, slightly rough, slow voice, wise and patient.",
                 "villain": "A man in his forties with a very deep, cold, resonant voice, composed and quietly menacing."}


MALE_WORDS = re.compile(r"(?i)\b(man|male|boy|guy|gentleman|husband|father|king|he|his)\b")
FEMALE_WORDS = re.compile(r"(?i)\b(woman|female|girl|lady|wife|mother|queen|she|her)\b")
FEMALE_TYPES = {"woman", "girl", "old_woman"}


def stored_type(ep, key):
    """The cast's decision for a character key: {"character", "gender": "male"/"female"}, or None."""
    for spk, v in (ep.voices or {}).items():
        if char_key(spk) == key and v.get("character") and not v.get("same_as"):
            return {"character": v["character"], "gender": "female" if v["character"] in FEMALE_TYPES or v.get("gender") == "F" else "male"}
    return None


def description_fits(desc, character):
    """A voice description must agree with the decided type (no 'mature woman' for a man)."""
    female = character in FEMALE_TYPES
    m, f = len(MALE_WORDS.findall(desc)), len(FEMALE_WORDS.findall(desc))
    return f >= m if female else m >= f or character in ("kid",)


def api_describe(show, chars):
    """One voice description per character for the voice designer (only text goes to the API)."""
    api = api_config()
    out = {}
    if api:
        user = (f"Anime: {show}\nWrite, for each character, one English sentence (20-35 words) describing the natural English "
                "dub voice to cast, written as a fixed voice identity that starts with 'Voice identity:' and lists gender, "
                "exact age, build, pitch (high/medium/low/very low), timbre (with or without rasp), accent, and personality "
                "(a detailed fixed identity keeps the character's voice the same on every line). Describe a calm, "
                "natural speaking voice with NO temporary emotion. A thin or weak man must sound thin and light; a villain deep "
                "and cold; a child like a child. Make every character CLEARLY different from the others: spread them "
                "over pitch (very low, low, medium, high, very high), timbre (gravelly, husky, nasal, breathy, bright, "
                "smooth, raspy), age and energy; no two characters may share the same pitch and timbre. "
                "Never name or imitate a real actor. Reply as JSON {\"name\": \"description\"}.\n\n"
                + "\n".join(f"- {k}: {v['gender'] or 'unknown gender'}, type {v['character']}, {v['n']} lines"
                            + (f", Japanese actor's pitch about {v['pitch']:.0f} Hz" if v.get("pitch") else "")
                            + f". Sample lines: {' | '.join(v['samples'])}" for k, v in chars.items()))
        try:
            r = requests.post(f"{api['base']}/chat/completions", headers={"Authorization": f"Bearer {api['key']}"}, json={
                "model": api["model"], "temperature": 0.4, "max_tokens": 80 * len(chars) + 100,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": user}]}, timeout=120)
            if r.status_code == 200:
                out = json.loads(r.json()["choices"][0]["message"]["content"])
        except Exception as e:
            log(f"voice descriptions failed: {e}")
    res = {}
    for k, v in chars.items():
        d = out.get(k)
        if not (isinstance(d, str) and len(d) > 20 and description_fits(d, v["character"])):
            if isinstance(d, str) and len(d) > 20:
                log(f"voice description for {k} disagreed with its type {v['character']}; using the standard {v['character']} voice")
            d = GENERIC_VOICE.get(v["character"], GENERIC_VOICE["man"])
        res[k] = d
    return res


def prune_prepared(keep_id):
    """Keep the prepared clips under prepared_keep_gb (oldest episodes are deleted first)."""
    if not PREP_DIR.exists():
        return
    import shutil
    size = lambda d: sum(f.stat().st_size for f in d.glob("*"))
    dirs = sorted((d for d in PREP_DIR.iterdir() if d.is_dir() and d.name != _safe(keep_id)), key=lambda d: d.stat().st_mtime)
    total = sum(size(d) for d in PREP_DIR.iterdir() if d.is_dir())
    while dirs and total > PREP_KEEP_GB * 1e9:
        d = dirs.pop(0)
        total -= size(d)
        shutil.rmtree(d, ignore_errors=True)
        log(f"deleted old prepared episode {d.name} (disk limit {PREP_KEEP_GB} GB)")


PREP_MOOD = {"angry": "angry", "shouting": "angry", "scared": "scared", "happy": "happy", "excited": "happy",
             "laughing": "happy", "sad": "sad", "crying": "sad", "surprised": "surprised", "whisper": "whisper"}


def char_key(name):
    """One character per person: 'Glenda INT', 'Rimuru NA', 'SHIGERU/I' (inner voice) or 'Kai (thinking)' is still that
    person, and a group line 'SHIGERU/SEIKA/REEZE' is voiced by its first member (measured, Uglymug: 'SHIGERU/I' was
    treated as a separate character and designed as a woman, and group lines including a girl were voiced by a man)."""
    s = (name or "").strip()
    s = re.sub(r"(?i)(?:\s+|\s*[(\[])(INT|NA|VO|V\.O\.|OS|O\.S\.|THOUGHTS?|THINKING|INNER( VOICE)?|NARRATION|NARRATOR)[)\]]?\s*$", "", s).strip()
    s = re.sub(r"(?i)\s*/\s*(I|INT|INNER|VO|NA)\s*$", "", s).strip()
    if "/" in s:
        s = s.split("/")[0].strip()
    return s


def _ckey(a):
    """One designed voice per character (see char_key)."""
    s = char_key(a.get("speaker") or "") or "?"
    return s if s != "?" else f"?{a.get('character', 'man')}"


def prepare_job(ep):
    """Label every line, describe the cast, then start the Qwen worker."""
    try:
        prep_state.update(eid=ep.id, step="labelling all lines", error=None)
        todo = [l for l in ep.lines if l["i"] not in ep.ann]
        for k in range(0, len(todo), ANNOTATE_BATCH):
            batch = todo[k:k + ANNOTATE_BATCH]
            try:
                annotate(ep, batch)
            except Exception as e:
                log(f"prepare: labelling failed, simple rules: {e}")
                fallback_annotation(ep, batch)
        reconcile_genders(ep)
        save_labels(ep)
        prep_state["step"] = "describing the cast"
        chars = {}
        for l in ep.lines:
            a = ep.ann.get(l["i"])
            if not a:
                continue
            c = chars.setdefault(_ckey(a), {"gender": a.get("gender", ""), "character": a.get("character", "man"), "n": 0,
                                            "samples": [], "moods": {}, "pitch": jp_hz(ep, a.get("speaker"))})
            c["n"] += 1
            if len(c["samples"]) < 3 and len(l["text"]) > 12:
                c["samples"].append(l["text"][:80])
            m = PREP_MOOD.get(a.get("emotion"))
            if m:
                c["moods"][m] = c["moods"].get(m, 0) + 1
        # one decision per character: the stored cast (with the user's fixes) decides gender and age for BOTH the live
        # voice and the best-quality description, so the two can never disagree (Uglymug: 'SHIGERU/I' was a man in
        # the live cast and a woman in the description)
        for k, c in chars.items():
            v = stored_type(ep, k)
            if v:
                c["character"], c["gender"] = v["character"], v["gender"]
            manual = any(char_key(s_) == k and e_.get("manual") for s_, e_ in (ep.voices or {}).items())
            vm, vf = text_votes(ep, k)
            flip = None
            if not manual and c["gender"] != "female" and vf >= vm + 2:
                flip = ("female", {"boy": "girl", "young_man": "girl", "man": "woman", "old_man": "old_woman", "villain": "woman"}.get(c["character"], "woman"))
            elif not manual and c["gender"] == "female" and c["character"] != "kid" and vm >= vf + 2:
                flip = ("male", {"girl": "young_man", "woman": "man", "old_woman": "old_man"}.get(c["character"], "man"))
            if flip:
                log(f"type of {k}: the dialogue says {flip[0]} ({vm} he / {vf} she); {c['character']} -> {flip[1]}")
                c["gender"], c["character"] = flip
                for s_ in [s_ for s_ in list(ep.voices or {}) if char_key(s_) == k]:
                    recast(ep, s_, flip[0], "woman" if flip[1] == "old_woman" else flip[1])
        dpath = CASTS_DIR / f"{ep.series}.designs.json"
        designs = json.loads(dpath.read_text(encoding="utf-8")) if dpath.exists() else {}
        new = {k: v for k, v in chars.items() if k not in designs or designs[k].get("character") != v["character"]}
        if new:
            for k, v in api_describe(ep.series.replace("-", " "), new).items():
                designs[k] = {"description": v, "gender": new[k]["gender"], "character": new[k]["character"]}
            CASTS_DIR.mkdir(exist_ok=True)
            dpath.write_text(json.dumps(designs, indent=2), encoding="utf-8")
        job_chars = {}
        for k, c in chars.items():
            # mood versions only for characters with 6+ lines and 2+ lines in that mood (minor characters: calm only)
            moods = [m for m, n in c["moods"].items() if n >= 2] if c["n"] >= 6 else []
            job_chars[k] = {"description": designs[k]["description"], "folder": _safe(k), "moods": moods}
        lines = []
        for l in ep.lines:
            a = ep.ann.get(l["i"])
            if not a:
                continue
            nxt_same = next((x for x in ep.lines if x["start"] > l["start"] + 0.05 and
                             (ep.ann.get(x["i"], {}).get("speaker") or x.get("name")) == a.get("speaker")), None)
            nxt_any = next((x for x in ep.lines if x["start"] > l["start"] + 0.05), None)
            lines.append({"i": l["i"], "start": l["start"], "end": l["end"], "text": a.get("dub") or l["text"],
                          "char": _ckey(a), "emotion": a.get("emotion", "neutral"),
                          "budget": round(nxt_same["start"] - l["start"] - 0.1, 2) if nxt_same else None,
                          "room": round(nxt_any["start"] - l["start"] - 0.1, 2) if nxt_any else 99})
        out = PREP_DIR / _safe(ep.id)
        out.mkdir(parents=True, exist_ok=True)
        prune_prepared(ep.id)
        job = {"eid": ep.id, "out_dir": str(out), "design_dir": str(DESIGNED_DIR / _safe(ep.series)),
               "characters": job_chars, "lines": lines,
               # "design": Qwen designs every line from the character's description (rated most human), with a
               # consistency gate against the character's calm anchor clip; "clone": copies the calm anchor voice
               "method": CONFIG.get("prepare_method", "design"),
               # v2 take rule (closest take, up to 4, gate 0.83, copy below 0.80); config.json can override
               "gate_sim": CONFIG.get("prepare_gate", 0.83), "fallback_sim": CONFIG.get("prepare_fallback", 0.80),
               "take_rounds": CONFIG.get("prepare_take_rounds", [2, 2]), "pick": CONFIG.get("prepare_pick", "closest"),
               "low_memory": prep_settings().get("low_memory", False)}
        (out / "job.json").write_text(json.dumps(job, indent=1), encoding="utf-8")
        if not QWEN_PY.exists():
            raise RuntimeError(f"Qwen is not installed ({QWEN_PY})")
        import subprocess
        errf = open(out / "worker.log", "a", encoding="utf-8")
        prep_state["proc"] = subprocess.Popen([str(QWEN_PY), str(ROOT / "prepare_worker.py"), str(out / "job.json")],
                                              cwd=str(ROOT), stdout=errf, stderr=errf,
                                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        prep_state["step"] = "preparing"
        to_design = sum(1 for k in job_chars if not (DESIGNED_DIR / _safe(ep.series) / _safe(k) / "calm.wav").exists())
        log(f"prepare {ep.id}: {len(lines)} lines, {len(job_chars)} voices ({to_design} new to design)")
    except Exception as e:
        prep_state.update(step="failed", error=str(e))
        log(f"prepare failed: {e}")


_measure_buf = {}


def save_measure(ep, i, f):
    """Japanese speech start/end of each line (seconds from the subtitle start), kept in prepared/<episode>/measured.json."""
    try:
        d = PREP_DIR / _safe(ep.id)
        buf = _measure_buf.setdefault(ep.id, {})
        if not buf and (d / "measured.json").exists():
            buf.update(json.loads((d / "measured.json").read_text(encoding="utf-8")))
        buf[str(i)] = {"start": round(float(f["speech_start"]), 3), "end": round(float(f.get("speech_end") or 0), 3),
                       "pause_at": f.get("pause_at"), "pause_len": f.get("pause_len")}
        if len(buf) % 8 == 0 or len(buf) >= len(ep.lines) - 2:
            d.mkdir(parents=True, exist_ok=True)
            (d / "measured.json").write_text(json.dumps(buf), encoding="utf-8")
    except Exception as e:
        log(f"saving measurement failed: {e}")


def flush_measure(eid):
    buf = _measure_buf.get(eid)
    if buf:
        d = PREP_DIR / _safe(eid)
        d.mkdir(parents=True, exist_ok=True)
        (d / "measured.json").write_text(json.dumps(buf), encoding="utf-8")
    return len(buf or {})


def early_endings(eid, ep=None):
    """Prepared lines whose speech ends more than 0.3 s before the actor's measured speech (start aligned 40 ms early)."""
    d = PREP_DIR / _safe(eid)
    meas = json.loads((d / "measured.json").read_text(encoding="utf-8")) if (d / "measured.json").exists() else {}
    job = json.loads((d / "job.json").read_text(encoding="utf-8"))
    by_i = {l["i"]: l for l in job["lines"]}
    order = sorted(by_i.values(), key=lambda l: l["start"])
    out, n = [], 0
    for k, l in enumerate(order):
        m = meas.get(str(l["i"]))
        p = d / f"{l['i']}.wav"
        if not m or not p.exists() or m["end"] <= m["start"] + 0.3:
            continue
        y, sr = sf.read(p, dtype="float32")
        lead, dur_sp = speech_extent(y if y.ndim == 1 else y.mean(1), sr)
        spoken = m["end"] - m["start"]
        gap = dur_sp - 0.04 - spoken
        n += 1
        nxt = order[k + 1] if k + 1 < len(order) else None
        room = (nxt["start"] - (l["start"] + m["start"] - 0.04) - 0.1) if nxt else 99
        if gap < -0.3:
            out.append({"i": l["i"], "gap": round(gap, 2), "speech": round(dur_sp, 2), "spoken": round(spoken, 2),
                        "target": round(min(spoken, room), 2)})
    return out, n


@app.get("/prepare/{eid}/endings")
def prepare_endings(eid: str):
    flush_measure(eid)
    early, n = early_endings(eid)
    return {"measured_lines": n, "ends_early_over_300ms": len(early), "share": round(len(early) / n, 2) if n else None,
            "lines": early[:400]}


@app.post("/prepare/{eid}/refit")
def prepare_refit(eid: str):
    """Re-word and re-speak only the prepared lines that end > 0.3 s before the actor (fit to the measured speech)."""
    flush_measure(eid)
    d = PREP_DIR / _safe(eid)
    early, n = early_endings(eid)
    fixable = [e for e in early if e["target"] - e["speech"] > 0.3]
    if not fixable:
        return {"ok": True, "refit": 0, "measured_lines": n}
    job = json.loads((d / "job.json").read_text(encoding="utf-8"))
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    (d / f"manifest.before-refit-{int(time.time())}.json").write_text(json.dumps(man), encoding="utf-8")
    tgt = {e["i"]: e["target"] for e in fixable}
    for l in job["lines"]:
        if l["i"] in tgt:
            l["target"] = tgt[l["i"]]
            l["text"] = man.get(str(l["i"]), {}).get("text") or l["text"]   # start from the current wording
            man.pop(str(l["i"]), None)
    job["method"] = CONFIG.get("prepare_method", "design")
    (d / "job.json").write_text(json.dumps(job, indent=1), encoding="utf-8")
    (d / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    import subprocess
    p = prep_state.get("proc")
    if p is not None and p.poll() is None:
        p.terminate()
    errf = open(d / "worker.log", "a", encoding="utf-8")
    prep_state.update(eid=eid, step="preparing", error=None)
    prep_state["proc"] = subprocess.Popen([str(QWEN_PY), str(ROOT / "prepare_worker.py"), str(d / "job.json")],
                                          cwd=str(ROOT), stdout=errf, stderr=errf,
                                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    log(f"refit {eid}: re-speaking {len(fixable)} lines that ended early (of {len(early)} early, {n} measured)")
    return {"ok": True, "refit": len(fixable), "early": len(early), "measured_lines": n}


class RevoiceIn(BaseModel):
    remap: dict | None = None        # {"SHIGERU/I": "SHIGERU"}: these lines now belong to that character
    redesign: list | None = None     # characters whose voice description changed: design them again, re-speak all their lines


@app.post("/prepare/{eid}/revoice")
def prepare_revoice(eid: str, body: RevoiceIn):
    """Re-speak only some characters' prepared lines (a corrected gender/age or speaker); everything else is kept."""
    d = PREP_DIR / _safe(eid)
    if not (d / "job.json").exists():
        raise HTTPException(404, "not prepared")
    p = prep_state.get("proc")
    if p is not None and p.poll() is None:
        raise HTTPException(409, "preparing is running; try again when it is done")
    job = json.loads((d / "job.json").read_text(encoding="utf-8"))
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8")) if (d / "manifest.json").exists() else {}
    (d / f"manifest.before-revoice-{int(time.time())}.json").write_text(json.dumps(man), encoding="utf-8")
    remap = body.remap or {}
    redo_chars = set(body.redesign or [])
    redo = 0
    for l in job["lines"]:
        if l["char"] in remap:
            l["char"] = remap[l["char"]]
            redo_chars_line = True
        else:
            redo_chars_line = l["char"] in redo_chars
        if redo_chars_line:
            man.pop(str(l["i"]), None)
            (d / f"{l['i']}.wav").unlink(missing_ok=True)
            redo += 1
    used = {l["char"] for l in job["lines"]}
    for k in list(job["characters"]):
        if k not in used:
            job["characters"].pop(k)
    series_dir = Path(job["design_dir"])
    for k in redo_chars:
        if k in job["characters"]:
            import shutil
            shutil.rmtree(series_dir / job["characters"][k]["folder"], ignore_errors=True)   # its voice is designed again
    job["method"] = CONFIG.get("prepare_method", "design")
    (d / "job.json").write_text(json.dumps(job, indent=1), encoding="utf-8")
    (d / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    if not redo:
        return {"ok": True, "lines": 0}
    import subprocess
    errf = open(d / "worker.log", "a", encoding="utf-8")
    prep_state.update(eid=eid, step="preparing", error=None)
    prep_state["proc"] = subprocess.Popen([str(QWEN_PY), str(ROOT / "prepare_worker.py"), str(d / "job.json")],
                                          cwd=str(ROOT), stdout=errf, stderr=errf,
                                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    log(f"revoice {eid}: re-speaking {redo} lines (remap {remap}, redesign {sorted(redo_chars)})")
    return {"ok": True, "lines": redo}


@app.post("/prepare/{eid}/measure-capture")
def prepare_measure_capture(eid: str):
    """Measure every line's Japanese speech start/end from a recorded Japanese capture of the episode
    (#animedub-capture=ja-0-<seconds> in a muted tab), for fitting prepared lines without the helper window."""
    import scout as _scout
    ep = episodes.get(eid)
    store = ep.compare.get("ja") if ep else None
    if store is None:
        raise HTTPException(404, "no Japanese capture for this episode")
    n = 0
    for l in ep.lines:
        voc = store.vocals(l["start"] - 0.5, l["end"] + 0.5)
        if voc is None:
            continue
        f = _scout.line_features(voc, 0.5, l["end"] - l["start"], None)
        if f and f.get("speech_start") is not None:
            save_measure(ep, l["i"], f)
            n += 1
    flush_measure(eid)
    return {"ok": True, "measured": n, "lines": len(ep.lines)}


@app.post("/compare/{eid}/dump")
def compare_dump(eid: str, lang: str = "en", t0: float = 0.0, t1: float = 600.0):
    """Writes a recorded scene's separated voices (16 kHz) to test_out for local transcription/measurement.
    Test use only; the caller deletes the file afterwards."""
    ep = episodes.get(eid)
    store = ep.compare.get(lang) if ep else None
    if store is None or not store.segs:
        raise HTTPException(404, "no recording")
    t0 = max(t0, min(s.t0 for s in store.segs))
    t1 = min(t1, max(s.t1 for s in store.segs))
    with store.lock:
        n = int(round((t1 - t0) * 16000))
        out = np.zeros(n, np.float32)
        for s in store.segs:
            if s.t1 <= t0 or s.t0 >= t1:
                continue
            src0 = max(0, int(round((t0 - s.t0) * 16000)))
            dst0 = max(0, int(round((s.t0 - t0) * 16000)))
            k = min(len(s.voc) - src0, n - dst0)
            if k > 0:
                out[dst0:dst0 + k] = s.voc[src0:src0 + k]
    p = ROOT / "test_out" / f"rec_{_safe(eid)}_{lang}.wav"
    p.parent.mkdir(exist_ok=True)
    sf.write(p, out, 16000)
    return {"path": str(p), "t0": round(t0, 2), "t1": round(t1, 2)}


# ------------------------------------------------------------------ prepare-ahead queue (stays 2-3 episodes ahead)
QUEUE_FILE = PREP_DIR / "queue.json"
SETTINGS_FILE = PREP_DIR / "settings.json"
WATCH_WINDOW_S = 30 * 60   # the queue only works for the show you watched in the last 30 minutes


def prep_settings():
    try:
        s_ = json.loads(SETTINGS_FILE.read_text(encoding="utf-8")) if SETTINGS_FILE.exists() else {}
    except Exception:
        s_ = {}
    return {"paused": bool(s_.get("paused", False)), "ahead": int(s_.get("ahead", CONFIG.get("prepare_ahead", 0))),
            "background": bool(s_.get("background", CONFIG.get("prepared_background", False))),
            "low_memory": bool(s_.get("low_memory", False))}   # opt-in 4-bit best quality for 4-5 GB cards


class PrepSettingsIn(BaseModel):
    paused: bool | None = None
    ahead: int | None = None
    background: bool | None = None
    low_memory: bool | None = None


@app.get("/prepare/settings")
def prep_settings_get():
    return prep_settings()


@app.post("/prepare/settings")
def prep_settings_set(body: PrepSettingsIn):
    cur = prep_settings()
    if body.paused is not None:
        cur["paused"] = body.paused
    if body.ahead is not None:
        cur["ahead"] = max(0, min(3, body.ahead))
    if body.background is not None:
        cur["background"] = body.background
    if body.low_memory is not None:
        cur["low_memory"] = body.low_memory
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(cur), encoding="utf-8")
    if cur["paused"]:                      # pause: stop the worker now (frees the graphics card)
        p = prep_state.get("proc")
        if p is not None and p.poll() is None:
            p.terminate()
            prep_state["step"] = "stopped"
            log("preparation paused by you: worker stopped")
    return cur
_queue_lock = threading.Lock()
_register_req = {"url": None, "t": 0.0}


def _queue_load():
    try:
        return json.loads(QUEUE_FILE.read_text(encoding="utf-8")) if QUEUE_FILE.exists() else []
    except Exception:
        return []


def _queue_save(q):
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    QUEUE_FILE.write_text(json.dumps(q, indent=1), encoding="utf-8")


def worker_alive(eid):
    """A preparation worker is busy on this episode (also one started before an engine restart): its progress
    file was written in the last 4 minutes and it is not finished."""
    p = prep_state.get("proc")
    if p is not None and p.poll() is None and prep_state.get("eid") == eid:
        return True
    f = PREP_DIR / _safe(eid) / "progress.json"
    try:
        pr = json.loads(f.read_text(encoding="utf-8"))
        return pr.get("phase") != "done" and time.time() - f.stat().st_mtime < 240
    except Exception:
        return False


def _ep_state(eid):
    d = PREP_DIR / _safe(eid)
    try:
        pr = json.loads((d / "progress.json").read_text(encoding="utf-8"))
    except Exception:
        pr = {}
    running = worker_alive(eid)
    if pr.get("phase") == "done" and pr.get("done") == pr.get("total") and not running:
        return "ready", 0, pr
    if running:
        done, total = pr.get("done", 0), pr.get("total", 0)
        per = pr["work_s"] / done if done >= 5 and pr.get("work_s") else 16.0
        return "preparing", round(((total - done) * per + max(0, pr.get("to_design", 0) - pr.get("designed", 0)) * 25) / 60), pr
    return "waiting", None, pr


class QueueIn(BaseModel):
    current: str
    next_url: str | None = None
    next_id: str | None = None
    title: str | None = None
    depth: int = 1


@app.post("/prepare/queue")
def queue_add(body: QueueIn):
    """The page reports the episode being watched (or just prepared) and the next one; the queue keeps
    PREP_AHEAD episodes after the one being watched."""
    st_ = prep_settings()
    if not body.next_id or not body.next_url or body.depth > st_["ahead"]:
        return {"ok": True, "added": False}
    with _queue_lock:
        q = _queue_load()
        if not any(x["id"] == body.next_id for x in q):
            ep_ = episodes.get(body.current)
            q.append({"id": body.next_id, "url": body.next_url.split("#")[0], "title": body.title or body.next_id,
                      "depth": body.depth, "added": time.strftime("%Y-%m-%d %H:%M"),
                      "series": ep_.series if ep_ else prep_state.get("last_series")})
            q = q[-12:]
            _queue_save(q)
            log(f"queue: added {body.next_id} ({body.title}) {body.depth} ahead of {body.current}")
            return {"ok": True, "added": True}
    return {"ok": True, "added": False}


@app.get("/prepare/queue")
def queue_list(current: str | None = None):
    q = _queue_load()
    out = []
    for x in q:
        st, mins, pr = _ep_state(x["id"])
        out.append({**x, "state": st, "minutes_left": mins, "done": pr.get("done", 0), "total": pr.get("total", 0)})
    cur = None
    if current:
        st, mins, pr = _ep_state(current)
        cur = {"id": current, "state": st, "minutes_left": mins, "done": pr.get("done", 0), "total": pr.get("total", 0)}
    return {"items": out, "current": cur, "playing": time.time() - prep_state["last_play"] < 20}


@app.get("/prepare/queue/next-register")
def queue_next_register():
    """For the extension: the next queued episode page to open briefly (register only + prepare), when nothing plays
    and no preparation runs. The page itself hands the subtitles over and starts the preparation."""
    st_ = prep_settings()
    if st_["paused"] or st_["ahead"] == 0:
        return {"url": None, "why": "paused"}
    # only for the show you are watching now (played in the last 30 minutes); other shows leave the queue
    show = prep_state.get("last_series")
    if not show or time.time() - prep_state["last_play"] > WATCH_WINDOW_S:
        return {"url": None, "why": "not watching anything"}
    with _queue_lock:
        q0 = _queue_load()
        q1 = [x for x in q0 if x.get("series") == show or _ep_state(x["id"])[0] == "ready"]
        if len(q1) != len(q0):
            _queue_save(q1)
    p = prep_state.get("proc")
    busy = (p is not None and p.poll() is None) or any(worker_alive(x["id"]) for x in _queue_load())
    if busy or time.time() - prep_state["last_play"] < 60:
        return {"url": None, "why": "busy" if busy else f"played {time.time() - prep_state['last_play']:.0f} s ago"}
    for x in _queue_load():
        st, _, _ = _ep_state(x["id"])
        if st == "waiting" and x.get("series") == show:
            if x["id"] in episodes:                     # subtitles already here: start without opening a page
                threading.Thread(target=prepare_job, args=(episodes[x["id"]],), daemon=True).start()
                return {"url": None, "started": x["id"]}
            if time.time() - _register_req["t"] < 240 and _register_req["url"] == x["url"]:
                return {"url": None, "why": "page opened recently"}   # asked recently; give the page time
            _register_req.update(url=x["url"], t=time.time())
            return {"url": x["url"] + f"#animedub-register=prepare-{x.get('depth', 1)}"}
    return {"url": None, "why": "nothing waiting"}


_anchor_emb = {}


def _voice_emb(path):
    import librosa
    y, _ = librosa.load(str(path), sr=16000)
    with tts_lock:
        e = tts.ve.embeds_from_wavs([y], sample_rate=16000)[0]
    return e / (np.linalg.norm(e) + 1e-9)


class SimIn(BaseModel):
    wav: str
    anchor: str


@app.post("/prepare/similarity")
def prepare_similarity(body: SimIn):
    """Voice similarity (0-1) of a freshly designed line to the character's anchor clip (consistency gate)."""
    w, a = Path(body.wav).resolve(), Path(body.anchor).resolve()
    for p in (w, a):
        if not (str(p).startswith(str(PREP_DIR.resolve())) or str(p).startswith(str(DESIGNED_DIR.resolve()))) or not p.exists():
            raise HTTPException(400, "path not allowed")
    key = (str(a), a.stat().st_mtime)
    if key not in _anchor_emb:
        _anchor_emb[key] = _voice_emb(a)
    return {"sim": round(float(_voice_emb(w) @ _anchor_emb[key]), 3)}


@app.get("/prepare/gate")
def prepare_gate():
    return {"go": time.time() - prep_state["last_play"] > 20}


class RewordIn(BaseModel):
    kind: str
    text: str
    words: int


@app.post("/prepare/reword")
def prepare_reword(body: RewordIn):
    fn = api_shorten if body.kind == "shorten" else api_lengthen
    return {"text": fn(body.text, max(1, body.words))}


@app.post("/prepare/{eid}")
def prepare_start(eid: str):
    ep = episodes.get(eid)
    if not ep:
        raise HTTPException(404, "open the episode and press Start once first, so the engine has its subtitles")
    if worker_alive(eid) and (prep_state.get("proc") is None or prep_state.get("proc").poll() is not None):
        return {"ok": True, "already": True}   # a worker from before an engine restart is still on it
    other = [d.name for d in PREP_DIR.glob("*") if d.is_dir() and d.name != _safe(eid) and worker_alive(d.name)] if PREP_DIR.exists() else []
    if other:                                  # one episode at a time: this one waits in the queue
        with _queue_lock:
            q = _queue_load()
            if not any(x["id"] == eid for x in q):
                q.append({"id": eid, "url": f"https://www.crunchyroll.com/watch/{eid}", "title": eid, "depth": 1,
                          "added": time.strftime("%Y-%m-%d %H:%M")})
                _queue_save(q)
        return {"ok": True, "queued": True}
    p = prep_state.get("proc")
    if p is not None and p.poll() is None:
        if prep_state.get("eid") == eid:
            return {"ok": True, "already": True}
        p.terminate()
    threading.Thread(target=prepare_job, args=(ep,), daemon=True).start()
    return {"ok": True}


@app.delete("/prepare/{eid}")
def prepare_stop(eid: str):
    p = prep_state.get("proc")
    if p is not None and p.poll() is None and prep_state.get("eid") == eid:
        p.terminate()
        prep_state["step"] = "stopped"
    return {"ok": True}


@app.get("/prepare/{eid}")
def prepare_progress(eid: str):
    """Everything the popup shows for one episode: state, step, percent, done/total, minutes left (from this run's own
    measured speed), and a plain reason when it failed. Read from files, so it is right after restarts too."""
    d = PREP_DIR / _safe(eid)
    pr, rec = {}, {}
    try:
        pr = json.loads((d / "progress.json").read_text(encoding="utf-8"))
    except Exception:
        pass
    try:
        rec = json.loads((d / "recording.json").read_text(encoding="utf-8"))
    except Exception:
        pass
    p = prep_state.get("proc")
    mine = prep_state.get("eid") == eid
    alive = worker_alive(eid)
    settings_ = prep_settings()
    playing = time.time() - prep_state["last_play"] < 20
    total, done = pr.get("total", 0), pr.get("done", 0)
    # speed of this run: seconds of work per line so far (first lines: a cautious guess until 5 lines are done)
    per_line = pr["work_s"] / max(1, done) if pr.get("work_s") and done >= 5 else 16.0
    left_s = (total - done) * per_line + max(0, pr.get("to_design", 0) - pr.get("designed", 0)) * 25.0
    recording = bool(rec) and time.time() - rec.get("updated", 0) < 30 and rec.get("total", 0) > 0
    out = {"eid": eid, "done": done, "total": total, "ready_clips": len(list(d.glob("[0-9]*.wav"))) if d.exists() else 0,
           "gate": pr.get("gate"), "error": None, "step": None, "percent": 0, "minutes_left": None}
    if recording:
        at, tot = rec["at"], rec["total"]
        out.update(state="preparing", step=1, percent=round(100 * min(1.0, at / tot)), detail=f"{int(at // 60)}:{int(at % 60):02d} of {int(tot // 60)}:{int(tot % 60):02d} recorded",
                   minutes_left=round(max(0.0, tot - at) / 60 + total * per_line / 60 if total else max(0.0, tot - at) / 60))
    elif pr.get("phase") == "done" and total and done >= total and not alive:
        out.update(state="ready", step=None, percent=100, detail=f"all {total} lines ready")
    elif pr.get("error") or (mine and prep_state.get("step") == "failed"):
        why = pr.get("error") or prep_state.get("error") or "stopped unexpectedly"
        out.update(state="failed", error=why[:140], percent=round(100 * done / total) if total else 0,
                   detail=f"{done} of {total} lines ready" if total else "")
    elif alive or (mine and prep_state.get("step") in ("labelling all lines", "describing the cast")):
        st = "paused_watching" if (pr.get("paused") or playing) else "preparing"
        if mine and prep_state.get("step") in ("labelling all lines", "describing the cast") and not total:
            out.update(state="preparing", step=2, percent=0, detail="reading the subtitles and casting the voices")
        elif pr.get("phase") == "designing voices":
            out.update(state=st, step=2, percent=0, detail=f"designing character voices {pr.get('designed', 0)} of {pr.get('to_design', 0)}",
                       minutes_left=round(left_s / 60))
        else:
            out.update(state=st, step=2, percent=round(100 * done / total) if total else 0,
                       detail=f"{done} of {total} lines" + (" (finishing touches)" if str(pr.get("phase", "")).startswith("keeping") else ""),
                       minutes_left=round(left_s / 60))
    else:
        queued = [x["id"] for x in _queue_load() if _ep_state(x["id"])[0] == "waiting"]
        part = dict(step=2, percent=round(100 * done / total), detail=f"{done} of {total} lines ready",
                    minutes_left=round(left_s / 60)) if total and done < total else dict(detail="")
        if settings_["paused"] and (eid in queued or total):
            out.update(state="paused_user", **part)
        elif eid in queued:
            out.update(state="waiting", place=queued.index(eid) + 1, **part)
        elif total and done < total:
            out.update(state="stopped", **part)      # stopped part-way; pressing Prepare continues it
        else:
            out.update(state="not_started", detail="")
    # older fields the popup used before
    out.update(running=out["state"] in ("preparing", "paused_watching"), phase=pr.get("phase", out["state"]),
               paused=out["state"] == "paused_watching", eta_min=out["minutes_left"])
    return out


# While a best-quality preparation runs and nothing plays, the live models (voice + separator, ~3 GB) move to
# system memory so Qwen gets the whole graphics card (measured: sharing it made Qwen ~4x slower). They move back in
# about a second as soon as playback, a helper window or a render needs them.
gpu_park = {"parked": False, "lock": threading.Lock()}


def _move_live_models(dev):
    import separator
    with tts_lock:
        if tts is not None:
            for m in (tts.t3, tts.s3gen, tts.ve):
                m.to(dev)
            tts.device = dev
        with separator._model_lock:
            if separator._model is not None:
                separator._model.to(dev)
    cond_cache.clear()
    global cond_key
    cond_key = None
    if dev == "cpu" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def gpu_unpark(why=""):
    if not gpu_park["parked"]:
        return
    with gpu_park["lock"]:
        if gpu_park["parked"]:
            t0 = time.time()
            _move_live_models("cuda")
            gpu_park["parked"] = False
            log(f"live models back on the graphics card in {time.time() - t0:.1f}s ({why})")


def park_loop():
    while True:
        time.sleep(5)
        try:
            p = prep_state.get("proc")
            preparing = (p is not None and p.poll() is None) or any(
                worker_alive(d.name) for d in PREP_DIR.glob("*") if d.is_dir()) if PREP_DIR.exists() else False
            idle = time.time() - prep_state["last_play"] > 20 and not scout_active(episodes.get(current_id))
            if preparing and idle and not gpu_park["parked"] and status["tts"] == "ready" and torch.cuda.is_available():
                with gpu_park["lock"]:
                    _move_live_models("cpu")
                    gpu_park["parked"] = True
                log("live models moved to system memory while preparing (nothing playing)")
            elif gpu_park["parked"] and (not preparing):
                gpu_unpark("preparation finished")
        except Exception:
            traceback.print_exc()


# ------------------------------------------------------------------ background track made during preparation
# The episode's music and effects (Japanese voices removed, laughs/gasps kept) are made once while preparing, so a
# prepared episode plays with no helper window and no live voice removal. Private and temporary: kept only in
# prepared/<episode>/bg.ogg, never offered for export, deleted 14 days after it was made or once the episode has
# been watched to the end (when another episode is opened), and counted in the prepared-cache size limit.
prep_capture = {"chunks": 0}
BG_DAYS = 14


def prepared_bg(eid, t, dur):
    p = PREP_DIR / _safe(eid) / "bg.ogg"
    if not p.exists():
        return None, None
    try:
        with sf.SoundFile(str(p)) as f:
            sr = f.samplerate
            off = json.loads((p.parent / "bg.json").read_text(encoding="utf-8")).get("t0", 0.0)
            start = int(round((t - off) * sr))
            n = int(round(dur * sr))
            out = np.zeros((n, 2), np.int16)
            if start + n <= 0 or start >= f.frames:
                return out, sr
            f.seek(max(0, start))
            x = f.read(n - max(0, -start), dtype="int16", always_2d=True)
            out[max(0, -start): max(0, -start) + len(x), : x.shape[1]] = x[:, :2]
            return out, sr
    except Exception as e:
        log(f"prepared background read failed: {e}")
        return None, None


@app.get("/prepare/{eid}/bg")
def prepare_bg_status(eid: str):
    p = PREP_DIR / _safe(eid) / "bg.ogg"
    return {"ready": p.exists(), "mb": round(p.stat().st_size / 1e6, 1) if p.exists() else 0}


@app.post("/prepare/{eid}/store-background")
def prepare_store_background(eid: str):
    """From a muted capture of the episode (#animedub-capture=ja-0-<seconds>): measure every line's Japanese speech,
    find the laughs/gasps, and store the music-and-effects track for the episode."""
    import scout as _scout
    if not prep_settings()["background"]:
        raise HTTPException(403, "the stored background track is switched off")
    ep = episodes.get(eid)
    store = ep.compare.get("ja") if ep else None
    if store is None or not store.segs:
        raise HTTPException(404, "no capture of this episode")
    # the longest stretch recorded without gaps (a capture can send a stray chunk from the player's old position
    # before it seeks to the start)
    segs = sorted(store.segs, key=lambda x: x.t0)
    runs, cur = [], [segs[0].t0, segs[0].t1]
    for x in segs[1:]:
        if x.t0 - cur[1] > 10:
            runs.append(cur)
            cur = [x.t0, x.t1]
        else:
            cur[1] = max(cur[1], x.t1)
    runs.append(cur)
    t0, t1 = max(runs, key=lambda r: r[1] - r[0])
    measured = prepare_measure_capture(eid)["measured"]
    keep_scout = ep.scout
    try:
        ep.scout = store                   # the reactions pass reads the capture like look-ahead audio
        ep.reactions = []
        ep.react_scanned = set()
        if KEEP_REACTIONS:
            ep.position = t0
            scan_reactions(ep)
        sr = store.segs[0].sr
        d = PREP_DIR / _safe(eid)
        d.mkdir(parents=True, exist_ok=True)
        with sf.SoundFile(str(d / "bg.ogg"), "w", samplerate=sr, channels=2, format="OGG", subtype="VORBIS") as f:
            t = t0
            while t < t1 - 0.01:
                n = min(6.0, t1 - t)
                pcm, _ = store.no_vocals(t, n) if store.covered(t, t + n) else (None, None)
                if pcm is None:
                    pcm = np.zeros((int(round(n * sr)), 2), np.int16)
                elif KEEP_REACTIONS:
                    pcm = mix_reactions(ep, pcm, sr, t, n)
                f.write(pcm)
                t += n
        (d / "bg.json").write_text(json.dumps({"t0": t0, "t1": t1, "made": time.time(), "reactions": len(ep.reactions)}), encoding="utf-8")
    finally:
        ep.scout = keep_scout
    mb = round((d / "bg.ogg").stat().st_size / 1e6, 1)
    log(f"stored background for {eid}: {t1 - t0:.0f} s, {mb} MB, {len(ep.reactions)} reactions kept, {measured} lines measured")
    return {"ok": True, "seconds": round(t1 - t0), "mb": mb, "reactions": len(ep.reactions), "measured": measured}


def prune_backgrounds(current=None):
    """Delete stored background tracks older than 14 days, or of episodes watched to the end (not the current one)."""
    if not PREP_DIR.exists():
        return
    for j in PREP_DIR.glob("*/bg.json"):
        try:
            meta = json.loads(j.read_text(encoding="utf-8"))
            old = time.time() - meta.get("made", 0) > BG_DAYS * 86400
            done = meta.get("watched") and j.parent.name != _safe(current or "")
            if old or done:
                (j.parent / "bg.ogg").unlink(missing_ok=True)
                j.unlink(missing_ok=True)
                log(f"deleted stored background of {j.parent.name} ({'14 days old' if old else 'watched'})")
        except Exception:
            pass


# ------------------------------------------------------------------ instant mode: cloud voice (Gemini TTS via OpenRouter)
CLOUD_FILE = ROOT / "cloud.json"
cloud_state = {"stopped": False, "error": None, "first_audio_s": None}


def cloud_on():
    import cloud_tts
    try:
        on = json.loads(CLOUD_FILE.read_text(encoding="utf-8")).get("enabled", False) if CLOUD_FILE.exists() else False
    except Exception:
        on = False
    return bool(on) and cloud_tts.key_saved()


def cloud_cast(ep):
    p = CASTS_DIR / f"{ep.series}.cloud.json"
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except Exception:
        return {}


def cloud_line(ep, l, cast):
    """Voice one line in the cloud, fit it to the time before the same character speaks again by wording only
    (one shorter rewrite if needed; never stretched), and cache it in prepared/<episode>/cloud/."""
    import cloud_tts
    a = ep.ann[l["i"]]
    spk = (a.get("speaker") or "?")
    key = spk if spk != "?" else f"?{a.get('character', 'man')}"
    voice = cloud_tts.pick_voice(cast, key, a.get("character", "man"), a.get("gender"))
    style = cloud_tts.style_for(a.get("emotion", "neutral"), a.get("intensity", 0.5))
    text = a.get("dub") or l["text"]
    y, sr, took = cloud_tts.synth(ep.id, text, voice, style)
    nxt = next((x for x in ep.lines if x["start"] > l["start"] + 0.05 and (ep.ann.get(x["i"], {}).get("speaker") or x.get("name")) == spk), None)
    budget = (nxt["start"] - l["start"] - 0.1) if nxt else None
    d_sp = speech_extent(y, sr)[1]
    if budget is not None and d_sp > budget + 0.15:
        shorter = api_shorten(text, int(len(text.split()) * budget / max(d_sp, 0.3) * 0.9))
        if shorter and len(shorter) < len(text):
            y, sr, _ = cloud_tts.synth(ep.id, shorter, voice, style)
            text = shorter
    d = PREP_DIR / _safe(ep.id) / "cloud"
    d.mkdir(parents=True, exist_ok=True)
    sf.write(d / f"{l['i']}.wav", y, sr)
    with _cloud_man_lock:
        mp = d / "manifest.json"
        man = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
        man[str(l["i"])] = {"text": text, "voice": voice, "secs": round(len(y) / sr, 2)}
        mp.write_text(json.dumps(man), encoding="utf-8")
    return took


_cloud_man_lock = threading.Lock()


def cloud_loop():
    """Keeps cloud clips ready ahead of the playhead: the first minute in parallel at Start, then a steady lead."""
    import cloud_tts
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=cloud_tts.PARALLEL)
    busy = set()
    cur = None
    while True:
        try:
            time.sleep(0.5)
            ep = episodes.get(current_id)
            if not ep or not cloud_on():
                continue
            if cur != ep.id:
                cur, cloud_state["stopped"], cloud_state["error"], cloud_state["first_audio_s"] = ep.id, False, None, None
            if cloud_state["stopped"]:
                continue
            cast = cloud_cast(ep)
            d = PREP_DIR / _safe(ep.id) / "cloud"
            want = [l for l in ep.lines if l["i"] in ep.ann and ep.position - 2 <= l["start"] <= ep.position + 90
                    and not (d / f"{l['i']}.wav").exists() and not (PREP_DIR / _safe(ep.id) / f"{l['i']}.wav").exists()
                    and l["i"] not in busy]
            for l in want[: max(0, cloud_tts.PARALLEL * 2 - len(busy))]:
                busy.add(l["i"])

                def job(l=l, cast=cast, t0=time.time()):
                    try:
                        cloud_line(ep, l, cast)
                        if cloud_state["first_audio_s"] is None:
                            cloud_state["first_audio_s"] = round(time.time() - t0, 1)
                        (CASTS_DIR / f"{ep.series}.cloud.json").write_text(json.dumps(cast, indent=1), encoding="utf-8")
                    except Exception as e:
                        cloud_state["error"] = str(e)[:160]
                        if "limit" in str(e):
                            cloud_state["stopped"] = True
                            log(f"cloud voice: {e}")
                    finally:
                        busy.discard(l["i"])
                pool.submit(job)
        except Exception:
            traceback.print_exc()
            time.sleep(2)


class CloudIn(BaseModel):
    enabled: bool | None = None
    key: str | None = None


@app.get("/settings/cloud")
def cloud_get():
    import cloud_tts
    try:
        on = json.loads(CLOUD_FILE.read_text(encoding="utf-8")).get("enabled", False) if CLOUD_FILE.exists() else False
    except Exception:
        on = False
    return {"enabled": bool(on), "key_saved": cloud_tts.key_saved(), "model": cloud_tts.MODEL,
            "episode": current_id, "cost": cloud_tts.episode_cost(current_id) if current_id else None,
            "limit_usd": cloud_tts.LIMIT_USD, **{k: v for k, v in cloud_state.items()}}


@app.post("/settings/cloud")
def cloud_set(body: CloudIn):
    import cloud_tts
    if body.enabled is not None:                  # the key itself is saved once, in /settings/key
        CLOUD_FILE.write_text(json.dumps({"enabled": bool(body.enabled) and cloud_tts.key_saved()}), encoding="utf-8")
    return cloud_get()


def saved_key_kind():
    """"openrouter" (translation + cloud voice), "deepseek" (translation), "other" (an OpenAI-compatible service) or None."""
    try:
        parts = API_FILE.read_text(encoding="utf-8").split()
    except OSError:
        return None
    key = next((x for x in parts if x.startswith("sk-") or (len(x) > 30 and "/" not in x)), None)
    if not key:
        return None
    base = next((x for x in parts if x.startswith("http")), "")
    if key.startswith("sk-or-") or "openrouter" in base:
        return "openrouter"
    return "deepseek" if (not base or "deepseek" in base) else "other"


class KeyIn(BaseModel):
    key: str


@app.get("/settings/key")
def key_get():
    k = saved_key_kind()
    return {"saved": k is not None, "kind": k, "translation": k is not None, "cloud_voice": k == "openrouter"}


@app.post("/settings/key")
def key_set(body: KeyIn):
    """One API key for everything; the engine works out what it is for. Never shown or logged."""
    k = body.key.strip()
    if len(k) < 20 or " " in k or len(k) > 300:
        raise HTTPException(400, "That does not look like an API key")
    API_FILE.write_text(k + "\n", encoding="utf-8")
    _api_cache["mtime"] = None
    return key_get()


@app.delete("/settings/key")
def key_remove():
    API_FILE.unlink(missing_ok=True)
    _api_cache["mtime"] = None
    TRANSLATION_FILE.write_text(json.dumps({"mode": "local"}), encoding="utf-8")
    CLOUD_FILE.write_text(json.dumps({"enabled": False}), encoding="utf-8")
    return key_get()


# ------------------------------------------------------------------ settings for the extension popup
_ollama_cache = {"t": 0.0, "ok": False}


def ollama_ready():
    """Ollama installed, running and has the configured model (checked at most every 30 s)."""
    if time.time() - _ollama_cache["t"] < 30:
        return _ollama_cache["ok"]
    ok = False
    try:
        tags = requests.get(f"{OLLAMA}/api/tags", timeout=2).json().get("models", [])
        ok = any(m.get("name", "").startswith(OLLAMA_MODEL.split(":")[0]) for m in tags)
    except Exception:
        ok = False
    _ollama_cache.update(t=time.time(), ok=ok)
    return ok


_pull = {"running": False, "done": 0, "total": 0, "error": None}


@app.get("/settings/translation")
def translation_get():
    installed = running = False
    try:
        requests.get(f"{OLLAMA}/api/version", timeout=2)
        installed = running = True
    except Exception:
        import shutil
        installed = shutil.which("ollama") is not None
    return {"mode": translation_mode(), "has_key": API_FILE.exists(),
            "ollama": {"installed": installed, "running": running, "model_ready": ollama_ready() if running else False,
                       "model": OLLAMA_MODEL, "download_page": "https://ollama.com/download",
                       "pulling": _pull["running"], "progress": round(_pull["done"] / _pull["total"], 3) if _pull["total"] else 0,
                       "pull_error": _pull["error"]}}


class TranslationIn(BaseModel):
    mode: str | None = None
    key: str | None = None


@app.post("/settings/translation")
def translation_set(body: TranslationIn):
    if body.key is not None and body.key.strip():
        k = body.key.strip()
        if len(k) < 20 or " " in k or len(k) > 300:
            raise HTTPException(400, "That does not look like an API key")
        API_FILE.write_text(k + "\n", encoding="utf-8")       # stored for the engine only; never shown or logged
        _api_cache["mtime"] = None
    mode = body.mode if body.mode in ("api", "local") else translation_mode()
    TRANSLATION_FILE.write_text(json.dumps({"mode": mode}), encoding="utf-8")
    return {"ok": True, "mode": mode, "has_key": API_FILE.exists()}


@app.post("/settings/translation/test")
def translation_test():
    """Translate-and-label one short line with the current choice; says whether it works and how long it took."""
    fake = Episode("test", [{"i": 0, "start": 0.0, "end": 2.0, "text": "Wait! Don't go in there!", "name": "", "style": ""}])
    t0 = time.time()
    try:
        annotate(fake, fake.lines)
        for f in CASTS_DIR.glob("episode-test*.json"):   # the test leaves nothing behind
            f.unlink(missing_ok=True)
        return {"ok": True, "via": "API" if api_config() else "Ollama on this PC", "seconds": round(time.time() - t0, 1)}
    except Exception as e:
        return {"ok": False, "error": str(e)[:160]}


@app.post("/settings/translation/pull")
def translation_pull():
    """Download the recommended model through Ollama (Ollama's own download), with progress for the popup."""
    if _pull["running"]:
        return {"ok": True}
    _pull.update(running=True, done=0, total=0, error=None)

    def run():
        try:
            with requests.post(f"{OLLAMA}/api/pull", json={"model": OLLAMA_MODEL, "stream": True}, stream=True, timeout=3600) as r:
                for line in r.iter_lines():
                    if not line:
                        continue
                    j = json.loads(line)
                    if j.get("total"):
                        _pull.update(total=j["total"], done=j.get("completed", 0))
                    if j.get("error"):
                        _pull["error"] = str(j["error"])[:160]
            _ollama_cache["t"] = 0.0
        except Exception as e:
            _pull["error"] = str(e)[:160]
        finally:
            _pull["running"] = False
    threading.Thread(target=run, daemon=True).start()
    return {"ok": True}


_system_cache = {}


@app.get("/system")
def system_info():
    """The PC's graphics card and what it can do (for the popup's one-line summary and default voice quality)."""
    if not _system_cache:
        name, vram = None, 0.0
        if torch.cuda.is_available():
            pr = torch.cuda.get_device_properties(0)
            name, vram = pr.name, pr.total_memory / 2 ** 30
        if not name:
            can, rec = "No NVIDIA graphics card found: the voice runs on the processor and will be slow.", "fast"
        elif vram >= 7.5:
            can, rec = f"{name}, {vram:.0f} GB: best quality, comfortably.", "best"
        elif vram >= 5.5:
            can, rec = f"{name}, {vram:.0f} GB: best quality works (prepared ahead; live voice while it prepares).", "best"
        elif vram >= 3.5:
            can, rec = f"{name}, {vram:.0f} GB: live voice works; best quality needs 6 GB.", "fast"
        else:
            can, rec = f"{name}, {vram:.0f} GB: too small for the voice models; they run slowly on the processor.", "fast"
        _system_cache.update(gpu=name, vram_gb=round(vram, 1), summary=can, recommended=rec)
    return {**_system_cache, "dev_tools": bool(CONFIG.get("dev_tools", False))}


# ------------------------------------------------------------------ voice test listening page (not used by dubbing)
VOICELAB = Path(__file__).resolve().parent.parent / "voicelab"


@app.get("/voice-test")
def voice_test_page():
    return Response((VOICELAB / "voice-test.html").read_bytes(), media_type="text/html; charset=utf-8")


@app.get("/voice-test/data")
def voice_test_data():
    rd = lambda p: json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    rows = rd(VOICELAB / "rows.json")
    for r in rows.get("rows", []):
        r["meta"] = rd(VOICELAB / "renders" / r["id"] / "meta.json")
    return {"lines": rd(VOICELAB / "scripts" / "lines.json"), "refs": rd(VOICELAB / "scripts" / "refs.json"),
            "rows": rows.get("rows", []), "measure": rd(VOICELAB / "measurements.json"),
            "ratings": rd(VOICELAB / "ratings.json")}


@app.get("/voice-test/audio/{row}/{name}")
def voice_test_audio(row: str, name: str):
    if not re.fullmatch(r"[A-Za-z0-9_]+", row) or not re.fullmatch(r"[A-Za-z0-9_]+\.wav", name):
        raise HTTPException(400, "bad name")
    p = VOICELAB / ("refs_ears" if row == "H_human_refs" else f"renders/{row}") / name
    if not p.exists():
        raise HTTPException(404, "missing")
    return Response(p.read_bytes(), media_type="audio/wav")


class RateIn(BaseModel):
    row: str
    line: str
    score: int | None = None
    note: str | None = None


@app.post("/voice-test/rate")
def voice_test_rate(body: RateIn):
    p = VOICELAB / "ratings.json"
    d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    e = d.setdefault(body.row, {}).setdefault(body.line, {})
    if body.score is not None:
        e["score"] = max(1, min(5, body.score))
    if body.note is not None:
        e["note"] = body.note[:500]
    e["t"] = time.strftime("%Y-%m-%d %H:%M:%S")
    p.write_text(json.dumps(d, indent=1), encoding="utf-8")
    return {"ok": True}


@app.get("/ext/build")
def ext_build():
    """A fingerprint of the extension's files; the extension reloads itself when it changes."""
    import hashlib
    if time.time() - _build["t"] > 3:
        h = hashlib.sha1()
        for p in sorted(EXT_DIR.rglob("*")):
            if p.is_file() and ".bak" not in p.name and p.suffix in (".js", ".json", ".html", ".css", ".mjs", ".png", ".wasm"):
                h.update(p.name.encode()); h.update(str(p.stat().st_size).encode()); h.update(str(int(p.stat().st_mtime)).encode())
        _build.update(t=time.time(), stamp=h.hexdigest()[:12])
    return {"stamp": _build["stamp"]}


_dbg_last = {}


@app.post("/debug/status")
def debug_status(body: dict):
    """The extension's main and scout tabs report their state every 2 s; logged when it changes."""
    role = str(body.get("role", "?"))
    key = {k: body.get(k) for k in ("mode", "scout", "laFailed", "error", "paused", "ctx", "aiHealthy", "laHealthy", "page")}
    prev = _dbg_last.get(role)
    now = time.time()
    if prev is None or prev["key"] != key or now - prev["t"] > 30:
        log(f"[{role}] " + ", ".join(f"{k}={v}" for k, v in body.items() if v not in (None, "")))
        _dbg_last[role] = {"key": key, "t": now, "body": body}
    else:
        prev["body"] = body
    return {"ok": True}


@app.get("/debug/status")
def debug_status_get():
    return {k: v["body"] for k, v in _dbg_last.items()}


class CastIn(BaseModel):
    speaker: str
    gender: str | None = None    # male | female (older popups)
    age: str | None = None       # kid | young | adult | old (older popups)
    type: str | None = None      # man | woman | boy | girl | child | old_man | old_woman


def jp_hz(ep, spk):
    """Median pitch of a speaker's Japanese voice (measured while playing), or None. Analysis only."""
    lst = ep.jp_pitch.get(spk) or []
    if lst:
        return float(np.median(lst))
    v = (ep.voices or {}).get(spk) or {}
    return v.get("jp_hz")


# the seven choices in the Characters box -> (gender, live voice type, description type)
TYPES = {"man": ("male", "man"), "woman": ("female", "woman"), "boy": ("male", "boy"), "girl": ("female", "girl"),
         "child": ("female", "kid"), "old_man": ("male", "old_man"), "old_woman": ("female", "woman")}


def type_of(e):
    c = e.get("type") or e.get("character") or "man"
    return {"young_man": "man", "villain": "man", "kid": "child"}.get(c, c)


def text_votes(ep, key):
    """How the other lines talk about a character: (male votes, female votes). 'Reeze will use her skill',
    'Mr. Sakurai', 'Seiji-kun', 'his uric acid' (measured on Uglymug: this alone settled REEZE as female)."""
    name = key.split()[0] if key else ""
    if len(name) < 3 or name.startswith("?"):
        return 0, 0
    nm = re.escape(name)
    m = f = 0
    texts = [l["text"] for l in ep.lines]
    for k, t in enumerate(texts):
        if not re.search(rf"(?i)\b{nm}\b", t):
            continue
        if re.search(rf"(?i)\b(Mr\.?|Sir|Lord|King|Prince|brother)\s+{nm}\b|\b{nm}-(kun|sama-ojisan)\b", t):
            m += 1
        if re.search(rf"(?i)\b(Ms\.?|Miss|Mrs\.?|Lady|Queen|Princess|sister)\s+{nm}\b|\b{nm}-chan\b", t):
            f += 1
        # a pronoun right after the name, in the same or the next line ("Reeze will use her skill")
        after = re.split(rf"(?i)\b{nm}\b", t, maxsplit=1)[1] + " " + (texts[k + 1] if k + 1 < len(texts) else "")
        mm = re.search(r"(?i)\b(he|him|his|she|her|hers)\b", after[:90])
        if mm:
            if mm.group(1).lower() in ("he", "him", "his"):
                m += 1
            else:
                f += 1
    return m, f


def unsure_reason(e, hz, votes=(0, 0)):
    """Why a character's type may be wrong: the Japanese pitch only raises a flag, it never decides the gender
    (anime boys and young men are often voiced by women)."""
    t, why = type_of(e), None
    female = t in ("woman", "girl", "old_woman", "child")
    vm, vf = votes
    if not female and vf >= vm + 2:
        return f"the dialogue calls them 'she/her' ({vf} times) but they are voiced as a {t.replace('_', ' ')}"
    if female and t != "child" and vm >= vf + 2:
        return f"the dialogue calls them 'he/his' ({vm} times) but they are voiced as a {t.replace('_', ' ')}"
    if hz:
        if t in ("man", "old_man") and hz > 300:
            why = f"high Japanese voice ({hz:.0f} Hz) for a {t.replace('_', ' ')}"
        elif t in ("woman", "girl", "old_woman", "child") and hz < 150:
            why = f"low Japanese voice ({hz:.0f} Hz) for a {t.replace('_', ' ')}"
    return why


@app.get("/cast/{eid}")
def get_cast(eid: str):
    """One row per character (inner voice and split names merged), unsure ones first."""
    ep = episodes.get(eid)
    if not ep:
        raise HTTPException(404, "unknown episode")
    counts = {}
    for a in ep.ann.values():
        k = char_key(a.get("speaker") or "")
        counts[k] = counts.get(k, 0) + 1
    rows = {}
    for spk, e in ep.voices.items():
        k = char_key(spk)
        if not k or k in rows or e.get("same_as"):
            continue
        hz = jp_hz(ep, spk)
        why = None if e.get("manual") else unsure_reason(e, hz, text_votes(ep, k))
        rows[k] = {"speaker": k, "type": type_of(e), "gender": {"M": "male", "F": "female"}.get(e.get("gender"), ""),
                   "character": e.get("character"), "voice": e.get("voice"), "manual": bool(e.get("manual")),
                   "lines": counts.get(k, 0), "jp_hz": round(hz) if hz else None, "unsure": bool(why), "why": why}
    return sorted(rows.values(), key=lambda x: (not x["unsure"], -x["lines"]))


@app.post("/cast/{eid}")
def set_cast(eid: str, body: CastIn):
    ep = episodes.get(eid)
    if not ep:
        raise HTTPException(404, "unknown episode")
    if body.type:
        if body.type not in TYPES:
            raise HTTPException(400, "type must be one of " + ", ".join(TYPES))
        gender, char = TYPES[body.type]
    else:
        gender, char = body.gender, AGE_TO_CHAR.get((body.gender, body.age))
        if not char:
            raise HTTPException(400, "gender must be male/female and age kid/young/adult/old")
    key = char_key(body.speaker)
    voice = None
    for spk in [s for s in list(ep.voices) if char_key(s) == key] or [body.speaker]:   # every name of this character
        voice = recast(ep, spk, gender, char, manual=True)
        if spk in ep.voices:
            ep.voices[spk]["type"] = body.type or char
    save_cast(ep.series, ep.voices)
    # prepared in best quality: design this character again and re-speak only their lines
    revoiced = redesign_prepared(ep, key, body.type or char)
    return {"ok": True, "voice": voice, "character": char, "prepared_lines_revoiced": revoiced}


def redesign_prepared(ep, key, typ):
    d = PREP_DIR / _safe(ep.id)
    if not (d / "job.json").exists():
        return 0
    job = json.loads((d / "job.json").read_text(encoding="utf-8"))
    if key not in job.get("characters", {}):
        return 0
    desc = GENERIC_VOICE.get(typ) or GENERIC_VOICE.get(TYPES.get(typ, ("", "man"))[1], GENERIC_VOICE["man"])
    job["characters"][key]["description"] = desc
    (d / "job.json").write_text(json.dumps(job, indent=1), encoding="utf-8")
    dpath = CASTS_DIR / f"{ep.series}.designs.json"
    designs = json.loads(dpath.read_text(encoding="utf-8")) if dpath.exists() else {}
    g, c = TYPES.get(typ, ("male", typ))
    designs[key] = {"description": desc, "gender": g, "character": c, "manual": True}
    dpath.write_text(json.dumps(designs, indent=2), encoding="utf-8")
    try:
        return prepare_revoice(ep.id, RevoiceIn(redesign=[key])).get("lines", 0)
    except HTTPException as e:
        log(f"re-voice of {key} waits: {e.detail}")
        return 0


class RenderIn(BaseModel):
    style: str | None = None      # test only: "open" = mood clips made by Qwen VoiceDesign instead of the default ones
    text: str
    voice: str | None = None
    character: str = "young_man"
    emotion: str = "neutral"
    intensity: float = 0.8
    variant: str | None = None


@app.post("/debug/render")
def debug_render(body: RenderIn):
    """Renders one line (for testing voices and emotions)."""
    gpu_unpark("render")
    keep = STYLE_ROOT["dir"]
    if body.style == "open":
        STYLE_ROOT["dir"] = ROOT.parent / "voicelab" / "open_styles"
    elif body.style == "open2":
        STYLE_ROOT["dir"] = ROOT.parent / "voicelab" / "open_styles_v2"
    try:
        y, sr, speed = synthesize(body.text, body.character, body.emotion, body.intensity, body.voice, body.variant)
    finally:
        STYLE_ROOT["dir"] = keep
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    return Response(content=buf.getvalue(), media_type="audio/wav", headers={"X-Speed": f"{speed:.3f}"})


@app.get("/lines/{eid}")
def list_lines(eid: str):
    ep = episodes.get(eid)
    if not ep:
        raise HTTPException(404, "unknown episode")
    return [{"i": l["i"], "start": l["start"], "end": l["end"], "text": l["text"], "name": l.get("name", ""), "ready": l["i"] in ep.audio,
             **{k: v for k, v in ep.ann.get(l["i"], {}).items()}} for l in ep.lines]


def no_power_throttling():
    """Windows 11 throttles background windows (EcoQoS: efficiency cores, low clocks).
    The voice model's token loop is CPU-bound per step, so throttling made it ~5x slower
    (5 s per line instead of 1 s). Opt this process out and raise its priority."""
    if os.name != "nt":
        return
    try:
        import ctypes
        from ctypes import wintypes

        class PPT(ctypes.Structure):
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        h = k32.GetCurrentProcess()
        s = PPT(1, 0x1 | 0x4, 0)  # EXECUTION_SPEED | IGNORE_TIMER_RESOLUTION, state 0 = never throttle
        ok = k32.SetProcessInformation(h, 4, ctypes.byref(s), ctypes.sizeof(s))  # ProcessPowerThrottling
        k32.SetPriorityClass(h, 0x8000)  # ABOVE_NORMAL_PRIORITY_CLASS
        log(f"Windows power throttling off: {bool(ok)}")
    except Exception as e:
        log(f"could not turn off power throttling: {e}")


if __name__ == "__main__":
    import uvicorn
    no_power_throttling()
    threading.Thread(target=load_tts, daemon=True).start()
    threading.Thread(target=annotator_loop, daemon=True).start()
    threading.Thread(target=synth_loop, daemon=True).start()
    threading.Thread(target=feature_loop, daemon=True).start()
    threading.Thread(target=park_loop, daemon=True).start()
    threading.Thread(target=cloud_loop, daemon=True).start()
    port = int(CONFIG.get("port", 8765))
    print(f"Anime Dub Engine on http://127.0.0.1:{port}  (TTS: {TTS_MODEL}, LLM: {OLLAMA_MODEL})")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
