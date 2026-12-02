"""Instant mode: English voices from Google's Gemini TTS through OpenRouter (paid; the user's own key in
dub-engine/openrouter_key.txt).

Only the English line text and a short acting note are sent; never audio or whole subtitle files; no user or session
ids; default stream delivery (nothing stored by OpenRouter for later download). The key is read here only and never
printed or logged. From OpenRouter's documentation:
  POST https://openrouter.ai/api/v1/audio/speech, Authorization: Bearer <key>, body {model, input, voice, instructions,
  response_format: "wav"} -> raw WAV bytes (24 kHz mono), header X-Generation-Id; cost via GET /api/v1/generation?id=.
  google/gemini-3.8-flash-tts: $0.50 per 1M input tokens, $9 per 1M output tokens (about 25 audio tokens per second
  of speech): roughly $0.20-0.30 for a 24-minute episode. Acting directions go in "instructions" (text is read verbatim)."""
import io
import threading
import time
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

ROOT = Path(__file__).parent
KEY_FILE = ROOT / "openrouter_key.txt"
URL = "https://openrouter.ai/api/v1/audio/speech"
GEN_URL = "https://openrouter.ai/api/v1/generation"
MODEL = "google/gemini-3.8-flash-tts"
PRICE_IN = 0.50 / 1e6       # dollars per input token (estimate until OpenRouter reports the real cost)
PRICE_OUT = 9.00 / 1e6      # dollars per output audio token
AUDIO_TOK_PER_S = 25
LIMIT_USD = 1.00            # per episode: stop and say so before passing this
PARALLEL = 4                # requests at once (backs off on 429)

VOICES = {   # Gemini prebuilt voices by character type; one fixed voice per character for the whole show
    "kid": ["Leda", "Laomedeia", "Puck"],
    "girl": ["Leda", "Zephyr", "Autonoe", "Laomedeia", "Aoede"],
    "woman": ["Kore", "Despina", "Callirrhoe", "Erinome", "Sulafat", "Vindemiatrix", "Achernar", "Pulcherrima"],
    "boy": ["Puck", "Fenrir", "Sadachbia"],
    "young_man": ["Puck", "Fenrir", "Achird", "Zubenelgenubi", "Iapetus", "Umbriel", "Sadachbia"],
    "man": ["Charon", "Orus", "Alnilam", "Schedar", "Rasalgethi", "Sadaltager", "Algieba", "Enceladus"],
    "old_man": ["Algenib", "Sadaltager", "Charon"],
    "villain": ["Algenib", "Orus", "Alnilam"],
}
MOOD = {"neutral": "natural, conversational", "serious": "serious and firm", "happy": "happy and cheerful",
        "excited": "excited and energetic", "sad": "sad and quiet", "crying": "crying, voice breaking",
        "angry": "angry", "shouting": "shouting angrily", "scared": "frightened, voice shaking",
        "surprised": "shocked and surprised", "whisper": "whispering", "tender": "gentle and warm",
        "laughing": "laughing while speaking", "smug": "smug and self-satisfied", "confused": "puzzled"}

_lock = threading.Lock()
_sem = threading.Semaphore(PARALLEL)
cost = {}                    # episode -> {"in_tok", "out_tok", "usd", "real_usd", "lines", "stopped"}


SHARED_FILE = ROOT / "api_key.txt"     # the popup's single API key; an OpenRouter key there also unlocks cloud voice


def read_key():
    """The OpenRouter key: the shared API key when it is an OpenRouter key, else the older openrouter_key.txt."""
    try:
        for x in SHARED_FILE.read_text(encoding="utf-8").split():
            if x.startswith("sk-or-"):
                return x
    except OSError:
        pass
    try:
        k = KEY_FILE.read_text(encoding="utf-8").strip()
        return k if len(k) > 20 else ""
    except OSError:
        return ""


def key_saved():
    return bool(read_key())


def key_hint():
    """Only the length and first 3 characters, for checks."""
    k = read_key()
    return {"length": len(k), "starts": k[:3]}


def pick_voice(cast, speaker, character, gender):
    """Fixed voice per character, distinct from the other characters where possible."""
    if speaker in cast:
        return cast[speaker]
    pool = VOICES.get(character) or (VOICES["woman"] if gender == "female" else VOICES["man"])
    used = set(cast.values())
    v = next((x for x in pool if x not in used), pool[len(cast) % len(pool)])
    cast[speaker] = v
    return v


def style_for(emotion, intensity):
    m = MOOD.get(emotion, "natural, conversational")
    return ("very " + m) if intensity >= 0.8 and emotion not in ("neutral", "whisper") else m


def episode_cost(eid):
    with _lock:
        return dict(cost.get(eid, {"in_tok": 0, "out_tok": 0, "usd": 0.0, "real_usd": 0.0, "lines": 0, "stopped": False}))


def _real_cost(eid, gen_id, key):
    """OpenRouter's billed cost for one generation (looked up a few seconds later, in the background)."""
    for wait in (3, 8, 20):
        time.sleep(wait)
        try:
            r = requests.get(GEN_URL, params={"id": gen_id}, headers={"Authorization": f"Bearer {key}"}, timeout=15)
            if r.status_code == 200:
                c = float((r.json().get("data") or {}).get("total_cost") or 0)
                with _lock:
                    cost[eid]["real_usd"] = round(cost[eid].get("real_usd", 0.0) + c, 5)
                return
        except Exception:
            pass


def synth(eid, text, voice, style, model=None, timeout=90):
    """One line: returns (float32 mono audio, sample rate, seconds to answer). Raises with a plain reason."""
    if not key_saved():
        raise RuntimeError("no OpenRouter key saved")
    with _lock:
        c = cost.setdefault(eid, {"in_tok": 0, "out_tok": 0, "usd": 0.0, "real_usd": 0.0, "lines": 0, "stopped": False})
        if c["stopped"] or max(c["usd"], c["real_usd"]) >= LIMIT_USD:
            c["stopped"] = True
            raise RuntimeError(f"cloud voice stopped: this episode reached the ${LIMIT_USD:.2f} limit")
    key = read_key()
    body = {"model": model or MODEL, "input": text, "voice": voice, "instructions": style, "response_format": "wav"}
    t0 = time.time()
    with _sem:
        for attempt in range(4):
            r = requests.post(URL, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                              json=body, timeout=timeout)
            if r.status_code == 429 and attempt < 3:
                time.sleep(float(r.headers.get("Retry-After") or 2 ** (attempt + 1)))
                continue
            break
    if r.status_code != 200:
        raise RuntimeError(f"OpenRouter answered {r.status_code}")    # no body: it could echo request details
    took = time.time() - t0
    try:
        y, sr = sf.read(io.BytesIO(r.content), dtype="float32")
    except Exception:                                                  # raw 16-bit PCM, 24 kHz
        y, sr = np.frombuffer(r.content, dtype="<i2").astype(np.float32) / 32768.0, 24000
    if y.ndim > 1:
        y = y.mean(1)
    secs = len(y) / sr
    with _lock:
        c = cost[eid]
        c["in_tok"] += len(text) // 4 + len(style) // 4 + 8
        c["out_tok"] += int(secs * AUDIO_TOK_PER_S)
        c["usd"] = round(c["in_tok"] * PRICE_IN + c["out_tok"] * PRICE_OUT, 4)
        c["lines"] += 1
    gid = r.headers.get("X-Generation-Id")
    if gid:
        threading.Thread(target=_real_cost, args=(eid, gid, key), daemon=True).start()
    return y.astype(np.float32), sr, took
