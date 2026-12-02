"""
Builds a larger voice pool so every character in a show can get its own voice.
Source: VCTK corpus (CSTR, University of Edinburgh), CC BY 4.0, about 110 English
speakers with gender and age. Read through the Hugging Face datasets-server API.

Output: voices/pool/<speaker>.wav (8-12 s reference, 24 kHz) + voices/pool/pool.json
Run once:  python build_pool.py        (re-running skips speakers already built)
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).parent
POOL = ROOT / "voices" / "pool"
API = "https://datasets-server.huggingface.co"
DATASET = "sanchit-gandhi/vctk"
SR = 24000
PER_GENDER = int(sys.argv[1]) if len(sys.argv) > 1 else 24
MIN_SEC, MAX_SEC = 8.0, 12.0


def get(url, tries=10, binary=False):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "anime-dub-voice-pool"})
            with urllib.request.urlopen(req, timeout=90) as r:
                data = r.read()
            return data if binary else json.loads(data)
        except Exception as e:
            if i == tries - 1:
                raise
            wait = 30 * (i + 1) if "429" in str(e) else 2 * (i + 1)
            print(f"  {e}; retry in {wait}s")
            time.sleep(wait)


_scan = {}


def scan_speakers(total=88156, step=700):
    """The search endpoint only covers part of the dataset, so walk it with the rows endpoint instead:
    every `step` rows, read a few rows and note which speaker they belong to."""
    if _scan:
        return _scan
    for off in range(0, total, step):
        q = urllib.parse.urlencode({"dataset": DATASET, "config": "default", "split": "train", "offset": off, "length": 14})
        try:
            rows = [r["row"] for r in get(f"{API}/rows?{q}").get("rows", [])]
        except Exception as e:
            print(f"  offset {off}: {e}")
            continue
        for r in rows:
            _scan.setdefault(r["speaker_id"], []).append(r)
        time.sleep(0.3)
    return _scan


def rows_for(spk, n=12):
    found = _rows_filter(spk, n)
    if found:
        return found
    return scan_speakers().get(spk, [])[:n]


def _rows_filter(spk, n=12):
    q = urllib.parse.urlencode({"dataset": DATASET, "config": "default", "split": "train",
                                "where": f"\"speaker_id\"='{spk}'", "offset": 0, "length": n})
    try:
        return [r["row"] for r in get(f"{API}/filter?{q}").get("rows", [])]
    except Exception as e:
        print(f"  {spk}: {e}")
        return []


def median_pitch(y):
    f0, voiced, _ = librosa.pyin(y[: SR * 8], fmin=60, fmax=500, sr=SR)
    f0 = f0[voiced] if voiced is not None else f0
    f0 = f0[~np.isnan(f0)]
    return float(np.median(f0)) if len(f0) else 0.0


def main():
    POOL.mkdir(parents=True, exist_ok=True)
    meta_path = POOL / "pool.json"
    pool = json.loads(meta_path.read_text()) if meta_path.exists() else {"source": (
        "VCTK corpus (CSTR, University of Edinburgh), CC BY 4.0, https://datashare.ed.ac.uk/handle/10283/3443"),
        "voices": {}}
    count = {"M": 0, "F": 0}
    for v in pool["voices"].values():
        count[v["gender"]] += 1
    for num in range(225, 377):
        if count["M"] >= PER_GENDER and count["F"] >= PER_GENDER:
            break
        spk = f"p{num}"
        if spk in pool["voices"]:
            continue
        rows = rows_for(spk)
        if not rows:
            continue
        g = (rows[0].get("gender") or "").upper()[:1]
        if g not in count or count[g] >= PER_GENDER:
            continue
        parts, total = [], 0.0
        for r in rows:
            a = r.get("audio")
            a = a[0] if isinstance(a, list) and a else a
            if not a or "src" not in a:
                continue
            tmp = POOL / f"_{spk}.tmp"
            tmp.write_bytes(get(a["src"], binary=True))
            y, _ = librosa.load(tmp, sr=SR, mono=True)
            tmp.unlink(missing_ok=True)
            y, _ = librosa.effects.trim(y, top_db=30)
            if len(y) < SR * 0.8:
                continue
            parts += [y, np.zeros(int(SR * 0.25), np.float32)]
            total += len(y) / SR + 0.25
            if total >= MAX_SEC - 1:
                break
            time.sleep(0.2)
        if total < MIN_SEC:
            print(f"  {spk}: only {total:.1f}s, skipped")
            continue
        y = np.concatenate(parts)[: int(SR * MAX_SEC)]
        y = y / (np.max(np.abs(y)) + 1e-6) * 0.9
        sf.write(POOL / f"{spk}.wav", y, SR)
        pitch = median_pitch(y)
        pool["voices"][spk] = {"gender": g, "age": rows[0].get("age"), "accent": rows[0].get("accent"),
                               "pitch_hz": round(pitch, 1), "seconds": round(len(y) / SR, 1)}
        count[g] += 1
        meta_path.write_text(json.dumps(pool, indent=2))
        print(f"{spk} {g} age {rows[0].get('age')} {rows[0].get('accent')}: {pitch:.0f} Hz, {len(y)/SR:.1f}s "
              f"(M {count['M']}/{PER_GENDER}, F {count['F']}/{PER_GENDER})", flush=True)
        time.sleep(0.5)
    print("Pool ready:", count, "->", POOL)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("Pool build failed:", e)
        sys.exit(1)
