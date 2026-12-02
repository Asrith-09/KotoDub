"""Three-way comparison: official English dub vs our dub, both measured against the Japanese original.

The extension's helper window plays the same scene once with Japanese audio and once with the official
English audio and streams both to the engine (memory only). For every subtitle line in the scene we
measure the official English line, our English clip and the Japanese line, then summarise per character.
"""
import io
import re
import numpy as np
import soundfile as sf

import scout as _scout


def syllables(text):
    words = re.findall(r"[a-zA-Z']+", text.lower())
    n = 0
    for w in words:
        n += max(1, len(re.findall(r"[aeiouy]+", w)) - (1 if w.endswith("e") and len(w) > 2 else 0))
    return n


def _db(x):
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-9)) if len(x) else -120.0


def _clip_features(wav_bytes, ve):
    y, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    import librosa
    y16 = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
    pad = np.zeros(8000, np.float32)
    f = _scout.line_features(np.concatenate([pad, y16, pad]), 0.5, len(y16) / 16000, ve)
    return f, _db(y16[np.abs(y16) > 0.01]) if np.any(np.abs(y16) > 0.01) else -120.0


def version_offset(ja, en):
    """Seconds to add to Japanese times to find the same moment in the English version. Music and
    effects are shared, so cross-correlate the two no-vocals tracks' loudness envelopes (10 ms steps)."""
    with ja.lock, en.lock:
        if not ja.segs or not en.segs:
            return 0.0, 0.0
        a0, a1 = ja.segs[0].t0, ja.segs[-1].t1
        b0, b1 = en.segs[0].t0, en.segs[-1].t1
    lo, hi = max(a0, b0 - 30), min(a1, b1 + 30)
    if hi - lo < 10:
        return 0.0, 0.0

    def env(store, s, e):
        pcm, sr = store.no_vocals(s, e - s)
        if pcm is None:
            # tolerate gaps: build from whatever is there
            with store.lock:
                sr = store.segs[0].sr
            pcm = np.zeros((int((e - s) * sr), 2), np.int16)
            for sg in store.segs:
                i0 = max(0, int((sg.t0 - s) * sr)); j0 = max(0, int((s - sg.t0) * sr))
                k = min(len(sg.nv) - j0, len(pcm) - i0)
                if k > 0:
                    pcm[i0:i0 + k] = sg.nv[j0:j0 + k]
        x = pcm.astype(np.float32).mean(1) / 32768.0
        hop = sr // 100
        n = len(x) // hop
        return np.log10(np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, 1)) + 1e-4)

    ea, eb = env(ja, a0, a1), env(en, b0, b1)
    ea, eb = ea - ea.mean(), eb - eb.mean()
    best, lag = -1e9, 0
    for d in range(-3000, 3001, 2):           # +-30 s in 10 ms steps
        # align: ja time t  <->  en time t + d/100
        i0 = max(0, int((b0 - a0) * 100) + d) if False else None
        sa = int(round((a0 - b0) * 100)) - d  # index offset of ja inside en
        if sa >= 0:
            m = min(len(ea), len(eb) - sa)
            if m < 500: continue
            c = float(np.dot(ea[:m], eb[sa:sa + m]) / m)
        else:
            m = min(len(ea) + sa, len(eb))
            if m < 500: continue
            c = float(np.dot(ea[-sa:-sa + m], eb[:m]) / m)
        if c > best:
            best, lag = c, d
    conf = best / (np.std(ea) * np.std(eb) + 1e-9)
    return lag / 100.0, round(float(conf), 2)


def report(ep, t0, dur, ve):
    ja, en = ep.compare.get("ja"), ep.compare.get("en")
    if ja is None or en is None:
        return {"error": "the scene has not been recorded in both languages yet"}
    off, conf = version_offset(ja, en)
    rows = []
    for l in ep.lines:
        if not (t0 <= l["start"] < t0 + dur):
            continue
        a, b = l["start"] - 0.5, l["end"] + 0.8
        vj, ve_ = ja.vocals(a, b), en.vocals(a + off, b + off)
        if vj is None or ve_ is None:
            continue
        fj = _scout.line_features(vj, 0.5, l["end"] - l["start"], ve) or {}
        fe = _scout.line_features(ve_, 0.5, l["end"] - l["start"], ve) or {}
        nv, sr = en.no_vocals(max(0.0, a + off), b - max(0.0, a))
        bg_db = _db(nv.astype(np.float32) / 32768.0) if nv is not None else None
        ann = ep.ann.get(l["i"], {})
        spk = l.get("name") or ann.get("speaker") or "?"
        row = {"i": l["i"], "speaker": spk, "text": l["text"][:60], "ja": fj, "en": fe, "en_bg_db": bg_db}
        if l["i"] in ep.audio:
            fo, odb = _clip_features(ep.audio[l["i"]][0], ve)
            row["ours"] = fo or {}
            row["ours_offset"] = ep.offset.get(l["i"], 0.0)
            row["ours_db"] = odb
        rows.append(row)
    if not rows:
        return {"error": "no subtitle lines with audio in that scene"}

    def agg(key, sub, fn=np.median):
        v = [r[key][sub] for r in rows if r.get(key) and r[key].get(sub) not in (None, 0)]
        return float(fn(v)) if v else None

    def speech(r, k):
        f = r.get(k) or {}
        return (f.get("speech_end", 0) - f.get("speech_start", 0)) if f else 0

    out = {"lines": len(rows), "lines_with_our_clip": sum(1 for r in rows if "ours" in r),
           "english_version_offset_s": off, "offset_confidence": conf,
           "recorded": {k: [round(v.segs[0].t0, 1), round(v.segs[-1].t1, 1)] for k, v in ep.compare.items() if v.segs}}
    # timing vs the Japanese speech
    for who in ("en", "ours"):
        offs, durs, rates, pauses = [], [], [], []
        for r in rows:
            fj, fw = r.get("ja") or {}, r.get(who) or {}
            if not fj or not fw:
                continue
            start_w = fw.get("speech_start", 0) + (r.get("ours_offset", 0) if who == "ours" else 0)
            offs.append(start_w - fj.get("speech_start", 0))
            dj, dw = speech(r, "ja"), speech(r, who)
            if dj > 0.3 and dw > 0.3:
                durs.append(dw / dj)
                rates.append(syllables(r["text"]) / dw)
            if fw.get("pause_len"):
                pauses.append(fw["pause_len"])
        out[who] = {"start_offset_ms_median": round(1000 * float(np.median(offs)), 0) if offs else None,
                    "start_offset_ms_spread": round(1000 * float(np.std(offs)), 0) if offs else None,
                    "duration_vs_japanese": round(float(np.median(durs)), 2) if durs else None,
                    "syllables_per_s": round(float(np.median(rates)), 2) if rates else None,
                    "pauses_over_300ms": len(pauses),
                    "pitch_hz_median": round(agg(who, "pitch_hz"), 0) if agg(who, "pitch_hz") else None,
                    "pitch_range_st": round(agg(who, "pitch_range_st"), 1) if agg(who, "pitch_range_st") else None}
    # loudness: dialogue vs background
    en_d = [r["en"]["loud_db"] - r["en_bg_db"] for r in rows if r.get("en") and r.get("en_bg_db") is not None]
    ou_d = [r["ours_db"] - 4.4 - r["en_bg_db"] for r in rows if "ours_db" in r and r.get("en_bg_db") is not None]
    # (our background plays at 60% = -4.4 dB and is ducked 3 dB under lines; ours_db is the clip level)
    out["en"]["dialogue_over_background_db"] = round(float(np.median(en_d)), 1) if en_d else None
    out["ours"]["dialogue_over_background_db"] = round(float(np.median(ou_d)) + 3.0, 1) if ou_d else None
    out["en"]["dialogue_level_spread_db"] = round(float(np.std([r["en"]["loud_db"] for r in rows if r.get("en")])), 1)
    out["ours"]["dialogue_level_spread_db"] = round(float(np.std([r["ours_db"] for r in rows if "ours_db" in r])), 1) if ou_d else None
    # per character
    chars = {}
    for r in rows:
        c = chars.setdefault(r["speaker"], {"en_p": [], "ou_p": [], "en_r": [], "ou_r": [], "en_e": [], "ou_e": [], "n": 0})
        c["n"] += 1
        for who, pk, rk, ek in (("en", "en_p", "en_r", "en_e"), ("ours", "ou_p", "ou_r", "ou_e")):
            f = r.get(who) or {}
            if f.get("pitch_hz"): c[pk].append(f["pitch_hz"])
            if f.get("pitch_range_st"): c[rk].append(f["pitch_range_st"])
            if f.get("emb") is not None: c[ek].append(f["emb"])
    per = {}
    for name, c in chars.items():
        per[name] = {"lines": c["n"],
                     "official_pitch_hz": round(float(np.median(c["en_p"]))) if c["en_p"] else None,
                     "our_pitch_hz": round(float(np.median(c["ou_p"]))) if c["ou_p"] else None,
                     "official_range_st": round(float(np.median(c["en_r"])), 1) if c["en_r"] else None,
                     "our_range_st": round(float(np.median(c["ou_r"])), 1) if c["ou_r"] else None}
    out["characters"] = per

    def distinct(key):
        cents = [np.mean(c[key], 0) for c in chars.values() if len(c[key]) >= 1]
        cents = [x / (np.linalg.norm(x) + 1e-9) for x in cents]
        sims = [float(cents[i] @ cents[j]) for i in range(len(cents)) for j in range(i + 1, len(cents))]
        return round(float(np.mean(sims)), 3) if sims else None
    out["en"]["voice_similarity_between_characters"] = distinct("en_e")
    out["ours"]["voice_similarity_between_characters"] = distinct("ou_e")
    # five biggest gaps (ours vs official), each as a plain sentence
    gaps = []
    e, o = out["en"], out["ours"]

    def gap(name, a_, b_, unit, scale=1.0):
        if a_ is not None and b_ is not None:
            gaps.append((abs(a_ - b_) * scale, f"{name}: official {a_}{unit}, ours {b_}{unit}"))
    gap("start offset vs Japanese (median)", e["start_offset_ms_median"], o["start_offset_ms_median"], " ms", 1 / 100)
    gap("line length vs Japanese", e["duration_vs_japanese"], o["duration_vs_japanese"], "x", 10)
    gap("speech rate", e["syllables_per_s"], o["syllables_per_s"], " syl/s", 2)
    gap("pitch range (expressiveness)", e["pitch_range_st"], o["pitch_range_st"], " semitones", 1)
    gap("dialogue above background", e["dialogue_over_background_db"], o["dialogue_over_background_db"], " dB", 0.5)
    gap("dialogue level spread", e["dialogue_level_spread_db"], o["dialogue_level_spread_db"], " dB", 0.5)
    gap("voice similarity between characters", e["voice_similarity_between_characters"],
        o["voice_similarity_between_characters"], "", 30)
    gap("pauses over 300 ms", e["pauses_over_300ms"], o["pauses_over_300ms"], "", 0.5)
    out["biggest_gaps"] = [g[1] for g in sorted(gaps, reverse=True)[:5]]
    return out
