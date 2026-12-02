"""Natural breaths for prepared lines: lengthen a pause that ALREADY exists in the audio at a comma, dash or sentence
end, by 0.15-0.25 s, at most two per line, and only within the time the line may use (up to the Japanese actor's
measured speech end). Never cuts into a word and never adds a gap where the voice runs straight on.

Measured against a professional dub: their lines have ~6% short pauses inside lines, ours ~0%, and ours end early."""
import re
import numpy as np

PUNCT = re.compile(r"(\.\.\.|…|[,;:—–]|(?<!\.)[.!?](?=\s+\S))")
SENT_END = {".", "!", "?", "...", "…"}


def _syl(t):
    return sum(max(1, len(re.findall(r"[aeiouy]+", w.lower())) - (w.lower().endswith("e") and len(w) > 3))
               for w in re.findall(r"[A-Za-z']+", t))


def add_breaths(y, sr, text, budget, max_gaps=2, min_ext=0.15, max_ext=0.25):
    """Returns (new audio, seconds added, gaps used). budget = seconds the line may grow."""
    if budget < min_ext or not text or len(y) < sr // 2:
        return y, 0.0, 0
    hop = int(sr * 0.01)
    n = len(y) // hop
    if n < 20:
        return y, 0.0, 0
    rms = np.sqrt(np.mean(y[: n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-9
    db = 20 * np.log10(rms / rms.max())
    loud = np.where(db > -35)[0]
    if len(loud) < 10:
        return y, 0.0, 0
    first, last = loud[0], loud[-1]
    total = max(1, _syl(text))
    marks = []
    for m in PUNCT.finditer(text):
        if len(text[m.end():].strip()) < 2:      # punctuation at the very end: that is the line end, not a breath
            continue
        frac = _syl(text[: m.start()]) / total
        marks.append((0 if m.group(0) in SENT_END else 1, first + frac * (last - first), m.group(0)))
    if not marks:
        return y, 0.0, 0
    quiet = db < -30
    cuts = []
    for prio, t_exp, p in sorted(marks):          # sentence ends first, then commas/dashes
        lo, hi = int(max(first + 5, t_exp - 30)), int(min(last - 5, t_exp + 30))   # +-0.3 s around the expected spot
        best = None
        k = lo
        while k < hi:
            if quiet[k]:
                j = k
                while j < last and quiet[j]:
                    j += 1
                if j - k >= 3:                     # an existing pause of 30 ms or more
                    score = (j - k) - 0.05 * abs((k + j) / 2 - t_exp)
                    if best is None or score > best[0]:
                        best = (score, k, j)
                k = j
            k += 1
        if best and all(abs(best[1] - c) > 20 for c in cuts):
            cuts.append((best[1] + best[2]) // 2)
        if len(cuts) >= max_gaps:
            break
    if not cuts:
        return y, 0.0, 0
    per = min(max_ext, budget / len(cuts))
    if per < min_ext:
        cuts = cuts[:1]
        per = min(max_ext, budget)
        if per < min_ext:
            return y, 0.0, 0
    out, prev, added = [], 0, 0.0
    fade = int(sr * 0.005)
    for c in sorted(cuts):
        pos = c * hop
        seg = y[prev:pos].copy()
        if len(seg) > fade:
            seg[-fade:] *= np.linspace(1, 0, fade)
        out.append(seg)
        out.append(np.zeros(int(per * sr), dtype=y.dtype))
        nxt = y[pos:pos + fade].copy()
        prev = pos
        added += per
        if len(nxt) == fade:
            y = y.copy()
            y[pos:pos + fade] *= np.linspace(0, 1, fade)
    out.append(y[prev:])
    return np.concatenate(out).astype(np.float32), added, len(cuts)


def pause_share(y, sr):
    """Share of the line (first to last speech) that is pauses of 100 ms or more."""
    hop = int(sr * 0.01)
    n = len(y) // hop
    if n < 10:
        return 0.0
    rms = np.sqrt(np.mean(y[: n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-9
    db = 20 * np.log10(rms / rms.max())
    loud = np.where(db > -35)[0]
    if len(loud) < 5:
        return 0.0
    q = db[loud[0]:loud[-1] + 1] < -30
    tot, run = 0, 0
    for v in q:
        if v:
            run += 1
        else:
            if run >= 10:
                tot += run
            run = 0
    return tot / max(1, len(q))
