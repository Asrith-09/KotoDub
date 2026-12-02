"""Look-ahead mode: audio from the hidden "scout" tab, which plays the episode ~60 s ahead.

The scout streams the episode's stereo audio with its exact video time. The engine separates it
(Demucs) into a no-vocals track (played in the main tab with zero delay) and a vocals track (used only
for measurements: when each line is really spoken, pitch, loudness and a voice fingerprint).
Everything stays in memory, in a sliding window; nothing is written to disk. The Japanese actors'
voices are never cloned: English timbre still comes only from the open-licence pool.
"""
import threading
import numpy as np

KEEP_BEHIND = 30.0     # seconds kept behind the main position
KEEP_AHEAD = 150.0     # and ahead of it


class Segment:
    __slots__ = ("t0", "sr", "nv", "voc", "vf")

    def __init__(self, t0, sr, nv, voc, vf=None):
        self.t0, self.sr, self.nv, self.voc = t0, sr, nv, voc   # nv: int16 (n, 2); voc: float32 16 kHz mono
        self.vf = vf                                           # full-quality vocals int16 (n, 2), for kept reactions

    @property
    def t1(self):
        return self.t0 + len(self.nv) / self.sr


class ScoutStore:
    def __init__(self):
        self.lock = threading.Lock()
        self.segs = []          # sorted by t0
        self.last_t = None
        self.updated = 0.0

    def reset(self):
        with self.lock:
            self.segs = []
            self.last_t = None

    def add(self, t0, sr, nv_int16, voc16k, main_pos, keep_all=False, vf_int16=None):
        import time
        seg = Segment(t0, sr, nv_int16.reshape(-1, 2), voc16k, vf_int16.reshape(-1, 2) if vf_int16 is not None else None)
        with self.lock:
            # replace anything overlapping this time range (re-seek / re-send)
            self.segs = [s for s in self.segs if s.t1 <= seg.t0 + 0.01 or s.t0 >= seg.t1 - 0.01]
            self.segs.append(seg)
            self.segs.sort(key=lambda s: s.t0)
            if not keep_all:
                lo, hi = main_pos - KEEP_BEHIND, main_pos + KEEP_AHEAD
                self.segs = [s for s in self.segs if s.t1 >= lo and s.t0 <= hi]
            self.last_t = seg.t1
            self.updated = time.time()

    def covered(self, a, b, tol=0.06):
        """True if [a, b] is fully covered by stored audio."""
        with self.lock:
            t = a
            for s in self.segs:
                if s.t0 > t + tol:
                    if s.t0 > b:
                        break
                    return False
                if s.t1 > t:
                    t = s.t1
                if t >= b:
                    return True
            return t >= b - tol

    def ahead(self, pos):
        """Seconds of contiguous audio available after pos."""
        with self.lock:
            t = pos
            for s in self.segs:
                if s.t1 <= t:
                    continue
                if s.t0 > t + 0.06:
                    break
                t = s.t1
            return max(0.0, t - pos)

    def no_vocals(self, a, dur):
        """int16 stereo no-vocals for [a, a + dur) at the stored rate, or None if not fully covered."""
        if not self.covered(a, a + dur):
            return None, None
        with self.lock:
            sr = self.segs[0].sr if self.segs else 48000
            n = int(round(dur * sr))
            out = np.zeros((n, 2), np.int16)
            for s in self.segs:
                if s.t1 <= a or s.t0 >= a + dur:
                    continue
                src0 = max(0, int(round((a - s.t0) * sr)))
                dst0 = max(0, int(round((s.t0 - a) * sr)))
                k = min(len(s.nv) - src0, n - dst0)
                if k > 0:
                    out[dst0:dst0 + k] = s.nv[src0:src0 + k]
            return out, sr

    def vocals_full(self, a, dur):
        """int16 stereo full-quality vocals for [a, a + dur), zeros where not stored."""
        with self.lock:
            sr = self.segs[0].sr if self.segs else 48000
            n = int(round(dur * sr))
            out = np.zeros((n, 2), np.int16)
            for s in self.segs:
                if s.vf is None or s.t1 <= a or s.t0 >= a + dur:
                    continue
                src0 = max(0, int(round((a - s.t0) * sr)))
                dst0 = max(0, int(round((s.t0 - a) * sr)))
                k = min(len(s.vf) - src0, n - dst0)
                if k > 0:
                    out[dst0:dst0 + k] = s.vf[src0:src0 + k]
            return out, sr

    def vocals(self, a, b):
        """float32 16 kHz mono vocals for [a, b), or None."""
        if not self.covered(a, b):
            return None
        with self.lock:
            n = int(round((b - a) * 16000))
            out = np.zeros(n, np.float32)
            for s in self.segs:
                if s.t1 <= a or s.t0 >= b:
                    continue
                src0 = max(0, int(round((a - s.t0) * 16000)))
                dst0 = max(0, int(round((s.t0 - a) * 16000)))
                k = min(len(s.voc) - src0, n - dst0)
                if k > 0:
                    out[dst0:dst0 + k] = s.voc[src0:src0 + k]
            return out


def line_features(voc, pad_before, sub_dur, ve=None):
    """Measurements of the original Japanese performance of one line.
    voc: 16 kHz vocals from (start - pad_before) to (end + pad). Returns a dict or None if no speech."""
    import librosa
    sr = 16000
    fr = int(0.02 * sr)
    if len(voc) < fr * 5:
        return None
    rms = np.sqrt(np.convolve(voc ** 2, np.ones(fr) / fr, mode="same"))[::fr]
    db = 20 * np.log10(rms + 1e-9)
    peak = np.percentile(db, 95)
    thr = max(-50.0, peak - 25.0)
    voiced = db > thr
    if peak < -50 or voiced.sum() < 3:
        return None
    idx = np.where(voiced)[0]
    # ignore isolated blips: first/last runs of at least 3 frames (60 ms)
    runs = np.split(idx, np.where(np.diff(idx) > 2)[0] + 1)
    runs = [r for r in runs if len(r) >= 3] or runs
    # a run already going at the window start that ends near the subtitle start is the previous
    # line's tail, not this line: skip it
    pad_fr = int(pad_before / 0.02)
    if len(runs) > 1 and runs[0][0] <= 1 and runs[0][-1] < pad_fr + 10:
        runs = runs[1:]
    # the speech must overlap the subtitle itself
    end_fr = pad_fr + int(sub_dur / 0.02)
    runs = [r for r in runs if r[-1] >= pad_fr - 5 and r[0] <= end_fr] or runs
    s_fr, e_fr = runs[0][0], runs[-1][-1] + 1
    # the clearest pause inside the spoken part (>= 300 ms), as (seconds from speech start, length)
    pause_at, pause_len = None, 0.0
    for r0, r1 in zip(runs[:-1], runs[1:]):
        gap = (r1[0] - r0[-1] - 1) * 0.02
        if gap >= 0.3 and gap > pause_len:
            pause_at, pause_len = (r0[-1] + 1 - s_fr) * 0.02, gap
    start = s_fr * 0.02 - pad_before
    end = e_fr * 0.02 - pad_before
    seg = voc[s_fr * fr: e_fr * fr]
    f0 = librosa.yin(seg, fmin=70, fmax=600, sr=sr, frame_length=1024) if len(seg) > 1200 else np.array([])
    # yin returns a value for every frame; keep frames that are loud enough
    if len(f0):
        fdb = 20 * np.log10(np.sqrt(np.convolve(seg ** 2, np.ones(256) / 256, mode="same"))[::256][:len(f0)] + 1e-9)
        f0 = f0[: len(fdb)][fdb > thr]
    pitch = float(np.median(f0)) if len(f0) >= 5 else 0.0
    prange = float(12 * np.log2(np.percentile(f0, 90) / max(1.0, np.percentile(f0, 10)))) if len(f0) >= 5 else 0.0
    loud = float(np.mean(db[voiced]))
    emb = None
    if ve is not None and len(seg) > sr * 0.6:
        try:
            e = ve.embeds_from_wavs([seg], sample_rate=sr)
            emb = (e.mean(0) / (np.linalg.norm(e.mean(0)) + 1e-9)).astype(np.float32)
        except Exception:
            emb = None
    return {"speech_start": round(start, 3), "speech_end": round(end, 3), "pitch_hz": round(pitch, 1),
            "pitch_range_st": round(prange, 1), "loud_db": round(loud, 1), "emb": emb,
            "pause_at": round(pause_at, 2) if pause_at is not None else None, "pause_len": round(pause_len, 2)}


def gender_age(pitch):
    """Rough voice class from the original actor's median pitch (anime voices run high)."""
    if pitch <= 0:
        return None, 0.0
    if pitch < 150:
        return "male", min(1.0, (165 - pitch) / 40)
    if pitch > 210:
        return "female", min(1.0, (pitch - 195) / 50)
    return None, 0.0
