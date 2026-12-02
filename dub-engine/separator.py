"""Live AI voice removal for the dub engine (Demucs htdemucs, MIT licence).

The extension streams the episode's stereo audio in short chunks; for each chunk we return the
"no vocals" part (music + sound effects). Each chunk is separated together with the past few
seconds of audio (the model needs context), and consecutive chunks are crossfaded over 20 ms.
Everything stays in memory; nothing is written to disk.

Wire format (binary WebSocket frames, little-endian):
  header: uint32 seq, uint32 sample_rate, uint32 frames, uint32 flags (1 = reset/seek)
  body:   int16 interleaved stereo PCM, `frames` frames
The reply uses the same header (flags = 0) and carries exactly `frames` frames of output.
Output for a chunk is delayed by FADE (20 ms) relative to its input, so the client adds that to its delay.
"""
import struct
import threading
import time

import numpy as np
import torch

MODEL_SR = 44100
CONTEXT_S = 4.0
FADE_S = 0.05        # crossfade between consecutive chunks
OUT_DELAY_S = 0.2    # each output sample gets this much real audio after it (no guessing at the edge)
SCALE_TAU_S = 20.0   # input level normaliser adapts over ~20 s
SHIFTS = 2           # look-ahead only: 2 shifted passes averaged (measured: background change -24.2 dB vs -22.4, 2x time)
HEADER = struct.Struct("<IIII")

_model = None
_model_lock = threading.Lock()
_run_lock = threading.Lock()   # one separation at a time
stats = {"chunks": 0, "mean_ms": 0.0, "max_ms": 0.0, "last_error": None}


def model():
    global _model
    with _model_lock:
        if _model is None:
            from demucs.pretrained import get_model
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            _model = get_model("htdemucs").to(dev).eval()
        return _model


def _resample(x, sr_from, sr_to):
    if sr_from == sr_to:
        return x
    import julius
    return julius.resample_frac(x, sr_from, sr_to)


class Stream:
    """Per-connection state: past context and the previous chunk's crossfade tail."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.history = None   # float32 tensor (2, n) at the client sample rate
        self.tail = None      # numpy (2, fade) from the previous output
        self.sr = None
        self.scale = None     # slow-moving level used to normalise the model input (no per-chunk jumps)

    def process(self, pcm16, sr, frames, reset=False, want_vocals=False):
        t0 = time.time()
        if reset or sr != self.sr:
            self.reset()
            self.sr = sr
        x = torch.from_numpy(pcm16.reshape(-1, 2).T.astype(np.float32) / 32768.0)
        ctx = int(CONTEXT_S * sr)
        fade = int(FADE_S * sr)
        D = int(OUT_DELAY_S * sr)                # output is this much behind the input (edge context)
        win = x if self.history is None else torch.cat([self.history, x], dim=1)
        self.history = win[:, -ctx:]
        # one steady scale instead of each chunk's own mean/std: avoids level jumps between chunks
        std_c = float(x.std()) if x.numel() else 0.0
        if std_c > 1e-4:
            a = min(1.0, (frames / sr) / SCALE_TAU_S)
            self.scale = std_c if self.scale is None else self.scale * (1 - a) + std_c * a
        scale = max(self.scale or 0.05, 1e-3)
        m = model()
        dev = next(m.parameters()).device
        with _run_lock, torch.inference_mode():
            w = _resample(win.to(dev), sr, MODEL_SR)
            from demucs.apply import apply_model
            long = w.shape[-1] > 7.5 * MODEL_SR   # htdemucs segment is 7.8 s; longer windows need splitting
            src = apply_model(m, (w / scale)[None], device=dev, split=long, overlap=0.25,
                              shifts=SHIFTS if want_vocals else 0, progress=False)[0]
            src = src * scale
            vi = m.sources.index("vocals")
            nv = src.sum(0) - src[vi]
            voc = _resample(src[vi].mean(0, keepdim=True), MODEL_SR, 16000)[0] if want_vocals else None
            vfull = _resample(src[vi], MODEL_SR, sr).cpu().numpy() if want_vocals else None   # full-quality vocals
            nv = _resample(nv, MODEL_SR, sr)
        nv = nv.cpu().numpy()
        if want_vocals and torch.cuda.is_available():
            del src
            torch.cuda.empty_cache()   # the big look-ahead pieces leave cached GPU memory behind; give it back
        n = win.shape[1]
        nv = nv[:, :n] if nv.shape[1] >= n else np.pad(nv, ((0, 0), (0, n - nv.shape[1])))
        # output covers [chunk_start - D, chunk_end - D): every output sample had D of real audio after it
        a0, a1 = n - frames - D, n - D
        out = nv[:, max(0, a0):a1]
        if out.shape[1] < frames:
            out = np.pad(out, ((0, 0), (frames - out.shape[1], 0)))
        out = out.copy()
        if self.tail is not None and fade and self.tail.shape[1] == fade:
            r = np.linspace(0, 1, fade, dtype=np.float32)
            r = np.sin(r * np.pi / 2) ** 2          # equal-power-ish crossfade
            out[:, :fade] = self.tail * (1 - r) + out[:, :fade] * r
        self.tail = nv[:, a1:a1 + fade].copy() if fade and a1 + fade <= n else None
        ms = (time.time() - t0) * 1000
        # loudness of input, cleaned output and the removed voices for this chunk (dBFS)
        inp = x.numpy()[:, :frames]
        db = lambda q: float(20 * np.log10(np.sqrt(np.mean(q ** 2)) + 1e-9))
        k = min(stats["chunks"] + 1, 20)
        for name, val in (("in_db", db(inp)), ("out_db", db(out))):
            stats[name] = stats.get(name, val) + (val - stats.get(name, val)) / k
        stats["chunks"] += 1
        stats["mean_ms"] += (ms - stats["mean_ms"]) / min(stats["chunks"], 50)
        stats["max_ms"] = max(stats["max_ms"] * 0.98, ms)
        y = np.clip(out.T.reshape(-1) * 32767.0, -32768, 32767).astype(np.int16)
        if want_vocals:
            v = voc.cpu().numpy()
            n16 = int(round(n * 16000 / sr)); f16 = int(round(frames * 16000 / sr)); d16 = int(round(D * 16000 / sr))
            v = v[:n16] if len(v) >= n16 else np.pad(v, (0, n16 - len(v)))
            vocals = v[max(0, n16 - f16 - d16): n16 - d16]
            if len(vocals) < f16:
                vocals = np.pad(vocals, (f16 - len(vocals), 0))
            vf = vfull[:, :n] if vfull.shape[1] >= n else np.pad(vfull, ((0, 0), (0, n - vfull.shape[1])))
            vf = vf[:, max(0, a0):a1]
            if vf.shape[1] < frames:
                vf = np.pad(vf, ((0, 0), (frames - vf.shape[1], 0)))
            vf16 = np.clip(vf.T.reshape(-1) * 32767.0, -32768, 32767).astype(np.int16)
            return y, ms, vocals.astype(np.float32), vf16
        return y, ms
