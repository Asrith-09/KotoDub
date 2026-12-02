// AI voice removal, audio side (runs in the AudioWorklet thread).
// Input: the video's stereo audio. It is cut into fixed chunks and posted to the page, which sends
// them to the Dub Engine. Cleaned chunks come back and are played at (capture time + delay).
// Output: cleaned stereo audio, or silence where a chunk is missing (the page then falls back).
class SepProcessor extends AudioWorkletProcessor {
  constructor(opts) {
    super();
    const o = opts.processorOptions || {};
    this.C = o.chunkFrames;          // frames per chunk
    this.D = o.delayFrames;          // playback delay in frames
    this.capL = new Float32Array(this.C);
    this.capR = new Float32Array(this.C);
    this.capN = 0;
    this.frame = 0;                  // input frame counter (chunks start at multiples of C)
    this.chunks = new Map();         // chunk start frame -> {L, R}
    this.okBlocks = 0;
    this.healthy = false;
    this.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'chunk') this.chunks.set(m.start, { L: m.L, R: m.R });
      else if (m.type === 'flush') { this.chunks.clear(); this.okBlocks = 0; }
      else if (m.type === 'delay') this.D = m.delayFrames;
    };
  }

  process(inputs, outputs) {
    const inp = inputs[0], out = outputs[0];
    const n = out[0].length;
    const inL = inp && inp[0], inR = inp && (inp[1] || inp[0]);
    let have = true;
    for (let i = 0; i < n; i++) {
      // capture
      this.capL[this.capN] = inL ? inL[i] : 0;
      this.capR[this.capN] = inR ? inR[i] : 0;
      if (++this.capN === this.C) {
        const start = this.frame + i + 1 - this.C;
        let ss = 0;
        for (let k = 0; k < this.C; k++) ss += this.capL[k] * this.capL[k] + this.capR[k] * this.capR[k];
        const rms = Math.sqrt(ss / (2 * this.C));
        const chans = inp ? inp.length : 0;
        this.port.postMessage({ type: 'capture', start, rms, chans, L: this.capL, R: this.capR }, [this.capL.buffer, this.capR.buffer]);
        this.capL = new Float32Array(this.C);
        this.capR = new Float32Array(this.C);
        this.capN = 0;
      }
      // playback of cleaned audio, delayed by D
      const f = this.frame + i - this.D;
      const cs = Math.floor(f / this.C) * this.C;
      const c = f >= 0 ? this.chunks.get(cs) : null;
      if (c) {
        out[0][i] = c.L[f - cs];
        if (out[1]) out[1][i] = c.R[f - cs];
      } else {
        out[0][i] = 0;
        if (out[1]) out[1][i] = 0;
        have = false;
      }
    }
    this.frame += n;
    // forget chunks that have been played
    for (const k of this.chunks.keys()) if (k + this.C < this.frame - this.D - this.C) this.chunks.delete(k);
    // health: cleaned audio present for the last ~20 blocks (about 50 ms)
    this.okBlocks = have ? this.okBlocks + 1 : 0;
    const healthy = this.okBlocks > 20;
    if (healthy !== this.healthy) {
      this.healthy = healthy;
      this.port.postMessage({ type: 'health', healthy });
    }
    return true;
  }
}
registerProcessor('sep-processor', SepProcessor);
