// Collects tab audio (mixed to mono) and hands it to the main thread in blocks.
class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buf = new Float32Array(4096);
    this.n = 0;
  }
  process(inputs) {
    const input = inputs[0];
    if (input && input.length) {
      const L = input[0];
      const R = input[1] || input[0];
      for (let i = 0; i < L.length; i++) {
        this.buf[this.n++] = (L[i] + R[i]) * 0.5;
        if (this.n === this.buf.length) {
          this.port.postMessage(this.buf.slice());
          this.n = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor('capture', CaptureProcessor);
