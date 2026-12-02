// Voice worker: Kokoro-82M, a small natural-sounding text-to-speech model,
// running locally on the graphics card (or CPU) via kokoro-js.
import { KokoroTTS, env } from './lib/kokoro/kokoro.web.js';

// Load the runtime files from the extension package, not a CDN.
env.wasmPaths = new URL('./lib/kokoro/', import.meta.url).href;

const MODEL = 'onnx-community/Kokoro-82M-v1.0-ONNX';
let tts = null;

async function load() {
  let device = 'wasm';
  try {
    if (navigator.gpu && (await navigator.gpu.requestAdapter())) device = 'webgpu';
  } catch (_) { /* CPU it is */ }
  const files = {};
  tts = await KokoroTTS.from_pretrained(MODEL, {
    dtype: device === 'webgpu' ? 'fp32' : 'q8',
    device,
    progress_callback: (p) => {
      if (p.status === 'progress' && p.file) {
        files[p.file] = { loaded: p.loaded || 0, total: p.total || 0 };
        let loaded = 0, total = 0;
        for (const f of Object.values(files)) { loaded += f.loaded; total += f.total; }
        self.postMessage({ type: 'progress', loaded, total });
      }
    },
  });
  await tts.generate('Ready.', { voice: 'af_heart' }); // warm up
  self.postMessage({ type: 'ready', device });
}

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'load') {
      await load();
    } else if (m.type === 'speak') {
      const out = await tts.generate(m.text, { voice: m.voice, speed: m.speed });
      const samples = out.audio;
      self.postMessage({ type: 'audio', id: m.id, samples, rate: out.sampling_rate }, [samples.buffer]);
    }
  } catch (err) {
    self.postMessage({ type: 'error', id: m.id, message: String(err?.message || err) });
  }
};
