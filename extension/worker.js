// AI worker: runs OpenAI's Whisper speech model locally (in the browser, via
// transformers.js). Japanese audio in, Japanese text or English text out.
import { pipeline, env } from './lib/transformers.min.js';

env.allowLocalModels = false;
// Extension pages can't import code from blob: URLs, so load the runtime files
// straight from the extension package.
env.useWasmCache = false;
env.backends.onnx.wasm.wasmPaths = {
  mjs: new URL('./lib/ort-wasm-simd-threaded.asyncify.mjs', import.meta.url).href,
  wasm: new URL('./lib/ort-wasm-simd-threaded.asyncify.wasm', import.meta.url).href,
};

const MODELS = {
  fast: 'onnx-community/whisper-base',
  better: 'onnx-community/whisper-small',
};

let asr = null;

async function pickDevice() {
  try {
    if (navigator.gpu) {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) return { device: 'webgpu', fp16: adapter.features.has('shader-f16') };
    }
  } catch (_) { /* fall through */ }
  return { device: 'wasm', fp16: false };
}

async function load(quality) {
  const { device, fp16 } = await pickDevice();
  // Without a GPU the bigger model is too slow to keep up, so use the fast one.
  const q = device === 'wasm' ? 'fast' : quality;
  const model = MODELS[q] || MODELS.better;
  const dtype = device === 'webgpu'
    ? { encoder_model: fp16 ? 'fp16' : 'fp32', decoder_model_merged: 'q4' }
    : { encoder_model: 'q8', decoder_model_merged: 'q8' };

  const files = {};
  asr = await pipeline('automatic-speech-recognition', model, {
    device,
    dtype,
    progress_callback: (p) => {
      if (p.status === 'progress' && p.file) {
        files[p.file] = { loaded: p.loaded || 0, total: p.total || 0 };
        let loaded = 0, total = 0;
        for (const f of Object.values(files)) { loaded += f.loaded; total += f.total; }
        self.postMessage({ type: 'progress', loaded, total });
      }
    },
  });
  // Warm up so the first real sentence isn't slow.
  await asr(new Float32Array(16000), { language: 'japanese', task: 'transcribe', max_new_tokens: 8 });
  self.postMessage({ type: 'ready', device, model, downgraded: q !== quality });
}

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'load') {
      await load(m.quality);
    } else if (m.type === 'run') {
      const t0 = performance.now();
      const out = await asr(m.audio, {
        language: 'japanese',
        task: m.task, // 'transcribe' (Japanese text) or 'translate' (English text)
        max_new_tokens: 96,
        no_repeat_ngram_size: 4,
      });
      self.postMessage({ type: 'result', id: m.id, task: m.task, text: (out.text || '').trim(), ms: performance.now() - t0 });
    }
  } catch (err) {
    self.postMessage({ type: 'error', id: m.id, message: String(err?.message || err) });
  }
};
