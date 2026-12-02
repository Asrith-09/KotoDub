// Offscreen engine. Everything heavy happens here, on the user's own computer:
//  1. capture the tab's audio and keep playing it (turned down while English speaks)
//  2. cut it into spoken phrases
//  3. Whisper (worker.js) turns each phrase into Japanese text or English text
//  4. Chrome's on-device translator turns Japanese text into English (when available)
//  5. guess the character type from pitch/loudness and pick a matching voice
//  6. Kokoro (tts-worker.js) speaks the English line with a natural voice
import { CHARACTER_VOICES, estimatePitch, rmsDb, pickCharacter } from './voices.js';

let ctx = null;
let stream = null;
let origGain = null;
let dubGain = null;
let captureNode = null;
let asrWorker = null;
let ttsWorker = null;
let translator = null;
let settings = {};
let running = false;
let ollamaNote = '';

const SR = 16000;              // Whisper wants 16 kHz mono
const FRAME = 480;             // 30 ms analysis frames
const MIN_PHRASE = 1.0 * SR;   // don't send tiny scraps
const MAX_PHRASE = 6.0 * SR;   // force a cut so we stay close to live
const END_SILENCE_MS = 450;    // pause length that ends a phrase

function send(msg) {
  return chrome.runtime.sendMessage({ target: 'background', ...msg }).catch(() => {});
}

chrome.runtime.onMessage.addListener((msg) => {
  if (msg.target !== 'offscreen') return;
  if (msg.type === 'start') start(msg.streamId, msg.settings).catch((e) => fail(e));
  if (msg.type === 'stop') stop();
  if (msg.type === 'duck') { fallbackSpeaking = msg.on; applyVolume(); }
  if (msg.type === 'settings') { settings = { ...settings, ...msg.settings }; applyVolume(); }
});

function fail(e) {
  console.error(e);
  send({ type: 'status', text: 'Error: ' + (e?.message || e), phase: 'error' });
}

// ---------------- status ----------------
const load = { asr: 0, tts: 0, asrReady: false, ttsReady: false, ttsFailed: false, device: '' };

function reportStatus() {
  if (!load.asrReady || !(load.ttsReady || load.ttsFailed)) {
    const pct = Math.round((load.asr + load.tts) / 2);
    send({ type: 'status', phase: 'loading', text: `Downloading the AI models… ${pct}% (first time only, a few minutes)` });
    return;
  }
  const parts = [load.device === 'webgpu' ? 'graphics card' : 'CPU only (slower)'];
  parts.push((translator ? translator.name : 'Whisper translation') + ollamaNote);
  parts.push(load.ttsFailed ? 'basic voice (natural voice failed to load)' : 'natural voices');
  send({ type: 'status', phase: 'running', text: `Listening… (${parts.join(', ')})` });
}

// ---------------- volume / ducking ----------------
let fallbackSpeaking = false;

function applyVolume() {
  if (!origGain || !ctx) return;
  const speaking = fallbackSpeaking || playing;
  const v = speaking ? settings.duckVolume : settings.originalVolume;
  origGain.gain.setTargetAtTime(v, ctx.currentTime, 0.08);
}

// ---------------- start / stop ----------------
async function start(streamId, s) {
  settings = s;
  running = true;

  // Capture the tab audio and keep it audible (capturing mutes the tab otherwise).
  stream = await navigator.mediaDevices.getUserMedia({
    audio: { mandatory: { chromeMediaSource: 'tab', chromeMediaSourceId: streamId } },
    video: false,
  });
  stream.getAudioTracks()[0].addEventListener('ended', () => send({ type: 'ended' }));
  ctx = new AudioContext();
  const src = ctx.createMediaStreamSource(stream);
  origGain = ctx.createGain();
  src.connect(origGain).connect(ctx.destination);
  dubGain = ctx.createGain();
  dubGain.gain.value = 1.0;
  dubGain.connect(ctx.destination);
  applyVolume();

  // Translation: your local Ollama LLM first, then Chrome's on-device translator,
  // then Whisper's own translation as a last resort.
  translator = null;
  ollamaNote = '';
  if (settings.engine === 'ollama') {
    translator = await makeOllamaTranslator(settings.ollamaModel || 'qwen2.5:3b');
  }
  if (!translator && settings.engine !== 'whisper' && 'Translator' in self) {
    try {
      const avail = await Translator.availability({ sourceLanguage: 'ja', targetLanguage: 'en' });
      if (avail === 'available') {
        const t = await Translator.create({ sourceLanguage: 'ja', targetLanguage: 'en' });
        translator = { name: 'Chrome translator', translate: (ja) => t.translate(ja), destroy: () => t.destroy() };
      }
    } catch (e) { console.warn('Translator unavailable', e); }
  }

  reportStatus();
  asrWorker = new Worker('worker.js', { type: 'module' });
  asrWorker.onmessage = onAsrMessage;
  asrWorker.onerror = (e) => fail(e.message || 'speech model error');
  asrWorker.postMessage({ type: 'load', quality: settings.quality });

  ttsWorker = new Worker('tts-worker.js', { type: 'module' });
  ttsWorker.onmessage = onTtsMessage;
  ttsWorker.onerror = (e) => { console.error(e); load.ttsFailed = true; reportStatus(); };
  ttsWorker.postMessage({ type: 'load' });

  // Start listening right away; phrases queue until the models are ready.
  await ctx.audioWorklet.addModule('capture-worklet.js');
  captureNode = new AudioWorkletNode(ctx, 'capture', { numberOfInputs: 1, numberOfOutputs: 0 });
  src.connect(captureNode);
  const resample = makeResampler(ctx.sampleRate);
  captureNode.port.onmessage = (e) => { if (running) feed(resample(e.data)); };
}

function stop() {
  running = false;
  try { captureNode?.port.close(); } catch (_) {}
  try { stream?.getTracks().forEach((t) => t.stop()); } catch (_) {}
  try { ctx?.close(); } catch (_) {}
  try { asrWorker?.terminate(); } catch (_) {}
  try { ttsWorker?.terminate(); } catch (_) {}
  try { translator?.destroy?.(); } catch (_) {}
  ctx = stream = origGain = dubGain = captureNode = asrWorker = ttsWorker = translator = null;
  pending.length = 0;
  speakQueue.length = 0;
  playQueue.length = 0;
  busy = ttsBusy = playing = false;
}

// ---------------- resampling to 16 kHz ----------------
function makeResampler(inRate) {
  const ratio = inRate / SR;
  let t = 0;
  return (x) => {
    const out = new Float32Array(Math.ceil(x.length / ratio) + 1);
    let n = 0;
    while (t + ratio <= x.length) {
      const s = Math.max(0, Math.floor(t));
      const e = Math.max(s + 1, Math.floor(t + ratio));
      let sum = 0;
      for (let i = s; i < e; i++) sum += x[i];
      out[n++] = sum / (e - s);
      t += ratio;
    }
    t -= x.length;
    return out.subarray(0, n);
  };
}

// ---------------- phrase detection ----------------
let carry = new Float32Array(0);
let chunks = [];
let phraseLen = 0;
let hadSpeech = false;
let silenceMs = 0;
let noiseFloor = 0.01;

function feed(samples) {
  const data = new Float32Array(carry.length + samples.length);
  data.set(carry);
  data.set(samples, carry.length);
  let off = 0;
  for (; off + FRAME <= data.length; off += FRAME) frame(data.subarray(off, off + FRAME));
  carry = data.slice(off);
}

function frame(f) {
  let sum = 0;
  for (let i = 0; i < f.length; i++) sum += f[i] * f[i];
  const rms = Math.sqrt(sum / f.length);
  // Track the background level (music etc.) slowly; speech stands out above it.
  noiseFloor = rms < noiseFloor ? noiseFloor * 0.9 + rms * 0.1 : noiseFloor * 0.998 + rms * 0.002;
  const isSpeech = rms > Math.max(0.008, noiseFloor * 2.2);

  chunks.push(f.slice());
  phraseLen += f.length;
  if (isSpeech) { hadSpeech = true; silenceMs = 0; } else { silenceMs += 30; }

  if (!hadSpeech) {
    while (phraseLen > 0.3 * SR) phraseLen -= chunks.shift().length; // keep a short lead-in
    return;
  }
  if ((silenceMs >= END_SILENCE_MS && phraseLen >= MIN_PHRASE) || phraseLen >= MAX_PHRASE) {
    emit();
  } else if (silenceMs >= 1500) {
    chunks = []; phraseLen = 0; hadSpeech = false; silenceMs = 0; // a blip, not a phrase
  }
}

function emit() {
  const audio = new Float32Array(phraseLen);
  let o = 0;
  for (const c of chunks) { audio.set(c, o); o += c.length; }
  chunks = []; phraseLen = 0; hadSpeech = false; silenceMs = 0;
  enqueuePhrase(audio);
}

// ---------------- speech recognition queue ----------------
const pending = [];
const phraseInfo = new Map(); // id -> { character }
let busy = false;
let nextId = 1;
let avgLoudness = null;
let lastCharacter = 'woman';

function characterFor(audio) {
  const db = rmsDb(audio);
  if (avgLoudness == null) avgLoudness = db;
  const loudness = db - avgLoudness;
  avgLoudness = avgLoudness * 0.85 + db * 0.15;
  lastCharacter = pickCharacter(estimatePitch(audio), loudness, lastCharacter);
  return lastCharacter;
}

function enqueuePhrase(audio) {
  pending.push({ id: nextId++, audio, character: characterFor(audio) });
  // Stay live: if the computer can't keep up, skip the oldest phrases.
  if (pending.length > 2) pending.splice(0, pending.length - 2);
  pumpAsr();
}

function pumpAsr() {
  if (!load.asrReady || busy || !pending.length || !asrWorker) return;
  busy = true;
  const p = pending.shift();
  phraseInfo.set(p.id, { character: p.character });
  asrWorker.postMessage({ type: 'run', id: p.id, audio: p.audio, task: translator ? 'transcribe' : 'translate' }, [p.audio.buffer]);
}

async function onAsrMessage(e) {
  const m = e.data;
  if (m.type === 'progress') {
    if (m.total) { load.asr = Math.min(100, (m.loaded / m.total) * 100); reportStatus(); }
  } else if (m.type === 'ready') {
    load.asrReady = true; load.asr = 100; load.device = m.device;
    reportStatus();
    pumpAsr();
  } else if (m.type === 'result') {
    busy = false;
    pumpAsr();
    const info = phraseInfo.get(m.id) || { character: lastCharacter };
    phraseInfo.delete(m.id);
    await handleText(m.text, m.task, info.character);
  } else if (m.type === 'error') {
    busy = false;
    if (!load.asrReady) fail(m.message); else console.warn('recognition error', m.message);
    pumpAsr();
  }
}

// Whisper sometimes "hears" these during music or silence.
const HALLUCINATIONS = [
  /ご視聴/, /チャンネル登録/, /字幕/,
  /thank(s| you) for watching/i, /subscribe/i, /subtitles? by/i, /amara\.org/i,
  /^\s*(\[|\().*(\]|\))\s*$/, /^[\s♪〜~.。、,!！?？…]*$/,
];
const isJunk = (t) => !t || HALLUCINATIONS.some((r) => r.test(t));

async function handleText(text, task, character) {
  if (!running || isJunk(text)) return;
  let ja = '', en = text;
  if (task === 'transcribe') {
    ja = text;
    try { en = await translator.translate(ja); } catch (e) { console.warn(e); return; }
    rememberLine(ja, en);
  }
  en = en.trim();
  if (!en || isJunk(en)) return;

  const useKokoro = load.ttsReady && !load.ttsFailed;
  send({ type: 'line', ja, en, character, speakFallback: !useKokoro });
  if (useKokoro) speak(en, character);
}

// ---------------- natural voice (Kokoro) ----------------
const speakQueue = [];
const playQueue = [];
let ttsBusy = false;
let playing = false;

function voiceFor(character) {
  if (settings.voiceMode === 'single' && settings.kokoroVoice) {
    return { voice: settings.kokoroVoice, speed: 1.0 };
  }
  return CHARACTER_VOICES[character] || CHARACTER_VOICES.woman;
}

function speak(text, character) {
  const v = voiceFor(character);
  speakQueue.push({ text, voice: v.voice, speed: v.speed * (settings.rate || 1) });
  if (speakQueue.length > 2) speakQueue.splice(0, speakQueue.length - 2);
  pumpTts();
}

function pumpTts() {
  if (ttsBusy || !speakQueue.length || !ttsWorker) return;
  ttsBusy = true;
  const item = speakQueue.shift();
  // Speed up a little when lines are piling up, so we don't drift behind the video.
  const backlog = speakQueue.length + playQueue.length;
  ttsWorker.postMessage({ type: 'speak', id: nextId++, text: item.text, voice: item.voice, speed: Math.min(1.6, item.speed + backlog * 0.1) });
}

function onTtsMessage(e) {
  const m = e.data;
  if (m.type === 'progress') {
    if (m.total) { load.tts = Math.min(100, (m.loaded / m.total) * 100); reportStatus(); }
  } else if (m.type === 'ready') {
    load.ttsReady = true; load.tts = 100;
    reportStatus();
  } else if (m.type === 'audio') {
    ttsBusy = false;
    playQueue.push(m);
    if (playQueue.length > 2) playQueue.splice(0, playQueue.length - 2);
    playNext();
    pumpTts();
  } else if (m.type === 'error') {
    ttsBusy = false;
    if (!load.ttsReady) { load.ttsFailed = true; load.tts = 100; console.error(m.message); reportStatus(); }
    pumpTts();
  }
}

function playNext() {
  if (playing || !playQueue.length || !ctx) return;
  const m = playQueue.shift();
  const buf = ctx.createBuffer(1, m.samples.length, m.rate);
  buf.copyToChannel(m.samples, 0);
  const node = ctx.createBufferSource();
  node.buffer = buf;
  node.connect(dubGain);
  playing = true;
  applyVolume();
  node.onended = () => {
    playing = false;
    if (!playQueue.length) applyVolume();
    playNext();
  };
  node.start();
}

// ---------------- local LLM translation (Ollama) ----------------
const OLLAMA = 'http://localhost:11434';
const recent = []; // last few lines, so the LLM knows the conversation

function rememberLine(ja, en) {
  recent.push({ ja, en });
  if (recent.length > 4) recent.shift();
}

async function makeOllamaTranslator(model) {
  try {
    const tags = await fetch(`${OLLAMA}/api/tags`);
    if (tags.status === 403) {
      ollamaNote = ' (Ollama blocked the extension: set OLLAMA_ORIGINS, see README)';
      return null;
    }
    const { models = [] } = await tags.json();
    const have = models.some((m) => m.name === model || m.name === model + ':latest' || m.model === model);
    if (!have) {
      ollamaNote = ` (Ollama model "${model}" not found: run  ollama pull ${model})`;
      return null;
    }
  } catch (e) {
    ollamaNote = ' (Ollama is not running)';
    return null;
  }

  const system =
    'You translate Japanese anime dialogue into natural, casual spoken English for a dub. ' +
    'Keep it short enough to say in the same time. Keep names and honorific feel (e.g. "-san" may be dropped). ' +
    'The Japanese comes from speech recognition and may have small errors; guess the intended meaning. ' +
    'Reply with ONLY the English line, no quotes, no notes.';

  async function translate(ja) {
    const context = recent.map((l) => `JA: ${l.ja}\nEN: ${l.en}`).join('\n');
    const user = (context ? `Previous lines:\n${context}\n\n` : '') + `Translate this line:\nJA: ${ja}\nEN:`;
    const res = await fetch(`${OLLAMA}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model,
        stream: false,
        think: false,
        keep_alive: '30m',
        options: { temperature: 0.2, num_predict: 100 },
        messages: [{ role: 'system', content: system }, { role: 'user', content: user }],
      }),
    });
    if (!res.ok) throw new Error('Ollama ' + res.status);
    const data = await res.json();
    let out = (data.message?.content || '').replace(/<think>[\s\S]*?<\/think>/g, '').trim();
    out = out.split('\n')[0].replace(/^EN:\s*/i, '').replace(/^["“]|["”]$/g, '').trim();
    return out;
  }

  // Warm up so the model is loaded on the graphics card before the first line.
  try { await translate('こんにちは'); } catch (e) { ollamaNote = ' (Ollama error: ' + e.message + ')'; return null; }
  return { name: `Ollama ${model}`, translate };
}
