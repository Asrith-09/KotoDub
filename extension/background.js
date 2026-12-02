// Service worker: coordinates the popup, the offscreen document (audio + AI),
// the English voice (chrome.tts) and the subtitle overlay in the video tab.

import { DEFAULT_SETTINGS } from './settings.js';

const OFFSCREEN_URL = 'offscreen.html';


let settings = { ...DEFAULT_SETTINGS };
let activeTabId = null;

// ---------- small state helpers (survive service worker restarts) ----------
async function loadState() {
  const s = await chrome.storage.local.get('settings');
  settings = { ...DEFAULT_SETTINGS, ...(s.settings || {}) };
  const sess = await chrome.storage.session.get('activeTabId');
  activeTabId = sess.activeTabId ?? null;
}
const ready = loadState();

async function setStatus(text, phase) {
  await chrome.storage.session.set({ status: { text, phase, at: Date.now() } });
}

async function addLine(ja, en, character) {
  const { lines = [] } = await chrome.storage.session.get('lines');
  lines.push({ ja, en, character, at: Date.now() });
  await chrome.storage.session.set({ lines: lines.slice(-20) });
}

// ---------- offscreen document ----------
async function hasOffscreen() {
  const contexts = await chrome.runtime.getContexts({ contextTypes: ['OFFSCREEN_DOCUMENT'] });
  return contexts.length > 0;
}

async function ensureOffscreen() {
  if (await hasOffscreen()) return;
  await chrome.offscreen.createDocument({
    url: OFFSCREEN_URL,
    reasons: ['USER_MEDIA', 'AUDIO_PLAYBACK'],
    justification: 'Capture the video tab audio, recognise Japanese speech, and keep playing the original audio.',
  });
}

async function closeOffscreen() {
  if (await hasOffscreen()) await chrome.offscreen.closeDocument();
}

function toOffscreen(msg) {
  return chrome.runtime.sendMessage({ target: 'offscreen', ...msg }).catch(() => {});
}

// ---------- English voice ----------
const speechQueue = [];
let speaking = false;

function speak(text) {
  speechQueue.push(text);
  // Stay live: if we fall behind, drop the oldest lines instead of lagging further.
  if (speechQueue.length > 2) speechQueue.splice(0, speechQueue.length - 2);
  pump();
}

function pump() {
  if (speaking || speechQueue.length === 0) return;
  const text = speechQueue.shift();
  speaking = true;
  const backlog = speechQueue.length;
  const rate = Math.min(1.8, settings.rate + backlog * 0.2);
  const opts = {
    lang: 'en-US',
    rate,
    onEvent: (e) => {
      if (e.type === 'start') toOffscreen({ type: 'duck', on: true });
      if (['end', 'interrupted', 'cancelled', 'error'].includes(e.type)) {
        speaking = false;
        if (speechQueue.length === 0) toOffscreen({ type: 'duck', on: false });
        pump();
      }
    },
  };
  if (settings.voice) opts.voiceName = settings.voice;
  chrome.tts.speak(text, opts, () => {
    if (chrome.runtime.lastError) {
      speaking = false;
      pump();
    }
  });
}

function stopSpeech() {
  speechQueue.length = 0;
  speaking = false;
  chrome.tts.stop();
}

// ---------- subtitles in the video tab ----------
async function injectSubtitles(tabId) {
  try {
    await chrome.scripting.executeScript({ target: { tabId, allFrames: true }, files: ['subtitles.js'] });
  } catch (e) {
    // Some frames (other sites' iframes) may refuse; the main frame is enough.
    try {
      await chrome.scripting.executeScript({ target: { tabId }, files: ['subtitles.js'] });
    } catch (_) { /* subtitles just won't show */ }
  }
}

function showSubtitle(text) {
  if (activeTabId == null) return;
  chrome.tabs.sendMessage(activeTabId, { type: 'dub-subtitle', text, show: settings.subtitles }).catch(() => {});
}

// ---------- start / stop ----------
async function start({ tabId, streamId, settings: newSettings }) {
  await ready;
  if (activeTabId != null) await stop();
  settings = { ...DEFAULT_SETTINGS, ...newSettings };
  activeTabId = tabId;
  await chrome.storage.session.set({ activeTabId, lines: [] });
  await setStatus('Starting…', 'loading');
  await injectSubtitles(tabId);
  await ensureOffscreen();
  await toOffscreen({ type: 'start', streamId, settings });
}

async function stop() {
  stopSpeech();
  if (activeTabId != null) {
    chrome.tabs.sendMessage(activeTabId, { type: 'dub-subtitle', text: '', show: false }).catch(() => {});
  }
  await toOffscreen({ type: 'stop' });
  await closeOffscreen();
  activeTabId = null;
  await chrome.storage.session.set({ activeTabId: null });
  await setStatus('Stopped', 'idle');
}

// ---------- messages ----------
chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg.target !== 'background') return;
  (async () => {
    await ready;
    switch (msg.type) {
      case 'start':
        await start(msg);
        break;
      case 'stop':
        await stop();
        break;
      case 'settings':
        settings = { ...settings, ...msg.settings };
        await toOffscreen({ type: 'settings', settings });
        if (!settings.subtitles) showSubtitle('');
        break;
      case 'status':
        await setStatus(msg.text, msg.phase);
        break;
      case 'line':
        await addLine(msg.ja, msg.en, msg.character);
        if (msg.speakFallback) speak(msg.en);
        showSubtitle(msg.en);
        break;
      case 'ended':
        await stop();
        break;
      case 'engine':
        sendResponse(await engineRequest(msg.method, msg.path, msg.body));
        return;
      case 'fetch-text':
        try {
          const r = await fetch(msg.url);
          sendResponse({ ok: r.ok, text: r.ok ? await r.text() : null });
        } catch (e) { sendResponse({ ok: false, error: String(e) }); }
        return;
    }
    sendResponse({ ok: true });
  })().catch((e) => {
    setStatus('Error: ' + (e?.message || e), 'error');
    sendResponse({ ok: false, error: String(e?.message || e) });
  });
  return true;
});

chrome.tabs.onRemoved.addListener(async (tabId) => {
  await ready;
  if (tabId === activeTabId) stop();
});

// ---------- local Dub Engine (Python, runs on the NVIDIA GPU) ----------
const ENGINE = 'http://127.0.0.1:8765';

function toBase64(buf) {
  const bytes = new Uint8Array(buf);
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

async function engineRequest(method, path, body) {
  try {
    const r = await fetch(ENGINE + path, {
      method,
      headers: body ? { 'Content-Type': 'application/json' } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    });
    if (!r.ok) return { ok: false, status: r.status };
    const type = r.headers.get('content-type') || '';
    if (type.startsWith('audio/')) {
      const headers = {};
      r.headers.forEach((v, k) => { if (k.startsWith('x-')) headers[k] = v; });
      return { ok: true, audio: toBase64(await r.arrayBuffer()), headers };
    }
    return { ok: true, data: await r.json() };
  } catch (e) {
    return { ok: false, error: String(e) };
  }
}

// ---------- live AI voice removal relay ----------
// The page sends stereo PCM chunks (base64 int16) over a port; we forward them to the Dub Engine's
// WebSocket and send the cleaned chunks back. (The Crunchyroll page's CSP could block a direct socket.)
const b64ToBytes = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
function bytesToB64(u8) {
  let s = '';
  for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
  return btoa(s);
}

chrome.runtime.onConnect.addListener((port) => {
  if (port.name !== 'separate') return;
  let ws = null;
  let open = false;
  const queue = [];
  try {
    ws = new WebSocket('ws://127.0.0.1:8765/ws/separate');
  } catch (e) {
    port.postMessage({ type: 'error', error: String(e) });
    return;
  }
  ws.binaryType = 'arraybuffer';
  ws.onmessage = (e) => {
    if (typeof e.data === 'string') {
      open = true;
      port.postMessage({ type: 'ready', info: JSON.parse(e.data) });
      while (queue.length) ws.send(queue.shift());
      return;
    }
    const dv = new DataView(e.data);
    const seq = dv.getUint32(0, true), frames = dv.getUint32(8, true);
    port.postMessage({ type: 'chunk', seq, frames, data: bytesToB64(new Uint8Array(e.data, 16)) });
  };
  ws.onerror = () => port.postMessage({ type: 'error', error: 'engine socket error' });
  ws.onclose = () => { try { port.postMessage({ type: 'closed' }); } catch (_) {} };
  port.onMessage.addListener((m) => {
    if (m.type !== 'chunk') return;
    const body = b64ToBytes(m.data);
    const buf = new Uint8Array(16 + body.length);
    const dv = new DataView(buf.buffer);
    dv.setUint32(0, m.seq, true); dv.setUint32(4, m.sr, true); dv.setUint32(8, m.frames, true); dv.setUint32(12, (m.flags || (m.scout ? 2 : 0)) | (m.reset ? 1 : 0), true);
    buf.set(body, 16);
    if (open && ws.readyState === 1) ws.send(buf);
    else if (queue.length < 4) queue.push(buf);
  });
  port.onDisconnect.addListener(() => { try { ws.close(); } catch (_) {} });
});

// ---------- look-ahead mode: a hidden "scout" tab plays the same episode ~60 s ahead ----------
// The scout streams its audio to the Dub Engine, which cleans it ahead of time (zero background delay)
// and measures the original performance. The scout never plays sound and never starts a dub itself.
let scout = { tabId: null, mainTabId: null, url: null, failed: null };
const scoutLoaded = chrome.storage.local.get('scout').then((s) => { if (s.scout) scout = s.scout; });
const saveScout = () => chrome.storage.local.set({ scout });   // local: survives the extension's self-reload

let capture = null;
async function nextCapture() {
  if (!capture) return;
  const item = capture.queue.shift();
  if (!item) {
    chrome.tabs.sendMessage(capture.mainTabId, { type: 'compare-done', t0: capture.t0, dur: capture.dur }).catch(() => {});
    capture = null;
    return;
  }
  capture.step++;
  const url = item.url + '#animedub-capture=' + item.lang + '-' + Math.round(capture.t0) + '-' + Math.round(capture.dur);
  // in front (focused) so Chrome treats it as visible and keeps the video playing
  const win = await chrome.windows.create({ url, type: 'popup', width: 640, height: 400, focused: true });
  capture.windowId = win.id;
  chrome.tabs.sendMessage(capture.mainTabId, { type: 'compare-progress', lang: item.lang, step: capture.step, steps: capture.steps, left: capture.dur + 15 }).catch(() => {});
}

async function closeScout(reason) {
  const id = scout.tabId;
  scout.tabId = null;
  if (reason) scout.failed = reason;
  await saveScout();
  if (scout.windowId != null) { try { await chrome.windows.remove(scout.windowId); } catch (_) {} scout.windowId = null; await saveScout(); }
  else if (id != null) { try { await chrome.tabs.remove(id); } catch (_) {} }
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (msg.target !== 'scout') return;
  (async () => {
    await scoutLoaded;   // the worker may have just restarted: restore the scout state first
    const tabId = sender.tab && sender.tab.id;
    if (msg.type === 'open') {
      // always start a fresh helper: a reused one may have reloaded hidden behind the main window
      await closeScout();
      // A small *visible* window: Chrome does not start video in a tab that has never been shown.
      // (default window position: a window placed partly off-screen counts as hidden and the player won't load)
      let left, top;
      const url = msg.url + '#animedub-scout=' + tabId + '-' + Math.round(msg.t || 0);
      // opened in front so the player loads (it does not load in a page Chrome considers hidden),
      // then the user's window is brought back to the front
      const win = await chrome.windows.create({ url, type: 'popup', width: 520, height: 340, focused: true });
      setTimeout(() => { chrome.windows.update(sender.tab.windowId, { focused: true }).catch(() => {}); }, 6000);
      const t = win.tabs[0];
      try { await chrome.tabs.update(t.id, { autoDiscardable: false }); } catch (_) {}
      scout = { tabId: t.id, windowId: win.id, mainTabId: tabId, url: msg.url, failed: null, startAt: msg.t || 0 };
      await saveScout();
      engineRequest('POST', '/debug/status', { role: 'background', mode: 'scout-created', scoutTab: t.id, mainTab: tabId, url: msg.url.slice(0, 80) });
      sendResponse({ ok: true, tabId: t.id });
    } else if (msg.type === 'role') {
      const isScoutTab = tabId != null && tabId === scout.tabId;
      engineRequest('POST', '/debug/status', { role: 'background', mode: 'role-query', fromTab: tabId, scoutTab: scout.tabId, mainTab: scout.mainTabId, answer: isScoutTab, url: (sender.tab && sender.tab.url || '').slice(0, 80) });
      sendResponse({ scout: isScoutTab, startAt: scout.startAt || 0 });
    } else if (msg.type === 'position') {          // main -> scout, every second
      if (scout.tabId != null && tabId === scout.mainTabId) {
        chrome.tabs.sendMessage(scout.tabId, { type: 'scout-follow', t: msg.t, playing: msg.playing, rate: msg.rate }).catch(() => {});
      }
      sendResponse({ ok: true, scout: scout.tabId != null, failed: scout.failed });
    } else if (msg.type === 'failed') {            // scout -> background (e.g. stream limit)
      if (tabId !== scout.tabId) {                 // a leftover helper from before a reload: just close it
        try { await chrome.tabs.remove(tabId); } catch (_) {}
      } else await closeScout(msg.reason || 'scout failed');
      sendResponse({ ok: true });
    } else if (msg.type === 'focus-me') {          // helper whose player hasn't loaded: show it for a moment
      try {
        await chrome.windows.update(sender.tab.windowId, { focused: true });
        setTimeout(() => { if (scout.mainTabId != null) chrome.tabs.get(scout.mainTabId).then((t) => chrome.windows.update(t.windowId, { focused: true })).catch(() => {}); }, 6000);
      } catch (_) {}
      sendResponse({ ok: true });
    } else if (msg.type === 'stalled') {           // helper stopped getting video (Chrome starves a hidden window)
      // Only in muted test/comparison runs is it OK to bring the helper to the front for a moment;
      // while the user watches, never steal focus (the main tab falls back to live mode by itself).
      let flashed = false;
      try {
        const m = scout.mainTabId != null ? await chrome.tabs.get(scout.mainTabId) : null;
        if (m && m.mutedInfo && m.mutedInfo.muted && tabId === scout.tabId) {
          await chrome.windows.update(sender.tab.windowId, { focused: true });
          setTimeout(() => chrome.windows.update(m.windowId, { focused: true }).catch(() => {}), 4000);
          flashed = true;
        }
      } catch (_) {}
      engineRequest('POST', '/debug/status', { role: 'background', mode: 'scout-stalled', flashed });
      sendResponse({ ok: true, flashed });
    } else if (msg.type === 'stale') {             // a helper window the extension no longer knows about
      if (tabId !== scout.tabId) { try { await chrome.tabs.remove(tabId); } catch (_) {} }
      sendResponse({ ok: true });
    } else if (msg.type === 'capture') {          // main -> background: record a scene in each language
      capture = { queue: msg.urls.slice(), t0: msg.t0, dur: msg.dur, mainTabId: tabId, windowId: null, step: 0, steps: msg.urls.length };
      await nextCapture();
      sendResponse({ ok: true });
    } else if (msg.type === 'capture-progress') { // recording window -> main tab
      if (capture) chrome.tabs.sendMessage(capture.mainTabId, { type: 'compare-progress', ...msg, step: capture.step, steps: capture.steps }).catch(() => {});
      sendResponse({ ok: true });
    } else if (msg.type === 'capture-done') {     // recording window -> background
      if (capture && capture.windowId != null) { try { await chrome.windows.remove(capture.windowId); } catch (_) {} capture.windowId = null; }
      if (capture && msg.actualT0 != null && Math.abs(msg.actualT0 - capture.t0) > 3) capture.t0 = msg.actualT0;  // record the same stretch next
      await nextCapture();
      sendResponse({ ok: true });
    } else if (msg.type === 'mute-me') {          // automatic comparison tab: nothing needs to be heard
      try { await chrome.tabs.update(tabId, { muted: true, active: true }); } catch (_) {}
      // a background tab that was never shown does not start video: bring it to the front (it is muted)
      try { await chrome.windows.update(sender.tab.windowId, { focused: true }); } catch (_) {}
      // close any other leftover tab opened with the comparison marker, so only one player runs
      const others = await chrome.tabs.query({ url: 'https://www.crunchyroll.com/*' });
      for (const t of others) if (t.id !== tabId && /animedub-compare=/.test(t.url || '')) { try { await chrome.tabs.remove(t.id); } catch (_) {} }
      sendResponse({ ok: true });
    } else if (msg.type === 'close-me') {
      try { await chrome.tabs.remove(tabId); } catch (_) {}
      sendResponse({ ok: true });
    } else if (msg.type === 'close') {
      if (tabId === scout.mainTabId) await closeScout();
      sendResponse({ ok: true });
    } else sendResponse({ ok: false });
  })();
  return true;
});

chrome.tabs.onRemoved.addListener((tabId) => {
  if (tabId === scout.mainTabId) closeScout();
  if (tabId === scout.tabId) { scout.tabId = null; saveScout(); }
});
chrome.tabs.onUpdated.addListener((tabId, info) => {
  if (tabId === scout.mainTabId && info.url && scout.url && !info.url.startsWith(scout.url.split('#')[0].split('?')[0])) closeScout();
});

// ---------- self-update: reload the extension when its files change (no trip to chrome://extensions) ----------
let buildStamp = null, lastBuildCheck = 0;
async function checkBuild() {
  if (Date.now() - lastBuildCheck < 4000) return;
  lastBuildCheck = Date.now();
  try {
    const r = await fetch(ENGINE + '/ext/build');
    if (!r.ok) return;
    const { stamp } = await r.json();
    if (!stamp) return;
    // remember the stamp across service-worker restarts (the worker sleeps when idle and forgets variables)
    if (buildStamp === null) {
      const st = await chrome.storage.local.get('buildStamp');
      buildStamp = st.buildStamp || stamp;
      if (!st.buildStamp) { await chrome.storage.local.set({ buildStamp: stamp }); return; }
    }
    if (stamp !== buildStamp) {
      await chrome.storage.local.set({ buildStamp: stamp });
      const tabs = await chrome.tabs.query({ url: 'https://www.crunchyroll.com/*' });
      for (const t of tabs) chrome.tabs.sendMessage(t.id, { type: 'ext-updated' }).catch(() => {});
      setTimeout(() => chrome.runtime.reload(), 500);
    }
  } catch (_) { /* engine not running */ }
}
setInterval(checkBuild, 5000);
checkBuild();
chrome.runtime.onMessage.addListener(() => { checkBuild(); });   // any activity also triggers a check

// ---------- prepare-ahead queue: when nothing plays, briefly open the next queued episode page (unfocused, register
// only: the page hands its subtitles to the engine and starts the best-quality preparation, then closes itself) ----------
let lastQueueTick = 0;
async function prepQueueTick() {
  if (Date.now() - lastQueueTick < 55000) return;
  lastQueueTick = Date.now();
  try {
    const { prepWin } = await chrome.storage.session.get('prepWin');
    if (prepWin && Date.now() - prepWin.t > 120000) {          // the page did not close itself: close it now
      try { await chrome.windows.remove(prepWin.id); } catch (_) {}
      await chrome.storage.session.remove('prepWin');
    } else if (prepWin) return;
    await scoutLoaded;
    if (scout.tabId != null) {                                 // a dub is running (unless that helper tab is gone)
      const alive = await chrome.tabs.get(scout.tabId).then(() => true).catch(() => false);
      if (alive) return;
      scout = { tabId: null, mainTabId: null, url: null, failed: null };
      await saveScout();
    }
    const r = await engineRequest('GET', '/prepare/queue/next-register');
    engineRequest('POST', '/debug/status', { role: 'background', mode: 'queue-tick', url: r && r.url ? r.url.slice(0, 90) : null });
    if (!r || !r.url) return;
    // Chrome only starts the player in a page it has shown, so the small window comes to the front for ~8 s,
    // then the window you were using gets the focus back (this happens once per episode, never while a dub plays)
    const before = await chrome.windows.getLastFocused().catch(() => null);
    const win = await chrome.windows.create({ url: r.url, focused: true, type: 'popup', width: 480, height: 320 });
    await chrome.storage.session.set({ prepWin: { id: win.id, t: Date.now() } });
    await new Promise((res) => setTimeout(res, 8000));
    if (before && before.id !== win.id) chrome.windows.update(before.id, { focused: true }).catch(() => {});
  } catch (e) {
    engineRequest('POST', '/debug/status', { role: 'background', mode: 'queue-error', error: String(e).slice(0, 120) });
  }
}
try {
  if (chrome.alarms) {
    chrome.alarms.create('prep-queue', { periodInMinutes: 1 });
    chrome.alarms.onAlarm.addListener((a) => { if (a.name === 'prep-queue') { lastQueueTick = 0; prepQueueTick(); } });
  }
} catch (_) {}
setInterval(prepQueueTick, 60000);
chrome.runtime.onMessage.addListener((m) => { if (m && m.target === 'ping') prepQueueTick(); });

// ---------- best-quality preparation step 1: record the episode's music and effects in a small muted window ----------
chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg.target !== 'background' || msg.type !== 'prepare-full') return;
  (async () => {
    try {
      const before = await chrome.windows.getLastFocused().catch(() => null);
      const url = msg.url.split('#')[0] + `#animedub-capture=ja-0-${Math.round(msg.duration || 1500)}-prep`;
      const win = await chrome.windows.create({ url, focused: true, type: 'popup', width: 480, height: 320 });
      await new Promise((res) => setTimeout(res, 8000));
      if (before && before.id !== win.id) chrome.windows.update(before.id, { focused: true }).catch(() => {});
      sendResponse({ ok: true });
    } catch (e) { sendResponse({ ok: false, error: String(e) }); }
  })();
  return true;
});

// ---------- best-quality preparation without the background track: read the subtitles in a small window, then prepare ----------
chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg.target !== 'background' || msg.type !== 'prepare-register') return;
  (async () => {
    try {
      const before = await chrome.windows.getLastFocused().catch(() => null);
      const win = await chrome.windows.create({ url: msg.url.split('#')[0] + '#animedub-register=prepare-9', focused: true, type: 'popup', width: 480, height: 320 });
      await new Promise((res) => setTimeout(res, 8000));
      if (before && before.id !== win.id) chrome.windows.update(before.id, { focused: true }).catch(() => {});
      sendResponse({ ok: true });
    } catch (e) { sendResponse({ ok: false, error: String(e) }); }
  })();
  return true;
});
