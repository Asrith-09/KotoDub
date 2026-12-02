import { DEFAULT_SETTINGS } from './settings.js';
import { ALL_VOICES, CHARACTER_VOICES } from './voices.js';

const $ = (id) => document.getElementById(id);
const toggle = $('toggle');
const statusEl = $('status');
const linesEl = $('lines');
let settings = { ...DEFAULT_SETTINGS };
let running = false;

// ---------- settings form ----------
async function loadSettings() {
  const s = await chrome.storage.local.get('settings');
  settings = { ...DEFAULT_SETTINGS, ...(s.settings || {}) };
  // one-time fix: the voices slider was easy to set the wrong way round
  if (!settings.migratedLookahead) {   // the user chose look-ahead as the default
    if (settings.voiceRemoval === 'ai') settings.voiceRemoval = 'lookahead';
    settings.migratedLookahead = true;
    await chrome.storage.local.set({ settings });
  }
  if (!settings.migratedBg100) {   // the background now keeps the original mix balance at 100%
    if (settings.originalVolume < 1) settings.originalVolume = 1;
    settings.migratedBg100 = true;
    await chrome.storage.local.set({ settings });
  }
  if (!settings.migratedDuck) {
    if (settings.duckVolume > 0.3) settings.duckVolume = 0;
    settings.migratedDuck = true;
    await chrome.storage.local.set({ settings });
  }
  for (const k of ['quality', 'engine', 'rate', 'originalVolume', 'duckVolume', 'voiceOffset']) $(k).value = settings[k];
  if (!settings.migratedSubsOff) {   // the video's own Crunchyroll subtitles are used; our overlay is off by default
    settings.subtitles = false;
    settings.migratedSubsOff = true;
    await chrome.storage.local.set({ settings });
  }
  $('subtitles').checked = !!settings.subtitles;
  $('keepReactions').checked = true;          // always on: laughs, gasps and reactions are kept
  showSliderValues();

  for (const [id, label] of ALL_VOICES) {
    const o = document.createElement('option');
    o.value = id;
    o.textContent = label;
    $('kokoroVoice').appendChild(o);
  }
  for (const k of ['ollamaModel', 'kokoroVoice', 'mode', 'voiceRemoval']) $(k).value = settings[k];
  $('voiceMode').value = 'auto';                 // always on: each character gets a matching voice
  showRows();
}

function showRows() {
  $('ollamaRow').hidden = $('engine').value !== 'ollama';
  $('singleRow').hidden = true;
  // AI mode always removes voices fully; the strength slider only applies to the Filter mode
  $('duckRow').hidden = $('voiceRemoval').value !== 'filter';  // AI and look-ahead always remove voices fully
}

function showSliderValues() {
  $('rateVal').textContent = Number(settings.rate).toFixed(2) + '×';
  $('origVal').textContent = Math.round(settings.originalVolume * 100) + '%';
  $('duckVal').textContent = Math.round(settings.duckVolume * 100) + '%';
  $('bgHint').hidden = !(Number(settings.originalVolume) < 0.2);
  const off = Number(settings.voiceOffset) || 0;
  $('offsetVal').textContent = (off > 0 ? '+' : '') + off.toFixed(2) + ' s' + (off < 0 ? ' (earlier)' : off > 0 ? ' (later)' : '');
}

function readForm() {
  settings = {
    ...settings,
    mode: $('mode').value,
    quality: $('quality').value,
    engine: $('engine').value,
    ollamaModel: $('ollamaModel').value.trim() || DEFAULT_SETTINGS.ollamaModel,
    voiceMode: 'auto',
    kokoroVoice: $('kokoroVoice').value,
    rate: parseFloat($('rate').value),
    originalVolume: parseFloat($('originalVolume').value),
    duckVolume: parseFloat($('duckVolume').value),
    voiceOffset: parseFloat($('voiceOffset').value),
    voiceRemoval: $('voiceRemoval').value,
    subtitles: $('subtitles').checked,
    keepReactions: true,
  };
}

document.querySelectorAll('select, input').forEach((el) => {
  el.addEventListener('input', async () => {
    readForm();
    showSliderValues();
    showRows();
    await chrome.storage.local.set({ settings });
    if (running) {
      chrome.runtime.sendMessage({ target: 'background', type: 'settings', settings });
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (tab) chrome.tabs.sendMessage(tab.id, { type: 'subdub-settings', settings }).catch(() => {});
    }
  });
});

// ---------- status + live lines ----------
function renderStatus(st) {
  if (!st) return;
  statusEl.textContent = st.text;
  statusEl.className = 'status ' + (st.phase || 'idle');
}

function renderLines(lines = []) {
  linesEl.hidden = lines.length === 0;
  linesEl.innerHTML = '';
  for (const l of lines.slice(-5)) {
    const div = document.createElement('div');
    div.className = 'line';
    if (l.ja) {
      const ja = document.createElement('div');
      ja.className = 'ja';
      ja.textContent = l.ja;
      div.appendChild(ja);
    }
    const en = document.createElement('div');
    en.className = 'en';
    const who = CHARACTER_VOICES[l.character]?.label;
    en.textContent = (who ? `[${who}] ` : '') + l.en;
    div.appendChild(en);
    linesEl.appendChild(div);
  }
  linesEl.scrollTop = linesEl.scrollHeight;
}

function setRunning(r) {
  running = r;
  toggle.textContent = r ? 'Stop English dub' : 'Start English dub';
  toggle.classList.toggle('stop', r);
}

async function refresh() {
  const s = await chrome.storage.session.get(['status', 'lines', 'activeTabId']);
  setRunning(s.activeTabId != null);
  renderStatus(s.status);
  renderLines(s.lines);
}

chrome.storage.onChanged.addListener((changes, area) => {
  if (area !== 'session') return;
  if (changes.status) renderStatus(changes.status.newValue);
  if (changes.lines) renderLines(changes.lines.newValue);
  if (changes.activeTabId) setRunning(changes.activeTabId.newValue != null);
});

// ---------- start / stop ----------
async function prepareChromeTranslator() {
  // Chrome's built-in translator needs a one-time download that must start from a click.
  if (settings.engine === 'whisper' || !('Translator' in self)) return; // also the fallback for Ollama
  try {
    const opts = { sourceLanguage: 'ja', targetLanguage: 'en' };
    const avail = await Translator.availability(opts);
    if (avail === 'downloadable' || avail === 'downloading') {
      Translator.create(opts).catch(() => {}); // download continues in the background
    }
  } catch (_) { /* not supported; the speech model translates instead */ }
}

async function engineHealth() {
  const r = await chrome.runtime.sendMessage({ target: 'background', type: 'engine', method: 'GET', path: '/health' });
  return r && r.ok ? r.data : null;
}

async function subtitleMode(tab) {
  // Version 2: Crunchyroll official subtitles + local Dub Engine, perfectly timed.
  if (settings.mode === 'listen') return false;
  const url = tab.url || '';
  if (!/crunchyroll\.com/i.test(url)) return false;
  if (!/\/watch\//.test(url)) throw new Error('Open an episode page on Crunchyroll first, then press Start.');
  const health = await engineHealth();
  if (!health) {
    // On Crunchyroll never fall back silently to the slow listening mode.
    throw new Error('Engine is not running: double-click start-engine in the dub-engine folder, wait a minute, then press Start again.');
  }
  if (health.tts !== 'ready') throw new Error('Dub Engine is still loading the voice model. Try again in a minute.');
  let res;
  try {
    res = await chrome.tabs.sendMessage(tab.id, { type: 'subdub-start', settings });
  } catch (_) {
    throw new Error('Refresh the Crunchyroll page (press F5), press play, then press Start again.');
  }
  if (res && res.official) throw new Error('This episode is playing the official English dub. Switch the player to Japanese audio, then press Start.');
  if (!res || !res.lines) {
    throw new Error('No English subtitles found. In the player, set Audio = Japanese and Subtitles = English, reload the page, then press Start.');
    return false;
  }
  await chrome.storage.session.set({ activeTabId: tab.id, subMode: true });
  renderStatus({ text: `Subtitle dub on: ${res.lines} lines. Voices are prepared about 2 minutes ahead.`, phase: 'running' });
  return true;
}

toggle.addEventListener('click', async () => {
  toggle.disabled = true;
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab) throw new Error('No active tab');
    if (running) {
      const s = await chrome.storage.session.get('subMode');
      if (s.subMode) {
        await chrome.tabs.sendMessage(tab.id, { type: 'subdub-stop' }).catch(() => {});
        await chrome.storage.session.set({ activeTabId: null, subMode: false, status: { text: 'Stopped', phase: 'idle' } });
      } else {
        await chrome.runtime.sendMessage({ target: 'background', type: 'stop' });
      }
    } else {
      readForm();
      if (!(await subtitleMode(tab))) {
        // Version 1 fallback: listen to the tab audio.
        prepareChromeTranslator();
        const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: tab.id });
        const res = await chrome.runtime.sendMessage({ target: 'background', type: 'start', tabId: tab.id, streamId, settings });
        if (res && !res.ok) throw new Error(res.error);
      }
    }
  } catch (e) {
    renderStatus({ text: 'Could not start: ' + (e?.message || e), phase: 'error' });
  } finally {
    toggle.disabled = false;
    refresh();
  }
});

loadSettings();
refresh();

// ---------- Characters: one row per character, a single type choice; unsure ones first ----------
const TYPE_NAMES = [['man', 'Man'], ['woman', 'Woman'], ['boy', 'Boy'], ['girl', 'Girl'], ['child', 'Child'], ['old_man', 'Old man'], ['old_woman', 'Old woman']];
async function loadCast() {
  const box = document.getElementById('castList');
  try {
    const h = await (await fetch('http://127.0.0.1:8765/health')).json();
    if (!h.episode) return;
    const cast = await (await fetch(`http://127.0.0.1:8765/cast/${encodeURIComponent(h.episode)}`)).json();
    if (!cast.length) { box.innerHTML = '<em>No characters yet.</em>'; return; }
    box.textContent = '';
    for (const c of cast.slice(0, 16)) {
      const row = document.createElement('div');
      row.className = 'castrow' + (c.unsure ? ' unsure' : '');
      const name = document.createElement('span');
      name.className = 'castname';
      name.textContent = `${c.unsure ? '? ' : ''}${c.speaker} (${c.lines})${c.manual ? ' ✓' : ''}`;
      if (c.why) name.title = 'Unsure: ' + c.why;
      const t = document.createElement('select');
      for (const [v, label] of TYPE_NAMES) t.add(new Option(label, v, false, c.type === v));
      t.onchange = async () => {
        name.textContent = `${c.speaker} … saving`;
        const r = await (await fetch(`http://127.0.0.1:8765/cast/${encodeURIComponent(h.episode)}`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ speaker: c.speaker, type: t.value }),
        })).json().catch(() => ({}));
        if (r.prepared_lines_revoiced) name.textContent = `${c.speaker}: re-voicing ${r.prepared_lines_revoiced} lines`;
        setTimeout(loadCast, r.prepared_lines_revoiced ? 2500 : 0);
      };
      row.append(name, t);
      box.appendChild(row);
    }
  } catch (_) { /* engine not running */ }
}
document.getElementById('castBox').addEventListener('toggle', (e) => { if (e.target.open) loadCast(); });

// ---------- comparison with the official English dub ----------
document.getElementById('compareBtn').addEventListener('click', async () => {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const r = await chrome.tabs.sendMessage(tab.id, { type: 'compare-start', dur: 180 }).catch((e) => ({ ok: false, error: String(e) }));
  document.getElementById('compareOut').textContent = r && r.ok ? 'Recording... keep the helper windows open.' : (r && r.error) || 'Could not start.';
});
chrome.storage.session.get('compare').then(({ compare }) => {
  if (!compare || compare.error) return;
  const e = compare.en || {}, o = compare.ours || {};
  const row = (name, a, b) => `${name}: official ${a ?? '-'} | ours ${b ?? '-'}`;
  document.getElementById('compareOut').textContent = [
    `Lines compared: ${compare.lines} (with our voice: ${compare.lines_with_our_clip})`,
    row('Start vs Japanese (ms)', e.start_offset_ms_median, o.start_offset_ms_median),
    row('Length vs Japanese', e.duration_vs_japanese, o.duration_vs_japanese),
    row('Syllables per second', e.syllables_per_s, o.syllables_per_s),
    row('Pitch range (semitones)', e.pitch_range_st, o.pitch_range_st),
    row('Voice above background (dB)', e.dialogue_over_background_db, o.dialogue_over_background_db),
    row('Character voice similarity', e.voice_similarity_between_characters, o.voice_similarity_between_characters),
    'Biggest gaps:', ...(compare.biggest_gaps || []).map((g) => ' - ' + g),
  ].join(String.fromCharCode(10));
});

// ---------- best quality: one press prepares the episode; live progress for it and the queue ----------
const E = 'http://127.0.0.1:8765';
const epIdOf = (url) => ((url || '').match(/crunchyroll\.com\/(?:[a-z-]+\/)?watch\/([^/?#]+)/) || [])[1];
const STATE_TEXT = {
  preparing: 'Preparing', paused_watching: 'Paused while you watch', paused_user: 'Paused by you', waiting: 'Waiting',
  ready: 'Ready', failed: 'Failed', not_started: 'Not prepared', stopped: 'Stopped',
};
const STEP_TEXT = { 1: 'Step 1/2', 2: 'Step 2/2' };
const fmtMin = (m) => (m == null ? '' : m >= 60 ? `${Math.floor(m / 60)} h ${m % 60} min left` : `${Math.max(1, m)} min left`);

function trackerRow(title, p, onRetry) {
  const row = document.createElement('div');
  row.className = 'trk ' + p.state;
  const head = document.createElement('div');
  head.className = 'trk-head';
  const t = document.createElement('b'); t.textContent = title;
  const st = document.createElement('span'); st.className = 'trk-state';
  st.textContent = (STATE_TEXT[p.state] || p.state) + (p.state === 'waiting' && p.place ? ` (no. ${p.place} in line)` : '') + (p.state === 'ready' ? ' ✓' : '');
  head.append(t, st);
  row.appendChild(head);
  if (p.state !== 'not_started') {
    const bar = document.createElement('progress'); bar.max = 100; bar.value = p.percent || 0;
    const pct = document.createElement('span'); pct.className = 'trk-pct'; pct.textContent = `${p.percent || 0}%`;
    const line = document.createElement('div'); line.className = 'trk-bar'; line.append(bar, pct);
    row.appendChild(line);
  }
  const info = document.createElement('div'); info.className = 'hint';
  const bits = [];
  if (p.step && p.state !== 'ready') bits.push(STEP_TEXT[p.step]);
  if (p.state !== 'ready' && p.minutes_left != null) bits.push(fmtMin(p.minutes_left));
  info.textContent = bits.join(' · ');
  row.appendChild(info);
  if (p.state === 'failed') {
    const why = document.createElement('div'); why.className = 'hint err'; why.textContent = 'Reason: ' + (p.error || 'unknown');
    const b = document.createElement('button'); b.type = 'button'; b.textContent = 'Retry'; b.onclick = onRetry;
    row.append(why, b);
  }
  return row;
}

function summaryLine(p) {
  if (!p || p.state === 'not_started') return 'Live voice (not prepared)';
  if (p.state === 'ready') return 'Best voices ready ✓';
  if (p.state === 'failed') return 'Preparing failed';
  const s = `Preparing ${p.percent || 0}%`;
  return p.minutes_left != null ? `${s}, ${fmtMin(p.minutes_left)}` : s;
}

async function startPrepare(eid, tabUrl) {
  const out = $('prepOut');
  // the engine already has this episode's subtitles: start straight away
  const r = await fetch(`${E}/prepare/${encodeURIComponent(eid)}`, { method: 'POST' }).catch(() => null);
  if (r && r.ok) {
    const j = await r.json();
    out.textContent = j.queued ? 'Next in line' : '';
    return;
  }
  // otherwise the extension fetches them itself in a small window (no Start press needed)
  const ps = await (await fetch(`${E}/prepare/settings`)).json().catch(() => ({}));
  const res = await chrome.runtime.sendMessage({ target: 'background', type: ps.background ? 'prepare-full' : 'prepare-register', url: tabUrl }).catch(() => null);
  out.textContent = res && res.ok === false ? 'Could not start: ' + res.error : 'Starting…';
}

async function renderTracker() {
  const box = $('prepQueue'), out = $('prepOut'), btn = $('prepBtn'), line = $('prepLine');
  let h;
  try { h = await (await fetch(`${E}/health`)).json(); } catch (_) {
    out.textContent = 'Engine not running';
    if (line) line.textContent = '';
    box.textContent = '';
    return;
  }
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const eid = epIdOf(tab && tab.url);
  box.textContent = '';
  let cur = null;
  if (eid) {
    cur = await (await fetch(`${E}/prepare/${encodeURIComponent(eid)}`)).json().catch(() => null);
    // the progress card only while there is progress to show; "ready" and "not prepared" are in the line under Start
    if (cur && !['ready', 'not_started'].includes(cur.state)) box.appendChild(trackerRow('This episode', cur, () => startPrepare(eid, tab.url).then(renderTracker)));
    btn.disabled = false;
    btn.textContent = cur && (cur.state === 'preparing' || cur.state === 'paused_watching') ? 'Stop preparing'
      : cur && cur.state === 'ready' ? 'Ready ✓' : 'Prepare this episode';
    out.textContent = '';
    btn.dataset.running = cur && (cur.state === 'preparing' || cur.state === 'paused_watching') ? '1' : '';
    if (cur && cur.state === 'ready') btn.disabled = true;
  } else {
    btn.disabled = true;
    out.textContent = 'Open an episode first';
  }
  if (line) line.textContent = eid ? summaryLine(cur) : '';
  const q = await (await fetch(`${E}/prepare/queue`)).json().catch(() => ({ items: [] }));
  const others = (q.items || []).filter((x) => x.id !== eid).slice(0, 3);
  for (const x of others) {           // one short line per queued episode; a full card only while it is being made
    const p = await (await fetch(`${E}/prepare/${encodeURIComponent(x.id)}`)).json().catch(() => null);
    if (!p) continue;
    if (p.state === 'preparing' || p.state === 'failed') { box.appendChild(trackerRow(x.title || x.id, p, () => startPrepare(x.id, x.url).then(renderTracker))); continue; }
    const d = document.createElement('div'); d.className = 'hint';
    d.textContent = `Next: ${(x.title || x.id).split(' - ')[0]} · ${STATE_TEXT[p.state] || p.state}${p.percent ? ' ' + p.percent + '%' : ''}`;
    box.appendChild(d);
  }
}

$('prepBtn').addEventListener('click', async () => {
  const out = $('prepOut');
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const eid = epIdOf(tab && tab.url);
  if (!eid) { out.textContent = 'Open an episode first'; return; }
  try {
    if ($('prepBtn').dataset.running) {
      await fetch(`${E}/prepare/${encodeURIComponent(eid)}`, { method: 'DELETE' });
      out.textContent = 'Stopped (finished lines kept)';
    } else await startPrepare(eid, tab.url);
  } catch (_) { out.textContent = 'Engine not running'; }
  setTimeout(renderTracker, 1500);
});
renderTracker();
setInterval(renderTracker, 3000);


// ---------- pause / resume preparing, and how many episodes to stay ahead ----------
async function prepSettings(change) {
  try {
    const r = await fetch(`${E}/prepare/settings`, change ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(change) } : {});
    const st = await r.json();
    const b = document.getElementById('prepPause');
    b.textContent = st.paused ? 'Resume' : 'Pause';
    b.dataset.paused = st.paused ? '1' : '';
    document.getElementById('prepAhead').value = String(st.ahead);
    document.getElementById('prepBackground').checked = !!st.background;
  } catch (_) { /* engine not running */ }
}
document.getElementById('prepPause').addEventListener('click', (e) => prepSettings({ paused: !e.target.dataset.paused }));
document.getElementById('prepAhead').addEventListener('change', (e) => prepSettings({ ahead: +e.target.value }));
document.getElementById('prepBackground').addEventListener('change', (e) => prepSettings({ background: e.target.checked }));
prepSettings();

// ---------- what this PC can do; voice quality ----------
async function pcInfo() {
  try {
    const sys = await (await fetch(`${E}/system`)).json();
    const can = sys.recommended === 'best' ? 'Best works' : 'Fast recommended';
    $('pcLine').textContent = sys.vram_gb ? `This PC: ${sys.vram_gb} GB, ${can}` : 'This PC: no graphics card found';
    $('compareBox').hidden = !sys.dev_tools;     // developer tool: hidden unless switched on in config.json
    $('lowRow').hidden = !(sys.vram_gb && sys.vram_gb < 5.5) && !sys.dev_tools;   // opt-in, for 4-5 GB cards (testing on bigger ones)
    let vq = settings.voiceQuality;
    if (!vq) { vq = sys.recommended; settings.voiceQuality = vq; await chrome.storage.local.set({ settings }); }
    document.querySelectorAll('input[name=vq]').forEach((r) => { r.checked = r.value === vq; });
    applyQuality(vq);
  } catch (_) { $('pcLine').textContent = 'Engine not running'; }
}
function applyQuality(vq) {
  $('prepBox').hidden = vq !== 'best' && vq !== 'best_low';
}
async function cloudInfo() {
  try {
    const c = await (await fetch(`${E}/settings/cloud`)).json();
    const k = c.cost;
    $('cloudCost').textContent = c.enabled && k ? `Cloud voice this episode: ${k.lines} lines, about $${(k.real_usd || k.usd).toFixed(3)} (stops at $${c.limit_usd.toFixed(2)})`
      + (c.error ? ` · last problem: ${c.error}` : '') : '';
  } catch (_) { /* engine not running */ }
}

// ---------- one API key for everything (the engine works out what it is for; never shown back) ----------
let keyState = { saved: false, kind: null, cloud_voice: false };
async function keyInfo() {
  try {
    keyState = await (await fetch(`${E}/settings/key`)).json();
    $('keyEdit').hidden = keyState.saved;
    $('keySaved').hidden = !keyState.saved;
    $('keyKind').textContent = keyState.kind === 'openrouter' ? 'OpenRouter key saved' : keyState.kind === 'deepseek' ? 'DeepSeek key saved' : 'Key saved';
    const cloud = document.querySelector('input[name=vq][value=cloud]');
    cloud.disabled = !keyState.cloud_voice;
    $('cloudRow').title = keyState.cloud_voice ? '' : 'Needs an OpenRouter key';
    $('cloudRow').classList.toggle('off', !keyState.cloud_voice);
  } catch (_) { /* engine not running */ }
}
$('apiSave').addEventListener('click', async () => {
  const k = $('apiKey').value.trim();
  if (!k) return;
  const r = await fetch(`${E}/settings/key`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ key: k }) }).catch(() => null);
  $('apiKey').value = '';                       // never kept or shown in the popup
  $('keyOut').textContent = r && r.ok ? '' : 'Not a valid key';
  $('keyRow').classList.remove('want');
  keyInfo(); trInfo();
});
$('keyRemove').addEventListener('click', async (e) => {
  e.preventDefault();
  await fetch(`${E}/settings/key`, { method: 'DELETE' }).catch(() => null);
  keyInfo(); trInfo();
});
keyInfo();
cloudInfo();
setInterval(cloudInfo, 4000);
document.querySelectorAll('input[name=vq]').forEach((r) => r.addEventListener('change', async () => {
  settings.voiceQuality = r.value;
  await chrome.storage.local.set({ settings });
  applyQuality(r.value);
  const body = r.value === 'best' ? { paused: false, low_memory: false }
    : r.value === 'best_low' ? { paused: false, low_memory: true } : { ahead: 0, paused: true };
  fetch(`${E}/prepare/settings`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }).catch(() => {});
  fetch(`${E}/settings/cloud`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ enabled: r.value === 'cloud' }) }).catch(() => {});
}));

// ---------- translation: Ollama on this PC, or an API key (saved by the engine, never shown back) ----------
async function trInfo() {
  try {
    const t = await (await fetch(`${E}/settings/translation`)).json();
    document.querySelectorAll('input[name=tr]').forEach((r) => { r.checked = r.value === t.mode; });
    const o = t.ollama, box = $('trLocal');
    box.textContent = '';
    $('keyRow').classList.toggle('want', t.mode === 'api' && !t.has_key);   // API key chosen but none saved: point at the key box
    if (t.mode === 'api') box.append(t.has_key ? 'Ready' : 'Paste a key below');
    else if (!o.installed) {
      const a = document.createElement('a'); a.href = o.download_page; a.target = '_blank'; a.textContent = 'Install Ollama';
      box.append(a);
    } else if (!o.running) box.append('Open Ollama');
    else if (!o.model_ready) {
      if (o.pulling) box.append(`Downloading ${Math.round(o.progress * 100)}%`);
      else {
        const b = document.createElement('button'); b.type = 'button'; b.textContent = 'Get model (2 GB)';
        b.onclick = async () => { await fetch(`${E}/settings/translation/pull`, { method: 'POST' }); trInfo(); };
        box.append(b);
        if (o.pull_error) box.append(' Failed: ' + o.pull_error);
      }
    } else box.append('Ready');
  } catch (_) { /* engine not running */ }
}
document.querySelectorAll('input[name=tr]').forEach((r) => r.addEventListener('change', async () => {
  await fetch(`${E}/settings/translation`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ mode: r.value }) }).catch(() => {});
  trInfo();
}));
$('trTest').addEventListener('click', async () => {
  $('trOut').textContent = 'Testing…';
  try {
    const r = await (await fetch(`${E}/settings/translation/test`, { method: 'POST' })).json();
    $('trOut').textContent = r.ok ? `Working (${r.via}, ${r.seconds} s)` : 'Not working: ' + r.error;
  } catch (_) { $('trOut').textContent = 'Engine not running'; }
});

// ---------- advanced: models and memory ----------
async function advInfo() {
  try {
    const h = await (await fetch(`${E}/health`)).json();
    const sys = await (await fetch(`${E}/system`)).json();
    $('advInfo').textContent = [`Graphics card: ${sys.gpu || 'none'} (${sys.vram_gb} GB)`,
      `Live voice: Chatterbox ${h.tts_model} (about 2.8 GB with the voice separator)`,
      'Best quality voice: Qwen3-TTS 1.7B VoiceDesign (about 4.4 GB, only while preparing)',
      `Translation: ${h.llm_model}`].join('\n');
  } catch (_) { /* engine not running */ }
}
document.getElementById('advanced').addEventListener('toggle', (e) => { if (e.target.open) advInfo(); });
// "i" tips: click or press Enter to show the explanation
document.querySelectorAll('.i').forEach((i) => {
  const show = () => { const t = i.nextElementSibling; if (t && t.classList.contains('tip')) t.hidden = !t.hidden; };
  i.addEventListener('click', show);
  i.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); show(); } });
});
pcInfo();
trInfo();
setInterval(trInfo, 4000);
