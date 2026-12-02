// Subtitle-timed dub player (runs on Crunchyroll pages).
// 1. gets the official English subtitles (via cr-hook.js)
// 2. sends all lines to the local Dub Engine, which prepares voiced lines ahead of time
// 3. plays each voiced line exactly when its subtitle starts, fitted to the same gap,
//    and turns the Japanese audio down while the English line plays.
(() => {
  if (window.__animeDubPlayer) return;
  window.__animeDubPlayer = true;

  const SKIP_STYLE = /(^|[_\s-])(op|ed)([_\s\d-]|$)|sign|song|lyric|karaoke|romaji|kanji|title|caption|note|insert|typeset/i;
  let subtitleSources = {};     // locale -> url
  let subtitleText = null;      // raw file text, if seen
  let audioVersions = [];       // [{locale, guid, original}] from the play data
  let playAudioLocale = null;
  let episodeId = null;
  let lines = [];               // {i, start, end, text}
  let enabled = false;
  let settings = { originalVolume: 1.0, duckVolume: 0, voiceOffset: -0.08, voiceRemoval: 'lookahead', subtitles: false, locale: 'en-US' };
  const clips = new Map();      // i -> {url, duration, speed, text}
  const fetching = new Set();
  const played = new Set();
  const playedAt = new Map();   // i -> Date.now() when it was played
  let current = null;           // {audio, i}
  let userVolume = null;
  let ticker = null;
  let lastPositionPost = 0;

  const log = (...a) => console.log('[AnimeDub]', ...a);
  const engine = (method, path, body) => chrome.runtime.sendMessage({ target: 'background', type: 'engine', method, path, body });

  // ---------------- subtitles ----------------
  window.addEventListener('message', (e) => {
    if (e.source !== window || !e.data || e.data.source !== 'anime-dub-hook') return;
    const { type, data } = e.data;
    if (type === 'play') {
      const subs = data.subtitles || {};
      subtitleSources = {};
      for (const [loc, s] of Object.entries(subs)) if (s && s.url) subtitleSources[loc] = s.url;
      subtitleText = null;
      // other audio versions of this episode (e.g. an official English dub), for the comparison tool
      audioVersions = (data.versions || []).map((v) => ({ locale: v.audio_locale || v.audioLocale, guid: v.guid || v.media_guid, original: !!v.original }))
        .filter((v) => v.locale && v.guid);
      playAudioLocale = data.audioLocale || null;
      if (/^en/i.test(playAudioLocale || '') && enabled && !isScout) {
        // the official English dub is playing: no voice removal or dubbing needed
        enabled = false; stopTicker(); aiDisconnect(); laStop(); applyMix();
        status('This episode is playing the official English dub, so the dub is paused. Switch back to Japanese audio and press Start to use the dub.', 'idle');
      }
      log('subtitle languages:', Object.keys(subtitleSources).join(', ') || 'none', '| audio:', data.audioLocale);
      if (enabled) loadEpisode();
    } else if (type === 'subtitle-file') {
      subtitleText = data.text;
      if (enabled && !lines.length) loadEpisode();
    }
  });

  function cleanAss(t) {
    return t.replace(/\{[^}]*\}/g, '').replace(/\\N|\\n/g, ' ').replace(/\\h/g, ' ').replace(/\s+/g, ' ').trim();
  }
  const toSec = (h, m, s) => (+h) * 3600 + (+m) * 60 + parseFloat(String(s).replace(',', '.'));

  function parseAss(text) {
    const out = [];
    let fmt = null, inEvents = false;
    for (const raw of text.split(/\r?\n/)) {
      const line = raw.trim();
      if (/^\[events\]/i.test(line)) { inEvents = true; continue; }
      if (/^\[/.test(line)) { inEvents = false; continue; }
      if (!inEvents) continue;
      if (/^format:/i.test(line)) { fmt = line.slice(7).split(',').map((s) => s.trim().toLowerCase()); continue; }
      if (!/^dialogue:/i.test(line) || !fmt) continue;
      const parts = line.slice(9).split(',');
      const rec = {};
      fmt.forEach((k, idx) => { rec[k] = idx === fmt.length - 1 ? parts.slice(idx).join(',') : (parts[idx] || '').trim(); });
      const style = rec.style || '';
      if (SKIP_STYLE.test(style) && !/^default/i.test(style)) continue;
      // on-screen signs/captions are labelled in the Name field (e.g. "SIGN (top)"): not spoken
      if (/^\s*(sign|song|lyrics?|title|caption|note|insert|typeset)\b/i.test(rec.name || '')) continue;
      if (/\\pos|\\move|\\p1|\\clip/.test(rec.text || '') && !/^(default|main|italics?|flashback|overlap|top)/i.test(style)) continue;
      const mS = (rec.start || '').match(/(\d+):(\d+):([\d.]+)/), mE = (rec.end || '').match(/(\d+):(\d+):([\d.]+)/);
      if (!mS || !mE) continue;
      const txt = cleanAss(rec.text || '');
      if (!txt || /^[♪～~\s]+$/.test(txt)) continue;
      out.push({ start: toSec(mS[1], mS[2], mS[3]), end: toSec(mE[1], mE[2], mE[3]), text: txt, style, name: rec.name || '' });
    }
    return out;
  }

  function parseVtt(text) {
    const out = [];
    const blocks = text.replace(/\r/g, '').split(/\n\n+/);
    for (const b of blocks) {
      const m = b.match(/(?:(\d+):)?(\d+):([\d.]+)\s+-->\s+(?:(\d+):)?(\d+):([\d.]+)/);
      if (!m) continue;
      const body = b.split('\n').slice(b.split('\n').findIndex((l) => l.includes('-->')) + 1).join(' ');
      const txt = body.replace(/<[^>]+>/g, '').replace(/\s+/g, ' ').trim();
      if (txt) out.push({ start: toSec(m[1] || 0, m[2], m[3]), end: toSec(m[4] || 0, m[5], m[6]), text: txt, style: '', name: '' });
    }
    return out;
  }

  function mergeLines(list) {
    // ASS often splits one spoken line into several events (e.g. top + bottom); merge same-timed ones.
    list.sort((a, b) => a.start - b.start);
    const out = [];
    for (const l of list) {
      const prev = out[out.length - 1];
      const norm = (s) => s.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
      if (prev && Math.abs(prev.start - l.start) < 0.05 && Math.abs(prev.end - l.end) < 0.05) {
        if (!prev.text.includes(l.text)) prev.text += ' ' + l.text;
      } else if (prev && norm(prev.text) === norm(l.text) && (l.start - prev.start < 1.5 || l.start < prev.end)) {
        // layered copy / split event of the same line: speak it once
        prev.end = Math.max(prev.end, l.end);
      } else out.push({ ...l });
    }
    return out.map((l, i) => ({ ...l, i }));
  }

  async function getSubtitleText() {
    const pref = [settings.locale, 'en-US', 'en-GB', 'en'];
    const loc = pref.find((p) => subtitleSources[p]);
    if (loc) {
      try {
        const r = await fetch(subtitleSources[loc]);
        if (r.ok) return await r.text();
      } catch (_) { /* fall back to the extension's own fetch */ }
      const res = await chrome.runtime.sendMessage({ target: 'background', type: 'fetch-text', url: subtitleSources[loc] });
      if (res && res.ok) return res.text;
    }
    return subtitleText;
  }

  // The page's "Next Episode" link (the queue keeps a few episodes after the one being watched prepared ahead)
  async function reportNext(current, depth) {
    let a = null;
    for (let k = 0; k < 20 && !a; k++) {
      a = [...document.querySelectorAll('a[href*="/watch/"]')].find((x) => /next episode/i.test(x.textContent || '') || /next episode/i.test(x.getAttribute('aria-label') || ''));
      if (!a) await new Promise((r) => setTimeout(r, 1000));
    }
    const href = a && a.getAttribute('href');
    const m = href && href.match(/\/watch\/([^/?#]+)/);
    if (!m || m[1] === current) return;
    const card = [...document.querySelectorAll('a[href*="' + m[1] + '"]')].map((x) => (x.textContent || '').trim()).find((t) => /^E\d+/.test(t)) || '';
    await engine('POST', '/prepare/queue', { current, next_id: m[1], next_url: new URL(href, location.origin).href, title: card || m[1], depth }).catch(() => {});
  }

  async function loadEpisode() {
    const id = (location.pathname.match(/\/watch\/([^/]+)/) || [])[1];
    if (!id) return;
    const text = await getSubtitleText();
    if (!text) {
      status('No English subtitles found yet. Set audio to Japanese and subtitles to English in the player, then press Start again.', 'error');
      return;
    }
    const parsed = mergeLines(text.startsWith('WEBVTT') ? parseVtt(text) : parseAss(text));
    if (!parsed.length) { status('Could not read the subtitle file.', 'error'); return; }
    if (id !== episodeId) { clips.forEach((c) => URL.revokeObjectURL(c.url)); clips.clear(); played.clear(); }
    episodeId = id;
    lines = parsed;
    // the show's own title link (not recommendation links elsewhere on the page)
    const seriesLink = document.querySelector('a.show-title-link[href*="/series/"], [data-t="show-title-link"][href*="/series/"], .current-media-parent-ref a[href*="/series/"], h4 a[href*="/series/"]');
    const r = await engine('POST', '/episode', { id, title: document.title, series: seriesLink ? seriesLink.getAttribute('href') : null, versions: audioVersions, audioLocale: playAudioLocale, lines: lines.map(({ start, end, text, style, name }) => ({ start, end, text, style, name })) });
    if (!r || !r.ok) { status('Dub Engine is not running. Start it with start-engine.bat, then press Start again.', 'error'); return; }
    log(`episode ${id}: ${lines.length} lines sent to the Dub Engine`);
    if (!/animedub-register/.test(location.hash)) reportNext(id, 1);   // keep the next episodes prepared ahead
    status(`Preparing voices… (${lines.length} lines)`, 'loading');
    startTicker();
  }

  // ---------------- playback ----------------
  // The page can hold several <video> elements (ads, previews); use the one actually playing the episode.
  let mainVideo = null;
  const video = () => {
    const all = [...document.querySelectorAll('video')];
    if (mainVideo && all.includes(mainVideo) && (!mainVideo.paused || all.length === 1)) return mainVideo;
    const score = (v) => (v.paused ? 0 : 4) + (v.readyState >= 2 ? 2 : 0) + (v.duration > 300 ? 2 : 0)
      + (v.offsetWidth * v.offsetHeight > 100000 ? 1 : 0);
    const best = all.sort((a, b) => score(b) - score(a))[0] || null;
    if (best && (!mainVideo || score(best) > score(mainVideo) || !all.includes(mainVideo))) mainVideo = best;
    return mainVideo;
  };

  let dueTimer = null;
  function startTicker() {
    if (ticker) return;
    ticker = setInterval(tick, 100);
    dueTimer = setInterval(checkDue, 25);  // tight timer just for starting lines on cue
  }
  function stopTicker() {
    clearInterval(ticker); ticker = null;
    clearInterval(dueTimer); dueTimer = null;
    stopCurrent();
  }

  async function syncWithEngine(t) {
    const now = Date.now();
    if (now - lastPositionPost < (holding ? 300 : 1000)) return;
    lastPositionPost = now;
    const r = await engine('POST', '/position', { id: episodeId, t });
    if (!r || !r.ok) return;
    const ready = r.data.ready || [];
    for (const i of ready) if (!clips.has(i) && !fetching.has(i)) fetchClip(i);
    const upcoming = lines.filter((l) => l.start >= t && l.start < t + 20);
    const readyUp = upcoming.filter((l) => clips.has(l.i)).length;
    const vid = video();
    const mix = vid && graphs.has(vid) ? (la.on && la.healthy ? laStatus() : laStatus() + aiStatus(graphs.get(vid))) : '';
    if (now - (lastDebug || 0) > 2000) { lastDebug = now; reportDebug('main', vid); }
    if (la.on && now - (la.lastHealth || 0) > 4000) {
      la.lastHealth = now;
      engine('GET', '/health').then((h) => { if (h && h.ok && h.data) la.lead = h.data.scout_ahead || 0; }).catch(() => {});
    }
    status(`Dubbing (${readyUp}/${upcoming.length} upcoming lines ready)${mix}`, 'running');
  }

  async function fetchClip(i) {
    fetching.add(i);
    try {
      const r = await engine('GET', `/line/${encodeURIComponent(episodeId)}/${i}`);
      if (r && r.ok && r.audio) {
        const bytes = Uint8Array.from(atob(r.audio), (c) => c.charCodeAt(0));
        const url = URL.createObjectURL(new Blob([bytes], { type: 'audio/wav' }));
        // decode now so playback starts instantly on cue
        const audio = new Audio();
        audio.preload = 'auto';
        audio.preservesPitch = true;
        audio.src = url;
        audio.load();
        clips.set(i, { url, audio, duration: +r.headers['x-duration'] || 0, speed: +r.headers['x-speed'] || 1, text: r.headers['x-text'] || '', speaker: r.headers['x-speaker'] || '', offset: +r.headers['x-offset'] || 0 });
      }
    } finally { fetching.delete(i); }
  }

  // ---------------- audio mixer: duck only the centre (voices), keep music/effects ----------------
  // mid = (L+R)/2 holds the dialogue; side = (L-R)/2 holds most music and effects.
  // While an English line plays, voice-band peaking filters cut the mid channel.
  const graphs = new WeakMap();  // video element -> {master, peaks} | null (fallback)
  let ctx = null;
  let duckOn = false;
  let duckFrom = 0, duckUntil = 0;
  const clamp = (x, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, x));

  function graphFor(vid) {
    if (graphs.has(vid)) return graphs.get(vid);
    let g = null;
    try {
      ctx = ctx || new AudioContext({ latencyHint: 'interactive' });
      const src = ctx.createMediaElementSource(vid);
      const split = ctx.createChannelSplitter(2);
      const merge = ctx.createChannelMerger(2);
      const gain = (v) => { const n = ctx.createGain(); n.gain.value = v; return n; };
      src.connect(split);
      const mid = gain(1), side = gain(1);
      const lMid = gain(0.5), rMid = gain(0.5), lSide = gain(0.5), rSide = gain(-0.5);
      split.connect(lMid, 0); split.connect(rMid, 1); split.connect(lSide, 0); split.connect(rSide, 1);
      lMid.connect(mid); rMid.connect(mid); lSide.connect(side); rSide.connect(side);
      // Mid (centre, where dialogue sits) is split into two paths that are crossfaded:
      //  full: the whole mid signal (used outside subtitle lines -> fully transparent)
      //  keep: only mid bass < 150 Hz plus highs > 7 kHz (24 dB/octave each), i.e. the voice band removed
      const biq = (type, f) => { const b = ctx.createBiquadFilter(); b.type = type; b.frequency.value = f; b.Q.value = 0.707; return b; };
      const full = gain(1), keep = gain(0);
      mid.connect(full);
      const lp1 = biq('lowpass', 150), lp2 = biq('lowpass', 150);
      const hp1 = biq('highpass', 7000), hp2 = biq('highpass', 7000);
      mid.connect(lp1); lp1.connect(lp2); lp2.connect(keep);
      mid.connect(hp1); hp1.connect(hp2); hp2.connect(keep);
      for (const n of [full, keep]) { n.connect(merge, 0, 0); n.connect(merge, 0, 1); } // L = mid + side, R = mid - side
      // Voice reverb leaks into the sides: a broad -8 dB dip (300 Hz - 4 kHz) there during lines.
      const sideDip = ctx.createBiquadFilter();
      sideDip.type = 'peaking'; sideDip.frequency.value = 1100; sideDip.Q.value = 0.6; sideDip.gain.value = 0;
      side.connect(sideDip);
      const negSide = gain(-1);
      sideDip.connect(merge, 0, 0); sideDip.connect(negSide); negSide.connect(merge, 0, 1);
      const master = gain(1);
      merge.connect(master); master.connect(bgBus());
      // diagnostics: peak level straight off the video's source node
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 2048;
      src.connect(analyser);
      g = { master, full, keep, sideDip, src, analyser, ai: null };
      log('audio mixer on (voice-only ducking)');
    } catch (e) {
      log('audio mixer unavailable (createMediaElementSource failed), using simple volume:', e && e.name, e && e.message);
      g = null;
    }
    graphs.set(vid, g);
    return g;
  }

  // ---------------- final mix: background bus + English bus -> limiter -> speakers ----------------
  const mix = { bg: null, en: null, limiter: null, mode: 'filter', since: 0, healthySince: {}, badSince: 0, ms: { 'look-ahead': 0, 'live-ai': 0, filter: 0 }, lastT: 0 };
  function finalBus() {
    if (!mix.limiter) {
      mix.limiter = ctx.createDynamicsCompressor();          // short limiter on the final mix
      mix.limiter.threshold.value = -1; mix.limiter.knee.value = 0; mix.limiter.ratio.value = 8;   // only real peaks
      mix.limiter.attack.value = 0.003; mix.limiter.release.value = 0.15;
      mix.limiter.connect(ctx.destination);
    }
    return mix.limiter;
  }
  function bgBus() {
    if (!mix.bg) { mix.bg = ctx.createGain(); mix.bg.connect(finalBus()); }
    return mix.bg;
  }
  function enBus() {
    if (!mix.en) { mix.en = ctx.createGain(); mix.en.connect(finalBus()); }
    return mix.en;
  }
  function routeEnglish(audio) {
    // play English clips through the same limiter as the background (one source node per element)
    if (!ctx || audio._routed) return;
    try { ctx.createMediaElementSource(audio).connect(enBus()); audio._routed = true; } catch (_) { /* plays directly */ }
  }
  // Pick look-ahead > live AI > filter, without flipping back and forth: going to a worse mode happens
  // at once (there is no cleaned audio otherwise), going back to a better one needs 3 s of steady health
  // and at most one switch per 10 s; nothing changes while paused or seeking.
  function chooseMode(vid, g) {
    if (!enabled) return 'filter';
    const now = Date.now();
    const ok = {
      'look-ahead': la.healthy && settings.voiceRemoval === 'lookahead',
      'live-ai': !!(g.ai && g.ai.healthy && settings.voiceRemoval !== 'filter'),
      filter: true,
    };
    for (const m of ['look-ahead', 'live-ai']) {
      if (ok[m]) { if (!mix.healthySince[m]) mix.healthySince[m] = now; } else mix.healthySince[m] = 0;
    }
    if (vid.paused || vid.seeking) { mix.wasPaused = true; mix.lastT = 0; return mix.mode; }
    if (mix.lastT) mix.ms[mix.mode] += Math.min(1000, now - mix.lastT);   // time spent in each mode while playing
    mix.lastT = now;
    if (mix.wasPaused) { mix.wasPaused = false; mix.resumeAt = now; }
    const afterResume = now - (mix.resumeAt || 0) < 4000;   // drops right after play/seek are expected
    const rank = { 'look-ahead': 0, 'live-ai': 1, filter: 2 };
    // measured (Uglymug, 1 Dec): the clean background blinked off for a moment (a re-sync or a late 2 s piece) and
    // every blink dropped to the filter, which lets the original audio through at 55%, then waited 10+ s to come back:
    // 68% of playback was in the filter with the look-ahead healthy. Now a blink under 0.8 s is ridden out.
    if (!ok[mix.mode]) {
      if (!mix.badSince) mix.badSince = now;
      if (now - mix.badSince < 800 && !afterResume) return mix.mode;
      mix.badSince = 0;
      mix.mode = ok['live-ai'] && mix.mode === 'look-ahead' ? 'live-ai' : 'filter'; mix.since = now;
      mix.downAfterResume = afterResume;
      return mix.mode;
    }
    mix.badSince = 0;
    for (const m of ['look-ahead', 'live-ai']) {
      // come back as soon as the cleaner audio has been steady for a moment (was 3 s plus 10 s since the last switch)
      const waitOk = mix.downAfterResume ? now - mix.healthySince[m] > 500 : now - mix.healthySince[m] > (m === 'look-ahead' ? 1000 : 1500);
      if (rank[m] < rank[mix.mode] && ok[m] && waitOk) {
        mix.mode = m; mix.since = now; mix.downAfterResume = false; break;
      }
    }
    return mix.mode;
  }

  function applyMix() {
    const vid = video();
    if (!vid) return;
    const g = enabled ? graphFor(vid) : graphs.get(vid);
    const orig = enabled ? settings.originalVolume : 1;
    const vt = vid.currentTime;
    const duck = enabled && (duckOn || (vt >= duckFrom && vt < duckUntil) || inAnyLine(vt));
    if (g) {
      if (ctx.state === 'suspended') ctx.resume().catch(() => {});
      // The WebAudio source is silent while the element is muted or at volume 0, so keep the
      // element itself unmuted at full volume and control loudness only with our gain nodes.
      if (enabled) {
        if (g.saved == null) g.saved = { muted: vid.muted, volume: vid.volume };
        if (vid.muted) vid.muted = false;
        if (vid.volume < 0.999) vid.volume = 1;
      } else if (g.saved) {
        vid.muted = g.saved.muted; vid.volume = g.saved.volume; g.saved = null;
      }
      const now = ctx.currentTime;
      if (enabled && settings.voiceRemoval !== 'filter' && !g.ai) startAI(g);
      // AI path (cleaned audio) when it is flowing, otherwise the filter mixer; 50 ms crossfade
      const mode = chooseMode(vid, g);
      const laOn = mode === 'look-ahead', aiOn = mode === 'live-ai';
      const xf = 0.1;   // ~300 ms equal-ish crossfade between modes
      g.master.gain.setTargetAtTime(aiOn || laOn ? 0 : clamp(orig), now, xf);
      if (g.ai) g.ai.out.gain.setTargetAtTime(aiOn ? clamp(orig) : 0, now, xf);
      if (la.out) la.out.gain.setTargetAtTime(laOn ? clamp(orig) : 0, now, xf);
      // gentle ducking of the whole background (max 3 dB) while an English line plays; slow, no pumping
      if (mix.bg) mix.bg.gain.setTargetAtTime(current && !current.ended ? 0.85 : 1, now, current ? 0.08 : 0.2);   // max 1.4 dB
      // Filter mode: depth follows the "Japanese voices left in" slider (0% = voice band fully removed).
      // AI mode: this filter is only the short fallback, so it always cuts fully, all the time.
      // In AI/look-ahead mode this filter is only a short fallback: cut the voice band during subtitle lines
      // only (cutting it all the time also removed the music in the centre).
      const aiMode = enabled && settings.voiceRemoval !== 'filter';
      const v = duck ? (aiMode ? 0 : clamp(settings.duckVolume)) : 1;
      const tc = duck ? 0.01 : 0.05;   // ~30 ms fade in, ~150 ms fade out
      g.full.gain.setTargetAtTime(v, now, tc);
      g.keep.gain.setTargetAtTime(1 - v, now, tc);
      g.sideDip.gain.setTargetAtTime(-8 * (1 - v), now, tc);
    } else {
      if (userVolume == null) userVolume = vid.volume;
      const want = enabled ? clamp(userVolume * (duck ? settings.duckVolume : orig)) : userVolume;
      if (Math.abs(vid.volume - want) > 0.01) vid.volume = want;
    }
  }

  // ---------------- live AI voice removal (Dub Engine, Demucs) ----------------
  // sep-worklet.js captures the video's audio in chunks; background.js relays them to the engine's
  // WebSocket; cleaned chunks (music + effects, no voices) are played back after a fixed delay.
  // If cleaned audio stops (engine down, late chunk, seek, pause) the filter mixer takes over.
  const toB64 = (u8) => { let s = ''; for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000)); return btoa(s); };

  async function startAI(g) {
    const ai = g.ai = { healthy: false, out: ctx.createGain(), port: null, node: null, rtt: 0, delayMs: 0, error: null };
    ai.out.gain.value = 0;
    try {
      const h = await engine('GET', '/health');
      if (!h || !h.ok || !h.data || !h.data.separate) throw new Error('engine has no voice removal');
      const sr = ctx.sampleRate;
      const C = Math.round((+h.data.separate_chunk || 1.0) * sr);
      // chunk + processing margin (from the engine, measured) + 20 ms crossfade
      const D = C + Math.round(((+h.data.separate_margin || 0.55) + (+h.data.separate_out_delay || 0.02)) * sr);
      ai.C = C; ai.sr = sr; ai.delayMs = Math.round(D / sr * 1000);
      await ctx.audioWorklet.addModule(chrome.runtime.getURL('sep-worklet.js'));
      const node = ai.node = new AudioWorkletNode(ctx, 'sep-processor', {
        numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [2], channelCount: 2,
        channelCountMode: 'explicit', processorOptions: { chunkFrames: C, delayFrames: D },
      });
      g.src.connect(node);
      node.connect(ai.out);
      ai.out.connect(bgBus());
      const sentAt = new Map();
      let needReset = true;
      node.port.onmessage = (e) => {
        const m = e.data;
        if (m.type === 'health') { ai.healthy = m.healthy; applyMix(); return; }
        if (m.type === 'capture') { ai.inRms = m.rms; ai.chans = m.chans; }
        // live AI rests while look-ahead works, but stays warm when its lead is short (a gap then falls back to live AI)
        if (m.type !== 'capture' || !ai.port || !ai.ready || !enabled || (la.healthy && la.lead > 20)) return;
        const pcm = new Int16Array(C * 2);
        for (let k = 0; k < C; k++) {
          pcm[2 * k] = Math.max(-32768, Math.min(32767, m.L[k] * 32767));
          pcm[2 * k + 1] = Math.max(-32768, Math.min(32767, m.R[k] * 32767));
        }
        const seq = Math.round(m.start / C);
        sentAt.set(seq, performance.now());
        try {
          ai.port.postMessage({ type: 'chunk', seq, sr, frames: C, reset: needReset, data: toB64(new Uint8Array(pcm.buffer)) });
          needReset = false;
          ai.sent = (ai.sent || 0) + 1;
        } catch (_) { ai.port = null; }
      };
      const flush = () => { node.port.postMessage({ type: 'flush' }); needReset = true; };
      const vid = video();
      if (vid) { vid.addEventListener('seeking', flush); vid.addEventListener('pause', flush); }
      const connect = () => {
        if (!enabled || settings.voiceRemoval === 'filter') { ai.port = null; return; }
        ai.ready = false;
        const port = ai.port = chrome.runtime.connect({ name: 'separate' });
        port.onMessage.addListener((m) => {
          if (m.type === 'ready') { ai.ready = true; ai.error = null; log('AI voice removal ready, delay', ai.delayMs, 'ms'); }
          else if (m.type === 'chunk') {
            const t0 = sentAt.get(m.seq);
            if (t0) { ai.rtt = Math.round(performance.now() - t0); sentAt.delete(m.seq); }
            ai.recv = (ai.recv || 0) + 1;
            const bytes = Uint8Array.from(atob(m.data), (c) => c.charCodeAt(0));
            const pcm = new Int16Array(bytes.buffer);
            const L = new Float32Array(m.frames), R = new Float32Array(m.frames);
            for (let k = 0; k < m.frames; k++) { L[k] = pcm[2 * k] / 32768; R[k] = pcm[2 * k + 1] / 32768; }
            node.port.postMessage({ type: 'chunk', start: m.seq * C, L, R }, [L.buffer, R.buffer]);
          } else if (m.type === 'error' || m.type === 'closed') { ai.error = m.error || 'engine closed'; }
        });
        port.onDisconnect.addListener(() => {
          ai.port = null; ai.ready = false;
          setTimeout(() => { if (enabled && !ai.port) connect(); }, 3000);   // recover automatically
        });
      };
      ai.connect = connect;
      connect();
    } catch (e) {
      ai.error = (e && e.message) || String(e);
      log('AI voice removal unavailable, using the filter:', ai.error);
    }
  }

  function aiOf() { const v = video(); const g = v && graphs.get(v); return g && g.ai; }
  function aiDisconnect() {
    const ai = aiOf();
    if (ai && ai.port) { const p = ai.port; ai.port = null; try { p.disconnect(); } catch (_) {} }
    if (ai) ai.healthy = false;
  }
  function aiReconnect() {
    const ai = aiOf();
    if (ai && ai.connect && !ai.port && enabled) ai.connect();
  }

  function aiStatus(g) {
    if (!g) return ' - basic volume mode (refresh the page)';
    if (settings.voiceRemoval === 'filter') return ' - voice removal: filter';
    const ai = g.ai;
    const buf = new Float32Array(g.analyser.fftSize);
    g.analyser.getFloatTimeDomainData(buf);
    let peak = 0;
    for (const s of buf) peak = Math.max(peak, Math.abs(s));
    const dB = (x) => (x > 0 ? Math.round(20 * Math.log10(x)) : -999);
    const v = video();
    const nv = document.querySelectorAll('video').length;
    const dbg = ai ? ` [videos ${nv}, playing ${v && !v.paused ? 'yes' : 'no'}, vol ${v ? Math.round(v.volume * 100) : '?'}%${v && v.muted ? ' muted' : ''}, ctx ${ctx.state} ${ctx.sampleRate} Hz, source peak ${dB(peak)} dB, worklet in ${dB(ai.inRms || 0)} dB (${ai.chans ?? '?'} ch), sent ${ai.sent || 0}, back ${ai.recv || 0}, original path ${Math.round(g.master.gain.value * 100)}%]` : '';
    if (ai && ai.healthy) return ` - voice removal: AI (background delay ${ai.delayMs} ms, round trip ${ai.rtt} ms)${dbg}`;
    if (ai && ai.error) return ` - voice removal: filter (AI unavailable: ${ai.error})${dbg}`;
    if (ai && ai.rtt > ai.delayMs - (ai.C / ai.sr) * 1000) return ` - voice removal: filter (AI too slow: round trip ${ai.rtt} ms)${dbg}`;
    if (ai && !ai.ready) return ` - voice removal: filter (AI connecting to engine…)${dbg}`;
    if (ai && ai.error) return ` - voice removal: filter (AI unavailable: ${ai.error})`;
    return ' - voice removal: filter (AI starting…)';
  }

  // Is time t inside any subtitle line (start - 0.15 .. end + 0.35)? Lines are sorted by start:
  // binary-search the last line starting before t, then check a few earlier (long/overlapping) lines.
  function inAnyLine(t) {
    let lo = 0, hi = lines.length - 1, k = -1;
    while (lo <= hi) {
      const m = (lo + hi) >> 1;
      if (lines[m].start - 0.15 <= t) { k = m; lo = m + 1; } else hi = m - 1;
    }
    for (let j = k; j >= 0 && j > k - 8; j--) if (t < lines[j].end + 0.35) return true;
    return false;
  }

  function setOriginalVolume(v) {
    duckOn = v === settings.duckVolume && v !== settings.originalVolume;
    applyMix();
  }

  // clips still playing while a newer line has started (a different speaker talking over)
  let overlapping = [];
  const startLag = { est: 0.03, samples: [], lastErr: null };   // play() delay, measured and corrected

  function fadeOut(audio, ms = 80) {
    const v0 = audio.volume, steps = 8;
    let k = 0;
    const iv = setInterval(() => {
      k++;
      audio.volume = Math.max(0, v0 * (1 - k / steps));
      if (k >= steps) { clearInterval(iv); audio.pause(); audio.volume = v0; }
    }, ms / steps);
  }

  function stopCurrent() {
    if (current) { current.audio.pause(); current = null; }
    for (const o of overlapping) o.audio.pause();
    overlapping = [];
    duckUntil = 0;
    setOriginalVolume(settings.originalVolume);
  }

  let lastT = 0;
  function tick() {
    const vid = video();
    if (!vid || !enabled || !lines.length) return;
    const t = vid.currentTime;
    // Seek detection: reset what's been played after the new position, but never
    // replay a line that was played in the last 3 s (stalls, resumes after a hold).
    if (Math.abs(t - lastT) > 2) {
      stopCurrent();
      const now = Date.now();
      for (const l of lines) if (l.start >= t - 0.2 && now - (playedAt.get(l.i) || 0) > 3000) played.delete(l.i);
    }
    lastT = t;
    laTick(vid, graphs.get(vid));
    applyMix();
    syncWithEngine(t);

    // Never let the voice fall behind: if the next line isn't voiced yet, hold the
    // video for a moment until it is (like buffering), then carry on exactly on cue.
    if (manageHold(vid, t)) return;

    overlapping = overlapping.filter((o) => !o.ended);
    for (const c of [current, ...overlapping]) {
      if (!c) continue;
      if (vid.paused && !c.audio.paused) { c.audio.pause(); c.pausedByVideo = true; }
      else if (!vid.paused && c.audio.paused && c.pausedByVideo && !c.ended) { c.pausedByVideo = false; c.audio.play().catch(() => {}); }
    }
    checkDue();
  }

  function checkDue() {
    const vid = video();
    // a due line always starts on time, even if another clip is still playing
    if (!vid || !enabled || !lines.length || holding || vid.paused) return;
    const t = vid.currentTime;
    const off = +settings.voiceOffset || 0;
    const due = lines.find((l) => {
      if (played.has(l.i)) return false;
      // actor's real speech start (look-ahead), started earlier by the measured play() delay
      const s = l.start + off + ((clips.get(l.i) || {}).offset || 0) - startLag.est;
      return t >= s && t < s + 0.8;
    });
    if (!due) return;
    played.add(due.i);
    playedAt.set(due.i, Date.now());
    const clip = clips.get(due.i);
    if (!clip) return; // only happens if the hold was skipped (e.g. seeking past it)
    // The engine already fitted the clip to the subtitle's length, so play it at normal speed.
    const natural = clip.duration / clip.speed;
    const rate = (clip.speed || 1) * (vid.playbackRate || 1);
    if (current && !current.ended) {
      // same speaker still talking: fade the old line out; another speaker: let both play
      if (current.speaker && current.speaker === clip.speaker) fadeOut(current.audio);
      else overlapping.push(current);
    }
    const audio = clip.audio || new Audio(clip.url);
    routeEnglish(audio);
    audio.preservesPitch = true;
    audio.currentTime = 0;
    audio.playbackRate = rate;
    audio.volume = 1;
    const me = { audio, i: due.i, ended: false, speaker: clip.speaker };
    current = me;
    // measure how late the clip really starts against where it should (video time), and adapt
    const intended = due.start + (+settings.voiceOffset || 0) + (clip.offset || 0);
    audio.addEventListener('playing', () => {
      const err = vid.currentTime - intended;            // > 0: the English started late
      if (Math.abs(err) < 1) {
        startLag.samples.push(err);
        if (startLag.samples.length > 40) startLag.samples.shift();
        const sorted = [...startLag.samples].sort((x, y) => x - y);
        const med = sorted[Math.floor(sorted.length / 2)];
        startLag.est = Math.max(0, Math.min(0.25, startLag.est + med * 0.5));   // gentle correction
        startLag.lastErr = err;
      }
    }, { once: true });
    duckFrom = due.start - 0.1;
    duckUntil = due.end + 0.25;
    setOriginalVolume(settings.duckVolume);
    audio.onended = () => {
      me.ended = true;
      if (current === me) { current = null; setOriginalVolume(settings.originalVolume); }
    };
    audio.play().catch((e) => { log('play blocked', e); current = null; setOriginalVolume(settings.originalVolume); });
    if (settings.subtitles) showLine(clip.text, natural / rate * clip.speed);
  }

  // ---------------- buffering (pause until voiced lines are ready) ----------------
  let holding = false;
  let holdSince = 0;
  const HOLD_AHEAD = 0.6;     // pause this many seconds before an unready line
  // Resume only with a real buffer, so it doesn't play 2 s and pause again:
  // every line in the next BUFFER_SECONDS is voiced, or RESUME_LINES in a row are, or MAX_WAIT passed.
  const BUFFER_SECONDS = 8;
  const RESUME_LINES = 3;
  const MAX_WAIT = 45;

  function nextLines(t, n) {
    return lines.filter((l) => !played.has(l.i) && l.start >= t - 0.05).slice(0, n);
  }

  function manageHold(vid, t) {
    if (holding) {
      const upcoming = lines.filter((l) => !played.has(l.i) && l.start >= t - 0.05);
      const windowSet = upcoming.filter((l) => l.start < t + BUFFER_SECONDS);
      const windowReady = windowSet.every((l) => clips.has(l.i));
      let run = 0;
      for (const l of upcoming) { if (!clips.has(l.i)) break; run++; }
      const waited = (Date.now() - holdSince) / 1000;
      if (windowReady || run >= RESUME_LINES || waited > MAX_WAIT) {
        holding = false;
        hideHold();
        vid.play().catch(() => {});
      } else {
        showHold(windowSet.filter((l) => clips.has(l.i)).length, windowSet.length);
      }
      return true;
    }
    if (vid.paused) return false;
    const next = nextLines(t, 1)[0];
    if (next && next.start - t < HOLD_AHEAD && !clips.has(next.i)) {
      holding = true;
      holdCount++;
      holdSince = Date.now();
      vid.pause();
      lastPositionPost = 0; // ask the engine right away
      showHold(0, lines.filter((l) => !played.has(l.i) && l.start >= t - 0.05 && l.start < t + BUFFER_SECONDS).length);
      return true;
    }
    return false;
  }

  let holdBox = null;
  function showHold(done, total) {
    if (!holdBox) {
      holdBox = document.createElement('div');
      Object.assign(holdBox.style, {
        position: 'fixed', top: '14%', left: '50%', transform: 'translateX(-50%)', zIndex: '2147483647',
        pointerEvents: 'none', font: '600 15px system-ui,sans-serif', color: '#fff',
        background: 'rgba(244,117,33,.85)', padding: '6px 14px', borderRadius: '20px',
      });
    }
    const host = document.fullscreenElement && document.fullscreenElement.tagName !== 'VIDEO' ? document.fullscreenElement : document.body;
    if (holdBox.parentNode !== host) host.appendChild(holdBox);
    holdBox.textContent = `Preparing English voices… ${done}/${total}`;
    holdBox.style.display = 'block';
  }
  function hideHold() { if (holdBox) holdBox.style.display = 'none'; }

  // ---------------- overlay + status ----------------
  let box = null, boxTimer = null;
  function showLine(text, secs) {
    if (!box) {
      box = document.createElement('div');
      Object.assign(box.style, {
        position: 'fixed', left: '50%', bottom: '16%', transform: 'translateX(-50%)', maxWidth: '80vw',
        zIndex: '2147483647', pointerEvents: 'none', font: '600 clamp(16px,2.2vw,30px)/1.3 system-ui,sans-serif',
        color: '#ffd9b3', background: 'rgba(0,0,0,.55)', padding: '.15em .6em', borderRadius: '8px', textAlign: 'center',
      });
    }
    const host = document.fullscreenElement && document.fullscreenElement.tagName !== 'VIDEO' ? document.fullscreenElement : document.body;
    if (box.parentNode !== host) host.appendChild(box);
    box.textContent = text;
    box.style.display = text ? 'block' : 'none';
    clearTimeout(boxTimer);
    boxTimer = setTimeout(() => { box.style.display = 'none'; }, Math.max(1500, secs * 1000 + 300));
  }

  function status(text, phase) {
    chrome.runtime.sendMessage({ target: 'background', type: 'status', text, phase }).catch(() => {});
  }

  // Crunchyroll's player can freeze when its position is changed by script while playing.
  // Safe sequence: pause, set the time, wait for 'seeked' and enough data, play, verify it advances.
  async function safeSeek(vid, t) {
    // Crunchyroll's player (Bitmovin) ignores direct changes to video.currentTime and keeps buffering
    // around its own position, so seek through the page's own timeline slider, like a user would:
    // mousedown, set the value with the native setter, input + change, mouseup.
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
    let inp = null;
    for (let k = 0; k < 30 && !(inp = document.querySelector('input.timeline-slider, input[aria-label="Video timeline"]')); k++) await sleep(500);
    if (!inp) { engine('POST', '/debug/status', { role: isScout ? 'scout' : 'main', mode: 'seek-no-slider' }).catch(() => {}); return false; }
    const setVal = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
    for (let attempt = 0; attempt < 3; attempt++) {
      const ev = (type, Ctor = Event) => inp.dispatchEvent(new Ctor(type, { bubbles: true, cancelable: true }));
      ev('pointerdown', PointerEvent); ev('mousedown', MouseEvent);
      setVal.call(inp, String(Math.max(0, Math.min(+inp.max || vid.duration || t, t))));
      ev('input'); ev('change');
      ev('mouseup', MouseEvent); ev('pointerup', PointerEvent);
      for (let k = 0; k < 24; k++) {           // up to 6 s to land
        await sleep(250);
        if (Math.abs(vid.currentTime - t) < 3 && !vid.seeking && vid.readyState >= 3) break;
      }
      if (vid.paused) { await Promise.race([vid.play().catch(() => {}), new Promise((r) => setTimeout(r, 5000))]); }
      const t1 = vid.currentTime;
      await sleep(2000);
      if (Math.abs(vid.currentTime - t) < 6 && vid.currentTime >= t1 + 1 && !vid.paused) return true;
    }
    if (vid.paused) { await Promise.race([vid.play().catch(() => {}), new Promise((r) => setTimeout(r, 5000))]); }   // never leave it paused
    return false;
  }

  // ---------------- comparison recording (helper window) ----------------
  // Plays one scene once (Japanese or official English audio) and streams it to the engine with exact
  // video times. Memory only on the engine side; nothing is saved.
  async function captureMain(lang, t0, dur) {
    isScout = true;
    const say = (state, extra = {}) => engine('POST', '/debug/status', { role: 'capture-' + lang, mode: state, ...extra }).catch(() => {});
    say('capture-start', { t0, dur });
    // recording only: the tab is muted (the audio still reaches the recorder, nothing is heard)
    chrome.runtime.sendMessage({ target: 'scout', type: 'mute-me' }).catch(() => {});
    let prep = false;
    try { prep = sessionStorage.getItem('animedub-capture-prep') === '1'; } catch (_) {}
    if (prep) {   // best-quality preparation: hand over the subtitles first, so the recording lands on this episode
      for (let k = 0; k < 10; k++) { await loadEpisode(); if (lines.length) break; await new Promise((r) => setTimeout(r, 3000)); }
      stopTicker();
    }
    let vid = null;
    for (let k = 0; k < 120 && !(vid = video()); k++) await new Promise((r) => setTimeout(r, 500));
    if (!vid) { chrome.runtime.sendMessage({ target: 'scout', type: 'capture-done', ok: false, reason: 'no video' }); return; }
    const banner = document.createElement('div');
    banner.textContent = `Anime Live Dub: recording ${lang === 'en' ? 'official English' : 'Japanese'} audio for the comparison - leave open`;
    Object.assign(banner.style, { position: 'fixed', top: '0', left: '0', right: '0', zIndex: '2147483647', background: '#3b82f6',
      color: '#fff', font: '600 13px system-ui,sans-serif', padding: '4px 8px', textAlign: 'center', pointerEvents: 'none' });
    (document.body || document.documentElement).appendChild(banner);
    const limit = (p, ms) => Promise.race([Promise.resolve(p).catch(() => {}), new Promise((r) => setTimeout(r, ms))]);
    say('video-found', { visible: document.visibilityState, paused: vid.paused, t: vid.currentTime });
    const cctx = new AudioContext({ latencyHint: 'playback' });
    await limit(cctx.audioWorklet.addModule(chrome.runtime.getURL('sep-worklet.js')), 10000);
    say('audio-ready', { ctx: cctx.state });
    const C = Math.round(6 * cctx.sampleRate);
    const src = cctx.createMediaElementSource(vid);
    const node = new AudioWorkletNode(cctx, 'sep-processor', { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [2],
      channelCount: 2, channelCountMode: 'explicit', processorOptions: { chunkFrames: C, delayFrames: C } });
    const silent = cctx.createGain(); silent.gain.value = 0;
    src.connect(node); node.connect(silent); silent.connect(cctx.destination);
    const T0 = cctx.currentTime;
    let samp = null, first = true, sent = 0, acks = 0, ready = false, finished = false;
    setInterval(() => { if (!vid.paused && !vid.seeking) samp = { c: cctx.currentTime, v: vid.currentTime, r: vid.playbackRate || 1 }; }, 200);
    const port = chrome.runtime.connect({ name: 'separate' });
    port.onMessage.addListener((m) => { if (m.type === 'ready') ready = true; else if (m.type === 'chunk') acks++; });
    const flags = 4 | (lang === 'en' ? 8 : 0);
    node.port.onmessage = (e) => {
      const m = e.data;
      if (m.type !== 'capture' || finished || !samp || vid.paused || !ready) return;
      const vStart = samp.v + (T0 + m.start / cctx.sampleRate - samp.c) * samp.r;
      if (vStart < t0 - 6 || vStart > t0 + dur) return;
      const pcm = new Int16Array(C * 2);
      for (let k = 0; k < C; k++) {
        pcm[2 * k] = Math.max(-32768, Math.min(32767, m.L[k] * 32767));
        pcm[2 * k + 1] = Math.max(-32768, Math.min(32767, m.R[k] * 32767));
      }
      port.postMessage({ type: 'chunk', seq: Math.round(vStart * 1000), sr: cctx.sampleRate, frames: C, reset: first,
        flags, data: toB64(new Uint8Array(pcm.buffer)) });
      first = false; sent++;
    };
    const keep = () => { if (vid.muted) vid.muted = false; if (vid.volume < 0.999) vid.volume = 1; };
    keep();
    const startAt = Math.max(0, t0 - 7);   // a few seconds of lead-in so the model has context
    await limit(cctx.resume(), 5000);
    await limit(vid.play(), 8000);
    if (vid.paused) {
      vid.muted = true; await limit(vid.play(), 5000); await new Promise((r) => setTimeout(r, 300)); vid.muted = false;
    }
    say('play-attempted', { paused: vid.paused, ctx: cctx.state, visible: document.visibilityState, t: vid.currentTime });
    // The player resumes from its own saved position once it starts. Seek after that: pause, move,
    // wait until the player confirms the move ('seeked' and enough data), then play. If seeking fails,
    // record from wherever it plays; the next window then records the same stretch.
    await new Promise((r) => setTimeout(r, 2000));
    let seekOk = Math.abs(vid.currentTime - startAt) < 3 || await safeSeek(vid, startAt);
    say(seekOk ? 'seek-ok' : 'seek-failed', { t: +vid.currentTime.toFixed(1), ready: vid.readyState, seeking: vid.seeking, paused: vid.paused });
    if (!seekOk) {   // fall back: record the stretch the player is actually playing
      if (vid.paused) { await Promise.race([vid.play().catch(() => {}), new Promise((r) => setTimeout(r, 5000))]); }
      t0 = Math.floor(vid.currentTime) + 7;
    }
    let lastT = -1, stuck = 0;
    const iv = setInterval(async () => {
      keep();
      if (Math.abs(vid.currentTime - lastT) < 0.2) {        // stalled (buffering, paused by the player)
        if (++stuck >= 3) { vid.play().catch(() => {}); }
        if (stuck >= 15) { finished = true; clearInterval(iv); say('capture-stalled', { t: vid.currentTime, ready: vid.readyState, seeking: vid.seeking, paused: vid.paused, page: pageError() });
          chrome.runtime.sendMessage({ target: 'scout', type: 'capture-done', ok: false, reason: 'playback stalled' }); return; }
      } else stuck = 0;
      lastT = vid.currentTime;
      const left = Math.max(0, Math.round(t0 + dur + 7 - vid.currentTime));
      chrome.runtime.sendMessage({ target: 'scout', type: 'capture-progress', lang, left, stuck: stuck >= 3 }).catch(() => {});
      say('recording', { t: +vid.currentTime.toFixed(1), sent, acks, ready: vid.readyState, paused: vid.paused, page: pageError() });
      if (vid.currentTime > t0 + dur + 7 || vid.ended) {
        finished = true; clearInterval(iv);
        for (let k = 0; k < 20 && acks < sent; k++) await new Promise((r) => setTimeout(r, 500));
        // leave the account's saved position near where you were watching
        await safeSeek(vid, t0); await new Promise((r) => setTimeout(r, 10000)); vid.pause();
        say('capture-done', { sent, acks, t0 });
        if (prep) {   // store the music-and-effects track, then let Qwen speak the lines; then close this window
          const id = (location.pathname.match(/\/watch\/([^/]+)/) || [])[1];
          await engine('POST', `/prepare/${encodeURIComponent(id)}/store-background`).catch(() => {});
          await engine('POST', `/prepare/${encodeURIComponent(id)}`).catch(() => {});
          try { sessionStorage.removeItem('animedub-capture-prep'); } catch (_) {}
          chrome.runtime.sendMessage({ target: 'scout', type: 'close-me' }).catch(() => {});
          return;
        }
        chrome.runtime.sendMessage({ target: 'scout', type: 'capture-done', ok: sent > 0, actualT0: t0 });
      }
    }, 2000);
  }

  // ---------------- automatic comparison (no popup needed) ----------------
  // Opening a watch URL with #animedub-compare=SECONDS starts the dub in this tab at that position,
  // waits for look-ahead, records the scene in Japanese and official English, posts the result to the
  // engine, puts the saved position back and closes the tab.
  async function autoCompare(sec) {
    const say = (mode, extra = {}) => engine('POST', '/debug/status', { role: 'auto-compare', mode, ...extra }).catch(() => {});
    say('start', { sec });
    chrome.runtime.sendMessage({ target: 'scout', type: 'mute-me' }).catch(() => {});   // nothing audible needed
    let vid = null;
    for (let k = 0; k < 120 && !(vid = video()); k++) await new Promise((r) => setTimeout(r, 500));
    if (!vid) { say('no-video'); return; }
    if (/^en/i.test(playAudioLocale || '')) { say('official-dub-playing'); return; }
    say('video-found', { visible: document.visibilityState, paused: vid.paused, t: vid.currentTime });
    const playT = (ms) => Promise.race([vid.play().catch(() => {}), new Promise((r) => setTimeout(r, ms))]);
    await playT(8000);
    await new Promise((r) => setTimeout(r, 3000));
    const seekOk = await safeSeek(vid, sec);
    say(seekOk ? 'seek-ok' : 'seek-failed', { t: vid.currentTime, paused: vid.paused, visible: document.visibilityState });
    const s = await chrome.storage.local.get('settings');
    settings = { ...settings, ...(s.settings || {}), voiceRemoval: 'lookahead' };
    enabled = true;
    userVolume = null;
    setOriginalVolume(settings.originalVolume);
    aiReconnect();
    await loadEpisode();
    laStart();
    say('dub-started', { lines: lines.length });
    for (let k = 0; k < 90 && !la.healthy; k++) await new Promise((r) => setTimeout(r, 2000));
    say(la.healthy ? 'look-ahead-active' : 'look-ahead-not-active', { lead: la.lead });
    autoCompareRunning = true;
    // same flow as the popup button
    const en = audioVersions.find((v) => /^en/i.test(v.locale));
    if (!en) { say('no-official-english'); return; }
    const t0 = Math.floor(vid.currentTime), dur = 180;
    const jaUrl = location.href.split('#')[0];
    const enUrl = location.origin + location.pathname.replace(/\/watch\/[^/]+/, '/watch/' + en.guid);
    laStop(); vid.pause();
    chrome.runtime.sendMessage({ target: 'scout', type: 'capture', t0, dur, urls: [{ url: jaUrl, lang: 'ja' }, { url: enUrl, lang: 'en' }] });
    say('recording', { t0, dur });
  }
  let autoCompareRunning = false;
  // Test mode (#animedub-test=SECONDS[-DURATION]): dub with look-ahead (default 4 minutes) in a muted tab, then close.
  async function autoTest(sec, dur = 240) {
    const say = (mode, extra = {}) => engine('POST', '/debug/status', { role: 'auto-test', mode, ...extra }).catch(() => {});
    try { sessionStorage.removeItem('animedub-test'); } catch (_) {}
    say('start', { sec });
    chrome.runtime.sendMessage({ target: 'scout', type: 'mute-me' }).catch(() => {});
    let vid = null;
    for (let k = 0; k < 120 && !(vid = video()); k++) await new Promise((r) => setTimeout(r, 500));
    if (!vid) { say('no-video'); return; }
    await Promise.race([vid.play().catch(() => {}), new Promise((r) => setTimeout(r, 8000))]);
    await new Promise((r) => setTimeout(r, 3000));
    await safeSeek(vid, sec);
    const s = await chrome.storage.local.get('settings');
    settings = { ...settings, ...(s.settings || {}), voiceRemoval: 'lookahead' };
    enabled = true; userVolume = null;
    setOriginalVolume(settings.originalVolume);
    aiReconnect();
    await loadEpisode();
    laStart();
    say('dub-started', { lines: lines.length });
    await new Promise((r) => setTimeout(r, dur * 1000));
    say('finished', { t: vid.currentTime, laHealthy: la.healthy, lead: la.lead });
    enabled = false; stopTicker(); aiDisconnect(); laStop(); applyMix(); vid.pause();
    chrome.runtime.sendMessage({ target: 'scout', type: 'close-me' }).catch(() => {});
  }
  async function autoCompareFinish(result) {
    engine('POST', '/debug/status', { role: 'auto-compare', mode: 'finished', ok: !!(result && !result.error) }).catch(() => {});
    const vid = video();
    const back = +((sessionStorage.getItem('animedub-compare') || '').split('-')[0]) || 820;
    enabled = false; stopTicker(); aiDisconnect(); laStop(); applyMix();
    if (vid) { await safeSeek(vid, back); await new Promise((r) => setTimeout(r, 10000)); vid.pause(); }   // saved position back
    try { sessionStorage.removeItem('animedub-compare'); } catch (_) {}
    chrome.runtime.sendMessage({ target: 'scout', type: 'close-me' }).catch(() => {});
  }

  // ---------------- look-ahead mode ----------------
  // A hidden "scout" tab plays the same episode ~60 s ahead and streams its audio to the Dub Engine.
  // The engine cleans it ahead of time; this (main) tab plays the cleaned background in sync with the
  // video, so there is no delay, and the engine measures the original performance for each line.
  let isScout = false;

  // ---- diagnostics: both tabs report their state to the engine log every 2 s ----
  let lastDebug = 0, holdCount = 0;
  function pageError() {
    const t = (document.body && document.body.innerText || '').slice(0, 20000);
    const m = t.match(/(too many (streams|devices).{0,80}|already (watching|streaming).{0,80}|stream limit.{0,80}|something went wrong.{0,80}|playback error.{0,80})/i);
    return m ? m[0].slice(0, 120) : '';
  }
  function reportDebug(role, vid, extra = {}) {
    const g = vid && graphs.get(vid);
    const ai = g && g.ai;
    let peak = null;
    if (g && g.analyser) {
      const b = new Float32Array(g.analyser.fftSize); g.analyser.getFloatTimeDomainData(b);
      let p = 0; for (const x of b) p = Math.max(p, Math.abs(x)); peak = p > 0 ? Math.round(20 * Math.log10(p)) : -999;
    }
    const mode = !enabled ? 'off' : mix.mode;
    engine('POST', '/debug/status', {
      role, mode, t: vid ? +vid.currentTime.toFixed(1) : null, paused: vid ? vid.paused : null,
      muted: vid ? vid.muted : null, vol: vid ? +vid.volume.toFixed(2) : null, videos: document.querySelectorAll('video').length,
      ctx: ctx ? ctx.state : null, srcPeakDb: peak, workletInDb: ai && ai.inRms ? Math.round(20 * Math.log10(ai.inRms)) : null,
      aiHealthy: ai ? ai.healthy : null, aiRtt: ai ? ai.rtt : null, aiSent: ai ? ai.sent : null, aiBack: ai ? ai.recv : null,
      aiError: ai ? ai.error : null, directGain: g ? +g.master.gain.value.toFixed(2) : null,
      la: la.on, laHealthy: la.healthy, laFailed: la.failed, scoutLead: la.lead, syncMs: la.syncMs,
      holds: holdCount, page: pageError(),
      startErrMs: startLag.samples.length ? Math.round(1000 * [...startLag.samples].sort((x, y) => x - y)[Math.floor(startLag.samples.length / 2)]) : null,
      startLagMs: Math.round(1000 * startLag.est),
      modeMs: { la: Math.round(mix.ms['look-ahead']), ai: Math.round(mix.ms['live-ai']), filter: Math.round(mix.ms.filter) }, ...extra,
    }).catch(() => {});
  }

  // ---- scout side ----
  async function scoutMain(startAt, standalone = false) {
    isScout = true;
    log('this tab is the look-ahead scout');
    if (!standalone) {   // after an extension reload an old helper window may be left over: close it
      await new Promise((r) => setTimeout(r, 4000));
      const r = await chrome.runtime.sendMessage({ target: 'scout', type: 'role' }).catch(() => null);
      if (!r || !r.scout) { chrome.runtime.sendMessage({ target: 'scout', type: 'stale' }).catch(() => {}); return; }
    }
    const early = (state) => engine('POST', '/debug/status', { role: 'scout', mode: state, videos: document.querySelectorAll('video').length, page: pageError() }).catch(() => {});
    early('scout-start');
    let waited = 0;
    const earlyIv = setInterval(() => {
      early('scout-waiting-for-video');
      if ((waited += 5) % 30 === 15) chrome.runtime.sendMessage({ target: 'scout', type: 'focus-me' }).catch(() => {});   // player loads only when shown
    }, 5000);
    const waitVideo = async () => { for (let k = 0; k < 120; k++) { const v = video(); if (v && v.readyState >= 1) return v; await new Promise((r) => setTimeout(r, 500)); } return null; };
    const vid = await waitVideo();
    clearInterval(earlyIv);
    if (!vid) { chrome.runtime.sendMessage({ target: 'scout', type: 'failed', reason: 'scout tab: no video' }).catch(() => {}); return; }
    const sctx = new AudioContext({ latencyHint: 'playback' });
    const C = Math.round(6 * sctx.sampleRate);            // 6 s chunks: full separation quality
    let port = null, ready = false, needReset = true, skipNext = false, sent = 0, acks = 0;
    try {
      await sctx.audioWorklet.addModule(chrome.runtime.getURL('sep-worklet.js'));
    } catch (e) {
      chrome.runtime.sendMessage({ target: 'scout', type: 'failed', reason: 'scout tab: audio worklet blocked' }).catch(() => {});
      return;
    }
    const src = sctx.createMediaElementSource(vid);
    const node = new AudioWorkletNode(sctx, 'sep-processor', {
      numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [2], channelCount: 2,
      channelCountMode: 'explicit', processorOptions: { chunkFrames: C, delayFrames: C },
    });
    const silent = sctx.createGain(); silent.gain.value = 0;   // the scout never makes a sound
    src.connect(node); node.connect(silent); silent.connect(sctx.destination);
    const T0 = sctx.currentTime;                              // worklet frame 0 ~ this context time
    // map context time -> video time from recent samples
    let samp = null;
    const sample = () => { if (!vid.paused && !vid.seeking) samp = { c: sctx.currentTime, v: vid.currentTime, r: vid.playbackRate || 1 }; };
    setInterval(sample, 200);
    vid.addEventListener('seeking', () => { needReset = true; skipNext = true; samp = null; });
    vid.addEventListener('pause', () => { needReset = true; skipNext = true; });
    const keepAudible = () => { if (vid.muted) vid.muted = false; if (vid.volume < 0.999) vid.volume = 1; };
    const connect = () => {
      port = chrome.runtime.connect({ name: 'separate' });
      port.onMessage.addListener((m) => { if (m.type === 'ready') ready = true; else if (m.type === 'chunk') acks++; });
      port.onDisconnect.addListener(() => { port = null; ready = false; setTimeout(connect, 3000); });
    };
    connect();
    node.port.onmessage = (e) => {
      const m = e.data;
      if (m.type !== 'capture') return;
      keepAudible();
      if (skipNext || !samp || vid.paused) { skipNext = false; return; }
      const ctxStart = T0 + m.start / sctx.sampleRate;
      const vStart = samp.v + (ctxStart - samp.c) * samp.r;
      if (vStart < 0 || !port || !ready) return;
      const pcm = new Int16Array(C * 2);
      for (let k = 0; k < C; k++) {
        pcm[2 * k] = Math.max(-32768, Math.min(32767, m.L[k] * 32767));
        pcm[2 * k + 1] = Math.max(-32768, Math.min(32767, m.R[k] * 32767));
      }
      // flags: 2 = scout chunk (+1 = context reset); seq = video time of the chunk start in ms
      port.postMessage({ type: 'chunk', seq: Math.round(vStart * 1000), sr: sctx.sampleRate, frames: C,
        reset: needReset, scout: true, data: toB64(new Uint8Array(pcm.buffer)) });
      needReset = false; sent++;
    };
    // follow the main tab: stay 45-90 s ahead of it
    let lastFollow = Date.now(), seekedAt = 0, badReads = 0;
    const banner = document.createElement('div');
    banner.textContent = 'Anime Live Dub helper - leave this window open (it prepares the dub ahead)';
    Object.assign(banner.style, { position: 'fixed', top: '0', left: '0', right: '0', zIndex: '2147483647', background: '#f47521',
      color: '#fff', font: '600 13px system-ui,sans-serif', padding: '4px 8px', textAlign: 'center', pointerEvents: 'none' });
    (document.body || document.documentElement).appendChild(banner);
    let playError = '';
    const startPlay = async () => {
      try { await sctx.resume(); } catch (e) { playError = 'audio context: ' + e.message; }
      try { keepAudible(); await vid.play(); playError = ''; return; } catch (e) { playError = 'play with sound blocked: ' + (e && e.message); }
      // autoplay rule: start muted, then unmute once playing (allowed for sites with media engagement)
      try { vid.muted = true; await vid.play(); await new Promise((r) => setTimeout(r, 300)); vid.muted = false;
        if (vid.muted || vid.paused) playError += ' | unmute after start failed'; else playError = ''; }
      catch (e) { playError += ' | muted play also blocked: ' + (e && e.message); }
    };
    await startPlay();
    // let the player finish its own start-up and resume-position jump before we move it
    {
      let prev = vid.currentTime, steady = 0;
      for (let k = 0; k < 30 && steady < 3; k++) {
        await new Promise((r) => setTimeout(r, 1000));
        const adv = vid.currentTime - prev;
        steady = !vid.paused && adv > 0.5 && adv < 1.6 ? steady + 1 : 0;
        prev = vid.currentTime;
      }
      engine('POST', '/debug/status', { role: 'scout', mode: steady >= 3 ? 'scout-player-started' : 'scout-player-not-steady', t: +vid.currentTime.toFixed(1), paused: vid.paused, ready: vid.readyState, visible: document.visibilityState }).catch(() => {});
    }
    let seeking = false;
    if (startAt || standalone) {
      seeking = true;
      const ok = await safeSeek(vid, Math.max(0, standalone ? startAt : startAt + 60));
      seeking = false; needReset = true; skipNext = true;
      engine('POST', '/debug/status', { role: 'scout', mode: ok ? 'scout-seek-ok' : 'scout-seek-failed', t: +vid.currentTime.toFixed(1), ready: vid.readyState, paused: vid.paused }).catch(() => {});
    }
    chrome.runtime.onMessage.addListener((m) => {
      if (m.type !== 'scout-follow') return;
      lastFollow = Date.now();
      const lead = vid.currentTime - m.t;
      if (seeking) return;
      // Every jump leaves a gap in the cleaned background, so only jump when the helper is really out of
      // range (under 15 s or over 120 s ahead) for 3 readings in a row, and say why.
      const out = m.playing && (lead < 15 || lead > 120);
      badReads = out ? badReads + 1 : 0;
      if (badReads >= 3 && Date.now() - seekedAt > 10000 && vid.duration && m.t + 60 < vid.duration) {
        badReads = 0;
        const before = vid.currentTime;
        seeking = true; seekedAt = Date.now(); needReset = true; skipNext = true;
        safeSeek(vid, Math.min(vid.duration - 1, m.t + 60)).then((ok) => { seeking = false; needReset = true; skipNext = true;
          engine('POST', '/debug/status', { role: 'scout', mode: ok ? 'scout-reseek-ok' : 'scout-reseek-failed',
            reason: `lead ${lead.toFixed(1)} s (helper ${before.toFixed(1)}, main ${(+m.t).toFixed(1)})`, t: +vid.currentTime.toFixed(1) }).catch(() => {}); });
        return;
      }
      if (lead > 90 && !vid.paused) vid.pause();
      else if (lead < 80 && vid.paused && !vid.ended) startPlay();
    });
    setInterval(() => engine('POST', '/debug/status', {
      role: 'scout', mode: 'scout', t: +vid.currentTime.toFixed(1), paused: vid.paused, muted: vid.muted,
      ready: vid.readyState, ctx: sctx.state, wsReady: ready, sent, acks, page: pageError(), playError,
      visible: document.visibilityState,
      error: vid.error ? String(vid.error.message || vid.error.code) : '',
    }).catch(() => {}), 2000);
    // stall watchdog: playing but no new audio chunk for 20 s (seen in tests: readyState stuck at 2 while the
    // window was hidden behind others) -> nudge playback and ask to be shown for a moment (test runs only)
    {
      let lastSent = 0, lastChange = Date.now(), lastAsk = 0;
      setInterval(() => {
        if (sent !== lastSent || vid.paused || seeking) { lastSent = sent; lastChange = Date.now(); return; }
        if (Date.now() - lastChange > 20000 && Date.now() - lastAsk > 60000) {
          lastAsk = Date.now();
          startPlay();
          chrome.runtime.sendMessage({ target: 'scout', type: 'stalled' }).catch(() => {});
        }
      }, 5000);
    }
    // the main tab stopped sending positions: pause (background.js closes the tab when the dub stops)
    if (!standalone) setInterval(() => { if (Date.now() - lastFollow > 20000 && !vid.paused) vid.pause(); }, 5000);
    // can't play (e.g. account stream limit): report so the main tab falls back
    setTimeout(() => {
      if (sent === 0) chrome.runtime.sendMessage({ target: 'scout', type: 'failed',
        reason: vid.paused ? 'second stream did not start (account limit or autoplay blocked)' : 'no audio captured in scout tab' }).catch(() => {});
    }, 30000);
  }

  // ---- main side ----
  const la = { on: false, buffers: new Map(), fetching: new Set(), sched: new Map(), out: null, healthy: false,
    syncMs: 0, scoutOk: false, failed: null, lead: 0, lastPos: 0 };
  const SEG = 2;   // seconds per background segment

  function laWanted() { return enabled && settings.voiceRemoval === 'lookahead' && !la.failed; }

  async function laStart() {
    if (!laWanted() || la.on) return;
    la.on = true;
    // a prepared episode has its music-and-effects track made ahead: no helper window, no live voice removal
    const pb = await engine('GET', `/prepare/${encodeURIComponent(episodeId)}/bg`).catch(() => null);
    const pbd = pb && (pb.data || pb);
    if (pbd && pbd.ready) {
      la.prepared = true;
      reportDebug('main', video(), { event: 'prepared background track (no helper window)' });
      return;
    }
    la.prepared = false;
    const r = await chrome.runtime.sendMessage({ target: 'scout', type: 'open', url: location.href.split('#')[0], t: (video() || {}).currentTime || 0 }).catch((e) => ({ ok: false, error: String(e) }));
    if (!r || !r.ok) { la.failed = 'could not open the scout tab' + (r && r.error ? ': ' + r.error : ''); la.on = false; }
    reportDebug('main', video(), { event: la.failed ? 'look-ahead start failed' : 'scout tab opened' });
  }
  function laStop() {
    if (!la.on) return;
    la.on = false;
    laFlush();
    if (la.prepared) { la.prepared = false; return; }
    chrome.runtime.sendMessage({ target: 'scout', type: 'close' }).catch(() => {});
  }
  function laFlush() {
    for (const s of la.sched.values()) { try { s.src.stop(); } catch (_) {} }
    la.sched.clear();
    la.healthy = false;
  }

  async function laFetch(k) {
    la.fetching.add(k);
    try {
      const r = await engine('GET', `/bg/${encodeURIComponent(episodeId)}?t=${k * SEG}&dur=${SEG}&react=${settings.keepReactions === false ? 0 : 1}`);
      if (r && r.ok && r.audio) {
        const bytes = Uint8Array.from(atob(r.audio), (c) => c.charCodeAt(0));
        la.buffers.set(k, await ctx.decodeAudioData(bytes.buffer));
      }
    } catch (_) { /* not ready yet */ } finally { la.fetching.delete(k); }
  }

  // called every 100 ms from tick()
  function laTick(vid, g) {
    if (!la.on || !g) { la.healthy = false; return; }
    const now = Date.now();
    if (!la.prepared && now - la.lastPos > 1000) {
      la.lastPos = now;
      chrome.runtime.sendMessage({ target: 'scout', type: 'position', t: vid.currentTime, playing: !vid.paused && !holding, rate: vid.playbackRate })
        .then((r) => {
          if (r && r.failed && !la.failed) {
            la.failed = r.failed; laStop();
            if ((la.retries = (la.retries || 0) + 1) <= 3) setTimeout(() => { la.failed = null; laStart(); }, 60000);
          }
        }).catch(() => {});
    }
    if (!la.out) { la.out = ctx.createGain(); la.out.gain.value = 0; la.out.connect(bgBus()); }
    const vt = vid.currentTime, k0 = Math.floor(vt / SEG);
    for (let k = k0; k <= k0 + 3; k++) if (!la.buffers.has(k) && !la.fetching.has(k)) laFetch(k);
    for (const k of la.buffers.keys()) if (k < k0 - 2) la.buffers.delete(k);
    if (vid.paused || holding || vid.seeking) { laFlush(); return; }
    const rate = vid.playbackRate || 1;
    const lat = (ctx.outputLatency || 0) + (ctx.baseLatency || 0);
    // drift check on the segment that should be playing now
    const cur = la.sched.get(k0);
    if (cur) {
      // what is heard right now was emitted 'lat' ago: buffer position = offset + (now - lat - when) * rate
      const pos = (ctx.currentTime - lat - cur.when) * rate + cur.offset;
      const err = pos - (vt - k0 * SEG);
      la.syncMs = Math.round(err * 1000);
      if (Math.abs(err) > 0.04) laFlush();
    }
    // schedule current + next segment
    let ok = true;
    for (let k = k0; k <= k0 + 1; k++) {
      if (la.sched.has(k)) continue;
      const buf = la.buffers.get(k);
      if (!buf) { if (k === k0) ok = false; continue; }
      const segStart = k * SEG;
      let when, offset;
      if (segStart > vt + lat * rate) {          // future segment: start it so it is heard exactly on time
        when = ctx.currentTime + (segStart - vt) / rate - lat; offset = 0;
      } else {                                   // already due: start now, further in by the output latency
        when = ctx.currentTime; offset = vt - segStart + lat * rate;
      }
      if (offset >= buf.duration) continue;
      const src = ctx.createBufferSource();
      src.buffer = buf; src.playbackRate.value = rate;
      src.connect(la.out);
      src.start(when, offset);
      la.sched.set(k, { src, when, offset });
      src.onended = () => { if (la.sched.get(k) && la.sched.get(k).src === src) la.sched.delete(k); };
    }
    la.healthy = ok && la.sched.has(k0);
  }

  function laStatus() {
    if (settings.voiceRemoval !== 'lookahead') return '';
    if (la.failed) return ` - look-ahead off (${la.failed}), using live AI`;
    if (la.healthy) return ` - voice removal: look-ahead (scout ${la.lead}s ahead, sync ${la.syncMs} ms)`;
    return ` - look-ahead: waiting for the scout (${la.lead}s ahead)`;
  }

  // ---------------- control from popup ----------------
  chrome.runtime.onMessage.addListener((m, _s, reply) => {
    if (m.type === 'subdub-start') {
      settings = { ...settings, ...(m.settings || {}) };
      enabled = true;
      userVolume = null;
      setOriginalVolume(settings.originalVolume);
      if (isScout) { reply({ ok: false, scout: true }); return true; }
      if (/^en/i.test(playAudioLocale || '')) { reply({ ok: false, official: true }); return true; }
      aiReconnect();
      loadEpisode().then(() => {
        laStart();
        reply({ ok: true, lines: lines.length, languages: Object.keys(subtitleSources) });
      });
      return true;
    }
    if (m.type === 'subdub-stop') {
      enabled = false;
      stopTicker();
      if (holding) { holding = false; hideHold(); }
      duckOn = false; duckUntil = 0;
      aiDisconnect();
      laStop();
      applyMix(); // enabled=false -> mixer back to transparent, full volume
      const vid = video();
      if (vid && userVolume != null && !graphs.get(vid)) vid.volume = userVolume;
      userVolume = null;
      if (box) box.style.display = 'none';
      reply({ ok: true });
    }
    if (m.type === 'subdub-settings') {
      settings = { ...settings, ...(m.settings || {}) };
      if (settings.voiceRemoval === 'filter') aiDisconnect(); else aiReconnect();
      if (enabled && !current) setOriginalVolume(settings.originalVolume);
    }
    if (m.type === 'compare-start') {
      const vid = video();
      const en = audioVersions.find((v) => /^en/i.test(v.locale));
      if (!vid || !episodeId) { reply({ ok: false, error: 'Start the dub on this episode first.' }); return; }
      if (!en) { reply({ ok: false, error: 'This episode has no official English audio on Crunchyroll.' }); return; }
      const t0 = Math.floor(vid.currentTime), dur = m.dur || 180;
      const jaUrl = location.href.split('#')[0];
      const enUrl = location.origin + location.pathname.replace(/\/watch\/[^/]+/, '/watch/' + en.guid);
      laStop();   // frees one Crunchyroll stream for the recording window
      vid.pause();
      chrome.runtime.sendMessage({ target: 'scout', type: 'capture', t0, dur, urls: [{ url: jaUrl, lang: 'ja' }, { url: enUrl, lang: 'en' }] });
      status(`Comparison: recording ${Math.round(dur / 60)} min of Japanese, then official English audio (about ${Math.round(2 * dur / 60) + 1} min)...`, 'loading');
      reply({ ok: true, t0, dur });
      return;
    }
    if (m.type === 'compare-progress') {
      const what = m.lang === 'en' ? 'official English' : 'Japanese';
      status(`Comparison step ${m.step || '?'} of ${m.steps || 2}: recording ${what} audio${m.left != null ? `, about ${m.left} s left` : ''}${m.stuck ? ' (playback stalled, retrying)' : ''}. Keep the blue window open.`, 'loading');
    }
    if (m.type === 'compare-done') {
      const v = video();
      if (v && enabled && v.paused) v.play().catch(() => {});   // resume the episode
      laStart();
      engine('GET', `/compare/${encodeURIComponent(episodeId)}?t0=${m.t0}&dur=${m.dur}`).then((r) => {
        const d = r && r.ok ? r.data : null;
        chrome.storage.session.set({ compare: d });
        if (autoCompareRunning) autoCompareFinish(d);
        status(d && !d.error ? 'Comparison ready: open the popup to see it.' : 'Comparison failed: ' + ((d && d.error) || 'engine error'), d && !d.error ? 'running' : 'error');
      });
    }
    if (m.type === 'subdub-probe') {
      reply({ ok: true, languages: Object.keys(subtitleSources), haveText: !!subtitleText, enabled, lines: lines.length });
    }
  });

  // After the extension updates itself, refresh this page once so the new code runs here too.
  const reloadOnce = () => {
    try {
      const last = +sessionStorage.getItem('animedub-reloaded') || 0;
      if (Date.now() - last < 60000) return;
      sessionStorage.setItem('animedub-reloaded', String(Date.now()));
    } catch (_) {}
    setTimeout(() => location.reload(), 1200);
  };
  chrome.runtime.onMessage.addListener((m) => { if (m && m.type === 'ext-updated') reloadOnce(); });
  setInterval(() => { try { if (!chrome.runtime || !chrome.runtime.id) reloadOnce(); } catch (_) { reloadOnce(); } }, 3000);
  // wake the extension's background every 20 s so it notices updates (it sleeps when idle)
  setInterval(() => { try { chrome.runtime.sendMessage({ target: 'ping' }).catch(() => {}); } catch (_) {} }, 20000);

  // Is this tab the hidden look-ahead scout opened by the extension?
  // (asked a few times: the background may still be recording the new tab's id when this runs)
  (async () => {
    let test = null;
    // #animedub-register[=prepare]: only hand the subtitles to the engine (optionally start the best-quality
    // preparation); the video is paused so your Crunchyroll watch position is not changed
    if (/animedub-register/.test(location.hash)) {
      const reg = async () => {
        let v = null;
        for (let k = 0; k < 60 && !(v = video()); k++) await new Promise((r) => setTimeout(r, 500));
        if (v) { v.pause(); setTimeout(() => v.pause(), 3000); }
        // the player may fetch the subtitles a few seconds after the page loads: retry for up to 30 s
        for (let k = 0; k < 10; k++) {
          await loadEpisode();
          if (lines.length) break;
          await new Promise((r) => setTimeout(r, 3000));
        }
        stopTicker();
        const id = (location.pathname.match(/\/watch\/([^/]+)/) || [])[1];
        if (id && /animedub-register=prepare/.test(location.hash)) await engine('POST', '/prepare/' + encodeURIComponent(id));
        const depth = +((location.hash.match(/animedub-register=(?:prepare|queue)-(\d+)/) || [])[1] || 0);
        if (id && depth) {                    // opened by the prepare-ahead queue: queue the one after, then close
          await reportNext(id, depth + 1);
          setTimeout(() => chrome.runtime.sendMessage({ target: 'scout', type: 'close-me' }).catch(() => {}), 4000);
        }
        engine('POST', '/debug/status', { role: 'register', mode: 'done', id, lines: lines.length }).catch(() => {});
      };
      reg();
      return;
    }
    try { test = sessionStorage.getItem('animedub-test'); } catch (_) {}
    if (test) { autoTest(+test.split('-')[0] || 0, +test.split('-')[1] || 240); return; }
    let auto = null;
    try { auto = sessionStorage.getItem('animedub-compare'); } catch (_) {}
    if (auto) { autoCompare(+auto.split('-')[0] || 0); return; }
    let cap = null;
    try { cap = sessionStorage.getItem('animedub-capture') || (location.hash.match(/animedub-capture=((ja|en)-\d+-\d+)/) || [])[1]; } catch (_) {}
    if (cap) { const [lang, t0, dur] = cap.split('-'); captureMain(lang, +t0, +dur); return; }
    let mark = null;
    try { mark = sessionStorage.getItem('animedub-scout') || (location.hash.match(/animedub-scout=(\d+-\d+)/) || [])[1]; } catch (_) {}
    if (mark) { const [mainId, t] = mark.split('-'); scoutMain(+t || 0, mainId === '0'); return; }
    for (let k = 0; k < 5 && !isScout && !enabled; k++) {
      const r = await chrome.runtime.sendMessage({ target: 'scout', type: 'role' }).catch(() => null);
      if (r && r.scout) { scoutMain(r.startAt || 0); return; }
      await new Promise((res) => setTimeout(res, 2000));
    }
  })();

  // Crunchyroll is a single-page app: reload subtitles when the episode changes.
  let lastPath = location.pathname;
  setInterval(() => {
    if (location.pathname !== lastPath) {
      lastPath = location.pathname;
      lines = [];
      stopCurrent();
    }
  }, 1000);
})();
