// Runs inside the Crunchyroll page itself (before the player loads) and passes
// along the subtitle information the player fetches, so the dub can use the
// official English subtitles with their exact timing.
(() => {
  if (window.__animeDubHook) return;
  // The look-ahead scout window is opened with a marker in the URL; keep it before the app rewrites the URL.
  // A normal page load (no marker in the URL) must never act as a helper, even in a tab that was one before.
  try { const m = location.hash.match(/animedub-scout=(\d+)-(\d+)/); if (m) sessionStorage.setItem('animedub-scout', m[1] + '-' + m[2]); else sessionStorage.removeItem('animedub-scout'); } catch (_) {}
  try { const c = location.hash.match(/animedub-capture=(ja|en)-(\d+)-(\d+)/); if (c) sessionStorage.setItem('animedub-capture', c[1] + '-' + c[2] + '-' + c[3]); else sessionStorage.removeItem('animedub-capture'); if (c && /animedub-capture=[a-z]+-\d+-\d+-prep/.test(location.hash)) sessionStorage.setItem('animedub-capture-prep', '1'); else if (!c) sessionStorage.removeItem('animedub-capture-prep'); } catch (_) {}
  try { const a = location.hash.match(/animedub-compare=(\d+)/); if (a) sessionStorage.setItem('animedub-compare', a[1]); } catch (_) {}
  try { const tt = location.hash.match(/animedub-test=(\d+(?:-\d+)?)/); if (tt) sessionStorage.setItem('animedub-test', tt[1]); } catch (_) {}
  window.__animeDubHook = true;

  const post = (type, data) => window.postMessage({ source: 'anime-dub-hook', type, data }, '*');
  const isPlay = (u) => /\/playback\/v\d+\/[^/]+\/[^/]+\/[^/]+\/play/.test(u) || /\/playback\/v\d+\/.+\/play/.test(u);
  const looksLikeSubs = (t) => typeof t === 'string' && (t.startsWith('[Script Info]') || t.startsWith('WEBVTT') || t.includes('\n[Events]'));

  function inspectJson(url, json) {
    if (!json || typeof json !== 'object') return;
    if (isPlay(url) || json.subtitles || json.captions) {
      post('play', {
        url,
        audioLocale: json.audioLocale || json.audio_locale || null,
        subtitles: json.subtitles || null,
        captions: json.captions || null,
        versions: json.versions || null,
      });
    }
  }

  function inspectText(url, text) {
    if (looksLikeSubs(text)) post('subtitle-file', { url, text });
  }

  // fetch
  const origFetch = window.fetch;
  window.fetch = async function (...args) {
    const res = await origFetch.apply(this, args);
    try {
      const url = typeof args[0] === 'string' ? args[0] : (args[0] && args[0].url) || '';
      if (isPlay(url)) res.clone().json().then((j) => inspectJson(url, j)).catch(() => {});
      else if (/\.(ass|vtt|srt)(\?|$)|subtitle|caption|\.txt(\?|$)/i.test(url)) res.clone().text().then((t) => inspectText(url, t)).catch(() => {});
    } catch (_) {}
    return res;
  };

  // XMLHttpRequest
  const origOpen = XMLHttpRequest.prototype.open;
  XMLHttpRequest.prototype.open = function (method, url, ...rest) {
    this.__dubUrl = String(url);
    return origOpen.call(this, method, url, ...rest);
  };
  const origSend = XMLHttpRequest.prototype.send;
  XMLHttpRequest.prototype.send = function (...args) {
    this.addEventListener('load', () => {
      try {
        const url = this.__dubUrl || '';
        const rt = this.responseType;
        if (rt === '' || rt === 'text') {
          const t = this.responseText;
          if (isPlay(url)) inspectJson(url, JSON.parse(t));
          else inspectText(url, t);
        } else if (rt === 'json' && isPlay(url)) {
          inspectJson(url, this.response);
        }
      } catch (_) {}
    });
    return origSend.apply(this, args);
  };
})();
