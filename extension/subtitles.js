// Injected into the video tab: shows the English line over the video,
// including in full screen.
(() => {
  if (window.__animeDubSubs) return;
  window.__animeDubSubs = true;

  const box = document.createElement('div');
  box.id = 'anime-dub-subtitle';
  Object.assign(box.style, {
    position: 'fixed', left: '50%', bottom: '14%', transform: 'translateX(-50%)',
    maxWidth: '80vw', zIndex: '2147483647', pointerEvents: 'none', display: 'none',
    font: '600 clamp(16px, 2.4vw, 34px)/1.3 system-ui, sans-serif', color: '#fff',
    background: 'rgba(0,0,0,0.6)', padding: '0.2em 0.7em', borderRadius: '8px',
    textAlign: 'center', textShadow: '0 1px 3px #000',
  });

  function mount() {
    const fs = document.fullscreenElement;
    const host = fs && fs.tagName !== 'VIDEO' ? fs : (document.body || document.documentElement);
    if (host && box.parentNode !== host) host.appendChild(box);
  }
  document.addEventListener('fullscreenchange', mount);
  mount();

  let timer = null;
  chrome.runtime.onMessage.addListener((m) => {
    if (m.type !== 'dub-subtitle') return;
    // Only the frame that actually has the video player shows subtitles.
    if (!document.querySelector('video')) return;
    mount();
    clearTimeout(timer);
    if (!m.show || !m.text) { box.style.display = 'none'; return; }
    box.textContent = m.text;
    box.style.display = 'block';
    timer = setTimeout(() => { box.style.display = 'none'; }, 6000);
  });
})();
