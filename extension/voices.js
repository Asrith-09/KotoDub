// Character voice matching: guess what kind of character is talking from the
// pitch and loudness of the Japanese line, then pick a fitting English voice.

// Kokoro voices used for each character type. speed > 1 = brisker delivery.
export const CHARACTER_VOICES = {
  kid:        { label: 'Kid / small child',     voice: 'af_sky',     speed: 1.1 },
  girl:       { label: 'Girl / young woman',    voice: 'af_bella',   speed: 1.05 },
  woman:      { label: 'Woman',                 voice: 'af_heart',   speed: 1.0 },
  youngMan:   { label: 'Boy / young man',       voice: 'am_puck',    speed: 1.05 },
  man:        { label: 'Man',                   voice: 'am_michael', speed: 1.0 },
  deep:       { label: 'Deep / older man',      voice: 'bm_george',  speed: 0.95 },
  angryMan:   { label: 'Shouting man',          voice: 'am_fenrir',  speed: 1.15 },
  angryWoman: { label: 'Shouting woman',        voice: 'af_nicole',  speed: 1.12 },
};

// All Kokoro voices offered for "single voice" mode.
export const ALL_VOICES = [
  ['af_heart', 'Heart (US woman, warm)'], ['af_bella', 'Bella (US woman, bright)'],
  ['af_nicole', 'Nicole (US woman, soft)'], ['af_sky', 'Sky (US, youthful)'],
  ['af_sarah', 'Sarah (US woman)'], ['af_kore', 'Kore (US woman)'], ['af_aoede', 'Aoede (US woman)'],
  ['bf_emma', 'Emma (UK woman)'], ['bf_isabella', 'Isabella (UK woman)'],
  ['am_michael', 'Michael (US man)'], ['am_puck', 'Puck (US young man)'],
  ['am_fenrir', 'Fenrir (US man, strong)'], ['am_echo', 'Echo (US man)'],
  ['bm_george', 'George (UK man, deep)'], ['bm_fable', 'Fable (UK man)'],
];

// Median pitch (Hz) of the voiced parts of a 16 kHz clip, or 0 if unclear.
export function estimatePitch(x, sr = 16000) {
  const N = 1024, hop = 512;
  const minLag = Math.floor(sr / 500), maxLag = Math.floor(sr / 70);
  const pitches = [];
  for (let off = 0; off + N + maxLag < x.length; off += hop) {
    let energy = 0;
    for (let i = 0; i < N; i++) energy += x[off + i] * x[off + i];
    if (energy / N < 1e-5) continue;
    const r = new Float32Array(maxLag + 1);
    let best = 0;
    for (let lag = minLag; lag <= maxLag; lag++) {
      let num = 0, e2 = 0;
      for (let i = 0; i < N; i++) {
        const b = x[off + i + lag];
        num += x[off + i] * b;
        e2 += b * b;
      }
      r[lag] = num / Math.sqrt(energy * e2 + 1e-12);
      if (r[lag] > best) best = r[lag];
    }
    // Take the first strong peak (shortest period) to avoid octave-too-low errors.
    let bestLag = 0;
    for (let lag = minLag + 1; lag < maxLag; lag++) {
      if (r[lag] >= 0.9 * best && r[lag] >= r[lag - 1] && r[lag] >= r[lag + 1]) { bestLag = lag; break; }
    }
    if (best > 0.55 && bestLag) pitches.push(sr / bestLag);
  }
  if (pitches.length < 3) return 0;
  pitches.sort((a, b) => a - b);
  return pitches[Math.floor(pitches.length / 2)];
}

export function rmsDb(x) {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i] * x[i];
  return 10 * Math.log10(s / Math.max(1, x.length) + 1e-12);
}

// Decide the character type. `loudness` is how many dB this line is above the
// running average of recent lines (shouting is clearly louder).
export function pickCharacter(pitch, loudness, previous = 'woman') {
  const shouting = loudness > 6;
  if (!pitch) return previous;
  if (pitch >= 330) return 'kid';
  if (pitch >= 230) return shouting ? 'angryWoman' : 'girl';
  if (pitch >= 180) return shouting ? 'angryWoman' : 'woman';
  if (pitch >= 135) return shouting ? 'angryMan' : 'youngMan';
  if (pitch >= 105) return shouting ? 'angryMan' : 'man';
  return shouting ? 'angryMan' : 'deep';
}
