// Shared defaults for the popup and the service worker.
export const DEFAULT_SETTINGS = {
  mode: 'auto',               // 'auto' | 'subs' (Crunchyroll subtitles + Dub Engine) | 'listen'
  locale: 'en-US',            // subtitle language used for the dub
  quality: 'better',          // speech recognition: 'fast' (whisper-base) | 'better' (whisper-small)
  engine: 'ollama',           // translation: 'ollama' (local LLM) | 'chrome' (Chrome on-device) | 'whisper'
  ollamaModel: 'qwen2.5:3b',  // any model you have pulled in Ollama
  voiceMode: 'auto',          // 'auto' = match the character, 'single' = always kokoroVoice
  kokoroVoice: 'af_heart',
  voice: '',                  // basic Chrome voice, only used if the natural voice fails to load
  rate: 1.0,                  // speaking speed multiplier
  originalVolume: 1.0,        // Japanese audio level while the dub runs
  duckVolume: 0,              // Japanese voice level while English speaks (0 = removed)
  voiceRemoval: 'lookahead',         // 'ai' (Dub Engine removes voices, ~1.5 s background delay) or 'filter'
  voiceOffset: -0.08,         // seconds; start each English line this much before/after the subtitle
  subtitles: false,
  keepReactions: true,         // keep the original laughs, gasps and other reactions (look-ahead mode)
};
