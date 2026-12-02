# KotoDub launch kit (drafts: nothing here is posted)

## GitHub repo settings (do on launch day)
- **Description:** Free, open source English dub for subtitled anime. A voice for every character, made on your own PC. Chrome extension + local AI.
- **Website:** https://asrith-09.github.io/KotoDub/
- **Topics:** anime, dubbing, text-to-speech, tts, voice-cloning, chrome-extension, crunchyroll, ollama, local-ai, chatterbox, qwen3-tts, demucs, windows, nvidia, open-source
- **Social preview image:** Settings → General → Social preview → upload `docs/img/social.png`
- **Pages:** Settings → Pages → Deploy from branch → `main` / `/docs`
- **Turn on:** Issues, Discussions (Q&A helps beginners), and a pinned issue "Tested on my PC" for people to report their GPU.
- **First release:** tag `v1.0.0`. GitHub Actions builds `KotoDub-Setup.exe` and the zip automatically.

## Before posting anywhere
1. Record a 20 to 40 second demo: the same scene with Japanese audio, then with the KotoDub dub. Show only a short clip
   (fair use is safest with a few seconds of an episode), and say the show name in the post rather than showing a logo.
   Save as `docs/img/demo.gif` (under 10 MB) and an MP4 for Reddit/X.
2. Make sure Setup.exe installs cleanly on a second PC or a fresh Windows user account.
3. The README is the landing page: the demo GIF must be at the top.

## Where to post (in this order, one per day)
| Where | Why | Note |
|---|---|---|
| r/LocalLLaMA | Loves local AI projects, most likely to star | Lead with "runs on a 6 GB laptop GPU" |
| Hacker News (Show HN) | Big traffic spike | Post Tue to Thu, 8 to 10 AM US Eastern; reply to every comment |
| r/selfhosted, r/opensource | Open source fans | |
| r/Crunchyroll / r/anime | The real users | Check each subreddit's self-promotion rules first; r/anime only allows it in specific threads |
| X / Bluesky | Demo clips spread well | Tag @ResembleAI, @Alibaba_Qwen, @ollama (they often repost projects using their models) |
| Product Hunt | Extra reach | Later, once the Chrome Web Store version exists |

## Draft: Show HN
**Title:** Show HN: KotoDub – a local, per-character English dub for subtitled anime

I wanted to watch anime that never got an English dub, so I built a Chrome extension plus a local engine that dubs it
live. It reads the episode's English subtitles, a small local LLM (Ollama) works out who is speaking and their emotion
and rewrites each line as spoken dialogue, then Chatterbox or Qwen3-TTS gives each character their own consistent voice.
Demucs removes the Japanese voices so the music and effects stay. Lines are time-fitted to the subtitle slots.

Everything runs on a 6 GB laptop GPU (RTX 4050), with no cloud and no account. There's a one-click Windows installer, and the
code is MIT. It works on Crunchyroll today, and I'd love help with other sites, AMD GPUs and other languages.

Repo: https://github.com/Asrith-09/KotoDub

## Draft: r/LocalLLaMA
**Title:** I made a free, fully local English dub for anime: per-character voices on a 6 GB GPU (open source)

[demo video]

What it does: a Chrome extension reads the English subtitles of the episode you're watching, and a local engine turns
them into an English dub with a different voice per character, keeping the music and sound effects.

Stack: Ollama (qwen2.5 1.5B by default) for speaker, emotion and dub-style rewrite → Chatterbox turbo for the live voice
or Qwen3-TTS 1.7B VoiceDesign for prepared best quality → Demucs to strip the Japanese voices → PANNs to keep laughs and gasps.
It fits in 6 GB of VRAM. You can optionally use an API key for better translation (a few cents per episode).

Windows installer, MIT licence: https://github.com/Asrith-09/KotoDub
Feedback very welcome, especially voice quality on other GPUs.

## Draft: X / Bluesky thread
1/ Anime with no English dub? I built KotoDub: a free, open source dub that runs on your own PC. Every character gets their own English voice 🎭 [video]
2/ It reads the official English subtitles, a local LLM figures out who is talking and how they feel, and open voice models speak each line on time, with the music kept 🎵
3/ No cloud, no account, and it runs on a 6 GB laptop GPU. One-click Windows installer → https://github.com/Asrith-09/KotoDub ⭐

## Draft: r/Crunchyroll (check the rules first)
**Title:** I made a free tool that gives sub-only anime an AI English dub (runs on your PC)

Lots of shows here are sub-only, so I built a free, open source extension that makes an English dub from the English
subtitles while you watch. Each character gets their own voice, the music stays, and it runs on your own PC (NVIDIA GPU
recommended). It's a fan hobby project, not affiliated with Crunchyroll. Picture install guide: https://asrith-09.github.io/KotoDub/guide.html

## Later: Chrome Web Store
- One-time $5 developer fee (Asrith's account). Users then click "Add to Chrome" and Developer mode is no longer needed.
- Needs: privacy policy page (can be `docs/privacy.html`), store screenshots 1280×800, a 440×280 tile, and a short
  justification for each permission (tabCapture, offscreen, scripting, host access to crunchyroll.com and 127.0.0.1).
- Risk: the store may reject or later remove an extension that modifies a streaming site. Keep the GitHub install path working either way.
