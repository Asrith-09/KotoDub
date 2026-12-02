<p align="center"><img src="docs/img/icon.png" width="96" alt="KotoDub icon"></p>
<h1 align="center">KotoDub</h1>
<p align="center"><b>Watch subtitled Japanese anime with a natural English dub, made on your own PC while you watch.</b><br>
Every character gets their own voice. The music and sound effects stay. Free and open source.</p>

<p align="center">
  <a href="https://github.com/Asrith-09/KotoDub/releases/latest/download/KotoDub-Setup.exe"><b>⬇ Download for Windows</b></a> ·
  <a href="https://asrith-09.github.io/KotoDub/guide.html"><b>📖 Picture guide</b></a> ·
  <a href="https://asrith-09.github.io/KotoDub/">🌐 Website</a>
</p>

<!-- DEMO: put docs/img/demo.gif here once recorded:  <p align="center"><img src="docs/img/demo.gif" width="720"></p> -->

> **New to GitHub?** You don't need an account or any coding. Click **Download for Windows** above, run the file,
> and follow the [picture guide](https://asrith-09.github.io/KotoDub/guide.html). That's it.

## What it does

- 🎭 **A voice for every character.** Kids, girls, old men and villains each get a fitting English voice that stays the same all episode.
- 😲 **Emotion.** Shouting, crying, whispering and laughing come through. Laughs and gasps from the original are kept.
- 🎵 **Keeps the soundtrack.** The Japanese voices are removed, while the music and effects keep playing.
- ⏱ **On time.** Each line plays when its subtitle appears, fitted to the same gap.
- 🔒 **Private and free.** Everything runs on your graphics card. You don't need an account or a subscription.
- ✨ **Best quality mode.** Press "Prepare this episode" and the most human voices are made before you watch.

## Will it run on my PC?

| Your PC | What you get |
|---|---|
| Windows 10/11 + Chrome or Edge | Required |
| NVIDIA graphics card, 6 GB or more | Best-quality voices (about 2 hours per episode to prepare) + live voice |
| NVIDIA graphics card, 4 GB | Live voice ("Fast"). Optional "Best, low memory": slower and lower quality |
| No NVIDIA card | Works, but slowly (not recommended yet) |
| Free disk space | About 20 GB |
| Streaming site | Crunchyroll (episode needs English subtitles). More sites welcome as contributions! |

## Install (about 10 minutes of clicking)

1. **Download** [`KotoDub-Setup.exe`](https://github.com/Asrith-09/KotoDub/releases/latest/download/KotoDub-Setup.exe) and open it.
   If Windows says *"Windows protected your PC"*, click **More info**, then **Run anyway** (the app is new and unsigned, and all the code is here to read).
2. **Click Next, Install, Finish.** A black window then downloads Ollama (the translator), Python and the voice models.
   Leave it open: it takes 20 to 60 minutes the first time. If anything goes wrong, just run setup again.
3. **Add it to Chrome** (3 clicks, Chrome opens the page for you):

| Turn on **Developer mode** | Click **Load unpacked** | Press **Ctrl+V**, Enter, **Select Folder** |
|---|---|---|
| <img src="docs/img/4-developer-mode.webp" alt="Developer mode switch"> | <img src="docs/img/5-load-unpacked.webp" alt="Load unpacked button"> | <img src="docs/img/6-pick-folder.webp" alt="Folder picker"> |

Every step with large pictures: **[picture guide](https://asrith-09.github.io/KotoDub/guide.html)**.

<details>
<summary>Prefer a zip instead of Setup.exe?</summary>

Download `KotoDub.zip` from the [latest release](https://github.com/Asrith-09/KotoDub/releases/latest), right-click it,
choose **Extract All**, then double-click `Install-KotoDub.bat` in the extracted folder.
</details>

## Watch

1. Double-click **Start KotoDub** on your Desktop.
2. Open an episode on Crunchyroll with **Audio: Japanese** and **Subtitles: English**, and press play.
3. Click the orange KotoDub icon in Chrome and press **Start**.

If a character gets the wrong kind of voice (say, a boy who sounds like a man), open **Characters** in the popup and pick
the right type: Man, Woman, Boy, Girl, Child, Old man or Old woman. Characters it isn't sure about are marked "?".

For the most human voices, press **Prepare this episode** and come back when it says *Ready* (about 2 hours per episode on a 6 GB laptop card).

## How it works

```
Crunchyroll tab ──► Chrome extension ──► local engine on 127.0.0.1 ──► English voice mixed into the video
  (English subs)      reads subtitles      1. Ollama: who speaks, emotion, dub-style English
                      plays the voices     2. Chatterbox / Qwen3-TTS: a voice per character
                      at the right time    3. Demucs: removes Japanese voices, keeps music
```

| Folder | What's inside |
|---|---|
| [`extension/`](extension) | The Chrome extension (Manifest V3) |
| [`dub-engine/`](dub-engine) | The local Python engine (FastAPI, Chatterbox, Qwen3-TTS, Demucs) |
| [`installer/`](installer) | `install.ps1` (readable PowerShell), the Inno Setup script for `Setup.exe`, and the uninstaller |
| [`docs/`](docs) | The website and picture guide (GitHub Pages) |

## Privacy

Audio never leaves your PC. If you choose the optional **API key** translation (better translations, not faster voices), only the
episode's subtitle text is sent to that provider. The popup has one key box: an OpenRouter key works for translation and the
cloud voice, a DeepSeek key for translation only. Your key is stored only on your PC and never logged.

There is also an **experimental, untested** paid voice option, "Cloud, paid (experimental)" (Gemini TTS through OpenRouter, your own key,
about $0.15 to $0.25 per episode and it stops before $1). It's off by default. If you turn it on, the dub text is sent to OpenRouter.

## Is this allowed?

KotoDub is a hobby project, **not affiliated with Crunchyroll** or any studio. It works only inside your own logged-in
browser, on episodes you're already watching, and it stores no video. Streaming services' terms often restrict modifying
their content, so use it for personal viewing only, at your own risk, and never to copy or share episodes.

## Help wanted

Star ⭐ the repo if you like it. That's what helps other anime fans find it. Contributions are very welcome:
more streaming sites, AMD/Intel GPU support, more languages, better voices, testing on different PCs.
See [CONTRIBUTING.md](CONTRIBUTING.md).

## Credits and licence

Code: [MIT](LICENSE). Models and datasets keep their own licences: see [CREDITS.md](CREDITS.md).
Built on [Chatterbox](https://github.com/resemble-ai/chatterbox), [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS),
[Demucs](https://github.com/facebookresearch/demucs), [PANNs](https://github.com/qiuqiangkong/audioset_tagging_cnn),
[Ollama](https://ollama.com) and the [VCTK corpus](https://datashare.ed.ac.uk/handle/10283/3443).
