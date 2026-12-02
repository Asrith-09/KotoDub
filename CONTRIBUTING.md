# Contributing to KotoDub

Thanks for helping! All kinds of help are welcome, including non-code help.

## Easy ways to help (no coding)
- **Test it on your PC** and report how it went in an issue: your graphics card, Windows version and what worked.
- **Report a voice that sounds wrong**, with the show, episode and time.
- **Improve the guide**: unclear steps, better screenshots, translations of the website.

## Code
- `extension/`: Chrome extension (plain JavaScript, Manifest V3, no build step). Load it unpacked from this folder to test.
- `dub-engine/`: Python 3.11 engine. Set it up with `Install-KotoDub.bat`, or by hand:
  `uv venv --python 3.11 .venv` then `uv pip install -r requirements.txt` and `python server.py`.
- `installer/`: PowerShell installer and Inno Setup script. GitHub Actions builds `KotoDub-Setup.exe` on every `v*` tag.
- `docs/`: the website (plain HTML/CSS, served by GitHub Pages from this folder).

Wanted: support for more streaming sites, AMD and Intel GPUs, Linux and macOS, other source and target languages, faster voices.

## Rules
- Only add models, voices and datasets whose licence allows redistribution and commercial use (MIT, Apache-2.0, CC BY, CC0).
  Add every new one to `CREDITS.md`.
- Never commit API keys, `config.json`, logs, prepared episodes or any audio or video taken from a streaming service.
- Keep the popup simple for non-technical users. Put new settings under "Advanced".
- Be kind. See the [Code of Conduct](CODE_OF_CONDUCT.md).
