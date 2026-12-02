# KotoDub: credits and licences

The code in this repository is MIT licensed (see `LICENSE`). Everything below is made by others. Models are
**downloaded by the setup script on first use** from their official sources; they are not part of this repository
unless marked "shipped".

| What | Used for | Licence | Shipped or downloaded |
|---|---|---|---|
| Chatterbox turbo (Resemble AI) | live English voice | MIT; its built-in Perth audio watermark is kept on | downloaded |
| Perth watermarker (Resemble AI) | watermark in every generated clip | MIT | installed with Chatterbox |
| Qwen3-TTS 1.7B VoiceDesign (Alibaba Qwen) | best-quality voice, prepared ahead | Apache-2.0 | downloaded |
| bitsandbytes (bitsandbytes-foundation) | optional low-memory best quality on 4-5 GB cards (4-bit weights) | MIT | installed only on 4-5 GB cards |
| Open mood clips (voices_open) | delivery of strong emotions in the live voice | Apache-2.0 (generated with Qwen3-TTS 1.7B VoiceDesign from text descriptions of fictional voices; no real person recorded or copied) | shipped |
| Demucs htdemucs (Meta) | removes the Japanese voices, keeps music and effects | MIT (code and weights) | downloaded |
| PANNs CNN14 (Kong et al.) | finds laughs, gasps and other reactions to keep | code MIT, weights CC BY 4.0 | downloaded |
| VCTK corpus (CSTR, University of Edinburgh) | reference clips for the live voice pool | CC BY 4.0 | shipped (short clips) |
| Ollama (optional, installed by the user) | local translation | MIT | not included |
| Qwen2.5 1.5B / 7B Instruct via Ollama | local translation (default 1.5B) | Apache-2.0 | downloaded through Ollama |
| DeepSeek or another OpenAI-compatible API (optional) | faster translation with the user's own key | provider's terms | not included |

## Not for release (kept only on the developer's machine)

| What | Why |
|---|---|
| Expresso dataset clips (Meta) | CC BY-NC 4.0 (non-commercial). Not included. The release uses the open mood clips instead; the developer's own PC still points at Expresso through its personal config.json. |
| EARS dataset clips | CC BY-NC 4.0; only used on the internal listening page. |
| qwen2.5:3b | Qwen Research licence (non-commercial); the release default is qwen2.5:1.5b. |

Thanks to all of these projects.
