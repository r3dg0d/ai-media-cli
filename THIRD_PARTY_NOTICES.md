# Third-Party Notices

This project (MIT) integrates or documents optional upstream models. Their
weights and licenses are **not** redistributed here. Install separately.

## Qwen-Image-2.1

- Source: https://huggingface.co/Qwen/Qwen-Image-2.1
- License: **Qwen Research License** (non-commercial without separate grant)
- Used by: `text2img`, `img2img`

## TRELLIS.2

- Source: https://github.com/microsoft/TRELLIS.2 · weights `microsoft/TRELLIS.2-4B`
- License: **MIT** (nvdiffrast/nvdiffrec: separate NVIDIA licenses)
- Used by: `trellis` / `3dai` reconstruct

## SCAIL-2

- Source: https://github.com/zai-org/SCAIL-2
- License: code **Apache-2.0** (verify HF card before commercial use)
- Used by: `editvideo` (optional)

## prompt2music music models (optional, downloaded on request)

Weights are never bundled or redistributed. Each download shows and records
its licence.

| Model | Source | Weights licence |
| ----- | ------ | --------------- |
| ACE-Step 1.5 | https://github.com/ace-step/ACE-Step-1.5 · `ACE-Step/Ace-Step1.5` | MIT |
| Stable Audio 3 | https://github.com/Stability-AI/stable-audio-3 · `stabilityai/stable-audio-3-*` | Stability AI Community License (gated; commercial use conditional) |
| MusicGen | https://github.com/facebookresearch/audiocraft · `facebook/musicgen-*` | CC-BY-NC-4.0 (non-commercial) |
| HeartMuLa | https://github.com/HeartMuLa/heartlib · `HeartMuLa/*` | Apache-2.0 |
| YuE2 | https://github.com/multimodal-art-projection/YuE · `m-a-p/YuE2-*` | CC-BY-NC-4.0 with additional creator permission; code Apache-2.0 |
| Demucs | https://github.com/adefossez/demucs · `adefossez/*` | MIT |

Upstream backend code is installed into separate venvs by
`prompt2music backends install` and is not redistributed here.
