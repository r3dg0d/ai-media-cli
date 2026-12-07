# ai-media-cli

Local-first AI media CLI suite for Vincent ([@r3dg0d](https://github.com/r3dg0d)).

| Command | Role |
| ------- | ---- |
| `text2img` / `img2img` *(Python entry points)* | Qwen-Image-2.1 text → image / edit |
| `text2img-qwen` / `img2img-qwen` *(NixOS wrappers)* | Same Qwen CLIs without shadowing system LLaDA |
| `ai-media image generate / edit` | Local text-to-image and img2img over an explicit [stable-diffusion.cpp runner](docs/local-image.md) |
| `3dai` | Multi-stage 3D asset pipeline (TRELLIS.2, fail-closed) |
| `editvideo` | SCAIL-2 character animation / video jobs |
| `prompt2music` / `aimusic` / `ai-media music` | Local music generation (ACE-Step 1.5, Stable Audio 3, MusicGen, HeartMuLa, YuE2), audio toolkit, stems, jobs |
| `prompt2music-mcp` / `aimusic-mcp` | MCP server exposing music tools to Claude Code, OpenCode, Cursor, VS Code |
| `ai-media doctor` | Environment / GPU / graphics diagnostics |

Model weights are **not** bundled. Shared infrastructure (terminal graphics,
preview, config, Rich UX, nvidia-smi parsing) works without a GPU.

## Workstation PATH note (NixOS / zionsec)

On this machine, **system** `text2img` / `img2img` / `llada-image` come from
**llada-cli** (LLaDA-Image Turbo) via `modules/local-ai-tools.nix`.

ai-media’s Qwen CLIs must **not** be installed as `~/.local/bin/text2img` —
that shadows LLaDA when `~/.local/bin` is prepended in `.bashrc`. Use:

```bash
./scripts/install_qwen_wrappers.sh
# → ~/.local/bin/text2img-qwen
# → ~/.local/bin/img2img-qwen
# → ~/.local/bin/ai-media
# Optional on machines without system LLaDA:
# INSTALL_AS_TEXT2IMG=1 ./scripts/install_qwen_wrappers.sh
```

| Name on PATH | Engine |
| ------------ | ------ |
| `text2img` / `img2img` | LLaDA (Nix system package) |
| `text2img-qwen` / `img2img-qwen` | Qwen-Image-2.1 (this repo + XDG venv) |

## Install

```bash
git clone https://github.com/r3dg0d/ai-media-cli.git
cd ai-media-cli   # or: cd ~/Projects/ai-media
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

Optional Qwen deps (GPU machine):

```bash
./scripts/setup_qwen_env.sh
pip install -e ".[qwen]"
./scripts/install_qwen_wrappers.sh
text2img-qwen --doctor
```

Optional SCAIL-2 / editvideo (GPU machine, weights explicit):

```bash
./scripts/setup_scail_env.sh
./scripts/setup_scail_env.sh --download-weights --convert   # ~82 GiB
./scripts/install_editvideo_wrapper.sh
editvideo doctor
editvideo smoke --example animation_001 --steps 20
```

## Quick examples

```bash
text2img-qwen --help
text2img-qwen --doctor
img2img-qwen --help
3dai --help
editvideo --help
ai-media doctor
```

## NixOS packaging status

| Piece | Status |
| ----- | ------ |
| llada-cli (`text2img`/`img2img`/`llada-image`) | **Already Nix** — thin wrapper → existing LLaDA venv (`local-ai-tools.nix`) |
| aiwmremover | **Already Nix** — same pattern |
| Qwen / TRELLIS / SCAIL engines | **Not fully Nixified** — pip CUDA wheels + custom CUDA exts + multi-GB weights live in XDG venvs; wrappers only |
| Full store packaging of models | **Blocked** — do not re-download huge weights into the Nix store |

Prefer `scripts/install_*_wrapper.sh` over rewriting engines.

## prompt2music — local music generation

*Your words. Your music. Your hardware.* Natural-language prompts and lyrics
become music, made locally with open-weight models. No cloud inference.

```bash
pip install -e ".[mcp]"                         # CLI + MCP server (no torch)
prompt2music doctor
prompt2music models available                   # licences, sizes, tasks
prompt2music backends install ace-step --yes    # isolated venv for the model family
prompt2music models download ace-step-1.5       # shows size + licence, then verifies
prompt2music generate "Beautiful ambient piano with soft strings" \
  --model ace-step-1.5 --duration 20 --output test.wav
claude mcp add prompt2music -- prompt2music-mcp # agents: generate, poll, fetch paths
```

| Model | Tasks | Vocals | Weights licence |
| ----- | ----- | ------ | --------------- |
| ACE-Step 1.5 (+ XL turbo) | text-to-music, song, edit, inpaint | yes | MIT |
| Stable Audio 3 Small-Music / Medium | text-to-music, edit, inpaint, continue | no | Stability AI Community (gated, conditional commercial) |
| MusicGen small/medium/large/melody | text-to-music, continue, melody | no | CC-BY-NC-4.0 (non-commercial) |
| HeartMuLa oss-3B | song | yes | Apache-2.0 |
| YuE2 3B | song (24 GB GPU) | yes | CC-BY-NC-4.0 (non-commercial) |
| Demucs (htdemucs, …) | stem separation | — | MIT |

Also included: prompt enhancement (rule-based, optional local LLM), lyrics
templates and validation, generative continuation, inpainting and editing
where the model supports it, an FFmpeg toolkit (convert, normalise, trim,
fade, loop, mix, duck, waveform, spectrogram), video soundtracks
(`prompt2music soundtrack --video clip.mp4`), a persistent job daemon, a
library with reproducibility sidecars, measured benchmarks, and Nix/Home
Manager modules.

Verification status: the MusicGen and Demucs integrations run against the
real upstream code in CI (tiny random-weight checkpoints). ACE-Step, Stable
Audio 3, HeartMuLa and YuE2 follow upstream's documented API but have not yet
run on real weights. See [docs/music/models.md](docs/music/models.md).

Docs: [docs/music/](docs/music/README.md): installation, models, commands,
MCP, NixOS, performance, troubleshooting.

## Related

Text-to-video lives in its own repo: [r3dg0d/text2video](https://github.com/r3dg0d/text2video).

## Terminal image preview

`TerminalImageRenderer` prefers Kitty graphics protocol, then chafa, then ANSI
blocks, else none (non-TTY). Animations stop cleanly before pixels are written.

## Config

Image commands report invalid generation settings with exit code 2. Backend
readiness and CUDA failures also use code 2; file I/O failures use code 1.
Errors go to stderr even with `--quiet`; use `--debug` for runtime tracebacks.
Aspect ratios must have positive, finite components (for example `16:9`),
and explicit aspect dimensions must be at least 64 pixels (`768x512`).

XDG path: `~/.config/ai-media/config.toml` (created with defaults on first load).

## Status

See [STATUS.md](STATUS.md).

## Cancellation

`text2img`, `img2img`, `3dai`, `editvideo` and `prompt2music` handle Ctrl+C (SIGINT) and SIGTERM
with exit code 130. Interrupts unwind active Python work, then run registered
shutdown callbacks once. Active editvideo/3dai jobs record an `interrupt` stage
with status `cancelled` when their job store remains writable. Interrupting a
preview after completion does not relabel the completed job. editvideo writes `completed` and the output path before asking to open the video, so Ctrl+C during that prompt leaves the finished job completed.

Cancellation does not remove partial outputs or undo side effects. Job records
are best-effort; interruption before job creation or unavailable storage cannot
record cancellation. Native backend calls may delay Python signal delivery;
see [Python signal execution](https://docs.python.org/3/library/signal.html#execution-of-python-signal-handlers).
Real GPU inference and arbitrary backend descendant cleanup are not established
by the CPU-only signal tests.

For an offline, CPU-only comparison when evaluating image restoration,
use [`ai-media image resize`](docs/image-resize.md) with bicubic or Lanczos.
It creates a verified PNG without opening, downloading, or running a model.
