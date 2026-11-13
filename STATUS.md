# Status — ai-media-cli 0.1.0

Last updated: 2026-10-18 (prompt2music music subsystem)

## Implemented (unit-testable, no GPU)

| Area | Status |
| ---- | ------ |
| Repo layout, MIT license, docs, CI, flake.nix | done |
| XDG config `~/.config/ai-media/config.toml` | done |
| Kitty / chafa / ANSI / none terminal graphics | done |
| media_preview (TTY-safe prompts, imv/xdg-open argv) | done |
| Rich UI + BounceAnimation (stop before render) | done |
| nvidia-smi parse, memory profiles, hardware probe | done |
| Jobs under XDG cache, signals Ctrl+C | done |
| CLI entry points: text2img, img2img, 3dai, editvideo, ai-media | done |
| Full argparse surfaces + `--help` / `--version` / `--doctor` | done |
| Qwen backend pluggable interface + NotInstalled errors | done |
| **Qwen `QwenImage21Pipeline` real generate path** (BF16, CPU offload ≤24GB, CUDA required) | done |
| Native 2K aspect map + `--native-aspect`; RGBA prompt wrap | done |
| Defaults under `~/Pictures/AI/{text2img,img2img}` | done |
| `scripts/setup_qwen_env.sh` → XDG venv + `transformers>=5.17` + NixOS `LD_LIBRARY_PATH` | done |
| TRELLIS backend/export stubs | done |
| 3dai state machine + fail-closed gates + JSON stages | done |
| editvideo runner/preprocess/TUI list + fail-closed | done |
| pytest suite (graphics, preview, config, CLI, jobs, gates, Qwen mocks) | done |
| setup scripts (no weight download by default) | done |

## Needs GPU / local model env

| Area | Notes |
| ---- | ----- |
| Qwen weights on disk | Run `scripts/setup_qwen_env.sh` then optionally `--download-weights` (not done in CI) |
| img2img / multi-ref on GPU | Wired (`image=[PIL…]`); verify on 4090 with offload |
| Prompt enhance via LLM | Currently light local polish only |
| TRELLIS reconstruct | Upstream install + weights |
| editvideo model stages | SCAIL/etc. placeholders; preprocess only |
| 3dai real retopo/bake/texture | Stages write JSON placeholders |
| chafa/imv integration on target box | Detected via PATH in doctor |
| asciinema demos under `demos/casts/` | `.gitkeep` only |

## Non-goals (this foundation)

- Bundling or downloading multi-GB weights in CI
- Cloud inference APIs
- Secrets / credentials

## 2026-09-22 — text2img / img2img working on an RTX 4090 (NixOS)

- Backend: BF16 + `enable_sequential_cpu_offload()` + `use_kv_cache=False` + `true_cfg_scale`
- Proven CLI runs:
  - `text2img` → `~/Pictures/AI/text2img/cli-fox-seed7.png` (512², 8 steps, ~29s)
  - `img2img` → `~/Pictures/AI/img2img/astronaut-watercolor-seed9.png` (1024², 8 steps, ~79s)

## 2026-09-29 — Phase 4 PATH honesty (zionsec)

- System `text2img` / `img2img` = **llada-cli** (do not shadow from `~/.local/bin`).
- Qwen exposed as `text2img-qwen` / `img2img-qwen` via `scripts/install_qwen_wrappers.sh`.
- Umbrella `~/.local/bin/ai-media` → XDG qwen venv `ai-media doctor`.
- Desktop entries: `~/.local/share/applications/matrix-ai-*.desktop` (help/doctor only).
- GitHub: published at https://github.com/r3dg0d/ai-media-cli (`origin` on this clone).
- Full Nix of Qwen/TRELLIS/SCAIL still blocked (CUDA wheels + huge weights); keep venv wrappers.

## 2026-09-22 — preview + TRELLIS stack

- Ghostty/Kitty graphics: `GHOSTTY_*` + `AI_MEDIA_GRAPHICS` + `--graphics`
- imv open fallbacks; `open_image_mode=auto`
- TRELLIS.2 cloned; env with torch/xformers; CUDA exts built (cumesh, flex_gemm, nvdiffrast, o_voxel)
- `3dai doctor` → trellis status **ready** (weights download separate)
- SCAIL-2 cloned; `scripts/setup_scail_env.sh` scaffold (weights not pulled)

## 2026-10-02 — editvideo completion is saved before open

- Finished editvideo jobs are marked `completed` (with the output path) before the open-video prompt. Interrupting that prompt no longer leaves the job at `running`.

## 2026-10-18 — prompt2music (music generation + MCP)

| Area | Status |
| ---- | ------ |
| CLI `prompt2music` / `aimusic` / `ai-media music`, MCP `prompt2music-mcp` / `aimusic-mcp` | done |
| Registry, config (TOML, validated, comment-preserving), doctor, setup wizard | done |
| HF downloader (plan, licence, resume, verify, atomic), import, verify, update, remove | done (fake-Hub tests; real Hub not reachable from dev container) |
| Worker/engine, isolated backend venvs, GPU budget + lock, cancellation | done |
| MusicGen backend | contract-tested with real transformers code + random weights |
| Demucs stems | contract-tested with real demucs code + `demucs_unittest` |
| ACE-Step 1.5, Stable Audio 3, HeartMuLa, YuE2 backends | written to documented upstream API; **not yet run on real weights** |
| Jobs daemon, library, benchmarks, audio toolkit, soundtrack workflow | done |
| MCP server (30 tools, resources, security policy, audit log) | done; real stdio client tests on SDK 2.2 and 1.29 |
| Nix package / HM module / NixOS module | package built + tests pass on nixos-unstable; modules evaluated with stubs |

Still to do on the RTX 4090 workstation (needs GPU + Hugging Face access):
`prompt2music backends install ace-step`, `pytest -m "gpu and network"`,
`prompt2music benchmark --all-installed`. No real-weight benchmark numbers exist
yet.

## 2026-11-13 — hub: catalog, shared jobs, adapters, local LLM, ai-media-mcp

Written and tested in a container with **no GPU, no model weights and no access to huggingface.co**.

| Area | Status |
| ---- | ------ |
| `ai-media catalog/run/jobs/llm/chat/bench/state/adapters` | done; unit and subprocess tests |
| Job worker: GPU lock shared with prompt2music, progress, cancel, lost-worker detection | done; tested with the mock adapter |
| `ai-media-mcp` (16 tools, `--include-music`) | done; discovery and calls verified over stdio with the official client |
| prompt2music through the hub | real run of the `test-tone` diagnostic (CPU); no music model inference |
| Local LLM chat / benchmark | protocol-tested against a fake Ollama / llama.cpp server; **no real model** |
| Qwen, LLaDA, TRELLIS/3dai, SCAIL/editvideo through the hub | argument lists unit-tested; **never executed** (no weights, no GPU) |
| LLaDA flag mapping | unverified: llada-cli was not available; flags are checked against `--help` at run time |
| Catalog revisions | unverified for image/3D/video/LLM entries; run `ai-media catalog refresh` on a machine that can reach Hugging Face |
| Local benchmarks | none recorded; run `ai-media bench run ...` and `ai-media llm bench ...` on the workstation |
