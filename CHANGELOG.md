# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Added
- `ai_media.hub`: refreshable model catalog with GPU fit, adapters over the existing CLIs,
  a shared job runner (GPU lock, progress, cancel, recovery), local LLM discovery, streamed
  chat and bounded benchmarks, and a benchmark store. New `ai-media` subcommands: `catalog`,
  `run`, `jobs`, `llm`, `chat`, `bench`, `state`, `adapters`, `caps`.
- `ai-media-mcp`: MCP server for text-to-image, image-to-image, 3D, video editing, music and
  local LLMs. `prompt2music-mcp` is unchanged.
- Docs: `docs/hub/README.md`, `docs/hub/mcp.md`.

## [Unreleased]

### Added

- **prompt2music** music generation subsystem (`ai_media.music`), exposed as
  `prompt2music`, `aimusic`, `ai-media music`, and the MCP servers
  `prompt2music-mcp` / `aimusic-mcp` (stdio default; HTTP bound to localhost,
  bearer token required elsewhere).
- Model registry with upstream-verified capabilities and licences: ACE-Step 1.5
  (+ XL turbo), Stable Audio 3 Small-Music / Medium, MusicGen
  small/medium/large/melody, HeartMuLa oss-3B, YuE2 3B, Demucs stem models.
- Per-backend isolated venvs (`prompt2music backends install`) and a JSON-lines
  worker process with cooperative and forced cancellation.
- Hugging Face downloader: exact-size plans, licence acceptance, revision
  pinning, resumable staging, sha256 / git-blob verification, atomic installs,
  `models import` for local checkpoints.
- SQLite job queue with a detached daemon (warm model reuse, idle unload,
  orphan recovery), library with JSON sidecars, measured benchmarks.
- FFmpeg audio toolkit, prompt enhancement and presets, lyrics tools, video
  soundtrack workflow, GPU/VRAM planning with a cross-process GPU lock.
- Nix package, Home Manager module (settings, systemd user daemon, MCP client
  config) and NixOS module; `scripts/install_music_wrappers.sh`.
- `ai-media doctor` reports a prompt2music summary.

### Changed

- NixOS driver library path helper moved to `ai_media.shared.nixos`; editvideo
  uses it (behaviour unchanged).
- `tests/test_signal_cli.py` prepends `src/` to `PYTHONPATH` instead of
  replacing it, so the suite also passes under Nix.

### Fixed

- editvideo persists a completed job, including its output path, before the
  open-video prompt. Ctrl+C during that prompt no longer leaves the finished
  job stuck at `running`, and a prompt error cannot relabel it failed.

- SIGINT/SIGTERM now unwind CLI work and return exit 130 instead of resuming
  generation after printing a shutdown message. Shutdown callbacks run once
  outside the signal handler; all four generation/workflow CLIs handle interrupts.
- Active editvideo/3dai jobs record a cancelled stage on interruption; completed,
  planned, and dry-run job states remain intact. Storage errors do not mask cancellation.

- editvideo no longer marks generation completed when its requested output file
  is missing or empty. Failed jobs retain their failure stage and return a CLI
  error; dry-run continues to work without creating a video.

- Image CLI validation now fails before backend probing. Invalid aspect ratios,
  steps, dimensions, strength, and non-finite guidance produce usage errors.
- Backend readiness, CUDA, and file errors are reported once on stderr,
  including in quiet mode. `--debug` preserves runtime tracebacks.

### Changed

- NixOS wrappers: Qwen CLIs install as `text2img-qwen` / `img2img-qwen` so they
  do not shadow system `llada-cli` `text2img` / `img2img`.
- Added `scripts/install_qwen_wrappers.sh` (+ optional `ai-media` umbrella).
- README / STATUS document PATH truth and Nix packaging blockers.

## [0.1.0] - 2026-09-22

### Added

- Monorepo foundation: shared infrastructure, CLI entry points, docs, CI.
- Shared: terminal graphics (Kitty/chafa/ANSI), media preview, XDG config,
  Rich UI + bounce animation, GPU/memory/hardware monitoring, signals, jobs.
- `text2img` / `img2img` CLI shells with full flag surface (Qwen-Image-2.1 stubs).
- `3dai` and `editvideo` CLI skeletons with fail-closed gates and XDG job dirs.
- TRELLIS reconstruction/export stubs.
- Unit tests for non-TTY graphics, preview prompts, config, and `--help`.
