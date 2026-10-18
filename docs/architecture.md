# Architecture

```
CLI entry points (pyproject scripts)
  text2img / img2img → ai_media.qwen.*
  3dai               → ai_media.threedai.*
  editvideo          → ai_media.editvideo.*
  ai-media doctor    → ai_media.shared.diagnostics
  prompt2music / aimusic / ai-media music → ai_media.music.cli
  prompt2music-mcp / aimusic-mcp          → ai_media.music.mcp.server

shared/
  terminal_graphics  Kitty → chafa → ANSI → none
  media_preview      preview / open (TTY-safe)
  config             XDG ~/.config/ai-media/config.toml
  ui + animation     Rich panels; stop Live before pixels
  gpu/memory/hardware/monitoring
  jobs               XDG cache job dirs + state.json
  signals            Ctrl+C clean shutdown
  nixos              NixOS driver/library path for backend venvs

music/               prompt2music (see docs/music/README.md)
  cli, service, selection, engine ⇄ worker (per-backend venvs), backends/*
  downloader/manager/manifest, jobs/daemon/library (SQLite), audio (FFmpeg),
  prompts/lyrics/llm, mcp/{server,tools,security}
```

Model backends are pluggable and raise explicit install errors until GPU envs exist.
