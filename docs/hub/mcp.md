# ai-media-mcp

MCP server for every hub capability: text-to-image, image-to-image, 3D, video
editing, music and local LLM inference. It is a sibling of `prompt2music-mcp`,
which keeps its name and tools so existing registrations keep working.
`--include-music` adds the full prompt2music toolset (except model download and
removal) to this server, for clients that should talk to one server only.

## Tools

| Tool | Kind |
| ---- | ---- |
| `media_capabilities`, `media_models_list`, `media_model_info`, `media_benchmarks`, `media_system_info` | discovery (read-only) |
| `media_text_to_image`, `media_image_to_image`, `media_generate_3d`, `media_edit_video`, `media_generate_music` | queued job, returns `job_id` |
| `media_job_status`, `media_job_cancel`, `media_job_result`, `media_jobs_list` | jobs |
| `llm_models_list`, `llm_chat` | local LLM (chat answers directly, at most 4096 new tokens) |

Resource: `media://job/{job_id}`.

Inputs are typed; the capability and fit filters are enumerations. Errors come
back as `{"error": {"code", "message", "hint", "details"}}` with codes
`invalid_request`, `not_found`, `not_runnable` (with a `missing` list of
dependency / weights / hardware items and a fix for each), `security` and
`confirmation_required`.

Safety properties:

* No tool installs, downloads or removes anything.
* Arguments are validated against the adapter's schema and passed to the runner
  as an argument list; there is no shell.
* Input files must resolve (after symlinks) inside `allowed_input_dirs`, outputs
  inside `allowed_output_dirs`; existing files are never overwritten.
* Media is returned as local paths and `file://` URIs, never inline.
* The audit log (`~/.cache/ai-media/hub/audit.jsonl`) stores prompt and message
  lengths, not their text.
* Job ids are 12 hex characters; anything else is rejected before touching disk.

## Registration

`ai-media-mcp --print-config claude|opencode|cursor|vscode|generic` prints
these. If the command is not on the client's `PATH`, use the absolute path of
the wrapper that `scripts/install_music_wrappers.sh` installs
(`~/.local/bin/ai-media-mcp`).

Claude Code:

```bash
claude mcp add ai-media -- ai-media-mcp
```

OpenCode (`opencode.json`):

```json
{ "$schema": "https://opencode.ai/config.json",
  "mcp": { "ai-media": { "type": "local", "command": ["ai-media-mcp"], "enabled": true } } }
```

Cursor / Claude Desktop / generic `mcpServers`:

```json
{ "mcpServers": { "ai-media": { "command": "ai-media-mcp", "args": [] } } }
```

VS Code (`.vscode/mcp.json`):

```json
{ "servers": { "ai-media": { "type": "stdio", "command": "ai-media-mcp", "args": [] } } }
```

HTTP: `ai-media-mcp --transport http` binds `127.0.0.1:8766`. Any other
interface is refused unless `AI_MEDIA_MCP_TOKEN` is set, and then every request
needs `Authorization: Bearer <token>`.

## Checking it

`examples/hub/mcp_harness.py` starts the server over stdio with the official
MCP client, lists the tools and runs a submit / poll / result round trip with
the mock adapter (`AI_MEDIA_HUB_SELFTEST=1`), which never touches a model.
