# ai-media hub

One catalog, one job runner and one set of adapters shared by the `ai-media`
CLI, the Quickshell **AI Media** widget and the `ai-media-mcp` server.

```
ai-media catalog list|show|refresh|status     model catalog, GPU fit, what is missing
ai-media run MODEL -p key=value ... [--wait]   queue a job through the model's adapter
ai-media jobs list|status|cancel|artifacts|log|open|folder
ai-media llm list | llm bench provider:name    local LLM servers, bounded benchmark
ai-media chat provider:name [-m TEXT]          streamed chat (--stream-json for front ends)
ai-media bench list|rank|run                   published vs local numbers
ai-media state --json                          everything a front end needs in one call
ai-media adapters                              can each adapter run here, and if not why
```

`ai-media doctor` and `ai-media music ...` are unchanged.

## What runs what

The hub never reimplements inference. An adapter builds the argument list for a
command that already exists and runs it as a job:

| Capability | Adapter | Command it runs |
| ---------- | ------- | --------------- |
| text-to-image | `qwen-text2img` | `text2img-qwen` |
| image-to-image | `qwen-img2img` | `img2img-qwen` |
| text-to-image / image-to-image | `llada-text2img`, `llada-img2img` | the system `text2img` / `img2img` |
| 3d | `3dai` | `3dai run` |
| video-edit | `editvideo` | `editvideo run` |
| music | `prompt2music` | `prompt2music generate --no-daemon` |
| llm | (none; HTTP) | a local Ollama or llama.cpp server |

### Qwen and LLaDA share the names `text2img` / `img2img`

On the workstation the bare names are the system LLaDA CLI. The Qwen adapters
only ever call the `-qwen` wrappers. The LLaDA adapters call the bare names, and
refuse to if that file turns out to be a Qwen wrapper shadowing the system
command (`ai-media adapters` reports it as a conflict and names the fix). Because
the LLaDA flags are not defined in this repo, every flag is checked against the
command's own `--help` before a run; an unsupported one is an error, not a guess.

## Jobs

State is one JSON file per job under `~/.cache/ai-media/jobs/hub/<id>/`, written
atomically. A detached worker runs the job, so closing the widget, terminal or
MCP client does not end it and any front end can pick it up again by id.

* **One GPU job at a time.** The worker holds the same lock file prompt2music
  uses, for the whole run. A second job shows `waiting-gpu` with the reason.
* **Cancel** ends the model's whole process group (SIGTERM, then SIGKILL), which
  frees its VRAM, then releases the lock. A job still waiting for the GPU
  cancels immediately.
* **Errors** carry the last lines of the job's own log and a hint (out of
  memory, missing environment, missing file, CUDA unavailable).
* **Lost workers** (crash, reboot) are detected and reported as failed.
* Every completed job appends runtime, peak VRAM (sampled from `nvidia-smi` for
  the job's process group) and its exact settings to
  `~/.local/share/ai-media/benchmarks.jsonl`.

## Catalog

`src/ai_media/hub/data/catalog.json` is the shipped seed. Music entries are not
duplicated there; they are read from the prompt2music registry.

`ai-media catalog refresh` asks the Hugging Face model-info API for each entry's
current revision, dates, file sizes, licence tag and gating, and writes
`~/.cache/ai-media/hub/catalog.json`. It contacts no other host, downloads no
weights and runs nothing. A source that fails leaves its entry as it was; the
file on disk is replaced only by a valid document, so the catalog keeps working
offline. `pinned_revision` (what an adapter is verified against) is never
changed by a refresh; a newer upstream revision is shown as `update_available`.

Each entry records release, licence and access terms, runtime, precision,
weight size, documented memory, inputs and outputs, and its sources. GPU fit is
one of `gpu`, `gpu-offload`, `cpu`, `no-fit`, `unknown`, labelled **measured**
(a local run recorded its peak VRAM), **estimated** (from documented or reported
figures) or **unknown**. Entries without downloadable weights stay in the
catalog with their availability spelled out and can never be run.

Published benchmarks keep their source, metric, settings and date. Local
numbers come only from this machine. `ai-media bench run MODEL...` runs a fixed
fixture (same prompt, seed, steps and size) through each model strictly one at
a time, with a per-model time limit, so results are comparable. `ai-media bench
rank` uses fixture runs only.

## Local LLMs

`ai-media llm list` shows Ollama (`:11434`) and llama.cpp `llama-server`
(`:8080`), the models they serve and GGUF files on disk that nothing is serving,
with the command to serve each. Endpoints must be loopback unless
`llm_allow_remote = true`.

Context length and GPU offload are real settings, not decoration: for Ollama
they are sent per request (`num_ctx`, `num_gpu`); for llama.cpp they are fixed
when the server starts and are read back from `/props`.

`ai-media llm bench provider:name` makes three bounded requests on fixed
prompts and records time to first token, prompt and generation throughput,
context, offload setting, whether schema-constrained JSON validated and whether
one tool call came back well-formed.

## Configuration

`~/.config/ai-media/hub.toml` (every key optional):

```toml
output_dir = "~/Pictures/AI/hub"
allowed_input_dirs = ["~/Pictures", "~/Videos", "~/Music", "~/Downloads", "~/Documents"]
allowed_output_dirs = ["~/Pictures/AI", "~/Videos/AI", "~/Music/AI"]
max_input_file_mb = 2048
gguf_dirs = ["~/models"]
llm_allow_remote = false

[llm_endpoints]
ollama = "http://127.0.0.1:11434"
llamacpp = "http://127.0.0.1:8080"
```

## Hosted services

Every adapter in this release is local. The adapter type has a
`hosted_service` field; a job for such an adapter is refused with
`confirmation_required` until the caller passes `--allow-hosted` (CLI) or
`allow_hosted=true` (MCP), and the widget shows the service name first.
