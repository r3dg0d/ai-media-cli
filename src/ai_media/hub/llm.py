"""Local LLM access: discovery, streamed chat and bounded benchmarks.

Two server kinds are supported through their own protocols so that context and
offload settings are real, not ignored:

* ``ollama``   - ``/api/chat`` (NDJSON stream; ``num_ctx`` / ``num_gpu`` per request)
* ``llamacpp`` - llama.cpp ``llama-server`` ``/v1/chat/completions`` (SSE; context and GPU
  layers are fixed when the server starts and are read back from ``/props``)

Model references are ``provider:name`` (``ollama:qwen3.8:27b``, ``llamacpp:default``).
Endpoints must be loopback unless ``llm_allow_remote = true`` in hub.toml, so a
prompt cannot leave the machine by accident.
"""

from __future__ import annotations

import ipaddress
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ai_media.hub.config import HubConfig, expand, load_hub_config
from ai_media.hub.errors import HubError, InvalidRequest, NotRunnable, SecurityError

PROVIDERS = ("ollama", "llamacpp")
OPTION_LIMITS = {
    "temperature": (0.0, 2.0),
    "top_p": (0.0, 1.0),
    "max_tokens": (1, 32768),
    "context": (256, 1048576),
    "gpu_layers": (-1, 999),
    "seed": (0, 2**32 - 1),
}


def _is_loopback(url: str) -> bool:
    host = urllib.parse.urlparse(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def endpoint(cfg: HubConfig, provider: str) -> str:
    if provider not in PROVIDERS:
        raise InvalidRequest(f"unknown LLM provider {provider!r}", hint="ollama or llamacpp")
    url = str(cfg["llm_endpoints"][provider]).rstrip("/")
    if not _is_loopback(url) and not cfg["llm_allow_remote"]:
        raise SecurityError(
            f"LLM endpoint {url} is not on this machine",
            hint="set llm_allow_remote = true in ~/.config/ai-media/hub.toml to permit it",
        )
    return url


def _request(url: str, payload: dict[str, Any] | None = None, timeout: float = 5.0):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310 - endpoint checked by endpoint()


def _get_json(url: str, timeout: float = 3.0) -> Any:
    with _request(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def split_ref(ref: str) -> tuple[str, str]:
    provider, _, name = ref.partition(":")
    if provider not in PROVIDERS or not name:
        raise InvalidRequest(
            f"model reference {ref!r} must look like ollama:NAME or llamacpp:NAME",
            hint="list what is installed with: ai-media llm list",
        )
    return provider, name


def discover(cfg: HubConfig | None = None) -> dict[str, Any]:
    """Models that can be chatted with right now, plus GGUF files on disk that no server is serving."""
    cfg = cfg or load_hub_config()
    servers: dict[str, Any] = {}
    models: list[dict[str, Any]] = []
    for provider in PROVIDERS:
        try:
            url = endpoint(cfg, provider)
        except HubError as exc:
            servers[provider] = {"up": False, "error": exc.message}
            continue
        try:
            if provider == "ollama":
                tags = _get_json(url + "/api/tags")
                for m in tags.get("models", []):
                    d = m.get("details") or {}
                    models.append(
                        {
                            "ref": f"ollama:{m['name']}",
                            "provider": "ollama",
                            "name": m["name"],
                            "size_gb": round(m.get("size", 0) / 1024**3, 2),
                            "quantization": d.get("quantization_level"),
                            "parameters": d.get("parameter_size"),
                            "family": d.get("family"),
                            "digest": (m.get("digest") or "")[:12],
                        }
                    )
            else:
                listing = _get_json(url + "/v1/models")
                try:
                    props = _get_json(url + "/props")
                except (urllib.error.URLError, OSError, ValueError):
                    props = {}
                ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
                for m in listing.get("data", []):
                    meta = m.get("meta") or {}
                    models.append(
                        {
                            "ref": f"llamacpp:{m['id']}",
                            "provider": "llamacpp",
                            "name": m["id"],
                            "size_gb": round(meta.get("size", 0) / 1024**3, 2)
                            if meta.get("size")
                            else None,
                            "parameters": meta.get("n_params"),
                            "context": ctx or meta.get("n_ctx_train"),
                            "path": props.get("model_path"),
                        }
                    )
            servers[provider] = {"up": True, "url": url}
        except (TimeoutError, urllib.error.URLError, OSError, ValueError) as exc:
            servers[provider] = {
                "up": False,
                "url": url,
                "error": f"{type(exc).__name__}: {getattr(exc, 'reason', exc)}"[:160],
                "fix": "ollama serve"
                if provider == "ollama"
                else "llama-server -m MODEL.gguf -ngl 99 -c 16384 --jinja",
            }
    served = {Path(m["path"]).name for m in models if m.get("path")}
    on_disk = []
    for root in cfg["gguf_dirs"]:
        base = expand(root)
        if base.is_dir():
            for f in sorted(base.rglob("*.gguf"))[:200]:
                if f.name not in served and "mmproj" not in f.name.lower():
                    on_disk.append(
                        {
                            "path": str(f),
                            "size_gb": round(f.stat().st_size / 1024**3, 2),
                            "serve": f"llama-server -m {f} -ngl 99 -c 16384 --jinja",
                        }
                    )
    return {"servers": servers, "models": models, "gguf_on_disk": on_disk}


def clean_options(raw: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in (raw or {}).items():
        if value is None:
            continue
        if key not in OPTION_LIMITS:
            raise InvalidRequest(
                f"unknown generation option {key!r}", hint="accepted: " + ", ".join(OPTION_LIMITS)
            )
        lo, hi = OPTION_LIMITS[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi:
            raise InvalidRequest(f"{key} must be a number in {lo}..{hi}")
        out[key] = float(value) if isinstance(lo, float) else int(value)
    return out


def clean_messages(messages: Any) -> list[dict[str, Any]]:
    if not isinstance(messages, list) or not messages:
        raise InvalidRequest("messages must be a non-empty list of {role, content}")
    out = []
    for m in messages:
        if (
            not isinstance(m, dict)
            or m.get("role") not in ("system", "user", "assistant", "tool")
            or not isinstance(m.get("content"), str)
        ):
            raise InvalidRequest(
                "each message needs role (system|user|assistant|tool) and string content"
            )
        out.append({k: m[k] for k in ("role", "content", "tool_call_id", "name") if k in m})
    return out


def chat_stream(
    ref: str,
    messages: list[dict[str, Any]],
    options: dict[str, Any] | None = None,
    *,
    cfg: HubConfig | None = None,
    tools: list[dict[str, Any]] | None = None,
    schema: dict[str, Any] | None = None,
    timeout: float = 600.0,
) -> Iterator[dict[str, Any]]:
    """Yield ``{"type": "token", "text"}`` events, then one ``{"type": "done", "text", "tool_calls", "stats"}``.

    Closing the generator closes the HTTP connection, which makes both servers stop generating.
    """
    cfg = cfg or load_hub_config()
    provider, name = split_ref(ref)
    url = endpoint(cfg, provider)
    messages = clean_messages(messages)
    opt = clean_options(options)
    t0 = time.monotonic()
    ttft: float | None = None
    text: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "model": ref,
        "context": opt.get("context"),
        "gpu_layers": opt.get("gpu_layers"),
    }
    try:
        if provider == "ollama":
            o = {
                k2: opt[k1]
                for k1, k2 in (
                    ("temperature", "temperature"),
                    ("top_p", "top_p"),
                    ("max_tokens", "num_predict"),
                    ("seed", "seed"),
                    ("context", "num_ctx"),
                    ("gpu_layers", "num_gpu"),
                )
                if k1 in opt
            }
            body: dict[str, Any] = {
                "model": name,
                "messages": messages,
                "stream": True,
                "options": o,
            }
            if tools:
                body["tools"] = tools
            if schema:
                body["format"] = schema
            with _request(url + "/api/chat", body, timeout) as resp:
                for line in resp:
                    if not line.strip():
                        continue
                    ev = json.loads(line)
                    if ev.get("error"):
                        raise NotRunnable(f"ollama: {ev['error']}")
                    msg = ev.get("message") or {}
                    tool_calls += [
                        {"name": c["function"]["name"], "arguments": c["function"].get("arguments")}
                        for c in msg.get("tool_calls") or []
                    ]
                    piece = msg.get("content") or ""
                    if piece:
                        ttft = ttft if ttft is not None else time.monotonic() - t0
                        text.append(piece)
                        yield {"type": "token", "text": piece}
                    if ev.get("done"):
                        pe, pd, ge, gd = (
                            ev.get(k) or 0
                            for k in (
                                "prompt_eval_count",
                                "prompt_eval_duration",
                                "eval_count",
                                "eval_duration",
                            )
                        )
                        stats.update(
                            {
                                "prompt_tokens": pe,
                                "gen_tokens": ge,
                                "prompt_tps": round(pe / (pd / 1e9), 1) if pd else None,
                                "gen_tps": round(ge / (gd / 1e9), 1) if gd else None,
                                "stop": ev.get("done_reason"),
                                "load_s": round((ev.get("load_duration") or 0) / 1e9, 2),
                            }
                        )
        else:
            body = {
                "model": name,
                "messages": messages,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            for k1, k2 in (
                ("temperature", "temperature"),
                ("top_p", "top_p"),
                ("max_tokens", "max_tokens"),
                ("seed", "seed"),
            ):
                if k1 in opt:
                    body[k2] = opt[k1]
            if tools:
                body["tools"] = tools
            if schema:
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "result", "schema": schema, "strict": True},
                }
            partial: dict[int, dict[str, Any]] = {}
            with _request(url + "/v1/chat/completions", body, timeout) as resp:
                for line in resp:
                    line = line.strip()
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    ev = json.loads(data)
                    if ev.get("error"):
                        raise NotRunnable(
                            f"llama-server: {ev['error'].get('message', ev['error'])}"
                        )
                    for choice in ev.get("choices") or []:
                        delta = choice.get("delta") or {}
                        for c in delta.get("tool_calls") or []:
                            slot = partial.setdefault(
                                c.get("index", 0), {"name": "", "arguments": ""}
                            )
                            fn = c.get("function") or {}
                            slot["name"] += fn.get("name") or ""
                            slot["arguments"] += fn.get("arguments") or ""
                        piece = delta.get("content") or ""
                        if piece:
                            ttft = ttft if ttft is not None else time.monotonic() - t0
                            text.append(piece)
                            yield {"type": "token", "text": piece}
                        if choice.get("finish_reason"):
                            stats["stop"] = choice["finish_reason"]
                    usage, timings = ev.get("usage"), ev.get("timings")
                    if usage:
                        stats.update(
                            {
                                "prompt_tokens": usage.get("prompt_tokens"),
                                "gen_tokens": usage.get("completion_tokens"),
                            }
                        )
                    if timings:
                        stats.update(
                            {
                                "prompt_tps": round(timings["prompt_per_second"], 1)
                                if timings.get("prompt_per_second")
                                else None,
                                "gen_tps": round(timings["predicted_per_second"], 1)
                                if timings.get("predicted_per_second")
                                else None,
                            }
                        )
            tool_calls = list(partial.values())
            if stats.get("context") is None:
                try:
                    stats["context"] = (
                        _get_json(url + "/props").get("default_generation_settings") or {}
                    ).get("n_ctx")
                except (urllib.error.URLError, OSError, ValueError):
                    pass
    except urllib.error.HTTPError as exc:
        detail = exc.read(600).decode("utf-8", "replace")
        raise NotRunnable(
            f"{provider} rejected the request ({exc.code}): {detail[:300]}",
            hint="check the model name with: ai-media llm list",
        ) from exc
    except (TimeoutError, urllib.error.URLError, ConnectionError) as exc:
        fix = (
            "ollama serve"
            if provider == "ollama"
            else "llama-server -m MODEL.gguf -ngl 99 -c 16384 --jinja"
        )
        raise NotRunnable(
            f"cannot reach the {provider} server at {url}: {getattr(exc, 'reason', exc)}",
            hint=f"start it: {fix}",
            missing=[{"kind": "dependency", "what": f"{provider} server not running", "fix": fix}],
        ) from exc
    total = time.monotonic() - t0
    stats.update(
        {"ttft_s": round(ttft, 3) if ttft is not None else None, "total_s": round(total, 3)}
    )
    if (
        stats.get("gen_tps") is None
        and stats.get("gen_tokens")
        and ttft is not None
        and total > ttft
    ):
        stats["gen_tps"] = round(stats["gen_tokens"] / (total - ttft), 1)
        stats["gen_tps_basis"] = "client clock"
    for call in tool_calls:
        if isinstance(call.get("arguments"), str):
            try:
                call["arguments"] = json.loads(call["arguments"] or "{}")
            except ValueError:
                call["arguments_invalid"] = True
    yield {"type": "done", "text": "".join(text), "tool_calls": tool_calls, "stats": stats}


def chat(
    ref: str, messages: list[dict[str, Any]], options: dict[str, Any] | None = None, **kw: Any
) -> dict[str, Any]:
    final: dict[str, Any] = {}
    for ev in chat_stream(ref, messages, options, **kw):
        if ev["type"] == "done":
            final = ev
    return final


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["c", "f"]},
            },
            "required": ["city"],
        },
    },
}
PERSON_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "languages": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["name", "age", "languages"],
    "additionalProperties": False,
}


def benchmark(
    ref: str, *, options: dict[str, Any] | None = None, cfg: HubConfig | None = None
) -> dict[str, Any]:
    """Three bounded requests on fixed prompts: chat speed, schema-constrained JSON, one tool call."""
    from ai_media.hub import bench

    fx = bench.FIXTURES["llm"]
    base = {
        "temperature": fx["temperature"],
        "seed": fx["seed"],
        "max_tokens": fx["max_tokens"],
        **(options or {}),
    }
    out: dict[str, Any] = {"model": ref, "capability": "llm", "fixture": "llm-v1", "settings": base}
    r = chat(ref, [{"role": "user", "content": fx["prompt"]}], base, cfg=cfg)
    s = r["stats"]
    out.update(
        {
            k: s.get(k)
            for k in (
                "ttft_s",
                "prompt_tps",
                "gen_tps",
                "prompt_tokens",
                "gen_tokens",
                "context",
                "gpu_layers",
                "total_s",
            )
        }
    )
    out["runtime_s"] = s.get("total_s")
    try:
        r = chat(
            ref,
            [{"role": "user", "content": "Invent a person. Reply with JSON only."}],
            {**base, "max_tokens": 200},
            cfg=cfg,
            schema=PERSON_SCHEMA,
        )
        obj = json.loads(r["text"])
        ok = (
            isinstance(obj, dict)
            and isinstance(obj.get("name"), str)
            and isinstance(obj.get("age"), int)
            and not isinstance(obj.get("age"), bool)
            and isinstance(obj.get("languages"), list)
            and set(obj) <= set(PERSON_SCHEMA["properties"])
        )
        out["structured_output"] = {"pass": bool(ok)}
    except (ValueError, HubError) as exc:
        out["structured_output"] = {"pass": False, "error": str(exc)[:200]}
    try:
        r = chat(
            ref,
            [
                {
                    "role": "user",
                    "content": "What is the weather in Lisbon right now, in celsius? Use the tool.",
                }
            ],
            {**base, "max_tokens": 200},
            cfg=cfg,
            tools=[WEATHER_TOOL],
        )
        calls = r["tool_calls"]
        ok = (
            bool(calls)
            and calls[0].get("name") == "get_weather"
            and isinstance(calls[0].get("arguments"), dict)
            and "lisbon" in str(calls[0]["arguments"].get("city", "")).lower()
        )
        out["tool_calling"] = {"pass": bool(ok), "calls": len(calls)}
    except HubError as exc:
        out["tool_calling"] = {"pass": False, "error": str(exc)[:200]}
    out["peak_vram_gb"] = _server_vram_gb()
    out["placement"] = "gpu" if out["peak_vram_gb"] else None
    return bench.record(out)


def _server_vram_gb() -> float | None:
    """VRAM currently held by ollama / llama-server processes (after a request, the model is loaded)."""
    import subprocess

    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    used = 0
    for row in res.stdout.splitlines():
        name, _, mem = row.rpartition(",")
        if any(s in name for s in ("ollama", "llama-server", "llama_server")):
            try:
                used += int(mem.strip())
            except ValueError:
                pass
    return round(used / 1024, 2) if used else None
