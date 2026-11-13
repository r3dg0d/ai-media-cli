"""MCP tools for the hub.

Inference tools validate their arguments, submit a hub job and return its
``job_id`` at once; ``media_job_status`` / ``media_job_cancel`` /
``media_job_result`` work on that id. The jobs are the same ones the CLI and the
desktop widget see. ``llm_chat`` is bounded and answers directly.

There are deliberately no tools that install, download or remove anything.
"""

import functools
import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from ai_media import __version__
from ai_media.hub import bench
from ai_media.hub import catalog as C
from ai_media.hub import jobs as J
from ai_media.hub import llm as L
from ai_media.hub import service as S
from ai_media.hub.capabilities import CAPABILITIES
from ai_media.hub.config import HubConfig
from ai_media.hub.errors import HubError, InvalidRequest, NotRunnable
from ai_media.hub.security import Policy, audit

Capability = Literal["text-to-image", "image-to-image", "3d", "video-edit", "music", "llm"]
Fit = Literal["gpu", "gpu-offload", "cpu", "no-fit", "unknown"]
NEXT = "poll media_job_status with this job_id; when completed call media_job_result"
MAX_CHAT_TOKENS = 4096


@dataclass
class ToolDef:
    name: str
    description: str
    fn: Callable[..., Any]
    read_only: bool = False
    destructive: bool = False


class State:
    def __init__(self, cfg: HubConfig) -> None:
        self.cfg = cfg
        self.policy = Policy(cfg)


def _summary(d: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": d["id"],
        "name": d["name"],
        "capability": d["capability"],
        "subtasks": d.get("subtasks", []),
        "installed": d["installed"],
        "runnable": d["runnable"],
        "fit": d["fit"],
        "local": d["local"],
        "hosted_service": d.get("hosted_service"),
        "license": d.get("license", {}).get("name"),
        "availability": d.get("availability", "weights"),
        "benchmarks": {"published": d["published_benchmarks"], "local": d["local_benchmarks"]},
        "missing": d["missing"],
        **({"llm_refs": d["llm_refs"]} if d.get("llm_refs") else {}),
    }


def make_tools(state: State) -> list[ToolDef]:
    tools: list[ToolDef] = []

    def tool(description: str, *, read_only: bool = False, destructive: bool = False):
        def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
            tools.append(ToolDef(fn.__name__, description, fn, read_only, destructive))
            return fn

        return deco

    def adapter_of(model_id: str) -> str:
        return (
            "selftest" if model_id == "selftest" else (C.get_model(model_id).get("adapter") or "")
        )

    def pick(capability: str, model: str, subtask: str | None = None) -> str:
        from ai_media.hub.adapters import ADAPTERS

        if (
            model == "selftest" and "selftest" in ADAPTERS
        ):  # mock adapter, only when explicitly enabled
            return model
        if model != "auto":
            m = C.get_model(model)
            if m["capability"] != capability:
                raise InvalidRequest(
                    f"{m['id']} is a {m['capability']} model, not {capability}",
                    hint="list candidates with media_models_list",
                )
            return m["id"]
        rows = S.models(capability=capability, subtask=subtask, cfg=state.cfg, with_llm=False)
        for d in rows:
            if d["runnable"] and d["local"] and not d.get("diagnostic"):
                return d["id"]
        raise NotRunnable(
            f"no {capability} model can run on this machine",
            hint="see media_models_list for what each one is missing",
            missing=[{"model": d["id"], **m} for d in rows[:6] for m in d["missing"][:2]],
        )

    def submit(
        capability: str,
        model: str,
        params: dict[str, Any],
        output_path: str | None,
        allow_hosted: bool,
        subtask: str | None = None,
    ) -> dict[str, Any]:
        mid = pick(capability, model, subtask)
        st = J.submit(
            mid,
            {k: v for k, v in params.items() if v is not None},
            cfg=state.cfg,
            output=output_path,
            policy=state.policy,
            allow_hosted=allow_hosted,
        )
        return {
            "job_id": st["job_id"],
            "status": st["status"],
            "model": st["model"],
            "capability": capability,
            "local": True,
            "next": NEXT,
        }

    # ------------------------------------------------------------------ discovery
    @tool(
        "List the capabilities this server offers and the sub-tasks each one distinguishes.",
        read_only=True,
    )
    def media_capabilities() -> dict[str, Any]:
        return {"capabilities": CAPABILITIES, "version": __version__}

    @tool(
        "List catalog models with install state, GPU fit (measured / estimated / unknown) and what is missing. "
        "Filter by capability, installed, fit or benchmark availability.",
        read_only=True,
    )
    def media_models_list(
        capability: Capability | None = None,
        installed_only: bool = False,
        fit: Fit | None = None,
        benchmarked_only: bool = False,
    ) -> dict[str, Any]:
        rows = S.models(
            capability=capability,
            installed=True if installed_only else None,
            fit=fit,
            benchmarked=True if benchmarked_only else None,
            cfg=state.cfg,
        )
        return {
            "count": len(rows),
            "models": [_summary(d) for d in rows],
            "catalog": S.state(state.cfg)["catalog"],
            "last_refresh": C.refresh_state().get("last_success"),
        }

    @tool(
        "Full details for one model: release and pinned revision, licence and access terms, runtime, precision, weight "
        "size, documented memory, inputs/outputs, accepted parameters, sources, and why it can or cannot run here.",
        read_only=True,
    )
    def media_model_info(model: str) -> dict[str, Any]:
        return S.describe(C.get_model(model), C.hardware(), L.discover(state.cfg))

    @tool(
        "Published benchmarks (with source, metric, settings, date) beside measurements made on this machine.",
        read_only=True,
    )
    def media_benchmarks(
        model: str | None = None, capability: Capability | None = None
    ) -> dict[str, Any]:
        if model:
            model = C.get_model(model)["id"]
        return bench.lookup(C.load_catalog(), model=model, capability=capability)

    @tool(
        "GPU, VRAM, RAM, free disk, local LLM servers and the directories this server may read and write.",
        read_only=True,
    )
    def media_system_info() -> dict[str, Any]:
        return {
            "hardware": C.hardware(),
            "llm_servers": L.discover(state.cfg)["servers"],
            "allowed_input_dirs": [str(p) for p in state.policy.input_roots],
            "allowed_output_dirs": [str(p) for p in state.policy.output_roots],
            "version": __version__,
        }

    # ------------------------------------------------------------------ inference (queued jobs)
    @tool("Generate an image from text. Returns a job_id immediately.")
    def media_text_to_image(
        prompt: str,
        model: str = "auto",
        seed: int | None = None,
        steps: int | None = None,
        width: int | None = None,
        height: int | None = None,
        negative_prompt: str | None = None,
        output_path: str | None = None,
        allow_hosted: bool = False,
    ) -> dict[str, Any]:
        params = {"prompt": prompt, "seed": seed, "steps": steps, "width": width, "height": height}
        mid = pick("text-to-image", model)
        if negative_prompt is not None and adapter_of(mid).startswith("qwen"):
            params["negative_prompt"] = negative_prompt
        return submit("text-to-image", mid, params, output_path, allow_hosted)

    @tool(
        "Edit or re-generate from an existing image (instruction editing / image-conditioned generation). "
        "image_path must be inside the allowed input directories. Returns a job_id."
    )
    def media_image_to_image(
        prompt: str,
        image_path: str,
        model: str = "auto",
        seed: int | None = None,
        steps: int | None = None,
        strength: float | None = None,
        output_path: str | None = None,
        allow_hosted: bool = False,
    ) -> dict[str, Any]:
        mid = pick("image-to-image", model)
        params = {"prompt": prompt, "image": image_path, "seed": seed, "steps": steps}
        if strength is not None and adapter_of(mid).startswith("qwen"):
            params["strength"] = strength
        return submit("image-to-image", mid, params, output_path, allow_hosted)

    @tool(
        "Build a 3D asset from an image. The result is a job directory with the mesh and stage reports. Returns a job_id."
    )
    def media_generate_3d(
        image_path: str, model: str = "auto", stages: str | None = None, allow_hosted: bool = False
    ) -> dict[str, Any]:
        return submit("3d", model, {"image": image_path, "stages": stages}, None, allow_hosted)

    @tool(
        "Animate a reference character with the motion of a driving video (motion transfer), or with replace=true "
        "replace the character inside the driving video (video editing). Returns a job_id."
    )
    def media_edit_video(
        image_path: str,
        driving_video_path: str,
        prompt: str | None = None,
        model: str = "auto",
        steps: int | None = None,
        seed: int | None = None,
        width: int | None = None,
        height: int | None = None,
        replace: bool = False,
        mask_video_path: str | None = None,
        output_path: str | None = None,
        allow_hosted: bool = False,
    ) -> dict[str, Any]:
        return submit(
            "video-edit",
            model,
            {
                "image": image_path,
                "driving_video": driving_video_path,
                "prompt": prompt,
                "steps": steps,
                "seed": seed,
                "width": width,
                "height": height,
                "replace": replace,
                "mask_video": mask_video_path,
            },
            output_path,
            allow_hosted,
        )

    @tool(
        "Generate music from a text description; pass lyrics for a vocal track (vocal-capable models only). "
        "Returns a job_id. The prompt2music-mcp server offers the full music toolset."
    )
    def media_generate_music(
        prompt: str,
        model: str = "auto",
        duration: float = 20.0,
        lyrics: str | None = None,
        seed: int | None = None,
        steps: int | None = None,
        output_path: str | None = None,
        allow_hosted: bool = False,
    ) -> dict[str, Any]:
        return submit(
            "music",
            model,
            {
                "prompt": prompt,
                "duration": duration,
                "lyrics": lyrics,
                "instrumental": lyrics is None,
                "seed": seed,
                "steps": steps,
            },
            output_path,
            allow_hosted,
            subtask="vocal" if lyrics else None,
        )

    # ------------------------------------------------------------------ local LLM
    @tool(
        "Local LLM servers, the models they serve (use `ref` with llm_chat) and GGUF files on disk that are not served.",
        read_only=True,
    )
    def llm_models_list() -> dict[str, Any]:
        return L.discover(state.cfg)

    @tool(
        "Chat with a local LLM (never a hosted one). Bounded to 4096 new tokens. Optional json_schema constrains the "
        "reply to JSON; optional tools enables function calling. Returns text, tool_calls and timing stats."
    )
    def llm_chat(
        model: str,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int = 512,
        context: int | None = None,
        seed: int | None = None,
        json_schema: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if not 1 <= max_tokens <= MAX_CHAT_TOKENS:
            raise InvalidRequest(f"max_tokens must be 1..{MAX_CHAT_TOKENS}")
        r = L.chat(
            model,
            messages,
            {
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "context": context,
                "seed": seed,
            },
            cfg=state.cfg,
            schema=json_schema,
            tools=tools,
        )
        return {
            "model": model,
            "text": r["text"],
            "tool_calls": r["tool_calls"],
            "stats": r["stats"],
            "local": True,
        }

    # ------------------------------------------------------------------ jobs
    @tool("Status and progress of a job.", read_only=True)
    def media_job_status(job_id: str) -> dict[str, Any]:
        return J.brief(J.read_state(job_id))

    @tool(
        "Cancel a queued or running job. The model process is ended, which frees its GPU memory.",
        destructive=True,
    )
    def media_job_cancel(job_id: str) -> dict[str, Any]:
        return J.cancel(job_id)

    @tool(
        "Artifacts of a completed job as local paths and file:// URIs, with the model, revision and settings that "
        "produced them. Media is never returned inline.",
        read_only=True,
    )
    def media_job_result(job_id: str) -> dict[str, Any]:
        return J.artifacts(job_id)

    @tool("Recent jobs, newest first. status may be a job status or 'active'.", read_only=True)
    def media_jobs_list(status: str | None = None, limit: int = 20) -> dict[str, Any]:
        if not 1 <= limit <= 100:
            raise InvalidRequest("limit must be 1..100")
        return {"jobs": [J.brief(s) for s in J.list_jobs(status=status, limit=limit)]}

    return tools


def error_payload(exc: BaseException) -> str:
    if isinstance(exc, HubError):
        return json.dumps({"error": exc.as_dict()})
    return json.dumps(
        {"error": {"code": "internal_error", "message": f"{type(exc).__name__}: {exc}"}}
    )


def wrap(tool: ToolDef, *, raise_as: type[Exception] = RuntimeError) -> Callable[..., Any]:
    """Async, audited, thread-offloaded version of a tool with the same typed signature."""
    import anyio

    fn = tool.fn

    @functools.wraps(fn)
    async def runner(**kwargs: Any) -> dict[str, Any]:
        def call() -> dict[str, Any]:
            try:
                result = fn(**kwargs)
            except Exception as exc:
                audit(
                    tool.name,
                    kwargs,
                    "error",
                    exc.as_dict() if isinstance(exc, HubError) else type(exc).__name__,
                )
                raise raise_as(error_payload(exc)) from exc
            audit(
                tool.name,
                kwargs,
                "ok",
                {k: result.get(k) for k in ("job_id", "status") if k in result},
            )
            return result

        return await anyio.to_thread.run_sync(call)

    runner.__signature__ = inspect.signature(fn)  # type: ignore[attr-defined]
    return runner
