"""The view every front end shares: catalog entries joined with what is true on this machine."""

from __future__ import annotations

import fnmatch
from typing import Any

from ai_media.hub import adapters as A
from ai_media.hub import bench
from ai_media.hub import catalog as C
from ai_media.hub import jobs as J
from ai_media.hub import llm as L
from ai_media.hub.capabilities import CAPABILITIES, check_capability
from ai_media.hub.config import HubConfig, load_hub_config
from ai_media.hub.errors import InvalidRequest


def _llm_installed(model: dict[str, Any], llm_state: dict[str, Any]) -> list[str]:
    pats = [p.lower() for p in model.get("llm_match", [])]
    skip = [p.lower() for p in model.get("llm_exclude", [])]
    refs = []
    for m in llm_state.get("models", []):
        name = m["name"].lower()
        if any(fnmatch.fnmatch(name, p) for p in pats) and not any(
            fnmatch.fnmatch(name, p) for p in skip
        ):
            refs.append(m["ref"])
    return refs


def describe(
    model: dict[str, Any],
    hw: dict[str, Any],
    llm_state: dict[str, Any] | None = None,
    local: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """One catalog entry plus fit, install state and exactly what is missing."""
    local = [
        e
        for e in (local if local is not None else bench.load(model=model["id"]))
        if e.get("model") == model["id"]
    ]
    fit = C.fit(model, hw, local)
    out = {
        **model,
        "fit": fit,
        "local_benchmarks": len(local),
        "published_benchmarks": len(model.get("benchmarks", [])),
    }
    availability = model.get("availability", "weights")
    if model["capability"] == "llm":
        refs = _llm_installed(model, llm_state or {})
        servers = (llm_state or {}).get("servers", {})
        missing = []
        if availability != "weights":
            missing.append(
                {
                    "kind": "availability",
                    "what": f"no downloadable weights ({availability})",
                    "fix": "none yet",
                }
            )
        elif not refs:
            if not any(s.get("up") for s in servers.values()):
                missing.append(
                    {
                        "kind": "dependency",
                        "what": "no local LLM server is running",
                        "fix": "ollama serve   or   llama-server -m MODEL.gguf -ngl 99 -c 16384 --jinja",
                    }
                )
            missing.append(
                {
                    "kind": "weights",
                    "what": f"{model['name']} is not loaded in a local LLM server",
                    "fix": model.get("install")
                    or "pull the GGUF listed under release, then serve it",
                }
            )
        if fit["status"] == "no-fit":
            missing.append(
                {"kind": "hardware", "what": fit["reason"], "fix": "use a smaller quantization"}
            )
        out.update(
            {
                "installed": bool(refs),
                "runnable": bool(refs),
                "llm_refs": refs,
                "missing": missing,
                "local": True,
                "params": [],
                "hosted_service": None,
            }
        )
        return out
    adapter = A.ADAPTERS.get(model.get("adapter") or "")
    if adapter is None:
        reason = model.get("unsupported_reason") or (
            "no downloadable weights"
            if availability != "weights"
            else "no adapter in this release; listed for comparison"
        )
        out.update(
            {
                "installed": False,
                "runnable": False,
                "local": True,
                "params": [],
                "hosted_service": None,
                "missing": [
                    {
                        "kind": "adapter" if availability == "weights" else "availability",
                        "what": reason,
                        "fix": "not supported yet"
                        if availability == "weights"
                        else "wait for a weights release",
                    }
                ],
            }
        )
        return out
    report = A.check(adapter, model, hw=hw, fit=None if model.get("mock") else fit)
    weights_missing = any(m["kind"] == "weights" for m in report["missing"])
    out.update(
        {
            "installed": report["executable"] is not None and not weights_missing,
            "runnable": report["runnable"],
            "missing": report["missing"],
            "local": adapter.local,
            "hosted_service": adapter.hosted_service,
            "params": [p.as_dict() for p in adapter.params],
            "adapter_label": adapter.label,
            "adapter_notes": adapter.notes,
        }
    )
    return out


def models(
    *,
    capability: str | None = None,
    installed: bool | None = None,
    fit: str | None = None,
    benchmarked: bool | None = None,
    subtask: str | None = None,
    cfg: HubConfig | None = None,
    with_llm: bool = True,
) -> list[dict[str, Any]]:
    if capability:
        check_capability(capability)
    if fit and fit not in C.FIT_ORDER:
        raise InvalidRequest(
            f"unknown fit filter {fit!r}", hint="one of: " + ", ".join(C.FIT_ORDER)
        )
    cat = C.load_catalog()
    hw = C.hardware()
    llm_state = L.discover(cfg) if with_llm and (capability in (None, "llm")) else {}
    local = bench.load()
    out = []
    for m in cat["models"]:
        if capability and m["capability"] != capability:
            continue
        if subtask and subtask not in m.get("subtasks", []):
            continue
        d = describe(m, hw, llm_state, local)
        if installed is not None and d["installed"] != installed:
            continue
        if fit and d["fit"]["status"] != fit:
            continue
        if (
            benchmarked is not None
            and bool(d["local_benchmarks"] or d["published_benchmarks"]) != benchmarked
        ):
            continue
        out.append(d)
    if (
        "selftest" in A.ADAPTERS
        and capability in (None, "text-to-image")
        and not installed
        and not fit
        and not benchmarked
    ):
        # Only when AI_MEDIA_HUB_SELFTEST=1: a labelled mock so front ends can exercise the job
        # path without a model.
        mock = {
            "id": "selftest",
            "name": "MOCK self-test (no model, not inference)",
            "capability": "text-to-image",
            "subtasks": ["generation"],
            "adapter": "selftest",
            "availability": "weights",
            "rank": 99,
            "mock": True,
            "license": {"name": "n/a"},
            "release": {},
            "memory": {},
            "benchmarks": [],
            "sources": [],
            "notes": "Writes a 64x64 placeholder so the job, progress and cancel paths can be tested.",
        }
        d = describe(mock, hw, llm_state, [])
        d["fit"] = {"status": "cpu", "basis": "n/a", "reason": "mock: runs no model"}
        out.append(d)
    out.sort(
        key=lambda d: (
            list(CAPABILITIES).index(d["capability"]),
            not d["runnable"],
            not d["installed"],
            C.FIT_ORDER.get(d["fit"]["status"], 9),
            d.get("rank", 99),
            d["id"],
        )
    )
    return out


def state(cfg: HubConfig | None = None) -> dict[str, Any]:
    """Everything the widget needs to draw itself, in one call."""
    cfg = cfg or load_hub_config()
    cat = C.load_catalog()
    return {
        "hardware": C.hardware(),
        "catalog": {
            "origin": cat["origin"],
            "generated": cat.get("generated"),
            "refreshed": cat.get("refreshed"),
            "models": len(cat["models"]),
        },
        "refresh": {k: v for k, v in C.refresh_state().items() if k != "sources"},
        "capabilities": CAPABILITIES,
        "jobs": [J.brief(s) for s in J.list_jobs(limit=12)],
        "llm": L.discover(cfg),
        "output_dir": str(cfg.output_dir),
    }
