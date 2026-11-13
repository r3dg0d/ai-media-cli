"""Hub jobs: one state file per job, shared by the CLI, the widget and MCP.

State lives in ``~/.cache/ai-media/jobs/hub/<job_id>/state.json`` (the layout of
``ai_media.shared.jobs``), written atomically. A job is executed by a detached
worker process (``python -m ai_media.hub.worker <job_id>``), so closing the
widget, the terminal or the MCP client does not end it, and any front end can
pick the job up again by id.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from ai_media.hub import adapters as A
from ai_media.hub.config import HubConfig, load_hub_config
from ai_media.hub.errors import ConfirmationRequired, InvalidRequest, NotFound, NotRunnable
from ai_media.shared.jobs import jobs_root

TOOL = "hub"
ACTIVE = ("queued", "waiting-gpu", "running", "cancelling")
FINAL = ("completed", "failed", "cancelled")


def job_dir(job_id: str) -> Path:
    if not job_id or not all(c in "0123456789abcdef" for c in job_id) or len(job_id) != 12:
        raise InvalidRequest(f"malformed job id {job_id!r}")
    return jobs_root(TOOL) / job_id


def write_state(state: dict[str, Any]) -> None:
    state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    path = job_dir(state["job_id"]) / "state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"state.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(state, indent=1, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _alive(pid: int | None, job_id: str) -> bool:
    """The pid is alive *and* is this job's worker (pids get reused)."""
    if not pid:
        return False
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace")
    except OSError:
        return False
    return job_id in cmdline and "ai_media.hub.worker" in cmdline


def read_state(job_id: str, *, reconcile: bool = True) -> dict[str, Any]:
    path = job_dir(job_id) / "state.json"
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise NotFound(f"no job {job_id}", hint="list jobs with: ai-media jobs list") from None
    if (
        reconcile
        and state["status"] in ACTIVE
        and not _alive(state["meta"].get("worker_pid"), job_id)
    ):
        # The worker is gone without recording an outcome (crash, reboot, kill -9).
        age = time.time() - path.stat().st_mtime
        if state["meta"].get("worker_pid") or age > 15:
            state["status"] = "cancelled" if state["status"] == "cancelling" else "failed"
            state["meta"]["error"] = {
                "code": "worker_lost",
                "message": "the job's worker process is no longer running",
                "hint": f"see the log: {state['meta'].get('log')}",
            }
            write_state(state)
    return state


def list_jobs(*, status: str | None = None, limit: int = 30) -> list[dict[str, Any]]:
    root = jobs_root(TOOL)
    out = []
    for d in root.iterdir():
        if (d / "state.json").is_file():
            try:
                out.append(read_state(d.name))
            except (ValueError, NotFound, InvalidRequest):
                continue
    out.sort(key=lambda s: s.get("created_at", ""), reverse=True)
    if status == "active":
        out = [s for s in out if s["status"] in ACTIVE]
    elif status:
        out = [s for s in out if s["status"] == status]
    return out[:limit]


def brief(state: dict[str, Any]) -> dict[str, Any]:
    """What front ends need to show a job; never includes the prompt."""
    m = state["meta"]
    return {
        "job_id": state["job_id"],
        "status": state["status"],
        "capability": m.get("capability"),
        "model": m.get("model"),
        "adapter": m.get("adapter"),
        "created_at": state.get("created_at"),
        "updated_at": state.get("updated_at"),
        "progress": m.get("progress"),
        "outputs": m.get("outputs", []),
        "error": m.get("error"),
        "runtime_s": m.get("runtime_s"),
        "peak_vram_gb": m.get("peak_vram_gb"),
        "queue_reason": m.get("queue_reason"),
        "log": m.get("log"),
        "mock": m.get("mock", False),
    }


def submit(
    model_id: str,
    raw_params: dict[str, Any],
    *,
    cfg: HubConfig | None = None,
    output: str | None = None,
    policy=None,
    allow_hosted: bool = False,
    fixture: str | None = None,
    spawn: bool = True,
) -> dict[str, Any]:
    """Validate, check the model can run here, write the job and start its worker. Returns the brief state."""
    from ai_media.hub import catalog as C

    cfg = cfg or load_hub_config()
    if model_id == "selftest" and "selftest" in A.ADAPTERS:
        model = {
            "id": "selftest",
            "capability": "text-to-image",
            "adapter": "selftest",
            "availability": "weights",
        }
    else:
        model = C.get_model(model_id)
    adapter_id = model.get("adapter")
    if not adapter_id:
        raise NotRunnable(
            f"{model['id']} has no adapter in this release",
            hint=model.get("unsupported_reason") or "it is in the catalog for comparison only",
            missing=[{"kind": "adapter", "what": "no adapter", "fix": "not supported yet"}],
        )
    adapter = A.get_adapter(adapter_id)
    if adapter.hosted_service and not allow_hosted:
        raise ConfirmationRequired(
            f"{adapter.label} sends your prompt and files to {adapter.hosted_service}",
            hint="nothing has been sent; repeat with allow_hosted to proceed",
        )
    params = A.validate(adapter, raw_params, resolve_input=policy.resolve_input if policy else None)
    hw = C.hardware()
    from ai_media.hub import bench

    report = A.check(adapter, model, hw=hw, fit=C.fit(model, hw, bench.load(model=model["id"])))
    if not report["runnable"]:
        raise NotRunnable(
            f"{model['id']} cannot run here: " + "; ".join(m["what"] for m in report["missing"]),
            hint=" | ".join(m["fix"] for m in report["missing"]),
            missing=report["missing"],
        )
    job_id = uuid.uuid4().hex[:12]
    out_path = (
        policy.resolve_output(output)
        if policy
        else (Path(output).expanduser().resolve() if output else None)
    ) or A.default_output(adapter, cfg, job_id)
    if adapter.id == "prompt2music":
        params["_model"] = model.get("adapter_model") or model["id"]
    argv = A.build_argv(adapter, report["executable"], params, out_path)
    params.pop("_model", None)
    state = {
        "tool": TOOL,
        "job_id": job_id,
        "status": "queued",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "stages": [],
        "meta": {
            "capability": adapter.capability,
            "model": model["id"],
            "adapter": adapter.id,
            "revision": model.get("release", {}).get("pinned_revision"),
            "params": params,
            "argv": argv,
            "output": str(out_path),
            "outputs": [],
            "gpu_lock": adapter.gpu_lock,
            "progress_total": params.get(adapter.progress_total_key or ""),
            "log": str(job_dir(job_id) / "job.log"),
            "fixture": fixture,
            "mock": adapter.id == "selftest",
            "progress": {"pct": 0, "stage": "queued"},
            "lock_timeout_s": cfg["gpu_lock_timeout_s"],
        },
    }
    write_state(state)
    if spawn:
        spawn_worker(job_id)
    return brief(state)


def spawn_worker(job_id: str) -> int:
    log = (job_dir(job_id) / "worker.log").open("ab")
    proc = subprocess.Popen(
        [sys.executable, "-m", "ai_media.hub.worker", job_id],
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=log,
        start_new_session=True,
        close_fds=True,
    )
    log.close()
    # Reap the worker when it ends so a long-lived front end (the MCP server) never accumulates zombies.
    import threading

    threading.Thread(target=proc.wait, daemon=True).start()
    return proc.pid


def cancel(job_id: str, *, wait: float = 12.0) -> dict[str, Any]:
    """Stop a job. The worker ends the model process group, which frees its VRAM, then releases the GPU lock."""
    state = read_state(job_id)
    if state["status"] in FINAL:
        return brief(state)
    pid = state["meta"].get("worker_pid")
    (job_dir(job_id) / "cancel").write_text(
        "1", encoding="utf-8"
    )  # seen by a worker still waiting for the GPU
    if _alive(pid, job_id):
        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline and _alive(pid, job_id):
            time.sleep(0.1)
        if _alive(pid, job_id):  # worker stuck: end its whole session, then the child's
            for target in (pid, state["meta"].get("child_pid")):
                if target:
                    try:
                        os.killpg(target, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass
            time.sleep(0.2)
    state = read_state(job_id)
    if state["status"] not in FINAL:
        state["status"] = "cancelled"
        state["meta"]["progress"] = {**(state["meta"].get("progress") or {}), "stage": "cancelled"}
        write_state(state)
    return brief(state)


def artifacts(job_id: str) -> dict[str, Any]:
    state = read_state(job_id)
    if state["status"] != "completed":
        raise InvalidRequest(
            f"job {job_id} is {state['status']}; artifacts exist only for completed jobs",
            hint=(state["meta"].get("error") or {}).get("message"),
        )
    m = state["meta"]
    files = [
        {
            "path": p,
            "uri": Path(p).as_uri(),
            "bytes": Path(p).stat().st_size if Path(p).is_file() else None,
            "kind": "directory" if Path(p).is_dir() else "file",
        }
        for p in m.get("outputs", [])
    ]
    return {
        "job_id": job_id,
        "status": "completed",
        "model": m["model"],
        "revision": m.get("revision"),
        "capability": m["capability"],
        "settings": {
            k: v for k, v in m["params"].items() if k not in ("prompt", "lyrics", "negative_prompt")
        },
        "artifacts": files,
        "runtime_s": m.get("runtime_s"),
        "peak_vram_gb": m.get("peak_vram_gb"),
        "note": "media is returned as local paths, never inline",
    }
