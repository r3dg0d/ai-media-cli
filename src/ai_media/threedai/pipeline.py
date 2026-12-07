"""Local 3D pipeline; unavailable stages fail instead of emitting fake assets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ai_media.shared.jobs import Job
from ai_media.threedai.gates import check_stage_preconditions, refuse_cloud, require_local_path
from ai_media.threedai.gpu import gpu_reservation
from ai_media.threedai.package import run as package_mesh
from ai_media.threedai.package import validate_glb
from ai_media.threedai.state import Stage, advance, create_job

_IMPLEMENTED = {"ingest", "reconstruct", "package"}


def run_pipeline(
    input_path: str,
    *,
    stages: list[str] | None = None,
    allow_cloud: bool = False,
    gpu_lock: bool = False,
) -> Job:
    if allow_cloud:
        raise RuntimeError("allow_cloud is not supported — fail-closed")
    for gate in (require_local_path(input_path), refuse_cloud(input_path)):
        if not gate.ok:
            raise RuntimeError(gate.reason)
    source = Path(input_path).resolve()
    if not source.is_file():
        raise RuntimeError("Input must be an existing local file")
    mesh = source if source.suffix.lower() == ".glb" else None
    base = ["ingest", "package"] if mesh else ["ingest", "reconstruct", "package"]
    planned = base if stages is None else stages
    if not planned:
        raise RuntimeError("At least one stage is required")
    for name in planned:
        if name not in _IMPLEMENTED:
            raise RuntimeError(f"Stage {name!r} is not implemented; no asset was generated")

    if gpu_lock and "reconstruct" not in planned:
        raise ValueError("--gpu-lock requires a reconstruct stage")
    with gpu_reservation(gpu_lock):
        return _execute(input_path, source, mesh, planned, gpu_lock=gpu_lock)


def _execute(
    input_path: str,
    source: Path,
    mesh: Path | None,
    planned: list[str],
    *,
    gpu_lock: bool,
) -> Job:
    resource = {"gpu_lock": "shared"} if gpu_lock else {}
    job = create_job(input=input_path, **resource)
    with job.cancel_on_interrupt():
        for name in planned:
            stage = Stage(name)
            try:
                pre = check_stage_preconditions(name, has_mesh=mesh is not None)
                if not pre.ok:
                    raise RuntimeError(pre.reason)
                result = _run_stage(job, name, source=source, mesh=mesh)
            except Exception as exc:
                advance(job, stage, "failed", reason=str(exc))
                raise RuntimeError(str(exc)) from exc
            if stage is Stage.RECONSTRUCT:
                mesh = Path(result["glb"])
            if stage is Stage.PACKAGE:
                job.meta["output"] = result["glb"]
            advance(job, stage, "done", result=result)
        advance(job, Stage.DONE, "done")
        return job


def _run_stage(job: Job, name: str, *, source: Path, mesh: Path | None) -> dict[str, Any]:
    payload: dict[str, Any] = {"stage": name, "status": "ok", "cloud": False}
    if name == "ingest":
        (job.dir / "input_ref.txt").write_text(str(source) + "\n", encoding="utf-8")
    elif name == "reconstruct":
        from ai_media.trellis.backend import TrellisBackend

        backend = TrellisBackend()
        report = backend.doctor()
        if report.get("status") != "ready":
            reason = (
                report.get("import_error")
                or report.get("cuda_error")
                or report.get("o_voxel_error")
            )
            raise RuntimeError(
                reason or "TRELLIS/o_voxel not ready — run scripts/setup_trellis_env.sh"
            )
        glb = Path(backend.reconstruct(source, output_dir=job.dir / "mesh"))
        validate_glb(glb)
        payload["glb"] = str(glb)
    else:
        if mesh is None:
            raise RuntimeError("stage package requires a local mesh")
        glb = package_mesh(job.dir, mesh=mesh)
        payload.update(glb=str(glb), manifest=str(glb.with_name("manifest.json")))
    out = job.dir / f"{name}.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {"path": str(out), **payload}
