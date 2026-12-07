"""Optional Blender worker for static, vertex-colored GLB assets."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_media.image.cli import _run
from ai_media.shared.cancellation import CancellationControl, JobCancelled, offer_cancellation
from ai_media.shared.jobs import Job

from .package import run as package_mesh
from .package import validate_glb
from .state import Stage, advance, create_job


def prepare_asset(input_path: str, blender_path: str, ratio: float, texture_size: int,
                  timeout: int, *, cancellable: bool = False) -> Job:
    if not 0.05 <= ratio <= 1:
        raise RuntimeError("triangle ratio must be between 0.05 and 1")
    if texture_size not in (0, 256, 512, 1024, 2048):
        raise RuntimeError("texture size must be 0, 256, 512, 1024, or 2048")
    if not 1 <= timeout <= 1800:
        raise RuntimeError("timeout must be between 1 and 1800 seconds")
    if "://" in input_path:
        raise RuntimeError("3dai requires a local GLB")
    source = Path(input_path).resolve()
    validate_glb(source)
    blender = Path(blender_path).expanduser()
    if not blender.is_absolute() or not blender.is_file() or not os.access(blender, os.X_OK):
        raise RuntimeError("--blender must name a trusted absolute Blender executable")
    if cancellable and sys.platform != "linux":
        raise RuntimeError("--cancellable is available on Linux only")

    job = create_job(input=str(source), triangle_ratio=ratio, texture_size=texture_size)
    with (offer_cancellation(job.job_id, kind="3dai") if cancellable else nullcontext()) as control:
        try:
            return _prepare(source, blender, ratio, texture_size, timeout, job, control)
        except JobCancelled:
            try:
                job.add_stage("stop", "cancelled")
            except OSError:
                print("warning: could not record cancelled 3D job", file=sys.stderr)
            raise


def _prepare(source: Path, blender: Path, ratio: float, texture_size: int, timeout: int,
             job: Job, control: CancellationControl | None) -> Job:
    def before_publish() -> None:
        if control is not None and control.finish():
            raise JobCancelled()

    stage = Stage.RETOPO
    with job.cancel_on_interrupt():
        try:
            with TemporaryDirectory(prefix=".prepare-", dir=job.dir) as tmp:
                mesh = Path(tmp) / "prepared.glb"
                report = Path(tmp) / "prepare.json"
                script = Path(__file__).with_name("prepare_blender.py")
                cmd = [str(blender), "--background", "--factory-startup", "--disable-autoexec",
                       "--python-exit-code", "1", "--python", str(script), "--",
                       str(source), str(mesh), str(report), str(ratio), str(texture_size)]
                with (job.dir / "blender.log").open("wb") as log:
                    code = _run(cmd, log, timeout, control=control)
                if control is not None and control.requested():
                    raise JobCancelled()
                if code:
                    raise RuntimeError(f"Blender preparation failed ({code}); see {job.dir / 'blender.log'}")
                document = validate_glb(mesh)
                if texture_size and not any(
                    isinstance(material, dict)
                    and isinstance(material.get("pbrMetallicRoughness"), dict)
                    and isinstance(material["pbrMetallicRoughness"].get("baseColorTexture"), dict)
                    for material in document.get("materials", [])
                ):
                    raise RuntimeError("Blender did not embed the baked base-color texture")
                if not report.is_file() or report.stat().st_size > 16384:
                    raise RuntimeError("Blender did not return preparation metrics")
                metrics = json.loads(report.read_text())
                if (not isinstance(metrics, dict)
                        or type(metrics.get("triangles_before")) is not int
                        or type(metrics.get("triangles_after")) is not int
                        or not 0 < metrics["triangles_after"] <= metrics["triangles_before"]
                        or metrics.get("texture_size") != texture_size):
                    raise RuntimeError("Invalid Blender preparation metrics")
                advance(job, Stage.RETOPO, result=metrics)
                if texture_size:
                    advance(job, Stage.UV, result={"method": "smart_project"})
                    advance(job, Stage.BAKE, result={"kind": "vertex_color", "size": texture_size})
                stage = Stage.PACKAGE
                artifact = package_mesh(job.dir, mesh=mesh, before_publish=before_publish)
                job.meta["output"] = str(artifact)
                job.meta["mesh_preparation"] = metrics
                advance(job, stage, result={"glb": str(artifact)})
                advance(job, Stage.DONE)
                return job
        except JobCancelled:
            raise
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            if control is not None and control.finish():
                raise JobCancelled() from exc
            detail = "Blender preparation timed out" if isinstance(exc, subprocess.TimeoutExpired) else str(exc)
            advance(job, stage, "failed", reason=detail)
            raise RuntimeError(detail) from exc
