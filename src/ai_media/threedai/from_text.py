"""Compose the local image runner and a separate TripoSR worker."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageChops, ImageDraw

from ai_media.image.cli import _generate, _log_tail, _run
from ai_media.shared.cancellation import CancellationControl, JobCancelled, offer_cancellation
from ai_media.shared.jobs import Job

from .gpu import gpu_reservation
from .package import run as package_mesh
from .state import Stage, advance, create_job

_REFERENCE_HINT = (
    "Single isolated object, full object centered, three-quarter front view, "
    "plain solid white background, no scenery, no other objects."
)


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("prompt", help="Describe one object")
    parser.add_argument("--image-model", type=Path, required=True, help="Local SDXL Turbo model")
    parser.add_argument("--image-runner", default="sd-cli", help="Trusted local sd-cli executable")
    parser.add_argument("--image-device", required=True, help="Single device, e.g. Vulkan0")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--triposr-python", type=Path, required=True, help="Local worker Python")
    parser.add_argument("--triposr-source", type=Path, required=True, help="Local TripoSR checkout")
    parser.add_argument(
        "--triposr-weights", type=Path, required=True, help="Local checkpoint directory"
    )
    parser.add_argument("--mesh-device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--resolution", type=int, choices=(96, 128, 144, 192, 256), default=144)
    parser.add_argument("--image-timeout", type=int, default=180)
    parser.add_argument("--mesh-timeout", type=int, default=180)
    parser.add_argument("--cancellable", action="store_true",
                        help="Linux: allow requests from ai-media jobs cancel --kind 3dai")
    parser.add_argument(
        "--gpu-lock",
        action="store_true",
        help="Linux: take one shared advisory GPU reservation for both workers",
    )


def prepare_reference(source: Path, target: Path) -> None:
    """Key a light, nearly flat backdrop from the border, not the interior."""
    with Image.open(source, formats=["PNG"]) as picture:
        rgb = picture.convert("RGB")
    w, h = rgb.size
    pixels = rgb.load()
    edges = [pixels[x, y] for x in range(w) for y in (0, h - 1)]
    edges.extend(pixels[x, y] for y in range(h) for x in (0, w - 1))
    key = tuple(round(statistics.median(channel)) for channel in zip(*edges, strict=True))
    # Pale neutral gradients at the edge are often a reflected studio backdrop.
    # Allow them into the flood-fill, but keep darker objects and interior color.
    matching_edges = sum(
        max(abs(a - b) for a, b in zip(pixel, key, strict=True)) < 30
        or (min(pixel) >= 185 and max(pixel) - min(pixel) <= 24)
        for pixel in edges
    )
    if min(key) < 190 or matching_edges < len(edges) * 0.9:
        raise RuntimeError("image lacks a light, even backdrop; try a simpler prompt or seed")
    delta = ImageChops.difference(rgb, Image.new("RGB", rgb.size, key))
    r, g, b = delta.split()
    distance = ImageChops.lighter(ImageChops.lighter(r, g), b)
    mask = distance.point(lambda n: 0 if n < 35 else 255)
    r, g, b = rgb.split()
    darkness = ImageChops.darker(ImageChops.darker(r, g), b)
    brightness = ImageChops.lighter(ImageChops.lighter(r, g), b)
    chroma = ImageChops.subtract(brightness, darkness)
    keep = ImageChops.lighter(
        chroma.point(lambda n: 255 if n > 24 else 0),
        darkness.point(lambda n: 255 if n < 185 else 0),
    )
    mask = ImageChops.multiply(mask, keep)
    # Pad with background so only regions connected to an image edge are keyed.
    padded = Image.new("L", (w + 2, h + 2))
    padded.paste(mask, (1, 1))
    ImageDraw.floodfill(padded, (0, 0), 128)
    mask = padded.crop((1, 1, w + 1, h + 1)).point(lambda n: 0 if n == 128 else 255)
    bbox = mask.getbbox()
    if bbox is None or mask.histogram()[255] < w * h * 0.04:
        raise RuntimeError("no distinct foreground object in the generated image")
    if bbox[0] == 0 or bbox[1] == 0 or bbox[2] == w or bbox[3] == h:
        raise RuntimeError("foreground touches an image edge; try a simpler prompt or seed")
    cutout = rgb.crop(bbox)
    cutout.putalpha(mask.crop(bbox))
    cutout.thumbnail((436, 436), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (512, 512), (128, 128, 128, 255))
    canvas.alpha_composite(cutout, ((512 - cutout.width) // 2, (512 - cutout.height) // 2))
    canvas.convert("RGB").save(target)


def from_text(args: argparse.Namespace) -> Job:
    prompt = args.prompt.strip()
    if not prompt or len(f"{prompt}. {_REFERENCE_HINT}") > 4096:
        raise ValueError("provide a nonempty object prompt shorter than 3900 characters")
    python = args.triposr_python.expanduser()
    source = args.triposr_source.expanduser().resolve()
    weights = args.triposr_weights.expanduser().resolve()
    if not python.is_absolute() or not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError("--triposr-python must name a trusted absolute Python executable")
    if not (source / "tsr" / "system.py").is_file():
        raise ValueError("--triposr-source must point at an existing local TripoSR checkout")
    if not all((weights / name).is_file() for name in ("config.yaml", "model.ckpt")):
        raise ValueError("--triposr-weights must contain local config.yaml and model.ckpt")
    if not 1 <= args.mesh_timeout <= 1800:
        raise ValueError("--mesh-timeout must be 1–1800 seconds")

    cancellable = getattr(args, "cancellable", False)
    if cancellable and sys.platform != "linux":
        raise ValueError("--cancellable is available on Linux only")
    with gpu_reservation(getattr(args, "gpu_lock", False)) as lock_fd:
        resource = {"gpu_lock": "shared"} if lock_fd is not None else {}
        job = create_job(workflow="sdxl-turbo-triposr", seed=args.seed, **resource)
        with (offer_cancellation(job.job_id, kind="3dai") if cancellable else nullcontext()) as control:
            try:
                return _execute(args, prompt, python, source, weights, job=job,
                                lock_fd=lock_fd, control=control)
            except JobCancelled:
                try:
                    job.add_stage("stop", "cancelled")
                except OSError:
                    print("warning: could not record cancelled 3D job", file=sys.stderr)
                raise


def _execute(
    args: argparse.Namespace,
    prompt: str,
    python: Path,
    source: Path,
    weights: Path,
    *,
    job: Job,
    lock_fd: int | None,
    control: CancellationControl | None,
) -> Job:
    def checkpoint() -> None:
        if control is not None and control.requested():
            raise JobCancelled()

    def before_publish() -> None:
        if control is not None and control.finish():
            raise JobCancelled()

    stage = Stage.INGEST
    with job.cancel_on_interrupt():
        try:
            reference = job.dir / "reference.png"
            prepared = job.dir / "triposr-input.png"
            image_settings = _generate(
                argparse.Namespace(
                    prompt=f"{prompt}. {_REFERENCE_HINT}",
                    model=args.image_model,
                    runner=args.image_runner,
                    device=args.image_device,
                    output=reference,
                    text_encoder=None,
                    vae=None,
                    offload_to_cpu=False,
                    width=512,
                    height=512,
                    steps=4,
                    guidance=1.0,
                    seed=args.seed,
                    sampler="euler_a",
                    timeout=args.image_timeout,
                ),
                inherited_lock_fd=lock_fd, control=control, retire_before_publish=False,
            )
            checkpoint()
            job.meta["reference"] = str(reference)
            prepare_reference(reference, prepared)
            checkpoint()
            job.meta["mesh_input"] = str(prepared)
            advance(job, stage, result=image_settings)
            stage = Stage.RECONSTRUCT
            with TemporaryDirectory(prefix=".triposr-", dir=job.dir) as directory:
                model = Path(directory) / "model.glb"
                worker = Path(__file__).with_name("triposr_worker.py")
                argv = [
                    str(python),
                    str(worker),
                    str(source),
                    str(weights),
                    str(prepared),
                    str(model),
                    args.mesh_device,
                    str(args.resolution),
                ]
                with (job.dir / "triposr.log").open("w+b") as log:
                    code = _run(argv, log, args.mesh_timeout, lock_fd=lock_fd, control=control)
                    checkpoint()
                    if code:
                        raise RuntimeError(f"TripoSR worker exited {code}:\n{_log_tail(log)}")
                if model.is_symlink() or not model.is_file():
                    raise RuntimeError("TripoSR worker did not produce a local GLB")
                advance(job, stage, result={"backend": "TripoSR", "resolution": args.resolution})
                stage = Stage.PACKAGE
                artifact = package_mesh(job.dir, mesh=model, before_publish=before_publish)
            job.meta["output"] = str(artifact)
            advance(job, stage, result={"glb": str(artifact)})
            advance(job, Stage.DONE)
            return job
        except JobCancelled:
            raise
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            if control is not None and control.finish():
                raise JobCancelled() from exc
            detail = (
                f"{stage.value} timed out"
                if isinstance(exc, subprocess.TimeoutExpired)
                else str(exc)
            )
            advance(job, stage, "failed", reason=detail)
            raise RuntimeError(f"{detail} (job {job.job_id}; {job.dir})") from exc


def report(job: Job) -> str:
    return json.dumps({"job_id": job.job_id, "status": job.status, **job.meta}, indent=2)
