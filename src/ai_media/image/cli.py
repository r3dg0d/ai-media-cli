"""Local image generation, img2img, and CPU still-image resizing."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import BinaryIO

from PIL import Image, ImageChops

from ai_media.image.cancellation import CancellationControl, ImageJobCancelled, offer_cancellation
from ai_media.shared.jobs import Job
from ai_media.shared.signals import install_sigint_handler, interruptible_cli

_DEVICE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,31}\Z")
_SAMPLERS = ("euler", "euler_a", "heun", "dpm++2m")
_TAIL_BYTES = 8192


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an integer") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ai-media image", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate", help="Create one local PNG; no downloads")
    _image_options(generate, steps=20, guidance=7.0, sampler="euler")
    generate.add_argument("--width", type=_positive_int, default=512)
    generate.add_argument("--height", type=_positive_int, default=512)
    edit = sub.add_parser("edit", help="Transform one local PNG at its original size")
    edit.add_argument("input", type=Path, help="Existing single-frame PNG")
    _image_options(edit, steps=4, guidance=1.0, sampler="euler_a")
    edit.add_argument("--strength", type=float, default=0.65, help="Denoising strength (0 < n ≤ 1)")
    edit.add_argument(
        "--mask", type=Path, help="Same-size grayscale PNG: white edits, black preserves"
    )
    resize = sub.add_parser("resize", help="Enlarge a local still as PNG using CPU resampling")
    resize.add_argument("input", help="Local PNG, JPEG or WebP still")
    resize.add_argument("-o", "--output", required=True, help="New local PNG")
    resize.add_argument("--scale", choices=(2, 3, 4), type=int, required=True)
    resize.add_argument("--method", choices=("bicubic", "lanczos"), default="lanczos")
    from ai_media.image.upscale import configure as configure_upscale

    configure_upscale(sub.add_parser("upscale", help="Run a pinned local tensor upscaler"))
    return parser


def _image_options(
    parser: argparse.ArgumentParser,
    *,
    steps: int,
    guidance: float,
    sampler: str,
) -> None:
    parser.add_argument("prompt", help="Describe the desired image")
    parser.add_argument("--model", type=Path, required=True, help="Local GGUF or safetensors")
    parser.add_argument(
        "--text-encoder", type=Path, help="Local text encoder for a split checkpoint"
    )
    parser.add_argument("--vae", type=Path, help="Local VAE for a split checkpoint")
    parser.add_argument("--offload-to-cpu", action="store_true", help="Use more RAM to save VRAM")
    parser.add_argument("--output", type=Path, required=True, help="New PNG path")
    parser.add_argument("--runner", default="sd-cli", help="Trusted local sd-cli executable")
    parser.add_argument("--device", required=True, help="Single device, e.g. Vulkan0 or CPU")
    parser.add_argument(
        "--gpu-lock",
        action="store_true",
        help="Linux: require the shared advisory GPU reservation before launching the runner",
    )
    parser.add_argument("--steps", type=_positive_int, default=steps)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--guidance", type=float, default=guidance)
    parser.add_argument("--sampler", choices=_SAMPLERS, default=sampler)
    parser.add_argument("--timeout", type=_positive_int, default=300, help="Seconds")
    parser.add_argument(
        "--cancellable",
        action="store_true",
        help="Linux: allow a cooperative cancellation request from ai-media jobs cancel",
    )


def _stop(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def _run(
    argv: list[str],
    sink: BinaryIO,
    timeout: int,
    *,
    lock_fd: int | None = None,
    control: CancellationControl | None = None,
    env: dict[str, str] | None = None,
) -> int:
    inherited = {"pass_fds": (lock_fd,)} if lock_fd is not None else {}
    with subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=sink,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env=env,
        **inherited,
    ) as process:
        try:
            if control is None:
                return process.wait(timeout=timeout)
            deadline = time.monotonic() + timeout
            while True:
                if control.requested():
                    raise ImageJobCancelled()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(argv, timeout)
                try:
                    return process.wait(timeout=min(0.1, remaining))
                except subprocess.TimeoutExpired:
                    continue
        except (
            OSError,
            ValueError,
            ImageJobCancelled,
            subprocess.TimeoutExpired,
            KeyboardInterrupt,
        ):
            if process.poll() is None:
                _stop(process)
            raise


def _log_tail(sink: BinaryIO) -> str:
    sink.seek(max(0, sink.seek(0, os.SEEK_END) - _TAIL_BYTES))
    return sink.read().decode("utf-8", errors="replace").strip()


def _model_file(path: Path, name: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved.suffix.lower() not in {".gguf", ".safetensors"} or not resolved.is_file():
        raise ValueError(f"{name} must be an existing local .gguf or .safetensors file")
    return resolved


def _validate_size(width: int, height: int) -> None:
    if any(value < 64 or value % 64 or value > 2048 for value in (width, height)):
        raise ValueError("width and height must be multiples of 64 from 64 to 2048")


def _edit_input(path: Path) -> Image.Image:
    if path.suffix.lower() != ".png" or not path.is_file():
        raise ValueError("edit requires an existing local single-frame PNG")
    try:
        with Image.open(path, formats=["PNG"]) as picture:
            _validate_size(*picture.size)
            if picture.n_frames != 1:
                raise ValueError("edit requires a single-frame PNG")
            return picture.convert("RGBA")
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("edit input is not a valid PNG") from exc


def _edit_mask(path: Path, size: tuple[int, int]) -> Image.Image:
    if path.suffix.lower() != ".png" or not path.is_file():
        raise ValueError("mask must be an existing local grayscale PNG")
    try:
        with Image.open(path, formats=["PNG"]) as picture:
            if picture.size != size or picture.n_frames != 1 or picture.mode not in {"1", "L"}:
                raise ValueError("mask must be a single grayscale PNG matching the input size")
            mask = picture.convert("L")
            if mask.getbbox() is None:
                raise ValueError("mask has no selected pixels (white edits, black preserves)")
            return mask
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("mask is not a valid PNG") from exc


def generate(
    args: argparse.Namespace, *, cancellation_job: str | None = None,
    inherited_lock_fd: int | None = None,
) -> dict[str, object]:
    """Run the image worker, optionally borrowing a workflow-owned reservation."""
    if cancellation_job is None:
        return _generate(args, inherited_lock_fd=inherited_lock_fd)
    with offer_cancellation(cancellation_job) as control:
        try:
            return _generate(args, inherited_lock_fd=inherited_lock_fd, control=control)
        except ImageJobCancelled:
            raise
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            # If a request won before an error, keep the accepted cancellation
            # consistent with history as long as we have not crossed publish.
            if control.finish():
                raise ImageJobCancelled() from exc
            raise


def _generate(
    args: argparse.Namespace, *, inherited_lock_fd: int | None = None,
    control: CancellationControl | None = None, retire_before_publish: bool = True,
) -> dict[str, object]:
    gpu_lock = getattr(args, "gpu_lock", False)
    if gpu_lock and inherited_lock_fd is not None:
        raise ValueError("cannot acquire a second GPU lock under a workflow reservation")
    if not args.prompt.strip() or len(args.prompt) > 4096:
        raise ValueError("prompt must contain 1 to 4096 characters")
    if not _DEVICE.fullmatch(args.device):
        raise ValueError("select one local device, e.g. Vulkan0 or CPU")
    if not 1 <= args.steps <= 100 or not 0 <= args.seed < 2**63:
        raise ValueError(
            "steps must be 1–100 and seed must be a non-negative signed 64-bit integer"
        )
    if not math.isfinite(args.guidance) or not 1 <= args.guidance <= 20:
        raise ValueError("guidance must be 1–20 (use 1 to disable classifier-free guidance)")
    if not 1 <= args.timeout <= 3600:
        raise ValueError("timeout must be 1–3600 seconds")

    edit = getattr(args, "command", None) == "edit"
    source = None
    original = None
    picture = None
    mask = None
    mask_path = None
    if edit:
        if not math.isfinite(args.strength) or not 0 < args.strength <= 1:
            raise ValueError("strength must be greater than 0 and at most 1")
        if args.steps * args.strength < 1:
            raise ValueError("steps × strength must be at least 1")
        source = args.input.expanduser().resolve()
        original = _edit_input(source)
        width, height = original.size
        if args.mask is not None:
            mask_path = args.mask.expanduser().resolve()
            mask = _edit_mask(mask_path, original.size)
        backdrop = Image.new("RGBA", original.size, "white")
        backdrop.alpha_composite(original)
        picture = backdrop.convert("RGB")
    else:
        width, height = args.width, args.height
        _validate_size(width, height)

    model = _model_file(args.model, "model")
    if bool(args.text_encoder) != bool(args.vae):
        raise ValueError("split checkpoints require both --text-encoder and --vae")
    components: dict[str, str] = {}
    backend_args = ["-m", str(model)]
    if args.text_encoder and args.vae:
        components = {
            "text_encoder": str(_model_file(args.text_encoder, "text encoder")),
            "vae": str(_model_file(args.vae, "VAE")),
        }
        if len({str(model), *components.values()}) != 3:
            raise ValueError("split checkpoint files must be distinct")
        backend_args = [
            "--diffusion-model",
            str(model),
            "--llm",
            components["text_encoder"],
            "--vae",
            components["vae"],
        ]
    if args.offload_to_cpu:
        backend_args.append("--offload-to-cpu")
    requested = args.output.expanduser().absolute()
    output = requested.parent.resolve() / requested.name
    if output.suffix.lower() != ".png":
        raise ValueError("output must end in .png")
    if os.path.lexists(output):
        raise ValueError(f"refusing to overwrite {output}")
    executable = shutil.which(args.runner)
    if executable is None:
        raise ValueError("sd-cli was not found; pass --runner /path/to/a/trusted/sd-cli")
    executable = str(Path(executable).absolute())
    with ExitStack() as stack:
        lock_fd = inherited_lock_fd
        if gpu_lock:
            if sys.platform != "linux":
                raise ValueError("--gpu-lock is available on Linux only")
            from ai_media.shared.resources import reserve_gpu

            lock_fd = stack.enter_context(reserve_gpu())
        output.parent.mkdir(parents=True, exist_ok=True)
        directory = stack.enter_context(
            tempfile.TemporaryDirectory(prefix=".ai-media-image-", dir=output.parent)
        )
        pending = Path(directory) / "image.png"
        if picture is not None:
            init = Path(directory) / "init.png"
            picture.save(init)
            backend_args += ["--init-img", str(init), "--strength", str(args.strength)]
            if mask is not None:
                init_mask = Path(directory) / "mask.png"
                mask.save(init_mask)
                backend_args += ["--mask", str(init_mask)]
        argv = [
            executable,
            "--backend",
            args.device,
            *backend_args,
            "-p",
            args.prompt,
            "-W",
            str(width),
            "-H",
            str(height),
            "--seed",
            str(args.seed),
            "--steps",
            str(args.steps),
            "--cfg-scale",
            str(args.guidance),
            "--sampling-method",
            args.sampler,
            "-o",
            str(pending),
        ]
        if control is not None and control.requested():
            raise ImageJobCancelled()
        start = time.perf_counter()
        with tempfile.TemporaryFile() as log:
            result = _run(
                argv,
                log,
                args.timeout,
                lock_fd=lock_fd,
                control=control,
            )
            if result:
                detail = _log_tail(log)
                raise RuntimeError(f"sd-cli exited {result}" + (f":\n{detail}" if detail else ""))
        elapsed = time.perf_counter() - start
        if control is not None and control.requested():
            raise ImageJobCancelled()
        if not pending.is_file() or pending.is_symlink():
            raise RuntimeError("sd-cli did not produce a PNG")
        composite = None
        try:
            with Image.open(pending, formats=["PNG"]) as rendered:
                if rendered.size != (width, height) or rendered.n_frames != 1:
                    raise RuntimeError("output does not match the requested single PNG dimensions")
                rendered.verify()
            with Image.open(pending, formats=["PNG"]) as rendered:
                rendered.load()
                if mask is not None and original is not None:
                    # The VAE can change pixels even where the inference mask is zero.
                    # Restore the original decoded RGBA exactly at those positions.
                    composite = Image.composite(rendered.convert("RGBA"), original, mask)
                    difference = ImageChops.difference(original, composite)
                    if not difference.getbbox(alpha_only=False):
                        raise RuntimeError("edit did not change pixels inside the mask")
                elif picture is not None:
                    if not ImageChops.difference(picture, rendered.convert("RGB")).getbbox():
                        raise RuntimeError(
                            "edit did not change source pixels; try different strength"
                        )
        except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
            raise RuntimeError("sd-cli produced an invalid PNG") from exc
        if composite is not None:
            pending = Path(directory) / "composited.png"
            composite.save(pending)
        # A completed decode only checks the cached bytes. Flush the staged
        # PNG before publication while cancellation is still available.
        with pending.open("rb") as file:
            os.fsync(file.fileno())
        # Keep the marker live through PNG verification and mask compositing.
        # Under its lock, retire it before atomic publication so a request
        # either wins (no output) or is refused after the cutoff.
        if control is not None:
            cancelled = control.finish() if retire_before_publish else control.requested()
            if cancelled:
                raise ImageJobCancelled()
        try:
            # Both paths are in the same filesystem. Linking publishes the
            # completed file atomically without replacing a racing writer.
            os.link(pending, output, follow_symlinks=False)
        except FileExistsError as exc:
            raise RuntimeError(f"refusing to overwrite {output}") from exc

    result = {
        "output": str(output),
        "model": str(model),
        "device": args.device,
        "components": components,
        "offload_to_cpu": args.offload_to_cpu,
        "width": width,
        "height": height,
        "seed": args.seed,
        "steps": args.steps,
        "guidance": args.guidance,
        "sampler": args.sampler,
        "runner_seconds": round(elapsed, 3),
    }
    if lock_fd is not None:
        result["gpu_lock"] = "shared"
    if source is not None:
        result.update(input=str(source), strength=args.strength)
    if mask_path is not None:
        result.update(mask=str(mask_path), mask_mode="native-and-output-composite")
    return result


@interruptible_cli
def main(argv: list[str] | None = None) -> None:
    install_sigint_handler()
    args = build_parser().parse_args(argv)
    if args.command == "resize":
        from ai_media.image.resize import resize_still

        try:
            result = resize_still(args.input, args.output, scale=args.scale, method=args.method)
        except (OSError, RuntimeError, ValueError) as exc:
            sys.exit(f"ai-media image: {exc}")
        print(json.dumps(result))
        return
    if args.cancellable and sys.platform != "linux":
        sys.exit("ai-media image: --cancellable is available on Linux only")
    try:
        job = Job.create("image")
    except OSError:
        if args.cancellable:
            sys.exit("ai-media image: could not record cancellable image job")
        job = None
        print("warning: could not record image job status", file=sys.stderr)
    try:
        cancellation_job = job.job_id if args.cancellable and job else None
        if args.command == "upscale":
            from ai_media.image.upscale import upscale

            result = upscale(args, cancellation_job=cancellation_job)
        else:
            result = generate(args, cancellation_job=cancellation_job)
    except ImageJobCancelled:
        _record_status(job, "cancelled")
        print("ai-media image: job cancelled", file=sys.stderr)
        sys.exit(130)
    except KeyboardInterrupt:
        _record_status(job, "cancelled")
        raise
    except subprocess.TimeoutExpired:
        _record_status(job, "failed")
        sys.exit(f"ai-media image: runner exceeded {args.timeout} seconds")
    except (OSError, RuntimeError, ValueError) as exc:
        _record_status(job, "failed")
        sys.exit(f"ai-media image: {exc}")
    _record_status(job, "completed")
    if job:
        result["job_id"] = job.job_id
    print(json.dumps(result))


def _record_status(job: Job | None, status: str) -> None:
    if job is not None:
        try:
            job.status = status
            job.save()
        except OSError:
            print("warning: could not update image job status", file=sys.stderr)
