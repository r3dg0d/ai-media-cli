"""Local Wan2.2 TI2V 5B text/image-to-video through a caller-selected sd-cli."""
from __future__ import annotations

import json
import math
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, nullcontext
from fractions import Fraction
from pathlib import Path
from typing import Any

from ai_media.shared.cancellation import CancellationControl, JobCancelled


def _local(value: str, label: str) -> Path:
    if "://" in value:
        raise ValueError(f"{label} must be a local path")
    return Path(value).expanduser().resolve()


def _reference(value: str, width: int, height: int):
    """Decode exactly one full-size local image, without passing user bytes to sd-cli."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    source = _local(value, "reference image")
    if source.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise ValueError("reference image must be PNG, JPEG, or WebP")
    try:
        info = source.stat()
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= 32 * 1024 * 1024:
            raise ValueError("reference image must be a regular file between 1 byte and 32 MiB")
        with Image.open(source, formats=("PNG", "JPEG", "WEBP")) as opened:
            if opened.size not in {(width, height), (height, width)}:
                raise ValueError(f"reference image must match output dimensions {width}×{height}")
            if getattr(opened, "n_frames", 1) != 1:
                raise ValueError("reference image must contain exactly one still frame")
            rotated = ImageOps.exif_transpose(opened)
            if rotated.size != (width, height):
                raise ValueError(f"reference image must match output dimensions {width}×{height}")
            # Normalize metadata and color mode; composite transparent pixels over white.
            if rotated.mode in {"RGBA", "LA"} or "transparency" in rotated.info:
                rgba = rotated.convert("RGBA")
                rgb = Image.new("RGB", rgba.size, "white")
                rgb.paste(rgba, mask=rgba.getchannel("A"))
                return rgb
            return rotated.convert("RGB")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError(f"could not decode reference image: {exc}") from exc


def _check_cancel(control: CancellationControl | None) -> None:
    if control is not None and control.requested():
        raise JobCancelled()


def _kill(process: subprocess.Popen) -> None:
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except ProcessLookupError:
        pass
    process.wait()


def _run(command: list[str], directory: Path, label: str, timeout: int, *,
         lock_fd: int | None = None, control: CancellationControl | None = None) -> None:
    _check_cancel(control)
    log = directory / "process.log"
    with log.open("wb") as sink:
        with subprocess.Popen(
            command, cwd=directory, stdin=subprocess.DEVNULL, stdout=sink,
            stderr=subprocess.STDOUT, start_new_session=os.name == "posix",
            **({"pass_fds": (lock_fd,)} if lock_fd is not None else {}),
        ) as process:
            try:
                deadline = time.monotonic() + timeout
                while True:
                    _check_cancel(control)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(command, timeout)
                    try:
                        status = process.wait(timeout=min(0.1, remaining) if control else remaining)
                    except subprocess.TimeoutExpired:
                        if control is None:
                            raise
                        continue
                    break
            except (subprocess.TimeoutExpired, KeyboardInterrupt, JobCancelled):
                _kill(process)
                raise
    _check_cancel(control)
    if status:
        with log.open("rb") as report:
            report.seek(max(0, report.seek(0, 2) - 3500))
            message = report.read().decode("utf-8", "replace").strip()
        raise RuntimeError(f"{label} failed (exit {status}): {message}")


def _verify(probe: str, path: Path, width: int, height: int, frames: int, fps: int,
            *, control: CancellationControl | None = None) -> dict:
    try:
        if not stat.S_ISREG(path.lstat().st_mode) or path.stat().st_size == 0:
            raise ValueError("output is empty or is not a regular file")
        argv = [probe, "-v", "error", "-protocol_whitelist", "file,pipe", "-count_frames",
                "-show_entries",
                "stream=codec_type,codec_name,width,height,nb_read_frames,avg_frame_rate,duration"
                ":format=format_name", "-of", "json", str(path)]
        _check_cancel(control)
        with subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
            text=True, errors="replace", start_new_session=os.name == "posix",
        ) as proc:
            try:
                deadline = time.monotonic() + 40
                while True:
                    _check_cancel(control)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(argv, 40)
                    try:
                        stdout, stderr = proc.communicate(
                            timeout=min(0.1, remaining) if control else remaining,
                        )
                    except subprocess.TimeoutExpired:
                        if control is None:
                            raise
                        continue
                    break
            except (subprocess.TimeoutExpired, KeyboardInterrupt, JobCancelled):
                _kill(proc)
                raise
        _check_cancel(control)
        if proc.returncode or stderr.strip():
            raise ValueError(stderr.strip()[-1000:] or "ffprobe failed")
        data = json.loads(stdout)
        if len(data["streams"]) != 1:
            raise ValueError("expected exactly one silent video track")
        stream = data["streams"][0]
        duration = float(stream["duration"])
        if (
            stream["codec_type"] != "video" or stream["codec_name"] != "h264"
            or "mp4" not in data["format"]["format_name"].split(",")
            or (stream["width"], stream["height"]) != (width, height)
            or int(stream["nb_read_frames"]) != frames
            or Fraction(stream["avg_frame_rate"]) != fps
            or not math.isfinite(duration) or abs(duration - frames / fps) > 0.5 / fps
        ):
            raise ValueError(f"unexpected format, dimensions, frame count, or timing: {stream}")
        return {"width": width, "height": height, "frames": frames, "fps": fps,
                "duration_seconds": duration, "codec": "h264", "audio": False}
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
        raise RuntimeError(f"could not verify Wan MP4 output: {exc}") from exc


def generate_wan(
    *, sd_cli: str, diffusion_model: str, t5xxl: str, vae: str, prompt: str,
    output: str, width: int = 832, height: int = 480, frames: int = 33,
    fps: int = 8, steps: int = 28, seed: int = 42, timeout: int = 900,
    offload: bool = True, dry_run: bool = False, image: str | None = None, gpu_lock: bool = False,
    control: CancellationControl | None = None,
) -> dict[str, Any]:
    if not (128 <= width <= 832 and 128 <= height <= 832
            and width % 32 == height % 32 == 0 and width * height <= 832 * 480):
        raise ValueError("dimensions must be multiples of 32, each 128–832, at most 399360 pixels")
    if not (5 <= frames <= 81 and (frames - 1) % 4 == 0):
        raise ValueError("use 5–81 frames in increments of 4 (5, 9, 13, …)")
    if not (4 <= fps <= 24 and 1 <= steps <= 40 and 1 <= timeout <= 3600):
        raise ValueError("use 4–24 FPS, 1–40 steps, and 1–3600 seconds timeout")
    if not (-1 <= seed <= 2**32 - 1):
        raise ValueError("seed must be -1 (random) or a 32-bit unsigned integer")
    if not prompt.strip() or len(prompt) > 2000:
        raise ValueError("provide a prompt between 1 and 2000 characters")

    runner = _local(sd_cli, "sd-cli")
    requested = Path(output).expanduser().absolute()
    if "://" in output or requested.suffix.lower() != ".mp4":
        raise ValueError("output must be a local MP4 path")
    target = requested.parent.resolve() / requested.name
    models = [
        _local(diffusion_model, "diffusion model"), _local(t5xxl, "UMT5 text encoder"),
        _local(vae, "Wan 2.2 VAE"),
    ]
    if len(set(models)) != 3:
        raise ValueError("provide three different split model files")
    for path, extensions in zip(models, [{".gguf", ".safetensors"}] * 2 + [{".safetensors"}]):
        if path.suffix.lower() not in extensions:
            raise ValueError(f"unexpected split model file format: {path.name}")
    command = [str(runner), "-M", "vid_gen", "--diffusion-model", str(models[0]),
               "--t5xxl", str(models[1]), "--vae", str(models[2]), "-p", prompt,
               "--cfg-scale", "6.0", "--sampling-method", "euler", "--flow-shift", "3.0",
               "-W", str(width), "-H", str(height), "--video-frames", str(frames),
               "--fps", str(fps), "--steps", str(steps), "-s", str(seed)]
    if offload:
        command.append("--offload-to-cpu")
    reference = _reference(image, width, height) if image is not None else None
    result: dict[str, Any] = {"method": "wan22-ti2v-5b-sd-cli", "output": str(target),
                              "frames": frames, "fps": fps, "width": width, "height": height}
    if reference is not None:
        result["conditioning"] = "image"
    if gpu_lock:
        result["gpu_lock"] = "shared"
    if dry_run:
        planned_reference = ["-i", "<staging>/reference.png"] if reference is not None else []
        return {**result, "status": "planned",
                "argv": [*command, *planned_reference, "-o", "<staging>/native.avi"]}
    _check_cancel(control)
    if not runner.is_file() or not os.access(runner, os.X_OK):
        raise ValueError("provide a trusted local executable with --sd-cli")
    for path in models:
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"split model file missing or empty: {path}")
    if os.path.lexists(target):
        raise FileExistsError(f"output already exists; choose another path: {target}")
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("local FFmpeg with libx264 and ffprobe are required")

    reservation = nullcontext()
    if gpu_lock:
        if sys.platform != "linux":
            raise ValueError("the shared GPU reservation is supported only on Linux")
        from ai_media.shared.resources import reserve_gpu

        reservation = reserve_gpu()
    begin = time.monotonic()
    with ExitStack() as staging:
        with reservation as lock_fd:
            # Acquire before staging or invoking anything, including on a busy GPU.
            target.parent.mkdir(parents=True, exist_ok=True)
            stage = staging.enter_context(tempfile.TemporaryDirectory(prefix=".wan-video-", dir=target.parent))
            directory = Path(stage)
            native, pending = directory / "native.avi", directory / "render.mp4"
            if reference is not None:
                normalized = directory / "reference.png"
                clean_pixels = reference.copy()
                clean_pixels.info.clear()
                clean_pixels.save(normalized, format="PNG")
                command.extend(["-i", str(normalized)])
            _run([*command, "-o", str(native)], directory, "sd-cli Wan generation", timeout,
                 lock_fd=lock_fd, control=control)
        if not native.exists() or not stat.S_ISREG(native.lstat().st_mode) or native.stat().st_size == 0:
            raise RuntimeError("sd-cli did not produce native AVI output")
        # AVI is the runner's native output; preserve its timing, do not fake
        # requested frames/fps by duplicating or resampling during conversion.
        _run([ffmpeg, "-hide_banner", "-loglevel", "error", "-xerror", "-nostdin",
              "-protocol_whitelist", "file,pipe", "-f", "avi", "-i", str(native),
              "-map", "0:v:0", "-an", "-map_metadata", "-1", "-fps_mode", "passthrough",
              "-c:v", "libx264", "-pix_fmt", "yuv420p", "-threads", "4",
              "-movflags", "+faststart", "-n", str(pending)],
             directory, "FFmpeg AVI to MP4 conversion", 120, control=control)
        result.update(_verify(ffprobe, pending, width, height, frames, fps, control=control))
        if control is not None and control.finish():
            raise JobCancelled()
        try:
            os.link(pending, target, follow_symlinks=False)
        except FileExistsError:
            raise FileExistsError(f"output appeared during generation; refusing to overwrite: {target}") from None
    return {**result, "status": "completed", "elapsed_seconds": round(time.monotonic() - begin, 3)}
