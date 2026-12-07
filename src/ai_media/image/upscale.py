"""Opt-in local CPU adapter for a trusted executable and a pinned tensor file."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import stat
import struct
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

from PIL import Image

from ai_media.image.cancellation import ImageJobCancelled, offer_cancellation
from ai_media.image.resize import _decode
from ai_media.image.tensor_format import open_nofollow, tensor_header

_WEIGHT_CAP = 512 * 1024 * 1024
_HEADER_CAP = 4 * 1024 * 1024
_PNG_CAP = 80 * 1024 * 1024
_SHA = re.compile(r"[0-9a-f]{64}\Z")


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("input", help="Local RGB PNG, JPEG or WebP still")
    parser.add_argument("-o", "--output", required=True, help="New RGB PNG")
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--runner", help="Trusted absolute executable; not sandboxed by the CLI")
    backend.add_argument("--backend", choices=("espcn-rgb-v1",),
                         help="Built-in bounded CPU RGB sub-pixel CNN")
    parser.add_argument("--weights", required=True, help="Exact local .safetensors file")
    parser.add_argument("--weights-sha256", required=True, help="Expected lowercase SHA-256")
    parser.add_argument("--scale", choices=(2, 3, 4), type=int, required=True)
    parser.add_argument("--timeout", type=int, default=120, help="Runner seconds (1–300)")
    parser.add_argument("--cancellable", action="store_true", help="Linux: allow ai-media jobs cancel")


def _snapshot(source: Path, dest: Path, expected: str, control, *, weight_limit=_WEIGHT_CAP) -> None:
    if source.suffix.lower() != ".safetensors" or not _SHA.fullmatch(expected):
        raise ValueError("provide a local .safetensors file and 64 lowercase hex SHA-256")
    with open_nofollow(source) as original, dest.open("xb") as frozen:
        st = os.fstat(original.fileno())
        if not stat.S_ISREG(st.st_mode) or not 9 < st.st_size <= weight_limit:
            raise ValueError(f"safetensors weights must be a regular file up to {weight_limit // 1024} KiB")
        prefix = original.read(8)
        if len(prefix) != 8:
            raise ValueError("truncated safetensors length")
        length = struct.unpack("<Q", prefix)[0]
        if not 2 <= length <= min(_HEADER_CAP, st.st_size-9):
            raise ValueError("safetensors header exceeds the bound or is truncated")
        raw = original.read(length)
        if len(raw) != length:
            raise ValueError("truncated safetensors header")
        tensor_header(raw, st.st_size - 8 - length)
        digest = hashlib.sha256(prefix + raw)
        frozen.write(prefix)
        frozen.write(raw)
        remaining = st.st_size - 8 - length
        while remaining:
            _check(control)
            data = original.read(min(remaining, 1024 * 1024))
            if not data:
                raise ValueError("truncated safetensors payload")
            digest.update(data)
            frozen.write(data)
            remaining -= len(data)
        if original.read(1) or digest.hexdigest() != expected:
            raise ValueError("local safetensors SHA-256 does not match the expected digest")
    dest.chmod(0o400)


def _check(control) -> None:
    if control is not None and control.requested():
        raise ImageJobCancelled()


def upscale(args: argparse.Namespace, *, cancellation_job: str | None = None) -> dict:
    from ai_media.image.cli import _log_tail, _run

    for value in (args.input, args.output, args.weights, args.runner or ""):
        if "://" in value:
            raise ValueError("upscale accepts local paths only")
    if not 1 <= args.timeout <= 300:
        raise ValueError("upscale timeout must be between 1 and 300 seconds")
    source, output, weights = (Path(p).expanduser() for p in (args.input, args.output, args.weights))
    runner = Path(args.runner).expanduser() if args.runner else None
    output = output.absolute()
    if runner is not None and (not runner.is_absolute() or not runner.is_file() or not os.access(runner, os.X_OK)):
        raise ValueError("--runner must name an existing trusted absolute executable")
    if output.suffix.lower() != ".png" or os.path.lexists(output):
        raise ValueError("choose a new .png output; existing entries are never overwritten")
    with (offer_cancellation(cancellation_job) if cancellation_job else nullcontext()) as control:
        try:
            _check(control)
            with _decode(source, args.scale) as image:
                if image.mode != "RGB":
                    raise ValueError("upscale requires opaque input; flatten transparency explicitly")
                width, height = image.size
                if runner is None:
                    from ai_media.image.espcn import WEIGHT_LIMIT, validate_size
                    validate_size(width, height)
                expected_size = width * args.scale, height * args.scale
                output.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(prefix=".image-upscale-", dir=output.parent) as temp:
                    folder = Path(temp)
                    clean, snapshot, pending, final = (folder / p for p in
                        ("input.png", "weights.safetensors", "runner.png", "verified.png"))
                    image.save(clean, format="PNG")
                    _snapshot(weights, snapshot, args.weights_sha256, control,
                              weight_limit=_WEIGHT_CAP if runner else WEIGHT_LIMIT)
                    _check(control)
                    executable = [str(runner)] if runner else [sys.executable, "-P", "-s", "-m", "ai_media.image.espcn"]
                    argv = [*executable, "--input", str(clean), "--output", str(pending),
                            "--weights", str(snapshot), "--scale", str(args.scale), "--device", "cpu"]
                    with tempfile.TemporaryFile() as log:
                        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                               "CUDA_VISIBLE_DEVICES": ""}
                        if runner is None:
                            # Nix script wrapping can set sys.path in the parent
                            # without exporting it to a plain Python subprocess.
                            # Pass only the two already resolved import roots;
                            # -P/-s exclude a caller's CWD/user site in the worker.
                            env["PYTHONPATH"] = os.pathsep.join(map(str, (
                                Path(__file__).resolve().parents[2],
                                Path(Image.__file__).resolve().parents[1],
                            )))
                        status = _run(argv, log, args.timeout, control=control, env=env)
                        _check(control)
                        if status:
                            raise RuntimeError(f"upscale runner exited {status}: {_log_tail(log)}")
                    with open_nofollow(pending) as file:
                        st = os.fstat(file.fileno())
                        if not stat.S_ISREG(st.st_mode) or not 0 < st.st_size <= _PNG_CAP:
                            raise ValueError("runner PNG output must be a bounded regular file")
                        header = file.read(25)
                        file.seek(0)
                        with Image.open(file, formats=["PNG"]) as result:
                            if (result.size != expected_size or result.mode != "RGB"
                                    or result.n_frames != 1 or len(header) != 25 or header[24] != 8):
                                raise ValueError("runner must return one 8-bit RGB PNG at the requested scale")
                            result.load()
                            result.info.clear()
                            result.save(final, format="PNG")
                    with final.open("rb") as file:
                        digest = hashlib.file_digest(file, "sha256").hexdigest()
                        os.fsync(file.fileno())
                    if control is not None and control.finish():
                        raise ImageJobCancelled()
                    try:
                        os.link(final, output, follow_symlinks=False)
                    except FileExistsError as exc:
                        raise ValueError("output appeared; refusing to overwrite") from exc
        except ImageJobCancelled:
            raise
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            if control is not None and control.finish():
                raise ImageJobCancelled() from exc
            raise
    return {"implementation": "trusted-local-runner" if runner else "espcn-rgb-v1", "device_requested": "cpu",
            "weights_sha256": args.weights_sha256, "scale": args.scale, "width": expected_size[0],
            "height": expected_size[1], "output": str(output), "sha256": digest,
            "architecture_executed": runner is None,
            "learned_inference_verified": False}
