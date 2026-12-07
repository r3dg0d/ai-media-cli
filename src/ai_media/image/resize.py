"""Bounded local CPU enlargement for a single still image, with no learned model."""

from __future__ import annotations

import hashlib
import os
import stat
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

_MAX_INPUT_BYTES = 32 * 1024 * 1024
_MAX_DIMENSION = 8192
_MAX_OUTPUT_PIXELS = 16_777_216
_FORMATS = ("PNG", "JPEG", "WEBP")
_METHODS = {"bicubic": Image.Resampling.BICUBIC, "lanczos": Image.Resampling.LANCZOS}


def _decode(path: Path, scale: int) -> Image.Image:
    flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags), "rb") as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= _MAX_INPUT_BYTES:
            raise ValueError("input must be a nonempty regular file no larger than 32 MiB")
        header = file.read(25)
        file.seek(0)
        with Image.open(file, formats=_FORMATS) as source:
            width, height = source.size
            if (max(width, height) * scale > _MAX_DIMENSION
                    or width * height * scale * scale > _MAX_OUTPUT_PIXELS):
                raise ValueError("output would exceed 8192 pixels on one side or 16,777,216 total")
            if getattr(source, "n_frames", 1) != 1:
                raise ValueError("input must be exactly one still frame")
            if ((source.format == "PNG" and len(header) == 25 and header[24] > 8)
                    or source.mode in ("I", "F") or source.mode.startswith("I;16")):
                raise ValueError("resize supports 8-bit inputs; convert higher bit depth explicitly")
            oriented = ImageOps.exif_transpose(source)
            opacity = "A" in oriented.getbands() or "transparency" in oriented.info
            pixels = oriented.convert("RGBA" if opacity else "RGB")
            pixels.info.clear()
            return pixels


def resize_still(input_name: str, output_name: str, *, scale: int,
                 method: str = "lanczos") -> dict[str, Any]:
    if "://" in input_name or "://" in output_name:
        raise ValueError("resize accepts local paths only")
    if type(scale) is not int or scale not in (2, 3, 4) or method not in _METHODS:
        raise ValueError("choose scale 2, 3, or 4 and bicubic or lanczos")
    source, output = (Path(s).expanduser().absolute() for s in (input_name, output_name))
    if output.suffix.lower() != ".png" or os.path.lexists(output):
        raise ValueError("choose a new .png output; existing entries are never overwritten")
    try:
        pixels = _decode(source, scale)
    except (OSError, SyntaxError, EOFError, Image.DecompressionBombError) as exc:
        raise ValueError("could not decode a supported local PNG, JPEG or WebP") from exc
    with pixels:
        width, height = pixels.size
        size = (width * scale, height * scale)
        mode = pixels.mode
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".image-resize-", dir=output.parent) as directory:
            staged = Path(directory) / "resized.png"
            with pixels.resize(size, _METHODS[method]) as image:
                image.save(staged, format="PNG")
            with Image.open(staged, formats=["PNG"]) as checked:
                checked.verify()
            with Image.open(staged, formats=["PNG"]) as checked:
                checked.load()
                if (checked.mode, checked.size, checked.n_frames) != (mode, size, 1):
                    raise RuntimeError("resized PNG did not pass dimension, mode and frame checks")
            with staged.open("rb") as file:
                content_hash = hashlib.file_digest(file, "sha256").hexdigest()
                os.fsync(file.fileno())
            try:
                os.link(staged, output, follow_symlinks=False)
            except FileExistsError as exc:
                raise ValueError("output appeared during resize; refusing to overwrite") from exc
    return {"method": method, "implementation": "pillow-cpu-resampling", "learned_model": False,
            "input_width": width, "input_height": height, "width": size[0], "height": size[1],
            "scale": scale, "mode": mode, "output": str(output), "sha256": content_hash}
