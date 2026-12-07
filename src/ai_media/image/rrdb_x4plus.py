"""Standalone local RGB Real-ESRGAN x4plus architecture worker (Linux/CPU).

Independent implementation of the layout described by Real-ESRGAN's
v0.1.0 model and BasicSR v1.4.2 RRDBNet. See THIRD_PARTY_NOTICES.md for
architecture references, Apache-2.0 notices, and the distinction
between architecture compatibility and measured checkpoint support.
"""

from __future__ import annotations

import argparse
from array import array
import json
import math
import os
from pathlib import Path
import stat
import struct
import sys

_SIDE = 128
_PIXELS = 8192
_OUTPUT_PIXELS = 131_072
_WEIGHT_BYTES = 68 * 1024 * 1024
_INPUT_BYTES = 2 * 1024 * 1024
_VIRTUAL_BYTES = 6 * 1024 ** 3


def _limits():
    if sys.platform != "linux":
        raise ValueError("the RRDB worker requires Linux process and descriptor bounds")
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    bound = _VIRTUAL_BYTES if soft == resource.RLIM_INFINITY else min(soft, _VIRTUAL_BYTES)
    resource.setrlimit(resource.RLIMIT_AS, (bound, hard))


def _open(path: Path, max_bytes: int):
    f = os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), "rb")
    st = os.fstat(f.fileno())
    if not stat.S_ISREG(st.st_mode) or not 0 < st.st_size <= max_bytes:
        f.close()
        raise ValueError("RRDB worker requires bounded regular input files")
    return f


def schema() -> dict[str, tuple[int, ...]]:
    """Expected keys and shapes without importing Torch."""
    keys = {}

    def conv(name, cin, cout):
        keys[name + ".weight"] = (cout, cin, 3, 3)
        keys[name + ".bias"] = (cout,)

    conv("conv_first", 3, 64)
    for trunk in range(23):
        for group in range(1, 4):
            for stage in range(1, 6):
                conv(f"body.{trunk}.rdb{group}.conv{stage}", 64 + 32 * (stage - 1), 32 if stage < 5 else 64)
    for name in ("conv_body", "conv_up1", "conv_up2", "conv_hr"):
        conv(name, 64, 64)
    conv("conv_last", 64, 3)
    return keys


def model(torch):
    """The fixed 23-block 3→3 RGB native 4× graph; no external model factories."""
    from torch import nn
    from torch.nn import functional as op

    def conv(cin, cout):
        return nn.Conv2d(cin, cout, kernel_size=3, padding=1)

    def activate(x):
        return op.leaky_relu(x, negative_slope=.2)

    class Dense(nn.Module):
        def __init__(self):
            super().__init__()
            for i in range(5):
                self.add_module(f"conv{i + 1}", conv(64 + 32 * i, 32 if i < 4 else 64))

        def forward(self, image):
            intermediates = [image]
            for j, layer in enumerate(self.children()):
                feature = layer(torch.cat(intermediates, dim=1)) if j else layer(image)
                if j != 4:
                    intermediates.append(activate(feature))
            return image + .2 * feature

    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.rdb1, self.rdb2, self.rdb3 = Dense(), Dense(), Dense()

        def forward(self, image):
            return image + .2 * self.rdb3(self.rdb2(self.rdb1(image)))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_first = conv(3, 64)
            self.body = nn.Sequential(*(Residual() for _ in range(23)))
            self.conv_body = conv(64, 64)
            self.conv_up1, self.conv_up2 = conv(64, 64), conv(64, 64)
            self.conv_hr, self.conv_last = conv(64, 64), conv(64, 3)

        def forward(self, rgb):
            stem = self.conv_first(rgb)
            image = stem + self.conv_body(self.body(stem))
            for layer in (self.conv_up1, self.conv_up2):
                image = activate(layer(op.interpolate(image, scale_factor=2, mode="nearest")))
            return self.conv_last(activate(self.conv_hr(image)))

    return Net()


def _unique(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("checkpoint contains a duplicate JSON key")
        out[key] = value
    return out


def _preflight(file) -> dict[str, tuple[int, ...]]:
    expected = schema()
    count = os.fstat(file.fileno()).st_size
    prefix = file.read(8)
    if len(prefix) != 8:
        raise ValueError("checkpoint header is truncated")
    size, = struct.unpack("<Q", prefix)
    if not 2 <= size <= min(256 * 1024, count - 9):
        raise ValueError("checkpoint header exceeds the RRDB bound")
    try:
        header = json.loads(file.read(size), object_pairs_hook=_unique)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"invalid checkpoint header: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError("invalid checkpoint header shape")
    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or any(not isinstance(v, str) for v in metadata.values()):
        raise ValueError("invalid checkpoint metadata")
    if set(header) != expected.keys():
        raise ValueError("checkpoint keys do not match the full RRDB x4plus schema")
    spans = []
    for key, shape in expected.items():
        item = header[key]
        if (not isinstance(item, dict) or set(item) != {"dtype", "shape", "data_offsets"}
                or item["dtype"] != "F32" or item["shape"] != list(shape)
                or any(type(x) is not int for x in item["shape"])):
            raise ValueError(f"checkpoint F32 shape mismatch for {key}; expected {shape}")
        offsets = item["data_offsets"]
        if not (isinstance(offsets, list) and len(offsets) == 2
                and all(type(x) is int for x in offsets)):
            raise ValueError(f"invalid checkpoint offsets for {key}")
        start, end = offsets
        if not 0 <= start < end <= count - size - 8 or end - start != 4 * math.prod(shape):
            raise ValueError(f"invalid checkpoint tensor length for {key}")
        spans.append((start, end, key))
    cursor = 0
    for start, end, key in sorted(spans):
        if start != cursor:
            raise ValueError("checkpoint tensor payload is not contiguous")
        chunk = file.read(end - start)
        if len(chunk) != end - start:
            raise ValueError("checkpoint tensor is truncated")
        values = array("f")
        values.frombytes(chunk)
        if sys.byteorder != "little":
            values.byteswap()
        if not all(map(math.isfinite, values)):
            raise ValueError(f"checkpoint has nonfinite values in {key}")
        cursor = end
    if cursor != count - size - 8:
        raise ValueError("checkpoint contains unclaimed tensor bytes")
    return expected


def _load(torch, file, expected):
    from safetensors import safe_open

    # Map the same descriptor that was preflighted. Parent digest-checked
    # snapshot is private, regular and read-only.
    with safe_open(f"/proc/self/fd/{file.fileno()}", framework="pt", device="cpu") as mapped:
        graph = model(torch)
        graph.load_state_dict({key: mapped.get_tensor(key) for key in expected}, strict=True)
    return graph.eval()


def _image(image_api, path: Path):
    with _open(path, _INPUT_BYTES) as stream:
        header = stream.read(26)
        if len(header) != 26 or header[:16] != b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" or header[24:] != bytes((8, 2)):
            raise ValueError("RRDB x4plus requires truecolor RGB8 PNG input")
        w, h = struct.unpack(">II", header[16:24])
        if not 0 < w <= _SIDE or not 0 < h <= _SIDE or w * h > _PIXELS:
            raise ValueError("RRDB x4plus allows at most 128 pixels per edge and 8192 input pixels")
        if (w * 4) * (h * 4) > _OUTPUT_PIXELS:
            raise ValueError("RRDB x4plus output exceeds the decoded pixel budget")
        stream.seek(0)
        with image_api.open(stream, formats=["PNG"]) as image:
            if image.mode != "RGB" or image.n_frames != 1 or image.size != (w, h):
                raise ValueError("RRDB x4plus requires a single opaque RGB8 PNG")
            return w, h, bytearray(image.tobytes())


def _main() -> None:
    ap = argparse.ArgumentParser(description="Bounded offline x4plus worker (invoke with ai-media image upscale)")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--scale", required=True, type=int, choices=(4,))
    ap.add_argument("--device", required=True, choices=("cpu",))
    args = ap.parse_args()
    if not all(p.is_absolute() for p in (args.input, args.output, args.weights)):
        raise ValueError("RRDB runner requires absolute local file paths")
    if args.weights.suffix.lower() != ".safetensors" or args.output.suffix.lower() != ".png":
        raise ValueError("RRDB x4plus requires .safetensors input and .png output")
    if os.path.lexists(args.output):
        raise ValueError("RRDB output exists")
    _limits()
    from PIL import Image

    # Verify cheap format/size constraints before importing the model runtime.
    w, h, rgb = _image(Image, args.input)
    with _open(args.weights, _WEIGHT_BYTES) as file:
        expected = _preflight(file)
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        with torch.inference_mode():
            net = _load(torch, file, expected)
    with torch.inference_mode():
        source = torch.frombuffer(rgb, dtype=torch.uint8).reshape(h, w, 3)
        source = source.permute(2, 0, 1).unsqueeze(0).float().div_(255.)
        print("RRDB x4plus inference started", file=sys.stderr, flush=True)
        image = net(source)
        if tuple(image.shape) != (1, 3, h * 4, w * 4) or not torch.isfinite(image).all().item():
            raise ValueError("RRDB model did not return finite RGB at exact 4x size")
        out = image.clamp_(0, 1).mul_(255.).round_().to(torch.uint8)
        data = bytes(out[0].permute(1, 2, 0).contiguous().flatten().tolist())
    with args.output.open("xb") as dest:
        try:
            Image.frombytes("RGB", (w * 4, h * 4), data).save(dest, format="PNG")
        except (OSError, ValueError):
            args.output.unlink()
            raise


if __name__ == "__main__":
    try:
        _main()
    except (OSError, ValueError, RuntimeError, ImportError, MemoryError) as exc:
        sys.exit(f"RRDB x4plus: {exc}")
