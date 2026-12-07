"""Fixed RGB ESPCN-style inference, using only F32 safetensors and Pillow.

Not a loader for arbitrary ESPCN or Real-ESRGAN checkpoints. This worker
operates on privately staged local files supplied by the upscale controller.
"""

from __future__ import annotations

import argparse
import math
import os
import stat
import struct
import sys
from pathlib import Path

from PIL import Image

from ai_media.image.tensor_format import open_nofollow, tensor_header

WEIGHT_LIMIT = 32 * 1024


def validate_size(width: int, height: int) -> None:
    if max(width, height) > 128 or width * height > 8192:
        raise ValueError("espcn-rgb-v1 is limited to 128 pixels per edge and 8192 input pixels")


def shapes(scale: int) -> dict[str, list[int]]:
    return {
        "conv1.weight": [4, 3, 3, 3], "conv1.bias": [4],
        "conv2.weight": [4, 4, 1, 1], "conv2.bias": [4],
        "conv3.weight": [3 * scale * scale, 4, 3, 3],
        "conv3.bias": [3 * scale * scale],
    }


def _load(path: Path, scale: int) -> dict[str, tuple[float, ...]]:
    with open_nofollow(path) as reader:
        st = os.fstat(reader.fileno())
        if not stat.S_ISREG(st.st_mode) or not 9 < st.st_size <= WEIGHT_LIMIT:
            raise ValueError("espcn-rgb-v1 weights must be a regular safetensors file up to 32 KiB")
        data = reader.read(WEIGHT_LIMIT + 1)
    if len(data) != st.st_size:
        raise ValueError("truncated or changed espcn-rgb-v1 checkpoint")
    end = 8 + struct.unpack_from("<Q", data)[0]
    if not 8 < end < len(data):
        raise ValueError("invalid espcn-rgb-v1 checkpoint header length")
    tensors = tensor_header(data[8:end], len(data) - end)
    expected = shapes(scale)
    if tensors.keys() != expected.keys():
        raise ValueError("espcn-rgb-v1 checkpoint does not have the exact required tensor names")
    weights = {}
    for name, dims in expected.items():
        spec = tensors[name]
        if spec["dtype"] != "F32" or spec["shape"] != dims:
            raise ValueError(f"espcn-rgb-v1 tensor {name} requires F32 shape {dims}")
        values = struct.unpack_from(f"<{math.prod(dims)}f", data, end + spec["data_offsets"][0])
        if any(not math.isfinite(x) or abs(x) > 64 for x in values):
            raise ValueError(f"espcn-rgb-v1 tensor {name} contains nonfinite/out-of-range coefficients")
        weights[name] = values
    return weights


def _conv(inputs, width, height, cin, k, coefficients, biases, relu):
    count = cin * k * k
    filters = tuple(coefficients[i:i + count] for i in range(0, len(coefficients), count))
    if k == 3:
        # Match Kaiming/PyTorch Conv2d storage [out,C,y,x], cross-correlation,
        # same spatial size with zero padding, and channel-last feature planes.
        empty = (0.0,) * ((width + 2) * cin)
        side = (0.0,) * cin
        padded = [empty] + [side + tuple(inputs[y * width * cin:(y + 1) * width * cin]) + side
                            for y in range(height)] + [empty]
    out = []
    for y in range(height):
        for x in range(width):
            if k == 3:
                base = x * cin
                patch = tuple(padded[y + dy][base + dx * cin + c]
                              for c in range(cin) for dy in range(3) for dx in range(3))
            else:
                start = (y * width + x) * cin
                patch = inputs[start:start + cin]
            for taps, bias in zip(filters, biases):
                z = bias + sum(a * b for a, b in zip(taps, patch))
                out.append(max(0.0, z) if relu else z)
    return out


def infer(image: Image.Image, scale: int, weights: dict[str, tuple[float, ...]]) -> Image.Image:
    width, height = image.size
    validate_size(width, height)
    feature = [v / 255.0 for v in image.tobytes()]
    for i, cin, window in ((1, 3, 3), (2, 4, 1), (3, 4, 3)):
        feature = _conv(feature, width, height, cin, window,
                        weights[f"conv{i}.weight"], weights[f"conv{i}.bias"], i != 3)
    result = bytearray(width * height * scale * scale * 3)
    index = 0
    phases = scale * scale
    for y in range(height * scale):
        for x in range(width * scale):
            offset = ((y // scale) * width + x // scale) * (3 * phases) + (y % scale) * scale + x % scale
            for c in range(3):
                value = feature[offset + c * phases]
                result[index] = round(255.0 * min(1.0, max(0.0, value)))
                index += 1
    return Image.frombytes("RGB", (width * scale, height * scale), bytes(result))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--scale", type=int, choices=(2, 3, 4), required=True)
    ap.add_argument("--device", choices=("cpu",), required=True)
    args = ap.parse_args()
    try:
        weights = _load(args.weights, args.scale)
        with open_nofollow(args.input) as source:
            with Image.open(source, formats=["PNG"]) as image:
                validate_size(*image.size)
                if image.mode != "RGB" or image.n_frames != 1:
                    raise ValueError("espcn-rgb-v1 requires a staged RGB still")
                with args.output.open("xb") as dest, infer(image, args.scale, weights) as result:
                    result.save(dest, format="PNG")
    except (OSError, ValueError) as exc:
        print(f"espcn-rgb-v1: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
