"""Numerical model checks and actual public CLI, without learned weights."""

import hashlib
import json
import math
import os
import struct
import subprocess
import sys

import pytest
from PIL import Image


def write_weights(path, scale=2, mutation=None):
    # Independent shape description and sparse synthetic taps. The green
    # plane reads its neighbor to the right; right edge uses zero padding.
    phases = scale * scale
    names = ("conv1", "conv2", "conv3")
    definitions = [(4, 3, 3, 3), (4, 4, 1, 1), (3 * phases, 4, 3, 3)]
    kernels = [[0.] * math.prod(shape) for shape in definitions]
    biases = [[0.] * shape[0] for shape in definitions]
    for c in range(3):
        kernels[0][c * 27 + c * 9 + (5 if c == 1 else 4)] = 1.
        kernels[1][c * 4 + c] = 1.
        for phase in range(phases):
            out = c * phases + phase
            kernels[2][out * 36 + c * 9 + 4] = 1.
            biases[2][out] = phase / 32.
    if mutation == "nan":
        kernels[0][0] = math.nan
    if mutation == "large":
        kernels[0][0] = 65.
    index, raw, head = 0, bytearray(), {}
    for layer, shape, kernel, bias in zip(names, definitions, kernels, biases):
        for key, dims, values in (("weight", shape, kernel), ("bias", (shape[0],), bias)):
            chunk = struct.pack(f"<{len(values)}f", *values)
            name = f"{layer}.{key}"
            if mutation == "name" and name == "conv1.bias":
                name = "wrong.bias"
            if mutation == "shape" and name == "conv1.weight":
                dims = (math.prod(dims),)
            if mutation == "dtype" and name == "conv1.weight":
                dtype = "I32"
            else:
                dtype = "F32"
            head[name] = {"dtype": dtype, "shape": dims, "data_offsets": [index, index + len(chunk)]}
            raw.extend(chunk)
            index += len(chunk)
    header = json.dumps(head).encode()
    data = struct.pack("<Q", len(header)) + header + raw
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def invoke(source, output, weights, digest, scale=2, extra=()):
    package = os.environ.get("ESPCN_TEST_PACKAGE")
    env = dict(os.environ)
    if package:
        env.pop("PYTHONPATH", None)
        exe = [package + "/bin/ai-media"]
    else:
        exe = [sys.executable, "-m", "ai_media.shared.diagnostics"]
    return subprocess.run([*exe, "image", "upscale", str(source), "--backend", "espcn-rgb-v1",
                           "--weights", str(weights), "--weights-sha256", digest, "--scale", str(scale),
                           "-o", str(output), *extra], env=env, text=True, capture_output=True, timeout=8)


@pytest.mark.parametrize("scale", [2, 3, 4])
def test_exact_subpixel_order_and_zero_padding(tmp_path, scale):
    source, out, weights = (tmp_path / name for name in ("input.png", "out.png", "local.safetensors"))
    pixels = [(40, 90, 70), (72, 121, 180), (20, 35, 166),
              (9, 50, 28), (65, 112, 183), (10, 222, 5)]
    with Image.new("RGB", (3, 2)) as image:
        image.putdata(pixels)
        image.save(source)
    sha = write_weights(weights, scale)
    res = invoke(source, out, weights, sha, scale)
    assert res.returncode == 0, res.stderr
    info = json.loads(res.stdout)
    assert info["implementation"] == "espcn-rgb-v1" and info["architecture_executed"]
    assert info["learned_inference_verified"] is False and info["weights_sha256"] == sha
    assert info["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    with Image.open(out) as image:
        assert image.size == (3 * scale, 2 * scale) and not image.info
        for y in range(image.height):
            for x in range(image.width):
                cell, row = x // scale, y // scale
                p = pixels[3 * row + cell]
                expected = [p[0], pixels[3 * row + cell + 1][1] if cell < 2 else 0, p[2]]
                phase = (y % scale) * scale + x % scale
                expected = tuple(min(255, round(v + phase * 255 / 32)) for v in expected)
                assert image.getpixel((x, y)) == expected
    assert invoke(source, out, weights, sha, scale).returncode != 0
    assert info["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"scale={scale}, pixels={image.width}x{image.height}, sha256={info['sha256']}")


@pytest.mark.parametrize("mutation,message", [
    ("nan", "nonfinite"), ("large", "out-of-range"), ("shape", "requires F32 shape"),
    ("dtype", "requires F32 shape"), ("name", "tensor names"), ("mismatch", "requires F32 shape"),
])
def test_exact_model_layout_and_values(tmp_path, mutation, message):
    source, out, weights = (tmp_path / name for name in ("a.png", "b.png", "a.safetensors"))
    Image.new("RGB", (2, 1)).save(source)
    sha = write_weights(weights, 3 if mutation == "mismatch" else 2, mutation)
    result = invoke(source, out, weights, sha)
    assert result.returncode != 0 and message in result.stderr
    assert not out.exists() and not tuple(tmp_path.glob(".image-upscale-*"))


@pytest.mark.parametrize("reason", ["size", "sha", "timeout", "mutually_exclusive"])
def test_model_controller_refusals(tmp_path, reason):
    source, out, weights = (tmp_path / name for name in ("a.png", "b.png", "a.safetensors"))
    Image.new("RGB", (129, 1) if reason == "size" else (3, 2)).save(source)
    sha = write_weights(weights)
    expected = {
        "size": ("128 pixels per edge", ()), "sha": ("does not match", ()),
        "timeout": ("between 1 and 300", ("--timeout", "0")),
        "mutually_exclusive": ("not allowed", ("--runner", "/invalid")),
    }
    message, extra = expected[reason]
    result = invoke(source, out, weights, "0" * 64 if reason == "sha" else sha, extra=extra)
    assert result.returncode != 0 and message in result.stderr
    assert not out.exists() and not tuple(tmp_path.glob(".image-upscale-*"))
