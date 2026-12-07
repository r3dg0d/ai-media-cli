"""Small dependency-free reader for the bounded safetensors subset."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

_DTYPES = {"BOOL": 1, "I8": 1, "U8": 1, "I16": 2, "U16": 2, "I32": 4,
           "U32": 4, "I64": 8, "U64": 8, "F16": 2, "BF16": 2, "F32": 4, "F64": 8}


def open_nofollow(path: Path):
    return os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK
                             | getattr(os, "O_NOFOLLOW", 0)), "rb")


def _unique(pairs):
    data = {}
    for k, v in pairs:
        if k in data:
            raise ValueError("duplicate key in safetensors header")
        data[k] = v
    return data


def tensor_header(raw: bytes, payload_bytes: int) -> dict:
    if not raw.startswith(b"{"):
        raise ValueError("invalid safetensors header")
    try:
        tensors = json.loads(raw, object_pairs_hook=_unique)
    except (ValueError, RecursionError) as exc:
        raise ValueError("invalid or duplicate-key safetensors header") from exc
    if not isinstance(tensors, dict):
        raise ValueError("invalid safetensors header")
    labels = tensors.pop("__metadata__", {})
    if not isinstance(labels, dict) or any(not isinstance(v, str) for v in labels.values()):
        raise ValueError("invalid safetensors metadata")
    ranges = []
    for tensor in tensors.values():
        if not isinstance(tensor, dict) or set(tensor) != {"dtype", "shape", "data_offsets"}:
            raise ValueError("invalid safetensors tensor entry")
        dtype, shape, offsets = (tensor[k] for k in ("dtype", "shape", "data_offsets"))
        if (not isinstance(dtype, str) or dtype not in _DTYPES or not isinstance(shape, list)
                or len(shape) > 8 or any(type(n) is not int or not 1 <= n <= payload_bytes for n in shape)
                or not isinstance(offsets, list) or len(offsets) != 2
                or any(type(x) is not int for x in offsets)):
            raise ValueError("unsupported safetensors dtype, shape or offsets")
        start, end = offsets
        if not 0 <= start < end <= payload_bytes or end - start != _DTYPES[dtype] * math.prod(shape):
            raise ValueError("safetensors tensor length does not match its shape")
        ranges.append((start, end))
    cursor = 0
    for start, end in sorted(ranges):
        if start != cursor:
            raise ValueError("safetensors tensor payload is not contiguous")
        cursor = end
    if not ranges or cursor != payload_bytes:
        raise ValueError("safetensors payload is empty or has unclaimed bytes")
    return tensors
