"""Validate and package a self-contained GLB without a GPU or network."""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

_HEADER = struct.Struct("<4sII")
_CHUNK = struct.Struct("<I4s")
_MAX_JSON_BYTES = 16 * 1024 * 1024


def validate_glb(path: Path) -> dict[str, Any]:
    """Check GLB structure and self-contained mesh metadata, not mesh topology."""
    if path.suffix.lower() != ".glb" or not path.is_file():
        raise RuntimeError("3dai requires a local GLB mesh file")
    with path.open("rb") as stream:
        header = stream.read(_HEADER.size)
        if len(header) != _HEADER.size:
            raise RuntimeError("Truncated GLB header")
        magic, version, total = _HEADER.unpack(header)
        if magic != b"glTF" or version != 2 or total != path.stat().st_size:
            raise RuntimeError("Invalid GLB 2 header or file length")
        document = None
        has_bin = False
        bin_bytes = 0
        while stream.tell() < total:
            raw_chunk = stream.read(_CHUNK.size)
            if len(raw_chunk) != _CHUNK.size:
                raise RuntimeError("Truncated GLB chunk header")
            length, kind = _CHUNK.unpack(raw_chunk)
            if length % 4 or stream.tell() + length > total:
                raise RuntimeError("Invalid GLB chunk size")
            if document is None:
                if kind != b"JSON" or not 0 < length <= _MAX_JSON_BYTES:
                    raise RuntimeError("GLB must start with a bounded JSON chunk")
                try:
                    document = json.loads(stream.read(length))
                except (ValueError, RecursionError) as exc:
                    raise RuntimeError("Invalid GLB JSON chunk") from exc
                if not isinstance(document, dict):
                    raise RuntimeError("GLB JSON must be an object")
            else:
                if kind == b"JSON":
                    raise RuntimeError("GLB contains more than one JSON chunk")
                if kind == b"BIN\0":
                    if has_bin:
                        raise RuntimeError("GLB contains more than one BIN chunk")
                    has_bin = True
                    bin_bytes = length
                stream.seek(length, 1)
    if not document or not isinstance(document.get("asset"), dict):
        raise RuntimeError("GLB asset metadata is missing")
    if document["asset"].get("version") != "2.0":
        raise RuntimeError("GLB does not declare glTF 2.0")
    meshes = document.get("meshes")
    if not isinstance(meshes, list) or not any(
        isinstance(mesh, dict) and isinstance(mesh.get("primitives"), list)
        and any(
            isinstance(primitive, dict)
            and isinstance(primitive.get("attributes"), dict)
            and "POSITION" in primitive["attributes"]
            for primitive in mesh["primitives"]
        )
        for mesh in meshes
    ):
        raise RuntimeError("GLB contains no mesh with position data")
    for name in ("buffers", "images"):
        items = document.get(name, [])
        if not isinstance(items, list):
            raise RuntimeError(f"Invalid GLB {name} metadata")
        for item in items:
            if not isinstance(item, dict):
                raise RuntimeError(f"Invalid GLB {name} entry")
            uri = item.get("uri")
            if "uri" in item and (not isinstance(uri, str) or not uri.startswith("data:")):
                raise RuntimeError("GLB references an external resource")
            if name == "buffers" and uri is None:
                length = item.get("byteLength")
                if type(length) is not int or length < 1 or not has_bin or length > bin_bytes:
                    raise RuntimeError("GLB buffer is missing or exceeds its BIN chunk")
    return document


def run(job_dir: Path, *, mesh: Path, before_publish: Callable[[], None] | None = None) -> Path:
    """Publish model.glb and its integrity manifest as one directory."""
    target = job_dir / "asset"
    with TemporaryDirectory(prefix=".asset-", dir=job_dir) as temp:
        staging = Path(temp)
        asset = staging / "model.glb"
        shutil.copyfile(mesh, asset)
        validate_glb(asset)
        with asset.open("rb") as stream:
            sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest = {"format": "glb", "file": asset.name, "size": asset.stat().st_size,
                    "sha256": sha256, "validation": "GLB structure and local resources"}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                              encoding="utf-8")
        if before_publish is not None:
            before_publish()
        staging.rename(target)
    return target / "model.glb"
