"""Portable glTF 2.0 packaging for a bounded textured static GLB subset."""

from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import io
import json
import os
import re
import struct
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from .export import _snapshot

_MAX_JSON = 4 * 1024 * 1024
MAX_DESCRIPTOR = 8 * 1024 * 1024
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_COMPONENT = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
_TYPE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def configure(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("input", help="Local static GLB containing one embedded binary buffer")
    ap.add_argument("--expected-sha256", required=True, help="Expected lowercase SHA-256 of the GLB")
    ap.add_argument("-o", "--output", required=True, help="New directory for model.gltf, model.bin and manifest.json")


def _unique(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("duplicate key in GLB JSON")
        out[k] = v
    return out


def _finite(text: str):
    raise ValueError(f"invalid GLB JSON numeric constant: {text}")


def _split(source: Path, count: int) -> tuple[dict, bytes]:
    with source.open("rb") as f:
        if f.read(12) != struct.pack("<4sII", b"glTF", 2, count):
            raise ValueError("invalid GLB 2.0 header or length")
        hh = f.read(8)
        if len(hh) != 8:
            raise ValueError("truncated GLB JSON chunk")
        length, kind = struct.unpack("<I4s", hh)
        if kind != b"JSON" or not 0 < length <= _MAX_JSON or length % 4 or 28 + length >= count:
            raise ValueError("GLB requires a bounded aligned JSON chunk followed by BIN")
        try:
            doc = json.loads(f.read(length).decode("utf-8"), object_pairs_hook=_unique, parse_constant=_finite)
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"malformed GLB JSON: {exc}") from exc
        bh = f.read(8)
        if len(bh) != 8:
            raise ValueError("truncated GLB BIN chunk")
        length_bin, kind = struct.unpack("<I4s", bh)
        if kind != b"BIN\0" or length_bin != count - f.tell() or length_bin % 4:
            raise ValueError("GLB requires exactly one aligned binary chunk")
        binary = f.read(length_bin)
    if not isinstance(doc, dict) or len(binary) != length_bin:
        raise ValueError("invalid GLB document or truncated binary chunk")
    asset = doc.get("asset")
    if not isinstance(asset, dict) or asset.get("version") != "2.0" or asset.get("minVersion", "2.0") != "2.0":
        raise ValueError("portable pack requires glTF 2.0")
    return doc, binary


def _objects(doc: dict, key: str, limit: int = 4096) -> list[dict]:
    values = doc.get(key, [])
    if not isinstance(values, list) or len(values) > limit or not all(isinstance(v, dict) for v in values):
        raise ValueError(f"invalid or oversized glTF {key} list")
    return values


def _number(value, low: int, high: int) -> bool:
    return type(value) is int and low <= value <= high


def _reference(value, objects: list, label: str) -> int:
    if not _number(value, 0, len(objects) - 1):
        raise ValueError(f"invalid glTF {label} reference")
    return value


def _texture(raw: bytes, mime: str, pixel_budget: int) -> int:
    fmt = {"image/png": "PNG", "image/jpeg": "JPEG"}.get(mime) if isinstance(mime, str) else None
    if fmt is None or not 0 < len(raw) <= 8 * 1024 * 1024:
        raise ValueError("texture must be an embedded PNG or JPEG up to 8 MiB")
    try:
        with Image.open(io.BytesIO(raw), formats=[fmt]) as pic:
            width, height = pic.size
            if (max(width, height) > 4096 or width * height > pixel_budget
                    or getattr(pic, "n_frames", 1) != 1):
                raise ValueError("texture exceeds image dimensions, cumulative pixel budget or still-image limit")
            pic.verify()
        with Image.open(io.BytesIO(raw), formats=[fmt]) as pic:
            pic.load()
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("embedded texture is not a valid still image matching the declared MIME") from exc
    return width * height


def _validate(doc: dict, binary: bytes) -> tuple[bytes, int]:
    # Refuse every URI and extension anywhere in source, including unrecognized
    # nested fields: only our literal companion name can leave this function.
    pending = [doc]
    while pending:
        val = pending.pop()
        if isinstance(val, dict):
            if any(k in val for k in ("uri", "extensions", "extensionsUsed", "extensionsRequired", "extras")):
                raise ValueError("portable GLB subset does not allow URIs, extensions or extras")
            pending.extend(val.values())
        elif isinstance(val, list):
            pending.extend(val)
    if any(doc.get(k) for k in ("animations", "skins", "cameras")):
        raise ValueError("portable pack only supports static triangle assets")
    buffers = _objects(doc, "buffers", 1)
    if len(buffers) != 1 or not _number(buffers[0].get("byteLength"), 1, len(binary)):
        raise ValueError("portable pack requires one embedded binary buffer")
    useful = buffers[0]["byteLength"]
    if len(binary) - useful > 3 or any(binary[useful:]):
        raise ValueError("invalid GLB binary padding")

    views = _objects(doc, "bufferViews")
    spans = []
    for v in views:
        start, length = v.get("byteOffset", 0), v.get("byteLength")
        if (not _number(v.get("buffer"), 0, 0) or not _number(start, 0, useful - 1)
                or not _number(length, 1, useful - start)):
            raise ValueError("glTF buffer view is outside the binary payload")
        if "byteStride" in v and (not _number(v["byteStride"], 4, 252) or v["byteStride"] % 4):
            raise ValueError("invalid glTF buffer view stride")
        spans.append((start, length))

    accessors = _objects(doc, "accessors")
    for a in accessors:
        view_id = _reference(a.get("bufferView"), views, "accessor buffer view")
        component, shape = a.get("componentType"), a.get("type")
        if (type(component) is not int or component not in _COMPONENT
                or not isinstance(shape, str) or shape not in _TYPE or "sparse" in a):
            raise ValueError("unsupported glTF accessor type or sparse data")
        width = _COMPONENT[component] * _TYPE[shape]
        stride = views[view_id].get("byteStride", width)
        start, length = spans[view_id]
        offset, count = a.get("byteOffset", 0), a.get("count")
        if (not _number(count, 1, 750_000) or not _number(offset, 0, length - 1)
                or stride < width or offset + stride * (count - 1) + width > length
                or offset % _COMPONENT[component] or (start + offset) % _COMPONENT[component]):
            raise ValueError("glTF accessor exceeds its buffer view or is misaligned")

    images = _objects(doc, "images", 8)
    remaining = 16_777_216
    for im in images:
        v = _reference(im.get("bufferView"), views, "image buffer view")
        start, length = spans[v]
        if "byteStride" in views[v] or length > 8 * 1024 * 1024:
            raise ValueError("invalid texture buffer view or image byte budget")
        remaining -= _texture(binary[start:start + length], im.get("mimeType"), remaining)
    textures = _objects(doc, "textures", 32)
    samplers = _objects(doc, "samplers", 32)
    for texture in textures:
        _reference(texture.get("source"), images, "texture image")
        if "sampler" in texture:
            _reference(texture["sampler"], samplers, "texture sampler")

    materials = _objects(doc, "materials", 128)
    for material in materials:
        pbr = material.get("pbrMetallicRoughness", {})
        if not isinstance(pbr, dict):
            raise ValueError("invalid glTF PBR object")
        for slot, name in ((pbr, "baseColorTexture"), (pbr, "metallicRoughnessTexture"),
                           (material, "normalTexture"), (material, "occlusionTexture"),
                           (material, "emissiveTexture")):
            if name in slot:
                settings = slot[name]
                if not isinstance(settings, dict) or not _number(settings.get("texCoord", 0), 0, 7):
                    raise ValueError("invalid glTF material texture settings")
                _reference(settings.get("index"), textures, "material texture")

    meshes = _objects(doc, "meshes", 128)
    total = 0
    for mesh in meshes:
        primitives = _objects(mesh, "primitives", 128)
        if not primitives or mesh.get("weights"):
            raise ValueError("non-static or empty glTF mesh")
        for p in primitives:
            if not _number(p.get("mode", 4), 4, 4) or p.get("targets"):
                raise ValueError("glTF primitive must be a static triangle mesh")
            attrs = p.get("attributes")
            if not isinstance(attrs, dict) or "POSITION" not in attrs:
                raise ValueError("glTF primitive has no positions")
            pos = accessors[_reference(attrs["POSITION"], accessors, "positions accessor")]
            if pos["type"] != "VEC3" or pos["componentType"] != 5126:
                raise ValueError("glTF POSITION requires floating VEC3")
            for attr in attrs.values():
                a = accessors[_reference(attr, accessors, "vertex accessor")]
                if a["count"] != pos["count"]:
                    raise ValueError("glTF vertex attributes have inconsistent counts")
            if "indices" in p:
                indices = accessors[_reference(p["indices"], accessors, "triangle indices")]
                if indices["type"] != "SCALAR" or indices["componentType"] not in (5121, 5123, 5125):
                    raise ValueError("invalid glTF triangle index accessor")
                count = indices["count"]
            else:
                count = pos["count"]
            if count % 3:
                raise ValueError("incomplete glTF triangle")
            if "material" in p:
                _reference(p["material"], materials, "mesh material")
            total += count // 3
            if total > 250_000:
                raise ValueError("portable pack exceeds triangle budget")
    if total == 0:
        raise ValueError("portable GLB has no triangles")
    buffers[0]["uri"] = "model.bin"
    return binary[:useful], len(images)


def _rename_noreplace(source: Path, dest: Path) -> None:
    # os.rename can replace an empty directory even after our preflight.
    try:
        rename = ctypes.CDLL(None, use_errno=True).renameat2
    except AttributeError as exc:
        raise ValueError("portable pack requires Linux renameat2 no-replace support") from exc
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(dest), 1):
        error = ctypes.get_errno()
        if error in (errno.EEXIST, errno.ENOTEMPTY):
            raise ValueError("output appeared; refusing to overwrite") from None
        if error in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
            raise ValueError("filesystem does not support atomic no-replace directory publication") from None
        raise OSError(error, os.strerror(error), str(dest))


def descriptor_bytes(doc: dict) -> bytes:
    encoded = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode()
    if len(encoded) > MAX_DESCRIPTOR:
        raise ValueError("portable glTF descriptor exceeds the 8 MiB output limit")
    return encoded


def convert(args: argparse.Namespace) -> dict:
    if sys.platform != "linux":
        raise ValueError("portable pack requires Linux atomic no-replace directory publication")
    if any("://" in v for v in (args.input, args.output)):
        raise ValueError("portable GLB packaging requires local paths")
    source, dest = (Path(p).expanduser().absolute() for p in (args.input, args.output))
    if source.suffix.lower() != ".glb" or not _SHA.fullmatch(args.expected_sha256):
        raise ValueError("provide a .glb and its expected lowercase SHA-256")
    if os.path.lexists(dest):
        raise ValueError("portable pack requires a new directory; never overwrites")
    with TemporaryDirectory(prefix=".portable-gltf-", dir=dest.parent) as temp:
        stage = Path(temp)
        snapshot, pack = stage / "source.glb", stage / "package"
        count = _snapshot(source, snapshot, args.expected_sha256)
        doc, data = _split(snapshot, count)
        binary, textures = _validate(doc, data)
        encoded = descriptor_bytes(doc)
        pack.mkdir()
        files = {}
        for name, payload in (("model.gltf", encoded), ("model.bin", binary)):
            with (pack / name).open("xb") as file:
                file.write(payload)
                file.flush()
                os.fsync(file.fileno())
            files[name] = {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        receipt = {"schema": 1, "format": "gltf-2.0-fixed-companion", "input_sha256": args.expected_sha256,
                   "files": files, "embedded_textures": textures,
                   "validation": "bounded static resources and triangle accessor layout; not full glTF certification"}
        with (pack / "manifest.json").open("x", encoding="utf-8") as file:
            json.dump(receipt, file, indent=2)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        _rename_noreplace(pack, dest)
    return {**receipt, "output": str(dest)}
