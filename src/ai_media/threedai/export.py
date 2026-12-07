"""Offline geometry-only OBJ, STL, PLY, FBX and USDA conversion with verified publication."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import stat
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from .package import validate_glb

_LIMIT = 48 * 1024 * 1024
_TRIANGLES = 250_000
_COORDINATE = 1_000_000.0
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_READBACK_SIGNATURE = {".usda": b"#usda 1.0\n", ".fbx": b"Kaydara FBX Binary  \x00\x1a\x00"}
_PLY_HEADER = re.compile(
    rb"ply\nformat binary_little_endian 1\.0\n(?:comment [ -~]{0,224}\n){0,8}"
    rb"element vertex ([1-9][0-9]{0,5})\nproperty float x\nproperty float y\nproperty float z\n"
    rb"element face ([1-9][0-9]{0,5})\nproperty list uchar uint vertex_indices\n"
)


def configure(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("input", help="Verified local geometry-only GLB")
    ap.add_argument("--expected-sha256", required=True, help="Expected lowercase SHA-256 of the GLB")
    ap.add_argument("--blender", required=True, help="Trusted absolute Blender executable")
    ap.add_argument("-o", "--output", required=True, help="New .obj, .stl, .ply, .usda or .fbx file")
    ap.add_argument("--timeout", type=int, default=90, help="1–300 Blender seconds")


def _open(path: Path, limit: int):
    f = os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0)), "rb")
    st = os.fstat(f.fileno())
    if not stat.S_ISREG(st.st_mode) or not 0 < st.st_size <= limit:
        f.close()
        raise ValueError("export expects a bounded regular file")
    return f, st.st_size


def _snapshot(source: Path, staged: Path, expected: str) -> int:
    src, count = _open(source, _LIMIT)
    with src, staged.open("xb") as dst:
        remaining, digest = count, hashlib.sha256()
        while remaining:
            data = src.read(min(remaining, 1024 * 1024))
            if not data:
                raise ValueError("GLB changed during snapshot")
            remaining -= len(data)
            digest.update(data)
            dst.write(data)
        if src.read(1) or digest.hexdigest() != expected:
            raise ValueError("GLB SHA-256 does not match")
    staged.chmod(0o400)
    return count


def _static(document: dict) -> None:
    # Geometry-only lane: no remote/resources, animations, material images,
    # custom extension geometry, deformation or cameras/lights.
    if any(document.get(key) for key in ("images", "textures", "animations", "skins",
                                          "cameras", "extensionsUsed", "extensionsRequired",
                                          "extensions")):
        raise ValueError("export only supports static geometry-only GLB without images, skins, animations or extensions")
    work = [document]
    while work:
        val = work.pop()
        if isinstance(val, dict):
            if "uri" in val or val.get("extensions"):
                raise ValueError("export requires embedded resources and no nested extensions")
            work.extend(val.values())
        elif isinstance(val, list):
            work.extend(val)
    buffers = document.get("buffers", [])
    if len(buffers) != 1 or "uri" in buffers[0]:
        raise ValueError("export requires a single embedded GLB binary buffer")
    meshes = document.get("meshes", [])
    accessors = document.get("accessors", [])
    if not isinstance(accessors, list) or len(accessors) > 4096 or not all(
        isinstance(a, dict) and type(a.get("count")) is int
        and 0 < a["count"] <= 3 * _TRIANGLES and "sparse" not in a for a in accessors
    ):
        raise ValueError("export requires bounded, non-sparse mesh accessors")
    if len(meshes) > 512:
        raise ValueError("export has too many meshes")
    total = 0
    for mesh in meshes:
        primitives = mesh.get("primitives") if isinstance(mesh, dict) else None
        if not isinstance(primitives, list) or not primitives or mesh.get("weights"):
            raise ValueError("export requires a static triangle mesh")
        for p in primitives:
            if (not isinstance(p, dict) or p.get("mode", 4) != 4 or p.get("targets")
                    or not isinstance(p.get("attributes"), dict)):
                raise ValueError("export requires unanimated triangles")
            pos = p["attributes"].get("POSITION")
            index = p.get("indices", pos)
            if any(type(i) is not int or not 0 <= i < len(accessors) for i in (pos, index)):
                raise ValueError("invalid mesh accessor reference")
            n = accessors[index]["count"]
            if n % 3:
                raise ValueError("triangle index count must be a multiple of three")
            total += n // 3
            if total > _TRIANGLES:
                raise ValueError("too many input triangles")


def _bounds() -> tuple[list[float], list[float]]:
    return [math.inf] * 3, [-math.inf] * 3


def _extend(bounds, xyz) -> None:
    if not all(math.isfinite(v) and abs(v) <= _COORDINATE for v in xyz):
        raise ValueError("nonfinite or out-of-range exported vertex")
    lo, hi = bounds
    for i, val in enumerate(xyz):
        lo[i] = min(lo[i], val)
        hi[i] = max(hi[i], val)


def _obj(file) -> tuple[int, tuple[list[float], list[float]]]:
    verts = faces = 0
    bounds = _bounds()
    for line in iter(lambda: file.readline(1025), b""):
        if len(line) > 1024:
            raise ValueError("OBJ used an oversized record")
        parts = line.split()
        if not parts or parts[0].startswith(b"#") or parts[0] in {b"o", b"s"}:
            continue
        if parts[0] == b"v" and len(parts) == 4:
            verts += 1
            if verts > 3 * _TRIANGLES:
                raise ValueError("OBJ vertex count exceeds limit")
            _extend(bounds, tuple(float(p) for p in parts[1:]))
        elif parts[0] == b"f" and len(parts) == 4:
            face = [int(i) for i in parts[1:]]
            if len(set(face)) != 3 or not all(0 < i <= verts for i in face):
                raise ValueError("OBJ has invalid triangle references")
            faces += 1
            if faces > _TRIANGLES:
                raise ValueError("OBJ triangle count exceeds limit")
        else:
            raise ValueError("OBJ export is not standalone v/f triangle geometry")
    if not faces:
        raise ValueError("OBJ export contains no triangles")
    return faces, bounds


def _stl(file, size: int) -> tuple[int, tuple[list[float], list[float]]]:
    header = file.read(84)
    if len(header) != 84:
        raise ValueError("truncated binary STL header")
    faces = struct.unpack_from("<I", header, 80)[0]
    if not 0 < faces <= _TRIANGLES or size != 84 + 50 * faces:
        raise ValueError("binary STL triangle count/length mismatch")
    bounds = _bounds()
    for _ in range(faces):
        record = file.read(50)
        if len(record) != 50:
            raise ValueError("truncated binary STL triangle")
        xyz = struct.unpack("<12fH", record)
        if xyz[12] or not all(math.isfinite(v) for v in xyz[:3]):
            raise ValueError("invalid STL normal or attribute bytes")
        for index in (3, 6, 9):
            _extend(bounds, xyz[index:index + 3])
    return faces, bounds


def _ply(file, size: int) -> tuple[int, tuple[list[float], list[float]]]:
    header, marker, _ = file.read(1024).partition(b"end_header\n")
    schema = _PLY_HEADER.fullmatch(header) if marker else None
    if schema is None:
        raise ValueError("PLY export requires binary little-endian XYZ vertices and triangle indices")
    vertices, faces = map(int, schema.groups())
    point = struct.Struct("<3f")
    face = struct.Struct("<B3I")
    offset = len(header) + len(marker)
    if (vertices > 3 * _TRIANGLES or faces > _TRIANGLES
            or size != offset + point.size * vertices + face.size * faces):
        raise ValueError("binary PLY element count/length mismatch")
    file.seek(offset)
    bounds = _bounds()
    for _ in range(vertices):
        record = file.read(point.size)
        if len(record) != point.size:
            raise ValueError("truncated binary PLY vertex")
        _extend(bounds, point.unpack(record))
    for _ in range(faces):
        record = file.read(face.size)
        if len(record) != face.size:
            raise ValueError("truncated binary PLY triangle")
        count, *indices = face.unpack(record)
        if count != 3 or len(set(indices)) != 3 or any(index >= vertices for index in indices):
            raise ValueError("PLY has invalid triangle references")
    return faces, bounds


def convert(args: argparse.Namespace) -> dict:
    from ai_media.image.cli import _log_tail, _run

    if any("://" in v for v in (args.input, args.output, args.blender)):
        raise ValueError("export requires local paths")
    src, target, blender = (Path(v).expanduser() for v in (args.input, args.output, args.blender))
    target = target.absolute()
    kind = target.suffix.lower()
    if src.suffix.lower() != ".glb" or not _SHA.fullmatch(args.expected_sha256):
        raise ValueError("provide a local .glb and its expected lowercase SHA-256")
    signature = _READBACK_SIGNATURE.get(kind)
    if kind not in {".obj", ".stl", ".ply"} and signature is None:
        raise ValueError("choose a new mesh export file (.obj, .stl, .ply, .usda or .fbx)")
    if os.path.lexists(target):
        raise ValueError("output path exists; export never overwrites files")
    if not blender.is_absolute() or not blender.is_file() or not os.access(blender, os.X_OK):
        raise ValueError("--blender must name a trusted absolute Blender executable")
    if not 1 <= args.timeout <= 300:
        raise ValueError("export timeout must be 1–300 seconds")
    with TemporaryDirectory(prefix=".mesh-export-", dir=target.parent) as tmp, TemporaryFile() as log:
        stage = Path(tmp)
        source, out, report = [stage / p for p in ("source.glb", "export" + kind, "report.json")]
        count = _snapshot(src, source, args.expected_sha256)
        _static(validate_glb(source))
        script = Path(__file__).with_name("export_blender.py")
        command = [str(blender), "--background", "--factory-startup", "--disable-autoexec",
                   "--threads", "1", "--python-exit-code", "20", "--python", str(script),
                   "--", str(source), str(out), str(report)]
        env = {k: v for k, v in os.environ.items() if not k.startswith(("BLENDER_USER_", "BLENDER_SYSTEM_"))}
        env.update(CUDA_VISIBLE_DEVICES="", BLENDER_USER_RESOURCES=str(stage / "blender-user"))
        try:
            code = _run(command, log, args.timeout, env=env)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Blender export exceeded {args.timeout} seconds") from exc
        if code:
            raise RuntimeError(f"Blender export failed ({code}): {_log_tail(log)}")
        rep, _ = _open(report, 4096)
        with rep:
            metrics = json.load(rep)
        fields = {"blender", "triangles", "bounds", "sha256"} if signature else {"blender", "triangles"}
        if (not isinstance(metrics, dict) or set(metrics) != fields
                or not isinstance(metrics["blender"], str) or len(metrics["blender"]) > 80
                or type(metrics["triangles"]) is not int or not 0 < metrics["triangles"] <= _TRIANGLES):
            raise ValueError("invalid Blender export metrics")
        exported, size = _open(out, _LIMIT)
        with exported:
            if kind == ".obj":
                triangles, (lo, hi) = _obj(exported)
            elif kind == ".stl":
                triangles, (lo, hi) = _stl(exported, size)
            elif kind == ".ply":
                triangles, (lo, hi) = _ply(exported, size)
            else:
                triangles, bounds = metrics["triangles"], metrics["bounds"]
                if (not isinstance(bounds, list) or len(bounds) != 2
                        or any(not isinstance(p, list) or len(p) != 3
                               or any(type(v) not in (float, int) for v in p) for p in bounds)):
                    raise ValueError("invalid Blender readback bounds")
                lo, hi = bounds
                for point in bounds:
                    _extend(_bounds(), point)
                if any(a > b for a, b in zip(lo, hi, strict=True)) or exported.read(len(signature)) != signature:
                    raise ValueError("invalid Blender readback bounds or file signature")
                if {path.name for path in stage.iterdir()} - {source.name, out.name, report.name, "blender-user"}:
                    raise ValueError("mesh export left unexpected companion files")
            if triangles != metrics["triangles"] or list(stage.glob("*.mtl")):
                raise ValueError("Blender export triangle count/standalone mismatch")
            exported.seek(0)
            sha = hashlib.file_digest(exported, "sha256").hexdigest()
            if signature and sha != metrics["sha256"]:
                raise ValueError("output changed after Blender readback")
            os.fsync(exported.fileno())
        try:
            os.link(out, target, follow_symlinks=False)
        except FileExistsError as exc:
            raise ValueError("output appeared; refusing to overwrite") from exc
    return {"schema": 1, "format": kind[1:], "output": str(target), "size": size, "sha256": sha,
            "input_size": count, "input_sha256": args.expected_sha256,
            "triangles": triangles, "bounds": {"min": lo, "max": hi},
            "blender": metrics["blender"], "geometry_only": True,
            "coordinates": "Blender world, Z up, unit scale"}
