import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def glb(path, mutation=None):
    verts = [(0, 0, 0), (2, 0, 0), (0, 3, 0), (0, 0, 5)]
    faces = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]
    binary = struct.pack("<12f12H", *[v for p in verts for v in p], *faces)
    doc = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "translation": [10., 20., 30.]}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
             "min": [0, 0, 0], "max": [2, 3, 5]},
            {"bufferView": 1, "componentType": 5123, "count": 12, "type": "SCALAR"},
        ],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 48, "target": 34962},
                        {"buffer": 0, "byteOffset": 48, "byteLength": 24, "target": 34963}],
        "buffers": [{"byteLength": len(binary)}],
    }
    if mutation == "texture":
        doc["images"] = [{"uri": "data:image/png;base64,AAAA"}]
    if mutation == "external":
        doc["images"] = [{"uri": "external.png"}]
    if mutation == "line":
        doc["meshes"][0]["primitives"][0]["mode"] = 1
    if mutation == "nested":
        doc["nodes"][0]["extensions"] = {"VENDOR_example": {"uri": "/tmp/no-resource"}}
    if mutation in {"assembly", "fbx_assembly"}:
        doc["scenes"][0]["nodes"] = [2]
        doc["nodes"] += [
            {"mesh": 0, "translation": [-3, 2, 0], "scale": [1, 1, 2]},
            {"children": [0, 1], "translation": [0, -5, 10], "scale": [2, 1, 1]},
        ]
    if mutation == "fbx_assembly":
        doc["materials"] = [{"name": "Source red", "pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 1]}}]
        doc["meshes"][0]["primitives"][0]["material"] = 0
    encoded = json.dumps(doc).encode()
    encoded += b" " * (-len(encoded) % 4)
    payload = (struct.pack("<I4s", len(encoded), b"JSON") + encoded +
               struct.pack("<I4s", len(binary), b"BIN\0") + binary)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, len(payload) + 12) + payload)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def call(input, out, blender, sha, *extra):
    env = dict(os.environ)
    if binary := env.get("MESH_TEST_PACKAGE"):
        argv = [binary + "/bin/3dai"]
        env.pop("PYTHONPATH", None)
    else:
        argv = [sys.executable, "-m", "ai_media.threedai.cli"]
    return subprocess.run([*argv, "export", str(input), "-o", str(out),
                           "--expected-sha256", sha, "--blender", str(blender), *extra],
                          capture_output=True, text=True, env=env, timeout=12)


@pytest.mark.parametrize("problem,message", [
    ("external", "external resource"), ("texture", "geometry-only"), ("line", "unanimated triangles"),
    ("nested", "embedded resources"), ("fifo", "bounded regular"), ("symlink", "symbolic links"),
    ("existing", "never overwrites"), ("sha", "does not match"), ("extension", "new mesh export"),
])
def test_refused_input_before_running_blender(tmp_path, problem, message):
    source, target = (tmp_path / p for p in ("test.glb", "out.obj"))
    digest = glb(source, problem)
    if problem == "sha":
        digest = "0" * 64
    if problem == "fifo":
        source.unlink()
        os.mkfifo(source)
    if problem == "symlink":
        original = source.rename(tmp_path / "not-input")
        source.symlink_to(original)
    if problem == "existing":
        target.write_bytes(b"keep")
    if problem == "extension":
        target = target.with_suffix(".blend")
    # Guaranteed non-import worker. If it ever starts, CLI reports code 1.
    result = call(source, target, shutil.which("false"), digest)
    assert result.returncode != 0 and message in result.stderr.lower(), result
    assert target.read_bytes() == b"keep" if problem == "existing" else not target.exists()
    assert not list(tmp_path.glob(".mesh-export-*"))


def test_artifact_parsers_reject_bad_topology():
    from io import BytesIO
    from ai_media.threedai.export import _obj, _stl

    with pytest.raises(ValueError, match="triangle references"):
        _obj(BytesIO(b"v 0 0 0\nf 1 2 3\n"))
    with pytest.raises(ValueError, match="standalone"):
        _obj(BytesIO(b"mtllib /tmp/no-material.mtl\n"))
    with pytest.raises(ValueError, match="nonfinite"):
        _obj(BytesIO(b"v NaN 0 0\n"))
    with pytest.raises(ValueError, match="length mismatch"):
        _stl(BytesIO(bytes(80) + struct.pack("<I", 1)), 84)


@pytest.mark.parametrize("problem,message", [
    ("attribute", "requires binary little-endian"), ("empty", "requires binary little-endian"),
    ("truncated", "length mismatch"), ("tail", "length mismatch"),
    ("out of range", "triangle references"), ("repeated index", "triangle references"),
    ("polygon", "triangle references"), ("nonfinite", "nonfinite"),
])
def test_ply_parser_refuses_output_outside_geometry_contract(problem, message):
    from io import BytesIO
    from ai_media.threedai.export import _ply

    header = (b"ply\nformat binary_little_endian 1.0\nelement vertex 3\n"
              b"property float x\nproperty float y\nproperty float z\n"
              b"element face 1\nproperty list uchar uint vertex_indices\nend_header\n")
    if problem == "attribute":
        header = header.replace(b"element face", b"property uchar red\nelement face")
    if problem == "empty":
        header = header.replace(b"element face 1", b"element face 0")
    vertices = (float("nan") if problem == "nonfinite" else 0., 0., 0., 1., 0., 0., 0., 1., 0.)
    face = (4 if problem == "polygon" else 3, 0, 0 if problem == "repeated index" else 1,
            3 if problem == "out of range" else 2)
    data = header + struct.pack("<9fB3I", *vertices, *face)
    if problem == "truncated":
        data = data[:-1]
    if problem == "tail":
        data += b"copy"
    with pytest.raises(ValueError, match=message):
        _ply(BytesIO(data), len(data))


@pytest.mark.parametrize("kind", ["obj", "stl", "ply"])
def test_real_blender_synthetic_mesh(tmp_path, kind):
    blender = os.environ.get("MESH_TEST_BLENDER")
    if not blender:
        pytest.skip("real Blender works only in the explicitly sealed fixture")
    from collections import Counter
    from itertools import combinations

    source, target = (tmp_path / p for p in ("input.glb", f"output.{kind}"))
    digest = glb(source)
    result = call(source, target, blender, digest)
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    assert receipt["format"] == kind and receipt["geometry_only"]
    assert receipt["input_sha256"] == digest and source.read_bytes()[:4] == b"glTF"
    assert receipt["triangles"] == 4 and receipt["size"] == target.stat().st_size
    assert receipt["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    assert receipt["bounds"] == {"min": [10, -35, 20], "max": [12, -30, 23]}, receipt
    if kind == "obj":
        # Parse independently, including absolute Blender axis conversion.
        rows = [row.split() for row in target.read_text().splitlines()]
        v = [tuple(map(float, row[1:])) for row in rows if row and row[0] == "v"]
        faces = [[v[int(i) - 1] for i in row[1:]] for row in rows if row and row[0] == "f"]
        assert not any(row and row[0] in ("mtllib", "usemtl") for row in rows)
    elif kind == "stl":
        data = target.read_bytes()
        assert struct.unpack_from("<I", data, 80) == (4,) and len(data) == 284
        faces = []
        for start in range(84, len(data), 50):
            unpacked = struct.unpack_from("<12fH", data, start)
            faces.append([tuple(unpacked[i:i+3]) for i in (3, 6, 9)])
    else:
        header, data = target.read_bytes().split(b"end_header\n", 1)
        assert header.startswith(b"ply\nformat binary_little_endian 1.0\n")
        assert b"element vertex 4\n" in header and b"element face 4\n" in header
        assert len(data) == 100
        points = list(struct.iter_unpack("<3f", data[:48]))
        faces = []
        for size, i, j, k in struct.iter_unpack("<B3I", data[48:]):
            assert size == 3
            faces.append([points[i], points[j], points[k]])
    vertices = set(v for face in faces for v in face)
    assert vertices == {(10, -30, 20), (12, -30, 20), (10, -30, 23), (10, -35, 20)}
    edges = Counter(tuple(sorted((a, b))) for face in faces for a, b in combinations(face, 2))
    assert len(faces) == 4 and len(edges) == 6 and set(edges.values()) == {2}
    assert call(source, target, blender, digest).returncode != 0
    assert hashlib.sha256(target.read_bytes()).hexdigest() == receipt["sha256"]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    assert set(tmp_path.iterdir()) == {source, target}
    probe = tmp_path / "readback.py"
    probe.write_text("""import bpy, json, sys
source = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
if source.endswith(".obj"):
    assert bpy.ops.wm.obj_import(filepath=source, forward_axis="Y", up_axis="Z") == {"FINISHED"}
elif source.endswith(".ply"):
    assert bpy.ops.wm.ply_import(filepath=source, forward_axis="Y", up_axis="Z") == {"FINISHED"}
else:
    assert bpy.ops.wm.stl_import(filepath=source, forward_axis="Y", up_axis="Z") == {"FINISHED"}
objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
points = {tuple(obj.matrix_world @ v.co) for obj in objects for v in obj.data.vertices}
for obj in objects:
    obj.data.calc_loop_triangles()
print("MESH_READBACK " + json.dumps({"vertices": sorted(points),
                                    "faces": sum(len(obj.data.loop_triangles) for obj in objects)}))
""")
    readback = subprocess.run([blender, "--background", "--factory-startup", "--disable-autoexec",
                               "--threads", "1", "--python-exit-code", "20", "--python", str(probe),
                               "--", str(target)], capture_output=True, text=True, timeout=12)
    assert readback.returncode == 0, (readback.stdout, readback.stderr)
    payload, = [line.removeprefix("MESH_READBACK ") for line in readback.stdout.splitlines()
                if line.startswith("MESH_READBACK ")]
    assert json.loads(payload) == {"faces": 4, "vertices": [list(v) for v in sorted(vertices)]}
    print(f"{kind} Blender={receipt['blender']} triangles=4 edges=6 size={receipt['size']} sha256={receipt['sha256']}")


def test_usda_openusd_independently_reads_relocated_export(tmp_path):
    blender = os.environ.get("MESH_TEST_BLENDER")
    reader = os.environ.get("MESH_TEST_USD_PYTHON")
    modules = os.environ.get("MESH_TEST_USD_MODULES")
    if not (blender and reader and modules):
        pytest.skip("Blender and independent OpenUSD run in the explicitly sealed fixture")
    source, target = tmp_path / "assembly.glb", tmp_path / "assembly.usda"
    digest = glb(source, "assembly")
    result = call(source, target, blender, digest)
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    assert receipt["format"] == "usda" and receipt["geometry_only"]
    assert receipt["triangles"] == 8
    assert receipt["bounds"] == {"min": [-6, -45, -3], "max": [24, -10, 18]}
    original = target.read_bytes()
    assert original.startswith(b"#usda 1.0\n") and b"@" not in original
    assert len(original) == receipt["size"] and hashlib.sha256(original).hexdigest() == receipt["sha256"]
    assert call(source, target, blender, digest).returncode != 0
    assert target.read_bytes() == original and hashlib.sha256(source.read_bytes()).hexdigest() == digest
    assert set(tmp_path.iterdir()) == {source, target}

    new_dir = tmp_path / "relocated artifact"
    new_dir.mkdir()
    relocated = target.rename(new_dir / "relocated.usda")
    check = subprocess.run([reader, "-c", """
import json, sys
from collections import Counter
from itertools import combinations
from pxr import Usd, UsdGeom

stage = Usd.Stage.Open(sys.argv[1])
assert stage and UsdGeom.GetStageUpAxis(stage) == "Z" and UsdGeom.GetStageMetersPerUnit(stage) == 1
assert all(prim.GetTypeName() in ("Xform", "Mesh") for prim in stage.Traverse())
assert len([layer for layer in stage.GetUsedLayers() if not layer.anonymous]) == 1
cache = UsdGeom.XformCache()
all_points = set()
meshes = triangles = 0
for prim in stage.Traverse():
    if not prim.IsA(UsdGeom.Mesh):
        continue
    meshes += 1
    mesh = UsdGeom.Mesh(prim)
    world = cache.GetLocalToWorldTransform(prim)
    points = [tuple(world.Transform(point)) for point in mesh.GetPointsAttr().Get()]
    all_points.update(points)
    counts = list(mesh.GetFaceVertexCountsAttr().Get())
    indices = list(mesh.GetFaceVertexIndicesAttr().Get())
    assert counts == [3] * 4 and len(indices) == 12
    assert all(0 <= i < len(points) for i in indices)
    assert not mesh.GetPointsAttr().GetNumTimeSamples()
    edges = Counter(tuple(sorted(edge)) for offset in range(0, 12, 3)
                    for edge in combinations(indices[offset:offset + 3], 2))
    assert len(edges) == 6 and set(edges.values()) == {2}
    triangles += len(counts)
assert all_points == {(20, -40, 15), (24, -40, 15), (20, -40, 18), (20, -45, 15),
                      (-6, -10, -3), (-2, -10, -3), (-6, -10, 0), (-6, -20, -3)}
print(json.dumps({"openusd": Usd.GetVersion(), "meshes": meshes, "triangles": triangles, "vertices": len(all_points)}))
""", str(relocated)], env={**os.environ, "PYTHONPATH": modules}, capture_output=True, text=True, timeout=15)
    assert check.returncode == 0, (check.stdout, check.stderr)
    result = json.loads(check.stdout)
    assert (result["meshes"], result["triangles"], result["vertices"]) == (2, 8, 8)
    print(f"OpenUSD {result['openusd']} independently checked two relocated meshes and eight triangles")


@pytest.mark.parametrize("problem, message", [
    ("changed", "changed after Blender readback"),
    ("extra", "unexpected companion files"),
    ("bounds", "invalid Blender readback bounds"),
])
def test_usda_export_requires_unchanged_verified_standalone_output(tmp_path, monkeypatch, problem, message):
    from ai_media.threedai.export import convert

    source, target = tmp_path / "input.glb", tmp_path / "export.usda"
    digest = glb(source)

    def export_worker(command, *args, **kwargs):
        artifact, report = map(Path, command[-2:])
        artifact.write_bytes(b"#usda 1.0\n")
        sha = hashlib.sha256(artifact.read_bytes()).hexdigest()
        bounds = [[0, 0, 0], [1, 1, 1]]
        if problem == "changed":
            artifact.write_bytes(b"#usda 1.0\n# bytes changed after readback\n")
        if problem == "extra":
            artifact.with_name("unexpected.usda").touch()
        if problem == "bounds":
            bounds[0][0] = True
        report.write_text(json.dumps({"blender": "5.1.1", "triangles": 4, "bounds": bounds, "sha256": sha}))
        return 0

    monkeypatch.setattr("ai_media.image.cli._run", export_worker)
    with pytest.raises(ValueError, match=message):
        convert(SimpleNamespace(input=str(source), output=str(target), blender=sys.executable,
                                expected_sha256=digest, timeout=10))
    assert not target.exists()
    assert set(tmp_path.iterdir()) == {source}


def test_static_fbx_blender_import_relocated_output(tmp_path):
    blender = os.environ.get("MESH_TEST_BLENDER")
    if not blender:
        pytest.skip("Blender FBX tools run in the explicitly sealed fixture")
    source, target = tmp_path / "assembly.glb", tmp_path / "assembly.fbx"
    digest = glb(source, "fbx_assembly")
    result = call(source, target, blender, digest)
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    assert receipt["format"] == "fbx" and receipt["geometry_only"]
    assert receipt["triangles"] == 8
    assert receipt["bounds"] == {"min": [-6, -45, -3], "max": [24, -10, 18]}
    raw = target.read_bytes()
    assert raw.startswith(b"Kaydara FBX Binary  \x00\x1a\x00")
    assert hashlib.sha256(raw).hexdigest() == receipt["sha256"] and hashlib.sha256(source.read_bytes()).hexdigest() == digest
    assert call(source, target, blender, digest).returncode != 0 and target.read_bytes() == raw
    assert set(tmp_path.iterdir()) == {source, target}

    moved = tmp_path / "relocated"
    moved.mkdir()
    asset = target.rename(moved / "asset.fbx")
    check = tmp_path / "readback.py"
    check.write_text("""import bpy, sys
from io_scene_fbx import parse_fbx
name = sys.argv[sys.argv.index("--") + 1]
root, version = parse_fbx.parse(name)
settings = next(node for node in root.elems if node.id == b"GlobalSettings")
properties = next(node.elems for node in settings.elems if node.id == b"Properties70")
units = next(node.props[-1] for node in properties if node.props[0] == b"UnitScaleFactor")
assert units == 100
children = next(node.elems for node in root.elems if node.id == b"Objects")
allowed = {b"Geometry", b"Model", b"NodeAttribute"}
assert {node.id for node in children} <= allowed, [(node.id, node.props[-1]) for node in children]
assert all(node.props[-1] == b"Null" for node in children if node.id == b"NodeAttribute")
assert len([node for node in children if node.id == b"Geometry"]) == 2
assert bpy.ops.wm.read_factory_settings(use_empty=True) == {"FINISHED"}
assert bpy.ops.import_scene.fbx(filepath=name, use_image_search=False) == {"FINISHED"}
assert not bpy.data.materials and not bpy.data.actions
meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
points = {tuple(round(v, 5) for v in (obj.matrix_world @ point.co))
          for obj in meshes for point in obj.data.vertices}
assert points == {(20, -40, 15), (24, -40, 15), (20, -40, 18), (20, -45, 15),
                  (-6, -10, -3), (-2, -10, -3), (-6, -10, 0), (-6, -20, -3)}
assert len(meshes) == 2 and all(len(obj.data.polygons) == 4 and not obj.data.uv_layers for obj in meshes)
print(f"Blender FBX {version} reopened two relocated meshes and eight triangles")
""")
    readback = subprocess.run([blender, "--background", "--factory-startup", "--disable-autoexec",
                               "--threads", "1", "--python-exit-code", "20", "--python", str(check),
                               "--", str(asset)], capture_output=True, text=True, timeout=15)
    assert readback.returncode == 0, f"{readback.stdout}\n{readback.stderr}"
    print(readback.stdout)
