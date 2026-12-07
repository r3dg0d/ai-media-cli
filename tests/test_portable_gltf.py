import hashlib
import io
import json
import os
import struct
import subprocess
import sys

import pytest
from PIL import Image

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="portable pack uses Linux renameat2")


def fixture(path, mutation=None):
    with Image.new("RGB", (2, 2)) as image, io.BytesIO() as encoded:
        image.putdata([(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)])
        image.save(encoded, format="PNG")
        payload = encoded.getvalue()
    if mutation == "broken_image":
        payload = payload[:40] + b"\0" * (len(payload) - 40)
    coords = struct.pack("<9f6f3H2x", 0, 0, 0, 2, 0, 0, 0, 3, 0,
                         0, 0, .75, 0, 0, .5, 0, 1, 2)
    binary = coords + payload
    model = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1},
                                    "indices": 2, "material": 0}]}],
        "materials": [{"name": "Fixture painted material", "pbrMetallicRoughness": {
            "metallicFactor": 0.28, "roughnessFactor": 0.37, "baseColorTexture": {"index": 0}}}],
        "textures": [{"source": 0, "sampler": 0}],
        "samplers": [{"magFilter": 9728, "minFilter": 9728}],
        "images": [{"bufferView": 3, "mimeType": "image/png", "name": "Fixture RGB texels"}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962},
            {"buffer": 0, "byteOffset": 36, "byteLength": 24, "target": 34962},
            {"buffer": 0, "byteOffset": 60, "byteLength": 6, "target": 34963},
            {"buffer": 0, "byteOffset": len(coords), "byteLength": len(payload)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0, 0, 0], "max": [2, 3, 0]},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"},
            {"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
    }
    if mutation == "external":
        model["images"][0]["uri"] = "../outside.png"
    if mutation == "inline":
        model["images"][0]["uri"] = "data:image/png;base64,bad"
    if mutation == "extension":
        model["images"][0]["extensions"] = {}
    if mutation == "view":
        model["bufferViews"][3]["byteLength"] += 1
    if mutation == "accessor":
        model["accessors"][1]["count"] = 4
    if mutation == "texture_ref":
        model["textures"][0]["source"] = 7
    if mutation == "animation":
        model["animations"] = [{"channels": [], "samplers": []}]
    if mutation == "mime":
        model["images"][0]["mimeType"] = "image/jpeg"
    document = json.dumps(model).encode()
    if mutation == "duplicate":
        document = document[0:1] + b'"asset":{"version":"2.0"},' + document[1:]
    if mutation == "infinity":
        document = document.replace(b"0.28", b"1e999")
    document += b" " * (-len(document) % 4)
    padded = binary + (b"z" if mutation == "trailing" else b"\0") * (-len(binary) % 4)
    body = (struct.pack("<I4s", len(document), b"JSON") + document +
            struct.pack("<I4s", len(padded), b"BIN\0") + padded)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)
    return model, binary, payload


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _call(source, destination, expected):
    env = dict(os.environ)
    if binary := env.get("GLTF_TEST_PACKAGE"):
        command = [binary + "/bin/3dai"]
        env.pop("PYTHONPATH", None)
    else:
        command = [sys.executable, "-m", "ai_media.threedai.cli"]
    return subprocess.run([*command, "pack-gltf", str(source), "--expected-sha256", expected,
                           "-o", str(destination)], env=env, text=True, capture_output=True, timeout=9)


def _verified_bundle(tmp_path):
    source, dest = tmp_path / "input.glb", tmp_path / "output"
    model, binary, payload = fixture(source)
    sha = _digest(source)
    result = _call(source, dest, sha)
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    assert receipt["output"] == str(dest) and receipt["input_sha256"] == sha
    assert receipt["embedded_textures"] == 1
    assert set(p.name for p in dest.iterdir()) == {"model.gltf", "model.bin", "manifest.json"}
    structured = json.loads((dest / "model.gltf").read_text())
    model["buffers"][0]["uri"] = "model.bin"
    assert model == structured
    assert (dest / "model.bin").read_bytes() == binary
    view = structured["bufferViews"][3]
    offset, length = view["byteOffset"], view["byteLength"]
    assert binary[offset:offset+length] == payload
    with Image.open(io.BytesIO(binary[offset:offset+length])) as retained:
        assert retained.tobytes() == bytes([255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0])
    assert json.loads((dest / "manifest.json").read_text()) == {k: v for k, v in receipt.items() if k != "output"}
    for name, info in receipt["files"].items():
        assert info == {"size": (dest / name).stat().st_size, "sha256": _digest(dest / name)}
    before = {p.name: _digest(p) for p in dest.iterdir()}
    assert _call(source, dest, sha).returncode != 0
    assert {p.name: _digest(p) for p in dest.iterdir()} == before
    assert _digest(source) == sha and not list(tmp_path.glob(".portable-gltf-*"))
    return source, dest, receipt


def test_textured_bundle_exact_bytes(tmp_path):
    _, _, receipt = _verified_bundle(tmp_path)
    print("Portable bytes " + json.dumps(receipt["files"], sort_keys=True))


@pytest.mark.parametrize(("mutation", "message"), [
    ("external", "uris"), ("inline", "uris"), ("extension", "extensions"), ("view", "buffer view"),
    ("accessor", "accessor exceeds"), ("texture_ref", "texture image"), ("animation", "static"),
    ("mime", "declared mime"), ("broken_image", "declared mime"), ("duplicate", "duplicate key"),
    ("infinity", "out of range float"), ("trailing", "padding"), ("sha", "does not match"),
    ("fifo", "regular file"), ("existing", "never overwrites"),
])
def test_rejects_invalid_inputs_without_publication(tmp_path, mutation, message):
    source, dest = tmp_path / "invalid.glb", tmp_path / "new"
    fixture(source, mutation)
    sha = _digest(source)
    if mutation == "sha":
        sha = "0" * 64
    if mutation == "fifo":
        source.unlink()
        os.mkfifo(source)
    if mutation == "existing":
        dest.mkdir()
    result = _call(source, dest, sha)
    assert result.returncode != 0 and message in result.stderr.lower(), result
    if mutation == "existing":
        assert dest.is_dir() and not list(dest.iterdir())
    else:
        assert not dest.exists()
    assert not list(tmp_path.glob(".portable-gltf-*"))


def test_atomic_rename_cannot_overwrite_late_empty_destination(tmp_path):
    from ai_media.threedai.portable import _rename_noreplace

    source = tmp_path / "incoming"
    late = tmp_path / "late_dest"
    source.mkdir()
    item = source / "contents"
    item.write_text("verified")
    assert not late.exists()
    late.mkdir()  # A late empty directory, overwritten by plain POSIX rename.
    ino = late.stat().st_ino
    with pytest.raises(ValueError, match="refusing to overwrite"):
        _rename_noreplace(source, late)
    assert late.stat().st_ino == ino and not list(late.iterdir()) and item.read_text() == "verified"


def test_conversion_removes_staging_when_destination_appears(tmp_path, monkeypatch):
    from argparse import Namespace
    from ai_media.threedai import portable

    src, dest = tmp_path / "input.glb", tmp_path / "out"
    fixture(src)
    actual_rename = portable._rename_noreplace
    inode = []

    def race(staged, output):
        assert sorted(p.name for p in staged.iterdir()) == ["manifest.json", "model.bin", "model.gltf"]
        output.mkdir()
        inode.append(output.stat().st_ino)
        return actual_rename(staged, output)

    monkeypatch.setattr(portable, "_rename_noreplace", race)
    with pytest.raises(ValueError, match="refusing to overwrite"):
        portable.convert(Namespace(input=str(src), output=str(dest), expected_sha256=_digest(src)))
    assert [dest.stat().st_ino] == inode and not list(dest.iterdir())
    assert not list(tmp_path.glob(".portable-gltf-*"))


def test_blender_reimports_moved_material_uv_and_texture(tmp_path):
    blender = os.environ.get("GLTF_TEST_BLENDER")
    if not blender:
        pytest.skip("actual Blender read-back only in separately sealed fixture")
    source, dest, _ = _verified_bundle(tmp_path)
    source.unlink()
    relocated = dest.rename(tmp_path / "moved package")
    probe = tmp_path / "probe.py"
    probe.write_text("""import bpy, json, sys
entry = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
assert bpy.ops.import_scene.gltf(filepath=entry) == {"FINISHED"}
mesh, = [o.data for o in bpy.context.scene.objects if o.type == "MESH"]
material, = mesh.materials[:]
shader, = [n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"]
texture, = [n for n in material.node_tree.nodes if n.type == "TEX_IMAGE"]
assert texture.image.packed_file and shader.inputs["Base Color"].is_linked
print("MATERIAL_READBACK " + json.dumps({
    "triangles": len(mesh.polygons), "uv": sorted(sorted(layer.uv[:]) for layer in mesh.uv_layers.active.data),
    "texture_size": list(texture.image.size), "pixels": [round(x) for x in texture.image.pixels[:]],
    "metallic": round(shader.inputs["Metallic"].default_value, 2),
    "roughness": round(shader.inputs["Roughness"].default_value, 2),
}))
""")
    done = subprocess.run([blender, "--background", "--factory-startup", "--disable-autoexec", "--threads", "1",
                           "--python-exit-code", "20", "--python", str(probe), "--", str(relocated / "model.gltf")],
                          text=True, capture_output=True, timeout=12)
    assert done.returncode == 0, (done.stdout, done.stderr)
    row, = [line.removeprefix("MATERIAL_READBACK ") for line in done.stdout.splitlines()
            if line.startswith("MATERIAL_READBACK ")]
    value = json.loads(row)
    assert value == {"triangles": 1, "texture_size": [2, 2], "metallic": .28, "roughness": .37,
                     "uv": [[0., .5], [0., 1.], [.75, 1.]],
                     "pixels": [0, 0, 1, 1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1]}, value
    print("Relocated Blender material re-import " + row)
