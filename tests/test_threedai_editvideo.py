
import hashlib
import json
import struct

import pytest

from ai_media.editvideo.runner import run_edit
from ai_media.threedai.gates import refuse_cloud
from ai_media.threedai.pipeline import run_pipeline


def test_refuse_cloud():
    assert refuse_cloud("https://evil.example/x").ok is False
    assert refuse_cloud("/tmp/local.png").ok is True


@pytest.fixture()
def trellis_absent(monkeypatch):
    from ai_media.trellis.backend import TrellisBackend

    monkeypatch.setattr(TrellisBackend, "doctor", lambda self: {"status": "missing"})


def test_pipeline_ingest_only(xdg_tmp, tmp_path):
    img = tmp_path / "in.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    job = run_pipeline(str(img), stages=["ingest"])
    assert job.state_path().is_file()
    assert (job.dir / "ingest.json").is_file()


def test_pipeline_package_needs_mesh(xdg_tmp, tmp_path, trellis_absent):
    img = tmp_path / "in.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(RuntimeError, match="requires a local mesh"):
        run_pipeline(str(img), stages=["ingest", "package"])


def _triangle_glb(*, external=False):
    vertices = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
    buffer = {"byteLength": len(vertices)}
    if external:
        buffer["uri"] = "triangle.bin"
    document = {
        "asset": {"version": "2.0"},
        "buffers": [buffer],
        "bufferViews": [{"buffer": 0, "byteLength": len(vertices), "target": 34962}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                       "min": [0, 0, 0], "max": [1, 1, 0]}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "nodes": [{"mesh": 0}], "scenes": [{"nodes": [0]}], "scene": 0,
    }
    doc = json.dumps(document).encode()
    doc += b" " * (-len(doc) % 4)
    chunks = struct.pack("<I4s", len(doc), b"JSON") + doc
    chunks += struct.pack("<I4s", len(vertices), b"BIN\0") + vertices
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks


def test_package_real_local_mesh(xdg_tmp, tmp_path):
    mesh = tmp_path / "triangle.glb"
    mesh.write_bytes(_triangle_glb())
    job = run_pipeline(str(mesh))
    package = job.dir / "asset"
    manifest = json.loads((package / "manifest.json").read_text())
    assert job.status == "done"
    assert job.meta["output"] == str(package / "model.glb")
    assert (package / "model.glb").read_bytes() == mesh.read_bytes()
    assert manifest["sha256"] == hashlib.sha256(mesh.read_bytes()).hexdigest()


@pytest.mark.parametrize(("payload", "error"), [
    (b'{"status":"placeholder"}', "Invalid GLB"),
    (_triangle_glb(external=True), "external resource"),
])
def test_package_refuses_unusable_mesh(xdg_tmp, tmp_path, payload, error):
    from ai_media.shared.jobs import Job, jobs_root

    mesh = tmp_path / "bad.glb"
    mesh.write_bytes(payload)
    with pytest.raises(RuntimeError, match=error):
        run_pipeline(str(mesh))
    state, = jobs_root("3dai").glob("*/state.json")
    job = Job.load("3dai", state.parent.name)
    assert job.status == "failed"
    assert not (job.dir / "asset").exists()


def test_reconstruct_unavailable_is_not_success(xdg_tmp, tmp_path, trellis_absent):
    from ai_media.shared.jobs import Job, jobs_root

    img = tmp_path / "in.png"
    img.write_bytes(b"test input")
    with pytest.raises(RuntimeError, match="not ready"):
        run_pipeline(str(img), stages=["ingest", "reconstruct"])
    state, = jobs_root("3dai").glob("*/state.json")
    assert Job.load("3dai", state.parent.name).status == "failed"


def test_unimplemented_stage_is_not_success(xdg_tmp, tmp_path):
    mesh = tmp_path / "triangle.glb"
    mesh.write_bytes(_triangle_glb())
    with pytest.raises(RuntimeError, match="not implemented"):
        run_pipeline(str(mesh), stages=["retopo", "package"])


def test_pipeline_blocks_url(xdg_tmp):
    with pytest.raises(RuntimeError):
        run_pipeline("https://example.com/a.png")


def test_editvideo_run(xdg_tmp, tmp_path):
    vid = tmp_path / "c.mp4"
    vid.write_bytes(b"\x00\x00")
    job = run_edit(str(vid), prompt="test")
    assert job.status == "planned"
    assert (job.dir / "probe.json").is_file()


def test_editvideo_blocks_url(xdg_tmp):
    with pytest.raises(RuntimeError):
        run_edit("https://example.com/v.mp4")


def test_reconstruction_only_publishes_valid_mesh(xdg_tmp, tmp_path, monkeypatch):
    from ai_media.trellis.backend import TrellisBackend

    image = tmp_path / "input.png"
    image.write_bytes(b"test fixture")
    monkeypatch.setattr(TrellisBackend, "doctor", lambda _: {"status": "ready"})

    def fake_reconstruct(_, source, *, output_dir):
        assert source == image
        output_dir.mkdir()
        output = output_dir / "triangle.glb"
        output.write_bytes(_triangle_glb())
        return output

    monkeypatch.setattr(TrellisBackend, "reconstruct", fake_reconstruct)
    job = run_pipeline(str(image))
    assert (job.dir / "asset" / "model.glb").read_bytes() == _triangle_glb()


@pytest.mark.parametrize("cuda", [False, True])
def test_trellis_readiness_requires_cuda(monkeypatch, cuda):
    import sys
    from types import SimpleNamespace

    from ai_media.trellis.backend import TrellisBackend

    available = SimpleNamespace(is_available=lambda: cuda, get_device_name=lambda _: "test GPU")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=available))
    monkeypatch.setitem(sys.modules, "trellis2.pipelines", SimpleNamespace(
        Trellis2ImageTo3DPipeline=object,
    ))
    monkeypatch.setitem(sys.modules, "o_voxel", SimpleNamespace())
    report = TrellisBackend().doctor()
    assert report["status"] == ("ready" if cuda else "needs_setup")
    assert report["o_voxel"] and report["cuda"] is cuda
    if not cuda:
        assert "CUDA is unavailable" in report["cuda_error"]


def test_pipeline_does_not_start_reconstruction_without_cuda(xdg_tmp, tmp_path, monkeypatch):
    from ai_media.trellis.backend import TrellisBackend

    image = tmp_path / "input.png"
    image.touch()
    monkeypatch.setattr(TrellisBackend, "doctor", lambda _: {
        "status": "needs_setup", "cuda_error": "CUDA is unavailable",
        "pipeline_class": "present", "o_voxel": True,
    })
    monkeypatch.setattr(TrellisBackend, "reconstruct", lambda *a, **k: pytest.fail("started"))
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        run_pipeline(str(image))
