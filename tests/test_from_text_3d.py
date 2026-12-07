"""Stub both executable boundaries, keeping image conditioning and packaging real."""

import json
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from ai_media.shared.jobs import Job, jobs_root
from ai_media.threedai.cli import main
from ai_media.threedai.from_text import prepare_reference
from tests.test_threedai_editvideo import _triangle_glb


def stub(root, name, code):
    path = root / name
    path.write_text(f"#!{sys.executable}\n{code}")
    path.chmod(0o700)
    return path


@pytest.fixture
def workflow(tmp_path):
    image = tmp_path / "image.safetensors"
    image.touch()
    source = tmp_path / "TripoSR"
    (source / "tsr").mkdir(parents=True)
    (source / "tsr" / "system.py").touch()
    weights = tmp_path / "weights"
    weights.mkdir()
    for name in ("model.ckpt", "config.yaml"):
        (weights / name).touch()
    runner = stub(
        tmp_path,
        "sd-cli",
        """
import sys
from PIL import Image, ImageDraw
assert sys.argv[sys.argv.index('--steps') + 1] == '4'
assert sys.argv[sys.argv.index('--cfg-scale') + 1] == '1.0'
im = Image.new('RGB', (512, 512), (249, 249, 249))
draw = ImageDraw.Draw(im)
draw.rectangle((0, 470, 511, 511), fill=(202, 200, 200))
draw.rectangle((150, 80, 350, 449), fill=(35, 80, 200))
im.save(sys.argv[sys.argv.index('-o') + 1])
""",
    )
    return [
        "from-text",
        "blue toy",
        "--image-model",
        str(image),
        "--image-runner",
        str(runner),
        "--image-device",
        "CPU",
        "--triposr-source",
        str(source),
        "--triposr-weights",
        str(weights),
    ]


def test_cli_packages_local_artifacts(xdg_tmp, tmp_path, workflow, capsys):
    worker = stub(
        tmp_path,
        "triposr-python",
        f"""
import sys
from PIL import Image
from pathlib import Path
worker, source, weights, image, output, device, resolution = sys.argv[1:]
assert worker.endswith('triposr_worker.py') and resolution == '144'
with Image.open(image) as ref:
    assert ref.size == (512, 512) and ref.getpixel((0,0)) == (128,128,128)
Path(output).write_bytes({_triangle_glb()!r})
""",
    )
    with pytest.raises(SystemExit) as exc:
        main([*workflow, "--triposr-python", str(worker)])
    assert exc.value.code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "done"
    assert Path(result["output"]).read_bytes() == _triangle_glb()
    assert Path(result["reference"]).is_file() and Path(result["mesh_input"]).is_file()
    assert Path(result["output"]).with_name("manifest.json").is_file()


@pytest.mark.parametrize(
    "bad_worker",
    [
        "sys.exit(3)",
        "Path(sys.argv[5]).write_bytes(b'truncated')",
        "Path(sys.argv[5]).symlink_to(sys.argv[4])",
    ],
)
def test_failed_mesh_never_publishes_asset(xdg_tmp, tmp_path, workflow, bad_worker):
    worker = stub(
        tmp_path, "triposr-python", f"import sys\nfrom pathlib import Path\n{bad_worker}\n"
    )
    with pytest.raises(SystemExit) as exc:
        main([*workflow, "--triposr-python", str(worker)])
    assert exc.value.code == 2
    (state,) = jobs_root("3dai").glob("*/state.json")
    assert Job.load("3dai", state.parent.name).status == "failed"
    assert (state.parent / "reference.png").is_file()
    assert not (state.parent / "asset").exists()
    assert not list(state.parent.glob(".triposr-*"))


@pytest.mark.parametrize("box", [None, (150, 0, 350, 449)])
def test_reference_requires_an_unclipped_foreground(tmp_path, box):
    image = Image.new("RGB", (512, 512), "white")
    if box:
        ImageDraw.Draw(image).rectangle(box, fill="blue")
    source, target = tmp_path / "source.png", tmp_path / "target.png"
    image.save(source)
    with pytest.raises(RuntimeError, match="foreground"):
        prepare_reference(source, target)
    assert not target.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="opt-in cancellation marker")
def test_cancel_from_text_at_final_asset_hash_keeps_only_diagnostics(
    xdg_tmp, tmp_path, workflow, monkeypatch
):
    import hashlib

    from ai_media.shared.cancellation import request_cancellation
    from ai_media.shared.job_history import list_jobs

    worker = stub(
        tmp_path, "triposr-python",
        f"import sys\nfrom pathlib import Path\nPath(sys.argv[5]).write_bytes({_triangle_glb()!r})",
    )
    digest = hashlib.file_digest
    sent = []

    def cancel_at_digest(stream, *args, **kwargs):
        (row,) = list_jobs(5)
        assert row["kind"] == "3dai" and row["state"] == "running" and row["cancellable"]
        request_cancellation(row["id"], kind="3dai")
        sent.append(row["id"])
        return digest(stream, *args, **kwargs)

    monkeypatch.setattr(hashlib, "file_digest", cancel_at_digest)
    with pytest.raises(SystemExit) as exc:
        main([*workflow, "--triposr-python", str(worker), "--cancellable"])
    assert exc.value.code == 130 and sent
    assert list_jobs(5) == [{"kind": "3dai", "state": "cancelled", "id": sent[0]}]
    job = Job.load("3dai", sent[0])
    assert (job.dir / "reference.png").is_file() and (job.dir / "triposr-input.png").is_file()
    assert not (job.dir / "asset").exists()
    assert not list(job.dir.glob(".*-*"))
    assert not (job.dir / "cancel.control").exists()


@pytest.mark.skipif(sys.platform != "linux", reason="opt-in cancellation marker")
def test_from_text_refuses_stop_after_publish_cutoff(xdg_tmp, tmp_path, workflow, monkeypatch):
    from ai_media.shared.cancellation import request_cancellation
    from ai_media.shared.job_history import list_jobs

    worker = stub(
        tmp_path, "triposr-python",
        f"import sys\nfrom pathlib import Path\nPath(sys.argv[5]).write_bytes({_triangle_glb()!r})",
    )
    rename = Path.rename
    seen = []

    def after_cutoff(path, target):
        if Path(target).name == "asset" and path.name.startswith(".asset-"):
            (row,) = list_jobs(5)
            assert "cancellable" not in row and row["kind"] == "3dai"
            with pytest.raises(ValueError, match="no live cancellable 3dai"):
                request_cancellation(row["id"], kind="3dai")
            seen.append(row["id"])
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", after_cutoff)
    with pytest.raises(SystemExit) as exc:
        main([*workflow, "--triposr-python", str(worker), "--cancellable"])
    assert exc.value.code == 0 and seen
    job = Job.load("3dai", seen[0])
    assert job.status == "done" and (job.dir / "asset" / "model.glb").is_file()
