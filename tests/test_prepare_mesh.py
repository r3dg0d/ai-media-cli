"""Test the Blender worker boundary without requiring Blender in ordinary CI."""
import hashlib
import shutil
import sys

import pytest

from ai_media.shared.jobs import Job, jobs_root
from ai_media.threedai.cli import main
from ai_media.threedai.prepare import prepare_asset
from tests.test_threedai_editvideo import _triangle_glb


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "triangle.glb"
    path.write_bytes(_triangle_glb())
    return path


def executable(tmp_path, body):
    path = tmp_path / "fixture-blender"
    path.write_text(f"#!{sys.executable}\n" + body)
    path.chmod(0o700)
    return str(path)


def test_prepare_pack_and_metadata(xdg_tmp, tmp_path, source):
    runner = executable(tmp_path, """import json,sys,shutil
from pathlib import Path
assert '--disable-autoexec' in sys.argv
src, out, report, *_ = sys.argv[sys.argv.index('--')+1:]
shutil.copyfile(src, out)
Path(report).write_text(json.dumps({'triangles_before':1,'triangles_after':1,'texture_size':0}))
""")
    job = prepare_asset(str(source), runner, 1.0, 0, 5)
    assert job.status == "done"
    assert job.meta["mesh_preparation"]["triangles_after"] == 1
    assert (job.dir / "asset" / "model.glb").read_bytes() == source.read_bytes()
    assert not list(job.dir.glob(".prepare-*"))


def test_prepare_timeout_removes_partial_output(xdg_tmp, tmp_path, source):
    runner = executable(tmp_path, """import sys,time
from pathlib import Path
Path(sys.argv[sys.argv.index('--')+2]).write_bytes(b'truncated')
time.sleep(30)
""")
    with pytest.raises(RuntimeError, match="timed out"):
        prepare_asset(str(source), runner, 1.0, 0, 1)
    state, = jobs_root("3dai").glob("*/state.json")
    assert Job.load("3dai", state.parent.name).status == "failed"
    assert not (state.parent / "asset").exists()
    assert not list(state.parent.glob(".prepare-*"))


def test_prepare_requires_baked_texture_before_publishing(xdg_tmp, tmp_path, source):
    runner = executable(tmp_path, """import sys,shutil
src, out, *_ = sys.argv[sys.argv.index('--')+1:]
shutil.copyfile(src, out)
""")
    with pytest.raises(RuntimeError, match="did not embed"):
        prepare_asset(str(source), runner, 1.0, 256, 5)
    state, = jobs_root("3dai").glob("*/state.json")
    assert not (state.parent / "asset").exists()


def test_prepare_rejects_invalid_or_untrusted_input_before_launch(tmp_path, source):
    with pytest.raises(RuntimeError, match="absolute Blender"):
        prepare_asset(str(source), "blender", 1.0, 0, 5)
    with pytest.raises(RuntimeError, match="triangle ratio"):
        prepare_asset(str(source), shutil.which("true") or "/bin/true", float("nan"), 0, 5)


@pytest.mark.skipif(sys.platform != "linux", reason="opt-in cancellation marker")
def test_prepare_cancellation_before_publication(xdg_tmp, tmp_path, source, monkeypatch):
    from ai_media.shared.cancellation import request_cancellation
    from ai_media.shared.job_history import list_jobs

    runner = executable(tmp_path, """import json,sys,shutil
from pathlib import Path
src, out, report, *_ = sys.argv[sys.argv.index('--')+1:]
shutil.copyfile(src, out)
Path(report).write_text(json.dumps({'triangles_before':1,'triangles_after':1,'texture_size':0}))
""")
    sent = []
    digest = hashlib.file_digest

    def stop_during_hash(stream, *args, **kwargs):
        job, = list_jobs()
        assert job["kind"] == "3dai" and job["state"] == "running" and job["cancellable"]
        request_cancellation(job["id"], kind="3dai")
        sent.append(job["id"])
        return digest(stream, *args, **kwargs)

    monkeypatch.setattr(hashlib, "file_digest", stop_during_hash)
    with pytest.raises(SystemExit) as exc:
        main(["prepare", str(source), "--blender", runner, "--cancellable"])
    assert exc.value.code == 130 and sent
    assert list_jobs() == [{"id": sent[0], "kind": "3dai", "state": "cancelled"}]
    job = Job.load("3dai", sent[0])
    assert (job.dir / "blender.log").is_file()
    assert not (job.dir / "asset").exists()
    assert not list(job.dir.glob(".*-*"))
    assert not (job.dir / "cancel.control").exists()
