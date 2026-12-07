"""Verify actual CLI-packaged synthetic GLBs without any inference or GPU."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_threedai_editvideo import _triangle_glb

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX descriptor-safe verification")
_SRC = Path(__file__).resolve().parents[1] / "src"
_CLI = [sys.executable, "-m", "ai_media.shared.diagnostics"]


@pytest.fixture
def env(xdg_tmp):
    return {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(_SRC), *sys.path]),
        "PYTHONDONTWRITEBYTECODE": "1",
    }


@pytest.fixture
def packaged(env, tmp_path):
    source = tmp_path / "synthetic.glb"
    source.write_bytes(_triangle_glb())
    proc = subprocess.run(
        [sys.executable, "-m", "ai_media.threedai.cli", "run", str(source)],
        env=env,
        capture_output=True,
        text=True,
        timeout=8,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    root = Path(env["XDG_CACHE_HOME"]) / "ai-media" / "jobs" / "3dai"
    (job,) = root.iterdir()
    return job


def verify(env, job_id):
    return subprocess.run(
        [*_CLI, "jobs", "artifact", job_id, "--json"],
        env=env,
        capture_output=True,
        text=True,
        timeout=8,
    )


def test_verifies_real_published_cli_artifact_and_does_not_mutate(packaged, env):
    glb = packaged / "asset/model.glb"
    manifest = packaged / "asset/manifest.json"
    prior = {
        path: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in (packaged / "state.json", glb, manifest)
    }
    result = verify(env, packaged.name)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "schema": 1,
        "id": packaged.name,
        "kind": "3dai",
        "status": "verified",
        "format": "glb",
        "bytes": len(_triangle_glb()),
        "sha256": hashlib.sha256(_triangle_glb()).hexdigest(),
    }
    assert not result.stderr and set(packaged.joinpath("asset").iterdir()) == {glb, manifest}
    for path, (data, timestamp) in prior.items():
        assert path.read_bytes() == data and path.stat().st_mtime_ns == timestamp


@pytest.mark.parametrize(
    "change",
    [
        "digest",
        "size",
        "manifest path",
        "incomplete",
        "asset symlink",
        "manifest symlink",
        "artifact symlink",
        "hardlink",
        "fifo",
        "writable",
        "oversized",
    ],
)
def test_refuses_unsafe_or_changed_artifact_files(packaged, env, tmp_path, change):
    assets = packaged / "asset"
    glb, manifest = assets / "model.glb", assets / "manifest.json"
    state = packaged / "state.json"
    original = _triangle_glb()
    if change == "digest":
        glb.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    elif change == "size":
        glb.write_bytes(original + b"    ")
    elif change == "manifest path":
        manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), file="../secret")))
    elif change == "incomplete":
        state.write_text(json.dumps(dict(json.loads(state.read_text()), status="failed")))
    elif change == "asset symlink":
        outside = tmp_path / "external-assets"
        assets.rename(outside)
        assets.symlink_to(outside, target_is_directory=True)
    elif change in ("manifest symlink", "artifact symlink"):
        target = manifest if change == "manifest symlink" else glb
        outside = tmp_path / "private-target"
        target.rename(outside)
        target.symlink_to(outside)
    elif change == "hardlink":
        os.link(glb, tmp_path / "another-name")
    elif change == "fifo":
        glb.unlink()
        os.mkfifo(glb)
    elif change == "writable":
        glb.chmod(0o666)
    else:
        with glb.open("r+b") as stream:
            stream.truncate(129 * 1024 * 1024)

    result = verify(env, packaged.name)
    assert result.returncode == 2, result.stderr
    assert result.stdout == "" and str(tmp_path) not in result.stderr
    if change.endswith("symlink"):
        assert (assets if change == "asset symlink" else target).is_symlink()


def test_traversal_and_other_tool_ids_do_not_create_cache(env):
    root = Path(env["XDG_CACHE_HOME"]) / "ai-media" / "jobs"
    for job_id in ("../../secret", "deadbeef0000"):
        result = verify(env, job_id)
        assert result.returncode == 2 and result.stdout == ""
    assert not root.exists()
    image = root / "image" / "deadbeef0000"
    image.mkdir(parents=True)
    (image / "state.json").write_text('{"tool":"image","job_id":"deadbeef0000","status":"done"}')
    result = verify(env, "deadbeef0000")
    assert result.returncode == 2 and not (root / "3dai").exists()


def test_detects_same_content_replacement_during_hash(packaged, env):
    code = """
import shutil, sys
from pathlib import Path
from ai_media.shared import job_artifact
from ai_media.shared.diagnostics import main
original = job_artifact._digest
folder = Path(sys.argv[2])
def digest(stream, count):
    result = original(stream, count)
    artifact = folder / "model.glb"
    artifact.rename(folder / "old.glb")
    shutil.copyfile(folder / "old.glb", artifact)
    return result
job_artifact._digest = digest
main(["jobs", "artifact", sys.argv[1]])
"""
    result = subprocess.run(
        [sys.executable, "-c", code, packaged.name, str(packaged / "asset")],
        env=env,
        capture_output=True,
        text=True,
        timeout=8,
    )
    assert result.returncode == 2 and "changed during verification" in result.stderr
    assert result.stdout == ""
