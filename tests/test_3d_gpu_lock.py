"""CPU-only process checks of the optional shared 3D reservation."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.test_threedai_editvideo import _triangle_glb

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux advisory GPU lock")
_SRC = Path(__file__).resolve().parents[1] / "src"
_CHECK_WORKER_FD = """
from pathlib import Path
import fcntl, os, sys, time
lock = Path(os.environ["PROMPT2MUSIC_DATA_DIR"]) / "gpu.lock"
assert any(x.is_symlink() and os.path.realpath(x) == str(lock)
           for x in Path("/proc/self/fd").iterdir()), "reservation FD not inherited"
with lock.open("rb") as probe:
    try:
        fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        pass
    else:
        raise AssertionError("expected a held GPU reservation")
"""


@pytest.fixture
def workflow(tmp_path, xdg_tmp, monkeypatch):
    monkeypatch.setenv("PROMPT2MUSIC_DATA_DIR", str(tmp_path / "music"))
    old_pythonpath = os.environ.get("PYTHONPATH")
    pythonpath = os.pathsep.join([str(_SRC), *([old_pythonpath] if old_pythonpath else [])])
    env = {**os.environ, "PYTHONPATH": pythonpath, "PYTHONDONTWRITEBYTECODE": "1"}
    model = tmp_path / "model.safetensors"
    model.touch()
    repo = tmp_path / "TripoSR"
    (repo / "tsr").mkdir(parents=True)
    (repo / "tsr" / "system.py").touch()
    weights = tmp_path / "weights"
    weights.mkdir()
    for name in ("model.ckpt", "config.yaml"):
        (weights / name).touch()

    image_marker, mesh_marker, stop = (tmp_path / name for name in ("image", "mesh", "stop"))

    def executable(name, body):
        path = tmp_path / name
        path.write_text(f"#!{sys.executable}\n{_CHECK_WORKER_FD}\n{body}")
        path.chmod(0o700)
        return path

    image = executable(
        "sd-fixture",
        f"""
from PIL import Image, ImageDraw
im = Image.new("RGB", (512, 512), "white")
ImageDraw.Draw(im).rectangle((150, 90, 330, 420), fill="blue")
im.save(sys.argv[sys.argv.index("-o")+1])
Path({str(image_marker)!r}).touch()
""",
    )
    mesh = executable(
        "triposr-fixture",
        f"""
Path({str(mesh_marker)!r}).touch()
if os.environ.get("FIXTURE_PAUSE"):
    deadline = time.monotonic() + 15
    while not Path({str(stop)!r}).exists() and time.monotonic() < deadline:
        time.sleep(.02)
Path(sys.argv[5]).write_bytes({_triangle_glb()!r})
""",
    )
    cli = [sys.executable, "-m", "ai_media.threedai.cli"]
    command = [
        *cli,
        "from-text",
        "a blue block",
        "--gpu-lock",
        "--image-model",
        str(model),
        "--image-runner",
        str(image),
        "--image-device",
        "CPU",
        "--triposr-source",
        str(repo),
        "--triposr-weights",
        str(weights),
        "--triposr-python",
        str(mesh),
        "--mesh-device",
        "cpu",
    ]
    return command, env, image_marker, mesh_marker, stop


def test_busy_workflow_does_not_create_job_or_launch_worker(workflow, tmp_path):
    from ai_media.shared.resources import reserve_gpu

    command, env, image, mesh, _ = workflow
    with reserve_gpu():
        result = subprocess.run(command, env=env, text=True, capture_output=True, timeout=8)
    assert result.returncode == 2 and "GPU reservation busy" in result.stdout + result.stderr
    assert not image.exists() and not mesh.exists()
    assert not (tmp_path / "cache" / "ai-media").exists()


def test_real_composed_cli_passes_held_reservation_to_both_workers(workflow):
    from ai_media.shared.resources import reserve_gpu

    command, env, image, mesh, _ = workflow
    result = subprocess.run(command, env=env, text=True, capture_output=True, timeout=8)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["gpu_lock"] == "shared"
    assert image.exists() and mesh.exists()
    assert Path(report["output"]).read_bytes() == _triangle_glb()
    with reserve_gpu():
        pass


@pytest.mark.parametrize("signum", [signal.SIGTERM, getattr(signal, "SIGKILL", 9)])
def test_interrupted_mesh_worker_honors_descriptor_lifetime(workflow, tmp_path, signum):
    from ai_media.shared.resources import GpuBusyError, reserve_gpu

    command, env, _, mesh, stop = workflow
    with subprocess.Popen(
        command,
        env={**env, "FIXTURE_PAUSE": "1"},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as parent:
        try:
            deadline = time.monotonic() + 5
            while not mesh.exists() and parent.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            assert mesh.exists(), "fixture did not reach mesh worker"
            parent.send_signal(signum)
            assert parent.wait(timeout=5) == (130 if signum == signal.SIGTERM else -signum)
            if signum == signal.SIGKILL:
                with pytest.raises(GpuBusyError):
                    with reserve_gpu():
                        pytest.fail("orphaned worker did not hold reservation")
            else:
                with reserve_gpu():
                    pass
                (state,) = (tmp_path / "cache" / "ai-media" / "jobs" / "3dai").glob("*/state.json")
                assert json.loads(state.read_text())["status"] == "cancelled"
            assert not list((tmp_path / "cache").glob("**/asset/model.glb"))
        finally:
            stop.touch()
            if parent.poll() is None:
                parent.kill()
                parent.wait(timeout=5)
    deadline = time.monotonic() + 5
    while True:
        try:
            with reserve_gpu():
                break
        except GpuBusyError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.02)


def test_trellis_route_can_reserve_without_gpu_or_model(workflow, tmp_path):
    from ai_media.shared.resources import reserve_gpu

    _, env, *_ = workflow
    source = tmp_path / "fixture.png"
    source.touch()
    code = f"""
from pathlib import Path
import sys
from ai_media.threedai.cli import main
from ai_media.trellis.backend import TrellisBackend
from ai_media.shared.resources import GpuBusyError, reserve_gpu
TrellisBackend.doctor = lambda self: {{"status": "ready"}}
def reconstruct(self, source, *, output_dir):
    try:
        with reserve_gpu():
            raise AssertionError("3dai run did not reserve")
    except GpuBusyError:
        pass
    output_dir.mkdir()
    result = output_dir / "triangle.glb"
    result.write_bytes({_triangle_glb()!r})
    return result
TrellisBackend.reconstruct = reconstruct
main(["run", sys.argv[1], "--gpu-lock"])
"""
    with reserve_gpu():
        denied = subprocess.run(
            [sys.executable, "-m", "ai_media.threedai.cli", "run", str(source), "--gpu-lock"],
            env=env,
            text=True,
            capture_output=True,
            timeout=8,
        )
        assert denied.returncode == 2 and "GPU reservation busy" in denied.stdout + denied.stderr
    result = subprocess.run(
        [sys.executable, "-c", code, str(source)],
        env=env,
        text=True,
        capture_output=True,
        timeout=8,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    (asset,) = (tmp_path / "cache").glob("**/asset/model.glb")
    assert asset.read_bytes() == _triangle_glb()
    with reserve_gpu():
        pass
