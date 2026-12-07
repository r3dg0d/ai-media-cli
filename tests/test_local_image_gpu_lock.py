"""Real CPU subprocesses at the opt-in image reservation boundary."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from PIL import Image

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux advisory GPU lock")
_SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture
def image_runner(tmp_path, xdg_tmp, monkeypatch):
    monkeypatch.setenv("PROMPT2MUSIC_DATA_DIR", str(tmp_path / "music"))
    marker, finish = tmp_path / "runner-started", tmp_path / "runner-stop"
    runner = tmp_path / "fixture-sd"
    runner.write_text(
        f"#!{sys.executable}\n"
        + """
import os, sys, time
from pathlib import Path
from PIL import Image
Path(os.environ["IMAGE_STARTED"]).touch()
if os.getenv("IMAGE_WAIT"):
    deadline = time.monotonic() + 12
    while not Path(os.environ["IMAGE_FINISH"]).exists() and time.monotonic() < deadline:
        time.sleep(0.02)
Image.new("RGB", (64, 64), "red").save(sys.argv[sys.argv.index("-o") + 1])
"""
    )
    runner.chmod(0o700)
    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"fixture")
    reference = tmp_path / "reference.png"
    Image.new("RGB", (64, 64), "blue").save(reference)
    output = tmp_path / "not-staged" / "result.png"
    # Nix injects Python dependencies through PYTHONPATH for subprocesses.
    python_paths = [str(_SRC)]
    if inherited := os.environ.get("PYTHONPATH"):
        python_paths.append(inherited)
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(python_paths),
        "IMAGE_STARTED": str(marker),
        "IMAGE_FINISH": str(finish),
    }

    def command(mode="generate", *, locked=True, timeout=15):
        positionals = ["generate", "red fixture", "--width", "64", "--height", "64"]
        if mode == "edit":
            positionals = ["edit", str(reference), "turn it red"]
        return [
            sys.executable,
            "-m",
            "ai_media.shared.diagnostics",
            "image",
            *positionals,
            "--runner",
            str(runner),
            "--model",
            str(model),
            "--device",
            "CPU",
            "--timeout",
            str(timeout),
            "--output",
            str(output),
            *(["--gpu-lock"] if locked else []),
        ]

    return command, env, output, marker, finish


@pytest.mark.parametrize("mode", ["generate", "edit"])
def test_image_lock_cooperates_with_music_without_changing_default(image_runner, mode):
    from ai_media.music.gpu import GpuLock

    command, env, output, marker, _ = image_runner
    reservation = GpuLock()
    assert reservation.acquire()
    try:
        lock_bytes = reservation.path.read_bytes()
        denied = subprocess.run(
            command(mode),
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert denied.returncode != 0 and "GPU reservation busy" in denied.stderr
        assert not output.parent.exists() and not marker.exists()
        ordinary = subprocess.run(
            command(mode, locked=False),
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert ordinary.returncode == 0, ordinary.stderr
        assert "gpu_lock" not in json.loads(ordinary.stdout)
        assert reservation.path.read_bytes() == lock_bytes
        output.unlink()
    finally:
        reservation.release()
    acquired = subprocess.run(
        command(mode),
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert acquired.returncode == 0, acquired.stderr
    assert json.loads(acquired.stdout)["gpu_lock"] == "shared"
    assert output.is_file()


def test_lease_survives_unexpected_image_parent_exit(image_runner):
    from ai_media.shared.resources import GpuBusyError, reserve_gpu

    command, env, output, marker, finish = image_runner
    with subprocess.Popen(
        command(),
        env={**env, "IMAGE_WAIT": "1"},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    ) as parent:
        try:
            deadline = time.monotonic() + 5
            while not marker.exists() and parent.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            assert marker.exists()
            parent.kill()
            parent.wait(timeout=5)
            with pytest.raises(GpuBusyError):
                with reserve_gpu():
                    pytest.fail("runner should retain the reservation when its parent exits")
            assert not output.exists()
        finally:
            finish.touch()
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


def test_timeout_releases_image_lock(image_runner):
    from ai_media.shared.resources import reserve_gpu

    command, env, output, marker, _ = image_runner
    timed_out = subprocess.run(
        command(timeout=1),
        env={**env, "IMAGE_WAIT": "1"},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert timed_out.returncode != 0 and "exceeded 1 seconds" in timed_out.stderr
    assert marker.exists() and not output.exists()
    assert not list(output.parent.iterdir())
    with reserve_gpu():
        pass
