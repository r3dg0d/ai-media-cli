"""Cross-process contention tests; the Wan executable is a CPU-only AVI fixture."""

from __future__ import annotations

import json
import os
import select
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from ai_media.shared.resources import GpuBusyError, reserve_gpu

SRC = Path(__file__).resolve().parents[1] / "src"
ENVIRONMENT_MARKER = "WAN_LOCK_FIXTURE_LAUNCHED"


@pytest.fixture
def fixture_cli(tmp_path, monkeypatch):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("requires FFmpeg/libx264 and ffprobe")
    monkeypatch.setenv("PROMPT2MUSIC_DATA_DIR", str(tmp_path / "music-data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv(ENVIRONMENT_MARKER, str(tmp_path / "ran"))
    marker = tmp_path / "ran"
    runner = tmp_path / "fixture-sd-cli"
    runner.write_text(
        f"#!{sys.executable}\n"
        + """
import fcntl
import os
import subprocess
import sys
from pathlib import Path

Path(os.environ["WAN_LOCK_FIXTURE_LAUNCHED"]).write_text("CPU fixture")
if os.getenv("WAN_LOCK_FIXTURE_REQUIRE_FD"):
    lock = Path(os.environ["PROMPT2MUSIC_DATA_DIR"]) / "gpu.lock"
    inherited = [p for p in Path("/proc/self/fd").iterdir() if p.is_symlink()
                 and os.path.realpath(p) == str(lock)]
    assert inherited, "reservation descriptor not inherited"
    with lock.open("rb") as probe:
        try:
            fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise AssertionError("runner did not hold reservation")
if os.getenv("WAN_LOCK_FIXTURE_FAIL"):
    sys.exit(26)
argv = sys.argv[1:]
native = argv[argv.index("-o") + 1]
subprocess.run([
    "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:size=128x128:rate=8",
    "-frames:v", "5", "-c:v", "mjpeg", "-threads", "1", native,
], check=True)
"""
    )
    runner.chmod(0o700)
    command = [
        sys.executable,
        "-m",
        "ai_media.editvideo.cli",
        "generate-wan",
        "--sd-cli",
        str(runner),
        "--width",
        "128",
        "--height",
        "128",
        "--steps",
        "1",
        "--frames",
        "5",
        "--prompt",
        "geometric fixture",
    ]
    for arg, filename in (
        ("--diffusion-model", "df.gguf"),
        ("--t5xxl", "t5.gguf"),
        ("--vae", "vae.safetensors"),
    ):
        item = tmp_path / filename
        item.write_text("not real weights")
        command.extend([arg, str(item)])

    def run(output, *flags):
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(SRC), *sys.path])}
        return subprocess.run(
            [*command, "-o", str(output), *flags],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )

    return run, marker


@pytest.mark.parametrize("package", ["ai_media.music", "prompt2music"])
def test_music_process_blocks_opted_in_wan_only_and_dead_holder_releases(
    fixture_cli, tmp_path, monkeypatch, package
):
    run, marker = fixture_cli
    other_src = os.getenv("PROMPT2MUSIC_TEST_SRC")
    if package == "prompt2music" and not other_src:
        pytest.skip("set PROMPT2MUSIC_TEST_SRC for standalone compatibility testing")
    libraries = [str(SRC), *sys.path]
    if other_src:
        libraries.insert(0, other_src)
    code = (
        f"from {package}.gpu import GpuLock\n"
        "import time\n"
        "lock=GpuLock()\n"
        "assert lock.acquire()\n"
        "print('reserved', flush=True)\n"
        "time.sleep(25)\n"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(libraries)}
    with subprocess.Popen(
        [sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, env=env
    ) as holder:
        try:
            readable, _, _ = select.select([holder.stdout], [], [], 5)
            assert readable and holder.stdout.readline() == "reserved\n"
            lock = tmp_path / "music-data/gpu.lock"
            bytes_before, inode = lock.read_bytes(), lock.stat().st_ino
            target = tmp_path / "exclusive/out.mp4"
            dry = run(target, "--gpu-lock", "--dry-run")
            assert dry.returncode == 0 and json.loads(dry.stdout)["gpu_lock"] == "shared"
            assert not target.parent.exists()
            blocked = run(target, "--gpu-lock")
            assert blocked.returncode == 2 and "GPU reservation busy" in blocked.stderr
            assert not marker.exists() and not target.parent.exists()
            ordinary = run(tmp_path / "uncoordinated.mp4")
            assert ordinary.returncode == 0, ordinary.stderr
            assert "gpu_lock" not in json.loads(ordinary.stdout)
            assert lock.read_bytes() == bytes_before and lock.stat().st_ino == inode
        finally:
            holder.kill()
            holder.wait(timeout=5)
    # Stale owner text is irrelevant and never truncated by the Wan client.
    assert lock.read_bytes() == bytes_before
    monkeypatch.setenv("WAN_LOCK_FIXTURE_REQUIRE_FD", "1")
    res = run(target, "--gpu-lock")
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout)["frames"] == 5
    assert target.read_bytes()[4:8] == b"ftyp"
    assert lock.read_bytes() == bytes_before and lock.stat().st_ino == inode


def test_runner_failure_releases_reservation_for_next_client(fixture_cli, tmp_path, monkeypatch):
    run, _ = fixture_cli
    monkeypatch.setenv("WAN_LOCK_FIXTURE_REQUIRE_FD", "1")
    monkeypatch.setenv("WAN_LOCK_FIXTURE_FAIL", "1")
    result = run(tmp_path / "failed.mp4", "--gpu-lock")
    assert result.returncode == 2 and "exit 26" in result.stderr
    assert not (tmp_path / "failed.mp4").exists()
    lock = tmp_path / "music-data/gpu.lock"
    assert lock.read_bytes() == b"" and lock.stat().st_mode & 0o777 == 0o600
    monkeypatch.delenv("WAN_LOCK_FIXTURE_FAIL")
    result = run(tmp_path / "next.mp4", "--gpu-lock")
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "kind", ["file-symlink", "ancestor-symlink", "hardlink", "writable-dir", "fifo"]
)
def test_unsafe_paths_are_refused_without_touching_other_files(tmp_path, monkeypatch, kind):
    victim = tmp_path / "victim"
    victim.write_bytes(b"unrelated data")
    base = tmp_path / "state"
    if kind == "ancestor-symlink":
        base.symlink_to(tmp_path, target_is_directory=True)
        directory = base / "attempt"
    else:
        base.mkdir(mode=0o700)
        directory = base
        lock = base / "gpu.lock"
        if kind == "file-symlink":
            lock.symlink_to(victim)
        elif kind == "hardlink":
            os.link(victim, lock)
        elif kind == "fifo":
            os.mkfifo(lock)
        elif kind == "writable-dir":
            base.chmod(0o777)
    monkeypatch.setenv("PROMPT2MUSIC_DATA_DIR", str(directory))
    with pytest.raises((OSError, ValueError), match="unsafe|Not a directory"):
        with reserve_gpu():
            pytest.fail("unsafe lock was acquired")
    assert victim.read_bytes() == b"unrelated data"
    assert not (tmp_path / "attempt").exists()


def test_descriptor_is_released_on_exception_without_clearing_existing_text(tmp_path, monkeypatch):
    monkeypatch.setenv("PROMPT2MUSIC_DATA_DIR", str(tmp_path))
    path = tmp_path / "gpu.lock"
    path.write_bytes(b"legacy text")
    with pytest.raises(RuntimeError, match="fixture exception"):
        with reserve_gpu():
            with pytest.raises(GpuBusyError):
                with reserve_gpu():
                    pytest.fail("second descriptor was granted the reservation")
            raise RuntimeError("fixture exception")
    with reserve_gpu():
        assert path.read_bytes() == b"legacy text"


def test_undeclared_and_dry_run_do_not_create_gpu_lock_state(fixture_cli, tmp_path):
    run, marker = fixture_cli
    output = tmp_path / "staged/out.mp4"
    report = run(output, "--gpu-lock", "--dry-run")
    assert report.returncode == 0 and json.loads(report.stdout)["status"] == "planned"
    assert not marker.exists() and not output.parent.exists()
    assert not (tmp_path / "music-data").exists()
    report = run(output)
    assert report.returncode == 0, report.stderr
    assert not (tmp_path / "music-data").exists()


@pytest.mark.parametrize("mode,accepted", [(0o755, True), (0o777, False)])
def test_namespace_root_owner_may_be_unmapped_but_mode_still_matters(
    tmp_path,
    monkeypatch,
    mode,
    accepted,
):
    monkeypatch.setenv("PROMPT2MUSIC_DATA_DIR", str(tmp_path / "local-state"))
    real_fstat = os.fstat
    anchor = Path("/").stat()

    def namespace_fstat(fd):
        current = real_fstat(fd)
        if (current.st_dev, current.st_ino) == (anchor.st_dev, anchor.st_ino):
            fields = list(current)
            fields[stat.ST_UID] = 65_534 if os.geteuid() != 65_534 else 65_533
            fields[stat.ST_MODE] = stat.S_IFDIR | mode
            return os.stat_result(fields)
        return current

    monkeypatch.setattr(os, "fstat", namespace_fstat)
    if accepted:
        with reserve_gpu():
            assert (tmp_path / "local-state/gpu.lock").is_file()
    else:
        with pytest.raises(ValueError, match="unsafe GPU lock root permissions"):
            with reserve_gpu():
                pytest.fail("unsafe writable root was accepted")
        assert not (tmp_path / "local-state").exists()


def test_named_descendant_still_requires_trusted_owner(tmp_path, monkeypatch):
    ancestor = tmp_path / "untrusted"
    ancestor.mkdir()
    info = ancestor.stat()
    real_fstat = os.fstat

    def untrusted_fstat(fd):
        current = real_fstat(fd)
        if (current.st_dev, current.st_ino) == (info.st_dev, info.st_ino):
            fields = list(current)
            fields[stat.ST_UID] = 65_534 if os.geteuid() != 65_534 else 65_533
            return os.stat_result(fields)
        return current

    monkeypatch.setattr(os, "fstat", untrusted_fstat)
    monkeypatch.setenv("PROMPT2MUSIC_DATA_DIR", str(ancestor / "local-state"))
    with pytest.raises(ValueError, match="unsafe GPU lock directory ownership"):
        with reserve_gpu():
            pytest.fail("untrusted named ancestor was accepted")
    assert not (ancestor / "local-state").exists()
