"""Real, read-only CLI status and image recovery without local GPU inference."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[1] / "src"
_CLI = [sys.executable, "-m", "ai_media.shared.diagnostics"]
pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX job cache reader")


@pytest.fixture
def env(xdg_tmp):
    return {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(_SRC), *sys.path]),
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def command(env, *args):
    return subprocess.run(
        [*_CLI, *args],
        env=env,
        text=True,
        capture_output=True,
        check=True,
        timeout=8,
    )


def jobs(env, *args):
    return json.loads(command(env, "jobs", "--json", *args).stdout)


def test_empty_history_does_not_create_storage(env):
    assert jobs(env) == {"schema": 1, "jobs": []}
    assert not (Path(env["XDG_CACHE_HOME"]) / "ai-media").exists()


def test_legacy_states_redacted_sorted_and_symlinks_ignored(env, tmp_path):
    root = Path(env["XDG_CACHE_HOME"]) / "ai-media" / "jobs"

    def write(kind, job_id, status, minute):
        job = root / kind / job_id
        job.mkdir(parents=True)
        data = {
            "tool": kind,
            "job_id": job_id,
            "status": status,
            "updated_at": f"2026-01-01T12:{minute:02}:00+00:00",
            "meta": {"prompt": "SECRET FORMULA", "output": "/secret/final.png"},
            "stages": [{"reason": "sensitive command line"}],
        }
        (job / "state.json").write_text(json.dumps(data))
        return job

    old = write("3dai", "a" * 12, "running", 10)
    write("editvideo", "b" * 12, "dry_run", 11)
    write("image", "c" * 12, "failed", 12)
    write("image", "d" * 12, "done", 13)
    write("unknown", "e" * 12, "done", 14)
    invalid = write("image", "f" * 12, "done", 15)
    (invalid / "state.json").write_bytes(b"x" * 140000)
    (root / "image" / ("0" * 12)).symlink_to(old, target_is_directory=True)
    fifo = root / "image" / ("1" * 12)
    fifo.mkdir()
    os.mkfifo(fifo / "state.json")

    result = jobs(env, "--limit", "3")
    assert result == {
        "schema": 1,
        "has_more": True,
        "jobs": [
            {"id": "d" * 12, "state": "completed", "kind": "image"},
            {"id": "c" * 12, "state": "failed", "kind": "image"},
            {"id": "b" * 12, "state": "planned", "kind": "editvideo"},
        ],
    }
    assert jobs(env)["jobs"][-1] == {"id": "a" * 12, "state": "unknown", "kind": "3dai"}
    assert "SECRET" in (old / "state.json").read_text()  # summaries never mutate records


@pytest.fixture
def image_command(env, tmp_path):
    runner = tmp_path / "image-fixture"
    runner.write_text(
        f"#!{sys.executable}\n"
        + """
import os
from pathlib import Path
import sys
import time
from PIL import Image
if os.path.exists(os.environ["FINISH_FIXTURE"] + ".fail"):
    raise SystemExit(3)
if os.environ.get("SLOW_FIXTURE"):
    Path(os.environ["FINISH_FIXTURE"] + ".started").touch()
    deadline = time.monotonic() + 8
    while not os.path.exists(os.environ["FINISH_FIXTURE"]) and time.monotonic() < deadline:
        time.sleep(0.02)
Image.new("RGB", (64, 64), "red").save(sys.argv[sys.argv.index("-o")+1])
"""
    )
    runner.chmod(0o700)
    model = tmp_path / "fixture.gguf"
    model.touch()
    gate = tmp_path / "finish"
    env["FINISH_FIXTURE"] = str(gate)
    args = [
        "image",
        "generate",
        "PRIVATE PROMPT",
        "--model",
        str(model),
        "--runner",
        str(runner),
        "--device",
        "CPU",
        "--width",
        "64",
        "--height",
        "64",
        "--output",
        str(tmp_path / "private-output.png"),
    ]
    return args, gate


def test_image_runner_records_success_and_failure(image_command, env):
    args, gate = image_command
    result = json.loads(command(env, *args).stdout)
    report = jobs(env)["jobs"]
    assert report == [{"id": result["job_id"], "state": "completed", "kind": "image"}]
    Path(result["output"]).unlink()
    gate.with_suffix(".fail").touch()
    failed = subprocess.run([*_CLI, *args], env=env, text=True, capture_output=True, timeout=8)
    assert failed.returncode != 0
    report = jobs(env)["jobs"]
    assert [row["state"] for row in report] == ["failed", "completed"]
    state_file = (
        Path(env["XDG_CACHE_HOME"]) / "ai-media" / "jobs" / "image" / report[0]["id"] / "state.json"
    )
    text = state_file.read_text()
    assert "PRIVATE PROMPT" not in text and "private-output.png" not in text


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process identity")
@pytest.mark.parametrize(
    "signum,terminal",
    [
        (signal.SIGTERM, "cancelled"),
        (getattr(signal, "SIGKILL", 9), "interrupted"),
    ],
)
def test_widget_can_distinguish_active_from_stopped_image_owner(
    image_command, env, signum, terminal
):
    args, gate = image_command
    with subprocess.Popen(
        [*_CLI, *args],
        env={**env, "SLOW_FIXTURE": "1"},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as proc:
        try:
            deadline = time.monotonic() + 5
            while not gate.with_suffix(".started").exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            (active,) = jobs(env)["jobs"]
            assert active["state"] == "running"
            proc.send_signal(signum)
            proc.wait(timeout=5)
            assert jobs(env)["jobs"] == [dict(active, state=terminal)]
        finally:
            gate.touch()
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)


def write_cached_job(root, kind, number, *, timestamp="2026-01-01T12:00:00+00:00"):
    job_id = f"{number:012x}"
    job = root / kind / job_id
    job.mkdir(parents=True)
    state = {
        "tool": kind,
        "job_id": job_id,
        "status": "completed",
        "updated_at": timestamp,
        "meta": {"output": "/private/path", "prompt": "private prompt"},
    }
    (job / "state.json").write_text(json.dumps(state))
    return job_id


def test_exact_scan_bound_still_returns_known_newest_first(env):
    from ai_media.shared.job_history import _MAX_ENTRIES_PER_TOOL

    root = Path(env["XDG_CACHE_HOME"]) / "ai-media" / "jobs"
    for n in reversed(range(_MAX_ENTRIES_PER_TOOL)):
        write_cached_job(root, "image", n)
    newest = write_cached_job(root, "3dai", 0, timestamp="2026-01-01T13:00:00+00:00")
    report = jobs(env, "--limit", "50")
    assert report["jobs"][0]["id"] == newest and report["jobs"][0]["kind"] == "3dai"
    assert [row["id"] for row in report["jobs"][1:]] == [
        f"{n:012x}" for n in range(_MAX_ENTRIES_PER_TOOL - 1, _MAX_ENTRIES_PER_TOOL - 50, -1)
    ]
    assert report["has_more"] is True and "scan_limited" not in report
    assert report == jobs(env, "--limit", "50")


def test_oversized_tool_is_omitted_without_claiming_global_absence(env):
    root = Path(env["XDG_CACHE_HOME"]) / "ai-media" / "jobs"
    source = write_cached_job(root, "image", 1048575, timestamp="2026-01-01T13:00:00+00:00")
    # Unrelated filenames also consume the enumeration budget. A formally
    # valid recent job in this bucket must not be sampled as if it were newest.
    for n in range(2048):
        (root / "image" / f"noise{n}").touch()
    assert jobs(env) == {"schema": 1, "jobs": [], "scan_limited": True}

    first = write_cached_job(root, "editvideo", 4, timestamp="2026-01-01T12:00:00+00:00")
    write_cached_job(root, "3dai", 2, timestamp="2026-01-01T11:00:00+00:00")
    expected = {
        "schema": 1,
        "jobs": [{"id": first, "state": "completed", "kind": "editvideo"}],
        "scan_limited": True,
        "has_more": True,
    }
    assert jobs(env, "--limit", "1") == expected
    assert jobs(env, "--limit", "1") == expected

    from ai_media.shared import job_history

    # Enforce the work contract as well as the externally visible result.
    # A capped tool's JSON files must not be touched at all.
    code = """
from ai_media.shared.diagnostics import main
from ai_media.shared import job_history
original = job_history._read
def read(directory, job_id, kind):
    assert kind != "image", "attempted a state read in the oversized tool bucket"
    return original(directory, job_id, kind)
job_history._read = read
main(["jobs", "--limit", "1"])
"""
    probe = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=8,
        check=True,
    )
    assert json.loads(probe.stdout) == expected
    assert len(job_history.list_jobs(50)) == 2
    assert (root / "image" / source / "state.json").is_file()


def test_symlinked_tool_bucket_is_not_followed(env, tmp_path):
    root = Path(env["XDG_CACHE_HOME"]) / "ai-media" / "jobs"
    outside = tmp_path / "excluded"
    write_cached_job(outside, "image", 1)
    root.mkdir(parents=True)
    (root / "image").symlink_to(outside / "image", target_is_directory=True)
    assert jobs(env) == {"schema": 1, "jobs": [], "scan_limited": True}


@pytest.mark.parametrize("invalid", ["0", "51", "999999999999"])
def test_invalid_limits_fail_before_creating_anything(env, invalid):
    proc = subprocess.run(
        [*_CLI, "jobs", "--limit", invalid],
        env=env,
        text=True,
        capture_output=True,
        timeout=8,
    )
    assert proc.returncode == 2 and "jobs limit must be" in proc.stderr
    assert proc.stdout == ""
    assert not (Path(env["XDG_CACHE_HOME"]) / "ai-media").exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process identity and marker")
@pytest.mark.parametrize("opted_in", [False, True])
def test_cancel_cli_does_not_signal_disk_pid(image_command, env, opted_in):
    args, gate = image_command
    if opted_in:
        args.append("--cancellable")
    with subprocess.Popen(
        [*_CLI, *args],
        env={**env, "SLOW_FIXTURE": "1"},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as proc:
        try:
            deadline = time.monotonic() + 5
            while not gate.with_suffix(".started").exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert gate.with_suffix(".started").exists()
            (active,) = jobs(env)["jobs"]
            assert active["state"] == "running"
            assert active.get("cancellable", False) is opted_in
            cache = Path(env["XDG_CACHE_HOME"]) / "ai-media" / "jobs" / "image" / active["id"]
            marker = cache / "cancel.control"
            assert marker.exists() is opted_in

            # Run the real cancel CLI with process-signaling forbidden by an
            # audit hook. Any signal belongs only to the image controller.
            code = """
import sys
from ai_media.shared.diagnostics import main
def audit(event, args):
    if event in {"os.kill", "os.killpg"}:
        raise AssertionError("cancel CLI attempted direct signaling")
sys.addaudithook(audit)
main(["jobs", "cancel", sys.argv[1], "--json"])
"""
            request = subprocess.run(
                [sys.executable, "-c", code, active["id"]],
                env=env,
                capture_output=True,
                text=True,
                timeout=8,
            )
            if not opted_in:
                assert request.returncode == 2 and request.stdout == ""
                assert "no live cancellable image job" in request.stderr
                assert proc.poll() is None and not marker.exists()
                return
            assert request.returncode == 0, request.stderr
            assert json.loads(request.stdout) == {
                "schema": 1,
                "id": active["id"],
                "status": "requested",
            }
            assert proc.wait(timeout=5) == 130
            assert not marker.exists()
            assert not Path(args[args.index("--output") + 1]).exists()
            assert not list(Path(args[args.index("--output") + 1]).parent.glob(".ai-media-image-*"))
            (result,) = jobs(env)["jobs"]
            assert result == {"id": active["id"], "state": "cancelled", "kind": "image"}
        finally:
            gate.touch()
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process identity and marker")
def test_cancel_refuses_stale_and_symlinked_records(env, tmp_path):
    from ai_media.shared.job_history import local_owner

    root = Path(env["XDG_CACHE_HOME"]) / "ai-media" / "jobs"
    live = local_owner()
    assert live is not None
    stale = dict(live, start_ticks=int(live["start_ticks"]) + 1)
    a = write_cached_job(root, "image", 1)
    b = write_cached_job(root, "image", 2)
    sensitive = tmp_path / "untouched"
    sensitive.write_bytes(b"0")
    for job, owner in ((a, live), (b, stale)):
        folder = root / "image" / job
        state = folder / "state.json"
        doc = json.loads(state.read_text())
        state.write_text(json.dumps(dict(doc, status="running", owner=owner)))
        marker = folder / "cancel.control"
        if job == a:
            marker.symlink_to(sensitive)
        else:
            marker.write_bytes(b"0")
            marker.chmod(0o600)
    for job in (a, b, "../../untouched"):
        proc = subprocess.run(
            [*_CLI, "jobs", "cancel", job, "--json"],
            env=env,
            capture_output=True,
            text=True,
            timeout=8,
        )
        assert proc.returncode == 2 and proc.stdout == ""
    assert sensitive.read_bytes() == b"0"
    assert (root / "image" / b / "cancel.control").read_bytes() == b"0"
    assert all("cancellable" not in row for row in jobs(env)["jobs"])


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process identity")
def test_cli_reports_interrupted_job_after_reboot_without_mutating_record(env):
    from ai_media.shared.job_history import local_owner

    owner = local_owner()
    if not owner or "machine_marker" not in owner:
        pytest.skip("requires a local machine marker")
    old_boot = "12345678-1234-1234-1234-123456789abc"
    if owner["boot"] == old_boot:
        old_boot = "abcdef12-1234-1234-1234-123456789abc"
    root = Path(env["XDG_CACHE_HOME"]) / "ai-media" / "jobs"
    job_id = write_cached_job(root, "image", 25)
    path = root / "image" / job_id / "state.json"
    record = json.loads(path.read_bytes())
    record.update(status="running", owner=dict(owner, boot=old_boot))
    original = json.dumps(record).encode()
    path.write_bytes(original)
    assert jobs(env)["jobs"] == [{"id": job_id, "kind": "image", "state": "interrupted"}]
    assert path.read_bytes() == original
