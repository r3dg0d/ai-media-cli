from ai_media.shared.jobs import Job
from ai_media.shared.signals import (
    is_shutdown_requested,
    on_shutdown,
    request_shutdown,
    reset_for_tests,
)


def test_shutdown_callback():
    reset_for_tests()
    called = []
    on_shutdown(lambda: called.append(1))
    request_shutdown()
    assert is_shutdown_requested()
    assert called == [1]
    reset_for_tests()


def test_job_roundtrip(xdg_tmp):
    job = Job.create("testtool", foo="bar")
    assert job.state_path().is_file()
    job.add_stage("a", "done")
    loaded = Job.load("testtool", job.job_id)
    assert loaded.meta["foo"] == "bar"
    assert loaded.stages[-1]["name"] == "a"


def test_shutdown_callbacks_are_once_only_even_after_callback_failure():
    reset_for_tests()
    called = []

    def failing():
        called.append("failing")
        raise RuntimeError("fixture callback failure")

    on_shutdown(failing)
    on_shutdown(lambda: called.append("next"))
    try:
        request_shutdown()
        request_shutdown()
        assert called == ["failing", "next"]
    finally:
        reset_for_tests()


def test_failed_job_state_replacement_preserves_last_readable_status(xdg_tmp, monkeypatch):
    import json

    import pytest

    from ai_media.shared import jobs

    job = jobs.Job.create("3dai")
    state = job.state_path()
    assert json.loads(state.read_text())["status"] == "created"
    job.status = "running"

    def failed_replace(pending, destination):
        assert destination == state
        assert json.loads(pending.read_text())["status"] == "running"
        raise OSError("fixture atomic rename failure")

    monkeypatch.setattr(jobs.os, "replace", failed_replace)
    with pytest.raises(OSError, match="atomic rename"):
        job.save()
    assert jobs.Job.load("3dai", job.job_id).status == "created"
    assert not list(job.dir.glob(".state-*"))


def test_job_status_cannot_read_through_an_untrusted_id_or_symlink(xdg_tmp, tmp_path):
    import json

    import pytest

    from ai_media.shared.jobs import Job, jobs_root

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "state.json").write_text(json.dumps({"tool": "3dai", "job_id": "f" * 12}))
    job_root = jobs_root("3dai")
    (job_root / ("f" * 12)).symlink_to(outside, target_is_directory=True)
    for name in (str(outside), "../outside", "f" * 12):
        with pytest.raises(FileNotFoundError):
            Job.load("3dai", name)
