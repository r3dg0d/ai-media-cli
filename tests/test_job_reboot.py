import pytest

from ai_media.shared import job_history


@pytest.mark.parametrize(("boot", "namespace", "marker", "expected"), [
    ("12345678-1234-1234-1234-123456789abc", "old", "local", "interrupted"),
    ("12345678-1234-1234-1234-123456789abc", "old", "other", "unknown"),
    ("12345678-1234-1234-1234-123456789abc", "old", None, "unknown"),
    ("current", "different", "local", "unknown"),
    ("malformed", "old", "local", "unknown"),
])
def test_history_distinguishes_a_previous_local_boot(monkeypatch, boot, namespace, marker, expected):
    monkeypatch.setattr(job_history.sys, "platform", "linux")
    monkeypatch.setattr(job_history, "_scope", lambda: ("current", "old"))
    monkeypatch.setattr(job_history, "_machine_marker", lambda: "local")

    def unexpected(pid):
        pytest.fail(f"probed PID {pid} from another boot or namespace")

    monkeypatch.setattr(job_history, "_process", unexpected)
    owner = {"pid": 12, "start_ticks": 10, "boot": boot, "namespace": namespace, "machine_marker": marker}
    assert job_history._state({"status": "running", "owner": owner}) == expected
