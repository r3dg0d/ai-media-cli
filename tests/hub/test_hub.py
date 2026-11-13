"""Hub: capability routing, parameter validation, jobs, cancellation, GPU serialization, catalog refresh."""

import json
import os
import time
from pathlib import Path

import pytest

from ai_media.hub import adapters as A
from ai_media.hub import bench
from ai_media.hub import catalog as C
from ai_media.hub import jobs as J
from ai_media.hub import service as S
from ai_media.hub.config import load_hub_config
from ai_media.hub.errors import InvalidRequest, NotFound, NotRunnable, SecurityError
from ai_media.hub.security import Policy, audit, redact
from ai_media.hub.worker import parse_progress


def _wait(job_id, statuses=J.FINAL, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st = J.brief(J.read_state(job_id))
        if st["status"] in statuses:
            return st
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} stuck in {st['status']}")


# ----------------------------------------------------------------- catalog
def test_seed_catalog_is_valid_and_every_entry_is_sourced_and_routed():
    cat = C.load_catalog()
    assert cat["origin"] == "seed"
    ids = [m["id"] for m in cat["models"]]
    assert len(ids) == len(set(ids))
    for m in cat["models"]:
        assert m["capability"] in (
            "text-to-image",
            "image-to-image",
            "3d",
            "video-edit",
            "music",
            "llm",
        )
        assert m.get("subtasks"), m["id"]
        assert m.get("sources") or m.get("adapter") == "prompt2music", m["id"]
        assert m.get("license", {}).get("name"), m["id"]
        adapter = m.get("adapter")
        if adapter and adapter != "llm":
            assert A.ADAPTERS[adapter].capability == m["capability"], m[
                "id"
            ]  # a model never routes to another capability
        if m.get("availability", "weights") != "weights":
            assert not adapter, f"{m['id']}: no weights, so nothing to run"
    assert {m["capability"] for m in cat["models"]} == {
        "text-to-image",
        "image-to-image",
        "3d",
        "video-edit",
        "music",
        "llm",
    }


def test_image_subtasks_keep_editing_inpainting_and_conditioning_apart():
    by_id = {m["id"]: m for m in C.load_catalog()["models"]}
    assert by_id["flux.1-fill-dev"]["subtasks"] == ["inpainting"]
    assert "inpainting" not in by_id["qwen-image-2.1-edit"]["subtasks"]
    assert by_id["wan2.2-ti2v-5b"]["subtasks"] == ["video-generation"]
    assert "video-generation" not in by_id["scail-2-14b"]["subtasks"]


def test_abliterated_variants_record_base_model_and_do_not_match_the_base_entry(fake_llm):
    by_id = {m["id"]: m for m in C.load_catalog()["models"]}
    for mid in (
        "huihui-qwen3.5-27b-abliterated",
        "huihui-qwen3.6-27b-abliterated",
        "qwen3.8-27b-heretic",
    ):
        assert by_id[mid]["release"]["base_model"].startswith("Qwen/")
    rows = {d["id"]: d for d in S.models(capability="llm")}
    assert rows["qwen3.8-27b"]["llm_refs"] == ["ollama:qwen3.8:27b"]  # not the abliterated tag
    assert rows["qwen3.8-27b"]["installed"] and not rows["qwen3.6-27b"]["installed"]
    assert any(m["kind"] == "weights" for m in rows["qwen3.6-27b"]["missing"])


def test_refresh_updates_metadata_only_and_never_touches_pinned_revisions():
    seen = []

    def fetch(url, timeout):
        seen.append(url)
        if "SCAIL" in url:
            raise OSError("network down")
        return {
            "sha": "a" * 40,
            "lastModified": "2026-11-01T00:00:00Z",
            "gated": False,
            "tags": ["license:apache-2.0"],
            "siblings": [{"rfilename": "model.safetensors", "size": 2 * 1024**3}],
        }

    report = C.refresh(fetch=fetch)
    assert report["updated"] > 0 and report["failed"] >= 1 and report["last_success"]
    assert all(u.startswith("https://huggingface.co/api/models/") for u in seen)
    cat = C.load_catalog()
    assert cat["origin"] == "refreshed"
    by_id = {m["id"]: m for m in cat["models"]}
    q = by_id["qwen-image-2.1"]
    assert q["upstream"]["revision"] == "a" * 40 and q["upstream"]["repo_size_gb"] == 2.0
    assert q["release"]["pinned_revision"] is None  # refresh reports upstream, it does not re-pin
    assert (
        "upstream" not in by_id["scail-2-14b"] and by_id["scail-2-14b"]["name"]
    )  # failed source: entry kept as it was
    assert C.refresh_state()["sources"]["scail-2-14b"]["ok"] is False


def test_refresh_with_every_source_failing_keeps_the_catalog_and_the_last_success(tmp_path):
    C.refresh(fetch=lambda url, timeout: {"sha": "b" * 40, "siblings": []})
    first = C.refresh_state()["last_success"]
    before = C.local_path().read_text()

    def down(url, timeout):
        raise OSError("offline")

    report = C.refresh(fetch=down)
    assert report["updated"] == 0 and report["last_success"] == first
    assert C.local_path().read_text() == before
    assert len(C.load_catalog()["models"]) > 20


def test_corrupt_local_catalog_falls_back_to_the_seed():
    C.local_path().write_text("{ not json")
    assert C.load_catalog()["origin"] == "seed"
    C.local_path().write_text(
        json.dumps({"schema": 1, "models": [{"id": "x", "capability": "smell"}]})
    )
    assert C.load_catalog()["origin"] == "seed"


def test_refresh_refuses_other_hosts():
    with pytest.raises(ValueError):
        C._fetch_json("https://example.com/api/models/x", 1)


def test_fit_labels_measured_estimated_and_unknown():
    model = {"id": "m", "memory": {"gpu_resident_gb": 36, "gpu_offload_gb": 16}}
    hw = {"vram_total_gb": 24.0, "ram_gb": 64}
    assert C.fit(model, hw)["status"] == "gpu-offload" and C.fit(model, hw)["basis"] == "estimated"
    assert C.fit(model, {"vram_total_gb": 48.0})["status"] == "gpu"
    assert C.fit(model, {"vram_total_gb": 8.0})["status"] == "no-fit"
    assert C.fit({"id": "u", "memory": {}}, hw) == {
        "status": "unknown",
        "basis": "unknown",
        "reason": "upstream documents no memory requirement",
    }
    measured = C.fit(model, hw, [{"model": "m", "peak_vram_gb": 21.5, "placement": "gpu-offload"}])
    assert measured["basis"] == "measured" and measured["peak_vram_gb"] == 21.5
    assert C.fit({"id": "a", "availability": "announced"}, hw)["status"] == "n/a"
    assert C.fit(model, {"vram_total_gb": None, "ram_gb": 16})["status"] == "no-fit"


# ----------------------------------------------------------------- adapters
def test_qwen_adapters_never_use_the_bare_names_and_llada_refuses_a_shadowing_wrapper(
    tmp_path, monkeypatch
):
    assert A.ADAPTERS["qwen-text2img"].executables == ("text2img-qwen",)
    assert A.ADAPTERS["qwen-img2img"].executables == ("img2img-qwen",)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    shadow = bindir / "text2img"
    shadow.write_text(
        '#!/usr/bin/env bash\nexec "$HOME/.local/share/ai-media/envs/qwen/bin/text2img" "$@"\n'
    )
    shadow.chmod(0o755)
    monkeypatch.setenv("PATH", str(bindir))
    exe, missing = A.resolve_executable(A.ADAPTERS["llada-text2img"])
    assert exe is None and missing[0]["kind"] == "conflict" and "shadows" in missing[0]["what"]
    real = bindir / "img2img"
    real.write_text("#!/bin/sh\necho 'usage: img2img PROMPT -i IMAGE -o OUT --seed N --steps N'\n")
    real.chmod(0o755)
    exe, missing = A.resolve_executable(A.ADAPTERS["llada-img2img"])
    assert exe == str(real) and not missing
    A.help_text.cache_clear()
    argv = A.build_argv(
        A.ADAPTERS["llada-img2img"],
        exe,
        {"prompt": "x", "image": "/a.png", "seed": 1},
        Path("/o.png"),
    )
    assert argv == [exe, "x", "-i", "/a.png", "-o", "/o.png", "--seed", "1"]


def test_llada_flags_missing_from_help_are_refused(tmp_path, monkeypatch):
    exe = tmp_path / "text2img"
    exe.write_text("#!/bin/sh\necho 'usage: text2img PROMPT -o OUT'\n")
    exe.chmod(0o755)
    A.help_text.cache_clear()
    with pytest.raises(InvalidRequest, match="does not accept: --seed"):
        A.build_argv(
            A.ADAPTERS["llada-text2img"], str(exe), {"prompt": "x", "seed": 3}, Path("/o.png")
        )


def test_argument_lists_for_existing_clis():
    out = Path("/tmp/o.png")
    assert A.build_argv(
        A.ADAPTERS["qwen-text2img"],
        "/b/text2img-qwen",
        {"prompt": "-rf fox", "seed": 7, "steps": 8},
        out,
    ) == [
        "/b/text2img-qwen",
        " -rf fox",
        "-o",
        "/tmp/o.png",
        "--no-preview",
        "-q",
        "--seed",
        "7",
        "--steps",
        "8",
    ]
    ev = A.build_argv(
        A.ADAPTERS["editvideo"],
        "/b/editvideo",
        {"image": "/i.png", "driving_video": "/d.mp4", "replace": True, "offload": True},
        Path("/o.mp4"),
    )
    assert (
        ev[:6] == ["/b/editvideo", "run", "--image", "/i.png", "--pose", "/d.mp4"]
        and "--replace" in ev
        and "--no-open" in ev
    )
    mu = A.build_argv(
        A.ADAPTERS["prompt2music"],
        "/b/prompt2music",
        {"prompt": "lofi", "_model": "ace-step-1.5", "lyrics": "la"},
        Path("/o.wav"),
    )
    assert "--vocals" in mu and "--no-daemon" in mu and mu[mu.index("-m") + 1] == "ace-step-1.5"


@pytest.mark.parametrize(
    "raw,match",
    [
        ({}, "prompt is required"),
        ({"prompt": "x", "steps": 0}, "outside"),
        ({"prompt": "x", "steps": "many"}, "must be int"),
        ({"prompt": "x", "steps": True}, "must be int"),
        ({"prompt": "x", "bogus": 1}, "unknown parameter"),
        ({"prompt": "x", "memory": "huge"}, "must be one of"),
        ({"prompt": "a\x00b"}, "NUL"),
        ({"prompt": "x", "width": 1.5}, "must be int"),
    ],
)
def test_validation_errors_are_specific(raw, match):
    with pytest.raises(InvalidRequest, match=match):
        A.validate(A.ADAPTERS["qwen-text2img"], raw)


def test_validation_applies_defaults_and_checks_files(tmp_path):
    p = A.validate(A.ADAPTERS["prompt2music"], {"prompt": "x"})
    assert p["duration"] == 20 and p["instrumental"] is True
    with pytest.raises(InvalidRequest, match="file not found"):
        A.validate(
            A.ADAPTERS["qwen-img2img"], {"prompt": "x", "image": str(tmp_path / "missing.png")}
        )


def test_missing_report_names_dependency_weights_and_hardware():
    d = S.describe(C.get_model("qwen-image-2.1"), {"gpus": [], "vram_total_gb": None, "ram_gb": 16})
    kinds = {m["kind"] for m in d["missing"]}
    assert {"dependency", "weights", "hardware"} <= kinds and not d["runnable"]
    assert all(m["fix"] for m in d["missing"])
    assert S.describe(C.get_model("wan2.5-plus"), {})["missing"][0]["kind"] == "availability"
    with pytest.raises(NotRunnable) as err:
        J.submit("qwen-image-2.1", {"prompt": "x"})
    assert err.value.details["missing"]
    with pytest.raises(NotRunnable, match="no adapter"):
        J.submit("z-image-turbo", {"prompt": "x"})
    with pytest.raises(NotFound):
        J.submit("nope", {"prompt": "x"})


# ----------------------------------------------------------------- jobs
def test_job_runs_reports_progress_and_records_a_mock_measurement():
    st = J.submit("selftest", {"prompt": "secret prompt", "steps": 5, "delay": 0.05})
    assert st["status"] == "queued" and "prompt" not in json.dumps(st)
    done = _wait(st["job_id"])
    assert done["status"] == "completed" and done["progress"]["pct"] == 100 and done["mock"] is True
    art = J.artifacts(st["job_id"])
    assert Path(art["artifacts"][0]["path"]).is_file() and "prompt" not in art["settings"]
    assert bench.load() == []  # mock runs are kept out of hardware results
    assert bench.load(include_mock=True)[0]["mock"] is True


def test_failed_job_carries_an_actionable_error():
    st = J.submit("selftest", {"prompt": "x", "steps": 1, "fail": True})
    done = _wait(st["job_id"])
    assert (
        done["status"] == "failed"
        and "simulated failure" in done["error"]["message"]
        and done["error"]["hint"]
    )
    with pytest.raises(InvalidRequest, match="failed"):
        J.artifacts(st["job_id"])


def test_cancel_ends_the_process_group_and_frees_the_gpu_lock():
    st = J.submit("selftest", {"prompt": "x", "steps": 200, "delay": 0.2})
    running = _wait(st["job_id"], ("running",))
    meta = J.read_state(st["job_id"])["meta"]
    child, worker = meta["child_pid"], meta["worker_pid"]
    assert running["status"] == "running" and Path(f"/proc/{child}").exists()
    out = J.cancel(st["job_id"])
    assert out["status"] == "cancelled"

    def gone(pid):  # no process, or an exited one not yet reaped
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
        except OSError:
            return True

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not (gone(child) and gone(worker)):
        time.sleep(0.05)
    assert gone(child) and gone(worker)
    assert not Path(meta["output"]).exists()
    from ai_media.music.gpu import GpuLock

    lock = GpuLock()
    assert lock.acquire(timeout=2)  # the next job can take the GPU straight away
    lock.release()
    assert J.cancel(st["job_id"])["status"] == "cancelled"  # idempotent


def test_two_jobs_never_hold_the_gpu_together_and_a_queued_job_can_be_cancelled():
    a = J.submit("selftest", {"prompt": "a", "steps": 12, "delay": 0.1})
    _wait(a["job_id"], ("running",))
    b = J.submit("selftest", {"prompt": "b", "steps": 2, "delay": 0.01})
    c = J.submit("selftest", {"prompt": "c", "steps": 2, "delay": 0.01})
    waiting = _wait(b["job_id"], ("waiting-gpu",))
    assert "holds the GPU" in waiting["queue_reason"]
    _wait(c["job_id"], ("waiting-gpu",))
    assert J.cancel(c["job_id"])["status"] == "cancelled"
    assert _wait(a["job_id"])["status"] == "completed"
    assert _wait(b["job_id"])["status"] == "completed"
    sa, sb = J.read_state(a["job_id"]), J.read_state(b["job_id"])
    assert sb["meta"]["started"] >= sa["updated_at"]  # b started only after a finished
    assert J.read_state(c["job_id"])["status"] == "cancelled"


def test_job_state_survives_the_front_end_and_a_lost_worker_is_reported():
    st = J.submit("selftest", {"prompt": "x", "steps": 3, "delay": 0.02})
    # A different "front end": nothing in memory, only the id.
    assert J.brief(J.read_state(st["job_id"]))["job_id"] == st["job_id"]
    _wait(st["job_id"])
    lost = J.submit("selftest", {"prompt": "x"}, spawn=False)
    state = J.read_state(lost["job_id"], reconcile=False)
    state["status"] = "running"
    state["meta"]["worker_pid"] = 2**22 - 3
    J.write_state(state)
    seen = J.brief(J.read_state(lost["job_id"]))
    assert seen["status"] == "failed" and seen["error"]["code"] == "worker_lost"
    for bad in ("../x", "zzzzzzzzzzzz", "", "abc"):
        with pytest.raises(InvalidRequest):
            J.read_state(bad)


@pytest.mark.parametrize(
    "line,total,expected",
    [
        ("step 3/12", 12, 25.0),
        (" 40%|████      | 8/20 [00:03<00:05]", 20, 40.0),
        ("progress 55%", None, 55.0),
        ("\x1b[32m 7/8\x1b[0m done", None, 87.5),
        ("loaded 12 tensors in 3.2s", None, None),
        ("resolution 1024/0", None, None),
    ],
)
def test_progress_parsing(line, total, expected):
    assert parse_progress(line, total) == expected


# ----------------------------------------------------------------- security
def test_policy_scopes_inputs_and_outputs(tmp_path):
    cfg = load_hub_config()
    cfg.data["allowed_input_dirs"] = [str(tmp_path / "in")]
    cfg.data["allowed_output_dirs"] = [str(tmp_path / "out")]
    cfg.data["output_dir"] = str(tmp_path / "out")
    (tmp_path / "in").mkdir()
    (tmp_path / "out").mkdir()
    ok = tmp_path / "in" / "a.png"
    ok.write_bytes(b"x")
    secret = tmp_path / "secret.txt"
    secret.write_text("k")
    (tmp_path / "in" / "link.png").symlink_to(secret)
    policy = Policy(cfg)
    assert policy.resolve_input(str(ok)) == ok.resolve()
    for bad in (
        str(secret),
        str(tmp_path / "in" / ".." / "secret.txt"),
        str(tmp_path / "in" / "link.png"),
        "/etc/passwd",
    ):
        with pytest.raises(SecurityError):
            policy.resolve_input(bad)
    with pytest.raises(SecurityError, match="URLs"):
        policy.resolve_input("https://example.com/a.png")
    with pytest.raises(SecurityError):
        policy.resolve_output("/etc/cron.d/x")
    assert policy.resolve_output("new.png") == (tmp_path / "out" / "new.png").resolve()
    (tmp_path / "out" / "exists.png").write_bytes(b"x")
    with pytest.raises(InvalidRequest, match="already exists"):
        policy.resolve_output("exists.png")


def test_audit_log_never_contains_prompts_or_message_bodies():
    audit(
        "llm_chat",
        {
            "model": "ollama:x",
            "messages": [{"role": "user", "content": "my private question"}],
            "prompt": "a red fox",
            "seed": 7,
        },
        "ok",
    )
    text = (Path(os.environ["XDG_CACHE_HOME"]) / "ai-media" / "hub" / "audit.jsonl").read_text()
    assert "private question" not in text and "red fox" not in text and '"seed": 7' in text
    assert redact({"lyrics": "la la"})["lyrics"] == "<5 chars>"


# ----------------------------------------------------------------- CLI
def test_cli_run_and_jobs_round_trip(capsys):
    from ai_media.hub.cli import run

    assert run(["run", "selftest", "-p", "prompt=x", "-p", "steps=3", "--wait", "--json"]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["status"] == "completed"
    assert run(["jobs", "artifacts", st["job_id"]]) == 0
    assert json.loads(capsys.readouterr().out)["artifacts"][0]["kind"] == "file"
    assert run(["run", "qwen-image-2.1", "-p", "prompt=x", "--json"]) == 3
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "not_runnable"
    assert run(["catalog", "list", "--capability", "3d", "--json"]) == 0
    assert {d["capability"] for d in json.loads(capsys.readouterr().out)} == {"3d"}
    assert run(["state", "--json"]) == 0
    assert "hardware" in json.loads(capsys.readouterr().out)


def test_umbrella_cli_keeps_doctor_and_music_and_routes_hub_commands(capsys):
    from ai_media.shared.diagnostics import main

    with pytest.raises(SystemExit) as e:
        main(["caps", "--json"])
    assert e.value.code == 0 and "text-to-image" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        main(["doctor", "--json"])
    assert e.value.code == 0 and "hardware" in json.loads(capsys.readouterr().out)
