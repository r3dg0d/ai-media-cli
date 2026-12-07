"""editvideo SCAIL wiring tests (no GPU / no weights required)."""

from __future__ import annotations

import pytest

from ai_media.editvideo.backend import GenerateRequest, ScailNotReadyError, build_generate_argv
from ai_media.editvideo.doctor import doctor
from ai_media.editvideo.models import list_models
from ai_media.editvideo.runner import run_edit


def test_models_honest_about_1_3b():
    models = {m["name"]: m for m in list_models()}
    assert models["SCAIL-14B"]["weights_available"] is True
    assert models["SCAIL-1.3B"]["weights_available"] is False


def test_doctor_json_shape(xdg_tmp):
    d = doctor()
    assert d["tool"] == "editvideo"
    assert d["cloud"] is False
    assert "blockers" in d
    assert "ready" in d
    assert "weights" in d


def test_editvideo_preprocess_only(xdg_tmp, tmp_path):
    vid = tmp_path / "c.mp4"
    vid.write_bytes(b"\x00\x00")
    job = run_edit(str(vid), prompt="test")
    assert job.status == "planned"
    assert (job.dir / "probe.json").is_file()


def test_editvideo_blocks_url(xdg_tmp):
    with pytest.raises(RuntimeError):
        run_edit("https://example.com/v.mp4")


def test_scail_1_3b_refused(monkeypatch, tmp_path):
    # Minimal fake repo + weights so we reach the 1.3B guard
    repo = tmp_path / "SCAIL-2"
    repo.mkdir()
    (repo / "generate.py").write_text("# stub\n", encoding="utf-8")
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "Wan2.1_VAE.pth").write_bytes(b"x")
    (ckpt / "model").mkdir()
    (ckpt / "umt5-xxl").mkdir()
    st = tmp_path / "SCAIL-2.safetensors"
    st.write_bytes(b"y" * 10)

    monkeypatch.setenv("AI_MEDIA_SCAIL_REPO", str(repo))
    monkeypatch.setenv("AI_MEDIA_SCAIL_MODELS", str(tmp_path / "models"))
    # point finders via env models dir containing safetensors + fake ckpt discovery
    # find_ckpt_dir searches models_root — put layout there
    models = tmp_path / "models"
    models.mkdir()
    for name in ("Wan2.1_VAE.pth",):
        (models / name).write_bytes(b"x")
    (models / "model").mkdir()
    (models / "umt5-xxl").mkdir()
    (models / "SCAIL-2.safetensors").write_bytes(b"y" * 10)

    img = tmp_path / "a.jpg"
    img.write_bytes(b"img")
    req = GenerateRequest(
        image=img,
        mask_image=img,
        pose=img,
        mask_video=img,
        model="SCAIL-1.3B",
    )
    with pytest.raises(ScailNotReadyError, match="1.3B"):
        build_generate_argv(req)


def test_cli_help():
    from ai_media.editvideo.cli import build_parser

    p = build_parser()
    help_text = p.format_help()
    assert "doctor" in help_text
    assert "smoke" in help_text


@pytest.fixture
def sample_video(tmp_path):
    import shutil
    import subprocess

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        pytest.skip("requires ffmpeg and ffprobe")
    video = tmp_path / "synthetic.mp4"
    subprocess.run(
        [ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=64x64:r=10",
         "-t", "0.3", "-c:v", "mpeg4", str(video)],
        check=True, timeout=20,
    )
    return video


@pytest.mark.parametrize("result", ["missing", "empty", "invalid", "valid", "dry_run",
                                    "preexisting", "symlink", "race", "failed", "interrupted", "no_ffprobe"])
def test_runner_publishes_only_new_decodable_video(xdg_tmp, tmp_path, monkeypatch, sample_video, result):
    import sys

    from ai_media.editvideo import backend
    from ai_media.shared.jobs import Job, jobs_root

    source = tmp_path / "input.bin"
    source.write_bytes(b"fixture")
    output = tmp_path / "requested" / "generated.mp4"
    output.parent.mkdir()
    if result == "preexisting":
        output.write_bytes(sample_video.read_bytes())
    elif result == "symlink":
        output.symlink_to(tmp_path / "dangling.mp4")

    marker = tmp_path / "started"
    script = tmp_path / "generate.py"
    script.write_text("""
import shutil
import sys
from pathlib import Path

stage, target, fixture, marker = map(Path, sys.argv[1:5])
mode = sys.argv[5]
marker.touch()
if mode == "empty":
    stage.touch()
if mode == "invalid":
    stage.write_bytes(b"fake video bytes")
if mode in {"valid", "race", "failed"}:
    shutil.copyfile(fixture, stage)
if mode == "race":
    target.write_bytes(b"concurrent writer")
if mode == "failed":
    sys.exit(42)
""", encoding="utf-8")

    requests = []

    def fake_argv(req):
        requests.append(req)
        return [sys.executable, str(script), str(req.save_file), str(output),
                str(sample_video), str(marker), result]

    monkeypatch.setattr(backend.paths, "scail_repo", lambda: tmp_path)
    monkeypatch.setattr(backend, "build_generate_argv", fake_argv)
    if result in {"dry_run", "no_ffprobe"}:
        monkeypatch.setattr(backend.shutil, "which", lambda name: None)
    if result == "interrupted":
        def stop(argv, *args):
            from pathlib import Path
            Path(argv[2]).write_bytes(b"partial")
            raise KeyboardInterrupt
        monkeypatch.setattr(backend, "_run_process", stop)

    kwargs = dict(image=str(source), mask_image=str(source), pose=str(sample_video),
                  mask_video=str(source), output=str(output), open_video=False,
                  replace=True, dry_run=result == "dry_run")
    failures = {
        "missing": (RuntimeError, "missing or empty"),
        "empty": (RuntimeError, "missing or empty"),
        "invalid": (RuntimeError, "not a decodable video"),
        "preexisting": (FileExistsError, "already exists"),
        "symlink": (FileExistsError, "already exists"),
        "race": (FileExistsError, "refusing to overwrite"),
        "failed": (RuntimeError, "exit 42"),
        "interrupted": (KeyboardInterrupt, None),
        "no_ffprobe": (RuntimeError, "ffprobe is required"),
    }
    if result in failures:
        error, message = failures[result]
        with pytest.raises(error, match=message):
            run_edit(**kwargs)
        states = list(jobs_root("editvideo").glob("*/state.json"))
        assert len(states) == 1
        loaded = Job.load("editvideo", states[0].parent.name)
        expected_status = "cancelled" if result == "interrupted" else "failed"
        assert loaded.status == loaded.stages[-1]["status"] == expected_status
        assert "output" not in loaded.meta
    else:
        job = run_edit(**kwargs)
        assert job.status == ("dry_run" if result == "dry_run" else "completed")
        if result == "valid":
            assert job.meta["output"] == str(output)
            assert (job.dir / output.name).read_bytes() == output.read_bytes() == sample_video.read_bytes()
        else:
            assert "output" not in job.meta

    assert not list(output.parent.glob(".scail-output-*"))
    if result in {"dry_run", "preexisting", "symlink", "no_ffprobe"}:
        assert not marker.exists()
    if result == "preexisting":
        assert output.read_bytes() == sample_video.read_bytes()
    elif result == "symlink":
        assert output.is_symlink()
    elif result == "race":
        assert output.read_bytes() == b"concurrent writer"
    elif result != "valid":
        assert not output.exists()
    if result == "dry_run":
        assert requests[0].save_file == output
    elif requests:
        assert requests[0].save_file.parent.parent == output.parent
        assert requests[0].save_file != output
    assert all(req.replace_flag for req in requests)


def test_validator_rejects_audio_only(tmp_path):
    import shutil
    import subprocess

    from ai_media.editvideo.backend import _validate_video

    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        pytest.skip("requires ffmpeg and ffprobe")
    audio = tmp_path / "audio-only.mp4"
    subprocess.run(
        [ffmpeg, "-v", "error", "-f", "lavfi", "-i", "sine=f=440:d=0.2",
         "-c:a", "aac", str(audio)],
        check=True, timeout=20,
    )
    with pytest.raises(RuntimeError, match="no video frames decoded"):
        _validate_video(audio, ffprobe)
