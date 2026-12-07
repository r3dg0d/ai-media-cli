"""CPU-only Wan wrapper tests with a local AVI-producing test executable."""
from __future__ import annotations

import json
import os
import threading
import time
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ai_media.editvideo.cli import main
from ai_media.editvideo.wan import generate_wan


@pytest.fixture
def inputs(tmp_path):
    files = {}
    for name, suffix in (("diffusion_model", ".gguf"), ("t5xxl", ".gguf"), ("vae", ".safetensors")):
        path = tmp_path / (name + suffix)
        path.write_bytes(b"fixture only; never read by test executable")
        files[name] = str(path)
    return dict(**files, sd_cli=str(tmp_path / "sd-cli"), prompt="a moving red square",
                output=str(tmp_path / "renders" / "wan.mp4"), width=320, height=192, frames=5, steps=2)


@pytest.fixture
def fake_runner(inputs):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("requires FFmpeg with libx264 and ffprobe")
    runner = Path(inputs["sd_cli"])
    runner.write_text(f"#!{sys.executable}\n" + """
import os
import subprocess
import sys
import time
from pathlib import Path

args = sys.argv[1:]
assert args[args.index("-M") + 1] == "vid_gen"
assert all(Path(args[args.index(flag) + 1]).is_file()
           for flag in ["--diffusion-model", "--t5xxl", "--vae"])
native = Path(args[args.index("-o") + 1])
assert native.suffix == ".avi" and native.parent.name.startswith(".wan-video-")
if "-i" in args:
    from PIL import Image
    reference = Path(args[args.index("-i") + 1])
    assert reference.parent == native.parent and reference.name == "reference.png"
    with Image.open(reference) as image:
        assert image.mode == "RGB" and image.getpixel((0, 0)) == (255, 255, 255)
        assert "private" not in image.info
mode = os.getenv("WAN_FIXTURE", "good")
if mode == "error":
    print("simulated model load failure")
    sys.exit(17)
if mode == "corrupt":
    native.write_bytes(b"invalid AVI")
    sys.exit(0)
if mode == "timeout":
    native.write_bytes(b"partial AVI")
    time.sleep(30)
if mode == "race":
    Path(os.environ["WAN_TARGET"]).write_bytes(b"competitor")
w, h, fps, frames = (args[args.index(flag) + 1] for flag in ("-W", "-H", "--fps", "--video-frames"))
if mode == "short":
    frames = str(int(frames) - 1)
subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s={w}x{h}:r={fps}",
                "-frames:v", frames, "-c:v", "mjpeg", "-threads", "1", str(native)], check=True)
""", encoding="utf-8")
    runner.chmod(0o700)
    return runner


def test_native_avi_is_transcoded_and_decoded(inputs, fake_runner):
    result = generate_wan(**inputs)
    assert result["status"] == "completed"
    assert result["frames"] == 5 and result["fps"] == 8 and result["codec"] == "h264"
    assert result["width"] == 320 and result["height"] == 192
    assert result["duration_seconds"] == 0.625 and not result["audio"]
    assert Path(inputs["output"]).read_bytes()[4:8] == b"ftyp"
    assert not list(Path(inputs["output"]).parent.glob(".wan-video-*"))


@pytest.mark.parametrize("mode,error,message", [
    ("error", RuntimeError, "simulated model load failure"),
    ("corrupt", RuntimeError, "AVI to MP4 conversion failed"),
    ("short", RuntimeError, "unexpected format, dimensions, frame count"),
    ("timeout", subprocess.TimeoutExpired, None),
    ("race", FileExistsError, "refusing to overwrite"),
])
def test_unverified_output_is_not_published(inputs, fake_runner, monkeypatch, mode, error, message):
    monkeypatch.setenv("WAN_FIXTURE", mode)
    monkeypatch.setenv("WAN_TARGET", inputs["output"])
    with pytest.raises(error, match=message):
        generate_wan(**inputs, timeout=1 if mode == "timeout" else 15)
    target = Path(inputs["output"])
    if mode == "race":
        assert target.read_bytes() == b"competitor"
    else:
        assert not target.exists()
    assert not list(target.parent.glob(".wan-video-*"))


@pytest.mark.parametrize("updates,message", [
    ({"width": 322}, "dimensions"),
    ({"frames": 6}, "5–81 frames"),
    ({"fps": 120}, "4–24 FPS"),
    ({"steps": 0}, "1–40 steps"),
    ({"vae": "https://example.invalid/vae.safetensors"}, "local path"),
    ({"output": "render.avi"}, "MP4 path"),
])
def test_bad_requests_are_refused_before_launch(inputs, updates, message):
    with pytest.raises(ValueError, match=message):
        generate_wan(**(inputs | updates), dry_run=True)


def test_existing_dangling_symlink_not_overwritten(inputs, fake_runner):
    target = Path(inputs["output"])
    target.parent.mkdir()
    target.symlink_to(target.with_name("absent.mp4"))
    with pytest.raises(FileExistsError, match="already exists"):
        generate_wan(**inputs)
    assert target.is_symlink() and not target.exists()


def test_cli_dry_run_does_not_need_runner_or_models(inputs, capsys):
    for role in ("diffusion_model", "t5xxl", "vae"):
        Path(inputs[role]).unlink()
    args = ["generate-wan", "--dry-run", "--frames", "5", "--steps", "2"]
    for key in ("sd_cli", "diffusion_model", "t5xxl", "vae", "prompt", "output"):
        args += ["--" + key.replace("_", "-"), inputs[key]]
    with pytest.raises(SystemExit) as raised:
        main(args)
    assert raised.value.code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "planned"
    assert result["argv"][-2:] == ["-o", "<staging>/native.avi"]
    assert "vid_gen" in result["argv"]
    assert not Path(inputs["output"]).parent.exists()


def test_default_wan_profile_uses_validated_larger_resolution(inputs):
    defaults = {key: value for key, value in inputs.items()
                if key not in {"width", "height", "frames", "steps"}}
    result = generate_wan(**defaults, dry_run=True)
    assert (result["width"], result["height"], result["frames"]) == (832, 480, 33)
    argv = result["argv"]
    assert argv[argv.index("--steps") + 1] == "28"


def test_image_conditioning_stages_normalized_reference(inputs, fake_runner, tmp_path):
    from PIL import Image, PngImagePlugin

    path = tmp_path / "original.png"
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("private", "should not reach runner")
    Image.new("RGBA", (inputs["width"], inputs["height"]), (0, 0, 0, 0)).save(path, pnginfo=metadata)
    result = generate_wan(**inputs, image=str(path))
    assert result["status"] == "completed"
    assert result["conditioning"] == "image"
    assert not list(Path(inputs["output"]).parent.glob(".wan-video-*"))
    with Image.open(path) as original:
        assert original.info["private"] == "should not reach runner"


@pytest.mark.parametrize("case,message", [
    ("url", "local path"), ("suffix", "must be PNG"), ("malformed", "could not decode"),
    ("dimensions", "must match output dimensions"), ("animated", "exactly one still frame"),
    ("empty", "between 1 byte and 32 MiB"),
])
def test_image_preflight_rejects_bad_sources_even_in_dry_run(inputs, tmp_path, case, message):
    from PIL import Image

    path = tmp_path / "source.png"
    image = Image.new("RGB", (inputs["width"], inputs["height"]), "red")
    if case == "url":
        path = "https://example.invalid/reference.png"
    elif case == "suffix":
        path = path.with_suffix(".tiff")
        image.save(path)
    elif case == "malformed":
        path.write_bytes(b"fake PNG")
    elif case == "dimensions":
        Image.new("RGB", (inputs["height"], inputs["width"]), "blue").save(path)
    elif case == "animated":
        image.save(path, save_all=True, append_images=[Image.new("RGB", image.size, "blue")])
    else:
        path.touch()
    with pytest.raises(ValueError, match=message):
        generate_wan(**inputs, image=str(path), dry_run=True)


def test_image_dry_run_only_plans_private_path(inputs, tmp_path):
    from PIL import Image

    path = tmp_path / "source.jpg"
    Image.new("RGB", (inputs["width"], inputs["height"]), "red").save(path)
    result = generate_wan(**inputs, image=str(path), dry_run=True)
    assert result["status"] == "planned"
    assert result["conditioning"] == "image"
    assert result["argv"][-4:] == ["-i", "<staging>/reference.png", "-o", "<staging>/native.avi"]
    assert not Path(inputs["output"]).parent.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only private Wan cancellation")
def test_cancel_wan_verifier_reaps_child_and_drops_output(inputs, fake_runner, xdg_tmp,
                                                         tmp_path, monkeypatch):
    from ai_media.shared.cancellation import request_cancellation
    from ai_media.shared.job_history import list_jobs

    fake_probe = tmp_path / "fixture-probe"
    active = tmp_path / "probe-ready"
    fake_probe.write_text(f"#!{sys.executable}\n" + f"""
from pathlib import Path
import os,time
Path({str(active)!r}).write_text(str(os.getpid()))
time.sleep(25)
""")
    fake_probe.chmod(0o700)
    locate = shutil.which
    monkeypatch.setattr(shutil, "which", lambda name: str(fake_probe) if name == "ffprobe"
                        else locate(name))
    request_error = []

    def cancel():
        try:
            deadline = time.monotonic() + 5
            while not active.exists() and time.monotonic() < deadline:
                time.sleep(.01)
            assert active.exists()
            jobs = list_jobs(5)
            (row,) = jobs
            assert row["kind"] == "wan" and row["cancellable"]
            with pytest.raises(ValueError, match="no live cancellable image"):
                request_cancellation(row["id"])
            request_cancellation(row["id"], kind="wan")
        except BaseException as exc:
            request_error.append(exc)

    args = ["generate-wan", "--cancellable"]
    for key, value in inputs.items():
        args += ["--" + key.replace("_", "-"), str(value)]
    watcher = threading.Thread(target=cancel, daemon=True)
    watcher.start()
    with pytest.raises(SystemExit) as raised:
        main(args)
    watcher.join(timeout=6)
    assert not request_error
    assert raised.value.code == 130
    assert not Path(f"/proc/{active.read_text()}").exists()
    target = Path(inputs["output"])
    assert not target.exists() and not list(target.parent.glob(".wan-video-*"))
    (row,) = list_jobs(5)
    assert row["kind"] == "wan" and row["state"] == "cancelled" and "cancellable" not in row


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only private Wan cancellation")
def test_wan_status_before_link_is_no_longer_cancellable(inputs, fake_runner, xdg_tmp, monkeypatch):
    from ai_media.shared.cancellation import request_cancellation
    from ai_media.shared.job_history import list_jobs

    target = Path(inputs["output"])
    recorded = []
    link = os.link

    def inspect_link(source, dest, *args, **kwargs):
        if dest == target:
            (row,) = list_jobs(5)
            assert row["state"] == "running" and "cancellable" not in row
            with pytest.raises(ValueError, match="no live cancellable wan"):
                request_cancellation(row["id"], kind="wan")
            recorded.append(row["id"])
        return link(source, dest, *args, **kwargs)

    monkeypatch.setattr(os, "link", inspect_link)
    opts = ["generate-wan", "--cancellable"]
    for key, value in inputs.items():
        opts += ["--" + key.replace("_", "-"), str(value)]
    with pytest.raises(SystemExit) as raised:
        main(opts)
    assert raised.value.code == 0 and target.is_file()
    assert list_jobs(5) == [{"id": recorded[0], "state": "completed", "kind": "wan"}]


def test_wan_cancellable_dry_run_never_creates_job(inputs, xdg_tmp):
    from ai_media.shared.job_history import list_jobs

    opts = ["generate-wan", "--cancellable", "--dry-run"]
    for key, value in inputs.items():
        opts += ["--" + key.replace("_", "-"), str(value)]
    with pytest.raises(SystemExit) as raised:
        main(opts)
    assert raised.value.code == 0 and not list_jobs()
