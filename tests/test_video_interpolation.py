from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from ai_media.editvideo.interpolate import interpolate


@pytest.fixture
def synthetic_clip(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg tools are unavailable")
    source = tmp_path / "source.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-nostdin",
                    "-f", "lavfi", "-i", "testsrc2=size=80x48:rate=12:duration=1",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
                    "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", str(source)], check=True, timeout=10)
    return source


def test_real_video_frame_count_duration_audio_and_do_not_overwrite(tmp_path, synthetic_clip):
    dest = tmp_path / "target.mp4"
    result = interpolate(str(synthetic_clip), str(dest), 24, 15)
    assert result["source_fps"] == "12" and result["output_fps"] == 24
    assert result["output_frames"] == 24 and result["seconds"] == pytest.approx(1)
    assert result["audio"] is True
    subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-xerror", "-nostdin",
                    "-i", str(dest), "-f", "null", "-"], check=True, timeout=10)
    original = dest.read_bytes()
    with pytest.raises(ValueError, match="no existing file"):
        interpolate(str(synthetic_clip), str(dest), 24, 15)
    assert Path(result["output"]).read_bytes() == original
    assert not list(tmp_path.glob(".video-interpolate-*"))


def test_bad_input_never_publishes_a_video(tmp_path):
    dest = tmp_path / "target.mp4"
    with pytest.raises(ValueError, match="local video"):
        interpolate("https://example.invalid/video.mp4", str(dest), 24, 15)
    with pytest.raises(ValueError, match="target FPS"):
        interpolate("clip.mp4", str(dest), 121, 15)
    assert not dest.exists()


def test_dry_run_does_not_read_source(tmp_path, capsys):
    from ai_media.editvideo.cli import main

    dest = tmp_path / "target.mp4"
    with pytest.raises(SystemExit) as result:
        main(["--dry-run", "interpolate", "missing.mp4", "-o", str(dest)])
    assert result.value.code == 0 and '"status": "planned"' in capsys.readouterr().out
    assert not dest.exists()
