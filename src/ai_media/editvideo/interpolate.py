"""Local motion-compensated video interpolation using FFmpeg, not a model."""
from __future__ import annotations

import json
import math
import os
import shutil
import signal
import subprocess
import tempfile
import time
from fractions import Fraction
from pathlib import Path


def _probe(probe: str, path: Path) -> tuple[dict, float, Fraction]:
    result = subprocess.run(
        [probe, "-v", "error", "-protocol_whitelist", "file,pipe", "-show_entries",
         "stream=codec_type,width,height,avg_frame_rate,duration,nb_frames:stream_side_data=rotation:format=duration",
         "-of", "json", str(path)], capture_output=True, text=True, timeout=20, check=False,
    )
    try:
        if result.returncode:
            raise ValueError(result.stderr.strip() or "ffprobe failed")
        data = json.loads(result.stdout)
        stream = next(s for s in data["streams"] if s["codec_type"] == "video")
        seconds = float(stream.get("duration") or data["format"]["duration"])
        fps = Fraction(stream["avg_frame_rate"])
        if not math.isfinite(seconds) or seconds <= 0 or fps <= 0:
            raise ValueError("invalid video timing")
        return data, seconds, fps
    except (ValueError, TypeError, KeyError, StopIteration, ZeroDivisionError) as exc:
        raise RuntimeError(f"could not verify video timing: {exc}") from exc


def interpolate(source_name: str, output_name: str, fps: int, timeout: int) -> dict:
    if not 12 <= fps <= 120 or not 1 <= timeout <= 3600:
        raise ValueError("target FPS must be 12–120 and timeout must be 1–3600 seconds")
    if "://" in source_name:
        raise ValueError("input must be a local video file")
    source = Path(source_name).expanduser().resolve()
    requested = Path(output_name).expanduser().absolute()
    target = requested.parent.resolve() / requested.name
    if not source.is_file() or source.suffix.lower() not in {".mp4", ".mkv", ".mov", ".webm"}:
        raise ValueError("input must be an existing local MP4, MKV, MOV, or WebM file")
    if target.suffix.lower() != ".mp4" or os.path.lexists(target):
        raise ValueError("output must be a new MP4 path; no existing file is overwritten")
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("local FFmpeg and ffprobe are required")
    metadata, duration, source_fps = _probe(ffprobe, source)
    stream = next(v for v in metadata["streams"] if v["codec_type"] == "video")
    width, height = stream.get("width", 0), stream.get("height", 0)
    if any(side.get("rotation", 0) for side in stream.get("side_data_list", [])):
        raise ValueError("normalize the input's rotation before interpolation")
    if not (32 <= width <= 3840 and 32 <= height <= 2160 and width % 2 == height % 2 == 0):
        raise ValueError("video must have even dimensions between 32×32 and 3840×2160")
    if duration * source_fps < 4 or duration > 300 or fps <= source_fps:
        raise ValueError("provide 4 or more frames, at most 300 seconds, and increase the FPS")
    target.parent.mkdir(parents=True, exist_ok=True)
    begin = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=".video-interpolate-", dir=target.parent) as directory:
        pending = Path(directory) / "render.mp4"
        log = Path(directory) / "ffmpeg.log"
        # Tail padding gives minterpolate future frames at the end. Trim back
        # to the probed video duration, independent of audio stream length.
        pad = max(0.25, 4 / float(source_fps))
        vf = (
            f"setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration={pad:.6f},"
            f"minterpolate=fps={fps}:mi_mode=mci:scd=fdiff,setpts=PTS-STARTPTS"
        )
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
               "-protocol_whitelist", "file,pipe", "-noautorotate", "-i", str(source),
               "-map", "0:v:0", "-map", "0:a:0?", "-vf", vf, "-t", f"{duration:.8f}",
               "-map_metadata", "-1", "-map_chapters", "-1",
               "-c:v", "libx264", "-threads", "4", "-pix_fmt", "yuv420p", "-crf", "18",
               "-c:a", "aac", "-movflags", "+faststart", "-n", str(pending)]
        with log.open("wb") as sink:
            with subprocess.Popen(cmd, stdout=sink, stderr=subprocess.STDOUT,
                                  start_new_session=True) as process:
                try:
                    status = process.wait(timeout=timeout)
                except (KeyboardInterrupt, subprocess.TimeoutExpired):
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                    raise
        if status:
            with log.open("rb") as report:
                report.seek(max(0, report.seek(0, 2) - 4096))
                message = report.read().decode("utf-8", "replace").strip()
            raise RuntimeError(f"FFmpeg interpolation failed ({status}): {message}")
        out, out_seconds, out_fps = _probe(ffprobe, pending)
        video = next(v for v in out["streams"] if v["codec_type"] == "video")
        nframes = int(video.get("nb_frames", 0))
        if out_fps != fps or nframes < 4 or abs(out_seconds - duration) > 2 / fps:
            raise RuntimeError("rendered video did not match the requested FPS and duration")
        if (video.get("width"), video.get("height")) != (width, height):
            raise RuntimeError("rendered video dimensions changed unexpectedly")
        source_audio = any(v["codec_type"] == "audio" for v in metadata["streams"])
        if source_audio != any(v["codec_type"] == "audio" for v in out["streams"]):
            raise RuntimeError("rendered video did not preserve audio presence")
        try:
            os.link(pending, target)
        except FileExistsError as exc:
            raise RuntimeError(f"refusing to overwrite {target}") from exc
    return {"output": str(target), "method": "ffmpeg-minterpolate-mci", "source_fps": str(source_fps),
            "output_fps": fps, "output_frames": nframes, "seconds": out_seconds,
            "audio": source_audio, "elapsed_seconds": round(time.monotonic() - begin, 3)}
