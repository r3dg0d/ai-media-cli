"""Offline, one-track soundtrack editing without replacing or re-encoding video."""

from __future__ import annotations

import hashlib
import json
import math
import os
import selectors
import shutil
import stat
import subprocess
import tempfile
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

INPUT_TOLERANCE = 0.020
OUTPUT_TOLERANCE = 0.050
MAX_PAD_SECONDS = 30
MAX_TRIM_SECONDS = 30
MAX_VIDEO_PACKETS = 100_000
MAX_TIMELINE_BYTES = 8 * 1024 * 1024


def _source(name: str, suffix: str) -> Path:
    if "://" in name:
        raise ValueError("input must be a local file, not a URL")
    path = Path(name).expanduser().absolute()
    info = path.lstat()
    if path.suffix.lower() != suffix or not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
        raise ValueError(f"input must be an existing, nonempty local {suffix} regular file")
    return path


def _duration(stream: dict) -> float:
    seconds = float(stream.get("duration", "nan"))
    start = float(stream.get("start_time", 0))
    if not math.isfinite(seconds) or not 0 < seconds <= 300:
        raise ValueError("tracks must report a duration between 0 and 300 seconds")
    if not math.isfinite(start) or abs(start) > 0.001:
        raise ValueError("tracks must start at zero; offsets and edits are not applied")
    return seconds


def _exact_duration(stream: dict, mode: str = "pad") -> Fraction:
    ticks, base = stream.get("duration_ts"), stream.get("time_base")
    if type(ticks) is not int or not isinstance(base, str):
        raise ValueError(f"{mode} mode requires exact input track durations")
    try:
        duration = ticks * Fraction(base)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"{mode} mode requires exact input track durations") from exc
    if not 0 < duration <= 300:
        raise ValueError(f"{mode} mode requires exact track durations within five minutes")
    return duration


def _padding(video: dict, audio: dict, sample_rate: int) -> tuple[int, float]:
    video_length, audio_length = _exact_duration(video), _exact_duration(audio)
    samples = audio_length * sample_rate
    if samples.denominator != 1:
        raise ValueError("pad mode requires a WAV duration in whole samples")
    if audio_length > video_length:
        raise ValueError("pad mode cannot use a soundtrack longer than the video; no trimming")
    # Round up by at most one sample. Rounding down would leave the audio short.
    target_samples = math.ceil(video_length * sample_rate)
    count = target_samples - int(samples)
    if count > MAX_PAD_SECONDS * sample_rate:
        raise ValueError(f"pad mode can append at most {MAX_PAD_SECONDS} seconds of silence")
    return count, target_samples / sample_rate


def _trimming(video: dict, audio: dict, sample_rate: int) -> tuple[int, int]:
    video_length, audio_length = _exact_duration(video, "trim"), _exact_duration(audio, "trim")
    samples = audio_length * sample_rate
    if samples.denominator != 1:
        raise ValueError("trim mode requires a WAV duration in whole samples")
    if audio_length < video_length:
        raise ValueError("trim mode cannot use a soundtrack shorter than the video; no padding")
    # Keep only samples that fit on the video ruler. Do not extend audio
    # past the video when the endpoint lands between two PCM samples.
    keep = math.floor(video_length * sample_rate)
    drop = int(samples) - keep
    if keep < 1 or drop > MAX_TRIM_SECONDS * sample_rate:
        raise ValueError(f"trim mode can remove at most {MAX_TRIM_SECONDS} seconds")
    return drop, keep


def _run(argv: list[str], deadline: float) -> str:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise subprocess.TimeoutExpired(argv[0], 0)
    result = subprocess.run(
        argv, capture_output=True, text=True, errors="replace", timeout=remaining, check=False
    )
    if result.returncode or result.stderr.strip():
        raise RuntimeError(
            result.stderr.strip()[-1200:] or f"{Path(argv[0]).name} exited {result.returncode}"
        )
    return result.stdout


def _demux(demuxer: str) -> list[str]:
    arguments = ["-protocol_whitelist", "file", "-f", demuxer]
    if demuxer == "mov":
        # Reject external media references and aliases even on FFmpeg builds
        # whose demuxer settings differ from the standard defaults.
        arguments += ["-enable_drefs", "0", "-use_absolute_path", "0"]
    return arguments


def _probe(ffprobe: str, path: Path, demuxer: str, deadline: float) -> dict:
    return json.loads(
        _run(
            [
                ffprobe,
                "-v",
                "error",
                *_demux(demuxer),
                "-show_entries",
                "format_tags=major_brand:stream=codec_type,codec_name,"
                "start_time,duration,duration_ts,time_base,width,height,sample_rate,channels",
                "-of",
                "json",
                str(path),
            ],
            deadline,
        )
    )


def _mp4(data: dict, *, with_audio: bool, replacing: bool = False) -> tuple[dict, dict | None]:
    brand = data.get("format", {}).get("tags", {}).get("major_brand", "").strip()
    if not brand or brand == "qt":
        raise ValueError("video input must be a finalized MP4, not a MOV or unindexed capture")
    streams = data.get("streams", [])
    if not with_audio and any(stream.get("codec_type") == "audio" for stream in streams):
        raise ValueError(
            "video already contains audio; use --replace-audio for a single AAC soundtrack"
        )
    videos = [s for s in streams if s.get("codec_type") == "video"]
    audios = [s for s in streams if s.get("codec_type") == "audio"]
    if (
        len(videos) != 1
        or len(streams) != (2 if with_audio else 1)
        or videos[0].get("codec_name") != "h264"
    ):
        raise ValueError(
            "replacement requires exactly one H.264 video and one AAC soundtrack, no extra streams"
            if replacing
            else "expected exactly one H.264 video track and no extra streams"
        )
    if not (2 <= videos[0].get("width", 0) <= 3840 and 2 <= videos[0].get("height", 0) <= 2160):
        raise ValueError("video dimensions exceed the supported 3840×2160 envelope")
    if with_audio and (len(audios) != 1 or audios[0].get("codec_name") != "aac"):
        raise ValueError(
            "replacement requires exactly one source AAC soundtrack"
            if replacing
            else "expected one AAC soundtrack after mux"
        )
    return videos[0], audios[0] if with_audio else None


def _video_packet_hash(ffmpeg: str, path: Path, deadline: float) -> str:
    result = _run(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            *_demux("mov"),
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            "-f",
            "hash",
            "-hash",
            "sha256",
            "-",
        ],
        deadline,
    ).strip()
    prefix = "SHA256="
    if not result.startswith(prefix):
        raise RuntimeError("could not verify encoded video packet hash")
    checksum = result[len(prefix) :]
    if len(checksum) != hashlib.sha256().digest_size * 2 or any(
        c not in "0123456789abcdef" for c in checksum
    ):
        raise RuntimeError("could not verify encoded video packet hash")
    return checksum


def _read_bounded_probe(argv: list[str], deadline: float) -> str:
    """Read bounded ffprobe output without trusting the input's reported duration."""
    with subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as process, selectors.DefaultSelector() as selector:
        assert process.stdout and process.stderr
        selector.register(process.stdout, selectors.EVENT_READ)
        selector.register(process.stderr, selectors.EVENT_READ)
        payload = bytearray()
        try:
            while selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not (events := selector.select(remaining)):
                    raise subprocess.TimeoutExpired(argv[0], 0)
                for key, _ in events:
                    chunk = os.read(key.fd, 65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    if key.fileobj is process.stderr:
                        raise RuntimeError("could not read the H.264 packet timeline")
                    if len(payload) + len(chunk) > MAX_TIMELINE_BYTES:
                        raise RuntimeError("H.264 packet timeline exceeds the validation limit")
                    payload.extend(chunk)
            if process.wait(timeout=max(0, deadline - time.monotonic())):
                raise RuntimeError("could not read the H.264 packet timeline")
        finally:
            if process.poll() is None:
                process.kill()
        return payload.decode("ascii")


def _video_timeline(ffprobe: str, path: Path, stream: dict, deadline: float) -> tuple[int, str]:
    try:
        time_base = Fraction(stream["time_base"])
        if time_base <= 0:
            raise ValueError
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise RuntimeError("H.264 video must report an exact positive time base") from exc

    payload = _read_bounded_probe(
        [
            ffprobe,
            "-v",
            "error",
            *_demux("mov"),
            "-select_streams",
            "v:0",
            "-show_packets",
            "-show_entries",
            "packet=pts,dts,duration",
            "-of",
            "compact=p=0:nk=0",
            str(path),
        ],
        deadline,
    )
    digest = hashlib.sha256()
    count = 0
    for line in payload.splitlines():
        if not line:
            continue
        count += 1
        if count > MAX_VIDEO_PACKETS:
            raise RuntimeError("H.264 packet timeline exceeds the validation limit")
        try:
            ticks = dict(part.split("=", 1) for part in line.split("|"))
            pts, dts, duration = (int(ticks[key]) for key in ("pts", "dts", "duration"))
            if duration <= 0:
                raise ValueError
        except (KeyError, ValueError) as exc:
            raise RuntimeError("H.264 packet timeline is missing exact timestamps or durations") from exc
        stamp = ",".join(str(value * time_base) for value in (pts, dts, duration))
        digest.update((stamp + "\n").encode("ascii"))
    if not count:
        raise RuntimeError("H.264 packet timeline is empty")
    return count, digest.hexdigest()



def attach_soundtrack(
    video_name: str,
    audio_name: str,
    output_name: str,
    *,
    timeout: int = 90,
    dry_run: bool = False,
    audio_fit: str = "strict",
    replace_audio: bool = False,
) -> dict[str, Any]:
    if audio_fit not in {"strict", "pad", "trim"}:
        raise ValueError("audio fit must be strict, pad or trim")
    if not 1 <= timeout <= 360:
        raise ValueError("soundtrack timeout must be between 1 and 360 seconds")
    if "://" in output_name:
        raise ValueError("output must be a local path")
    video, wav = _source(video_name, ".mp4"), _source(audio_name, ".wav")
    output = Path(output_name).expanduser().absolute()
    if output.suffix.lower() != ".mp4" or os.path.lexists(output):
        raise ValueError("choose a new .mp4 path; existing files are never overwritten")
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffprobe or (not ffmpeg and not dry_run):
        raise RuntimeError("local FFmpeg and ffprobe are required")
    deadline = time.monotonic() + timeout

    try:
        picture, _ = _mp4(
            _probe(ffprobe, video, "mov", deadline),
            with_audio=replace_audio,
            replacing=replace_audio,
        )
    except RuntimeError as exc:
        raise RuntimeError(f"could not read an indexed MP4: {exc}") from exc
    tracks = _probe(ffprobe, wav, "wav", deadline).get("streams", [])
    if (
        len(tracks) != 1
        or tracks[0].get("codec_type") != "audio"
        or tracks[0].get("codec_name") not in {"pcm_s16le", "pcm_s24le"}
        or tracks[0].get("sample_rate") not in {"44100", "48000"}
        or tracks[0].get("channels") not in {1, 2}
    ):
        raise ValueError("soundtrack must be one PCM16 or PCM24 WAV, mono/stereo at 44.1 or 48 kHz")
    video_s, audio_s = _duration(picture), _duration(tracks[0])
    pad = trim = 0
    audio_filter: list[str] = []
    planned_audio_s = audio_s
    rate = int(tracks[0]["sample_rate"])
    timing = "zero start, durations within 20 ms, no trim or retime"
    if audio_fit == "pad":
        pad, planned_audio_s = _padding(picture, tracks[0], rate)
        if pad:
            audio_filter = ["-af", f"apad=pad_len={pad}"]
        timing = "zero start, append sample-bounded tail silence only, no trim or retime"
    elif audio_fit == "trim":
        trim, keep = _trimming(picture, tracks[0], rate)
        planned_audio_s = keep / rate
        if trim:
            audio_filter = ["-af", f"atrim=end_sample={keep}"]
        timing = "zero start, remove trailing PCM samples only, no padding or retime"
    elif abs(audio_s - video_s) > INPUT_TOLERANCE + 1e-9:
        raise ValueError(
            "soundtrack and video durations differ by more than 20 ms "
            f"({audio_s:.3f} vs {video_s:.3f} s); "
            "prepare matching tracks explicitly, no trimming is performed"
        )
    result = {
        "method": "local-aac-soundtrack",
        "output": str(output),
        "video_seconds": video_s,
        "input_audio_seconds": audio_s,
        "audio_fit": audio_fit,
        "source_audio_policy": "replace" if replace_audio else "refuse-existing",
        "padded_audio_samples": pad,
        "planned_audio_seconds": planned_audio_s,
        "trimmed_audio_samples": trim,
        "timing": timing,
    }
    if dry_run:
        return {**result, "status": "planned"}
    assert ffmpeg
    timeline = _video_timeline(ffprobe, video, picture, deadline)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".soundtrack-", dir=output.parent) as directory:
        pending = Path(directory) / "muxed.mp4"
        checksum = _video_packet_hash(ffmpeg, video, deadline)
        _run(
            [
                ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-n",
                *_demux("mov"),
                "-i",
                str(video),
                *_demux("wav"),
                "-i",
                str(wav),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-map_metadata",
                "-1",
                "-map_chapters",
                "-1",
                "-c:v",
                "copy",
                *audio_filter,
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(pending),
            ],
            deadline,
        )
        out_video, out_audio = _mp4(_probe(ffprobe, pending, "mov", deadline), with_audio=True)
        assert out_audio is not None
        if (
            (out_video.get("width"), out_video.get("height"))
            != (picture.get("width"), picture.get("height"))
            or abs(_duration(out_video) - video_s) > 0.001
            or abs(_duration(out_audio) - planned_audio_s) > OUTPUT_TOLERANCE
            or abs(_duration(out_audio) - _duration(out_video)) > OUTPUT_TOLERANCE
            or out_audio.get("channels") != tracks[0].get("channels")
            or out_audio.get("sample_rate") != tracks[0].get("sample_rate")
        ):
            raise RuntimeError("muxed track parameters do not match the requested inputs")
        if _video_packet_hash(ffmpeg, pending, deadline) != checksum:
            raise RuntimeError("muxed video packet hash differs from the original H.264")
        if _video_timeline(ffprobe, pending, out_video, deadline) != timeline:
            raise RuntimeError("muxed H.264 packet timestamps differ from the original video")
        _run(
            [
                ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                *_demux("mov"),
                "-i",
                str(pending),
                "-map",
                "0:v:0",
                "-map",
                "0:a:0",
                "-f",
                "null",
                "-",
            ],
            deadline,
        )
        try:
            os.link(pending, output, follow_symlinks=False)
        except FileExistsError as exc:
            raise FileExistsError(
                f"output appeared while muxing; refusing to overwrite: {output}"
            ) from exc
    return {
        **result,
        "status": "completed",
        "output_audio_seconds": _duration(out_audio),
        "video_packet_sha256": checksum,
        "video_packet_count": timeline[0],
        "video_timeline_sha256": timeline[1],
        "verified": "both output tracks fully decoded",
    }
