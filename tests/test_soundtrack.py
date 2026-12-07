"""True offline FFmpeg CLI acceptance; no players, models, or devices."""

import hashlib
import json
import math
import shutil
import subprocess
import sys
from array import array
from fractions import Fraction

import pytest

from ai_media.editvideo import soundtrack

pytestmark = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="requires libx264/AAC FFmpeg and ffprobe",
)


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", *map(str, args)], check=True, timeout=10)


@pytest.fixture
def media(tmp_path):
    video, audio = tmp_path / "video.mp4", tmp_path / "audio.wav"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x96:rate=20",
        "-t",
        "1",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        video,
    )
    ffmpeg("-f", "lavfi", "-i", "sine=f=1000:r=48000:d=1", "-ac", "2", "-c:a", "pcm_s24le", audio)
    return video, audio, tmp_path / "with-audio.mp4"


def cli(media, *args):
    video, audio, output = media
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "ai_media.editvideo.cli",
            "soundtrack",
            str(video),
            "--audio",
            str(audio),
            "-o",
            str(output),
            *args,
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_real_cli_preserves_h264_packets_and_pcm24_sources(media):
    video, audio, output = media
    before = [digest(video), digest(audio)]
    done = cli(media)
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout)
    assert result["verified"] == "both output tracks fully decoded"
    assert result["video_packet_count"] == 20
    assert output.is_file() and [digest(video), digest(audio)] == before
    assert result["video_seconds"] == 1.0 and result["input_audio_seconds"] == 1.0
    assert result["output_audio_seconds"] == pytest.approx(1.0, abs=0.05)
    for path in (video, output):
        independently = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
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
            text=True,
            timeout=10,
        ).strip()
        assert independently == "SHA256=" + result["video_packet_sha256"]


def test_audio_already_present_and_duration_mismatch_fail(media):
    video, audio, output = media
    has_audio = output.with_name("existing-audio.mp4")
    ffmpeg("-i", video, "-i", audio, "-c:v", "copy", "-c:a", "aac", has_audio)
    bad = cli((has_audio, audio, output))
    assert bad.returncode == 2 and "already contains audio" in bad.stderr
    ffmpeg(
        "-y",
        "-f",
        "lavfi",
        "-i",
        "sine=f=440:r=44100:d=0.6",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        audio,
    )
    bad = cli(media)
    assert bad.returncode == 2 and "more than 20 ms" in bad.stderr
    assert not output.exists()


def test_pcm16_mono_and_dry_run(media):
    video, audio, output = media
    ffmpeg("-y", "-f", "lavfi", "-i", "sine=f=440:r=44100:d=1", "-c:a", "pcm_s16le", audio)
    result = cli((video, audio, output.parent / "new-dir" / output.name), "--dry-run")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "planned"
    assert not (output.parent / "new-dir").exists()
    result = cli(media)
    assert result.returncode == 0, result.stderr
    assert output.is_file()


def test_no_clobber_and_concurrent_publish(media, monkeypatch):
    video, audio, output = media
    output.symlink_to(output.with_name("missing.mp4"))
    bad = cli(media)
    assert bad.returncode == 2 and "never overwritten" in bad.stderr
    assert output.is_symlink()
    output.unlink()

    link = soundtrack.os.link

    def competitor(src, target, **kwargs):
        target.write_bytes(b"keep the winning output")
        link(src, target, **kwargs)

    monkeypatch.setattr(soundtrack.os, "link", competitor)
    with pytest.raises(FileExistsError, match="appeared while muxing"):
        soundtrack.attach_soundtrack(str(video), str(audio), str(output))
    assert output.read_bytes() == b"keep the winning output"
    assert not list(output.parent.glob(".soundtrack-*"))


def test_unindexed_input_is_rejected(media):
    video, _, output = media
    video.write_bytes(video.read_bytes()[:48])
    bad = cli(media)
    assert bad.returncode == 2 and "indexed MP4" in bad.stderr
    assert not output.exists()


def test_every_mp4_probe_and_decode_disables_external_references(media, monkeypatch):
    commands = []
    run = soundtrack._run

    def capture(argv, deadline):
        commands.append(argv)
        return run(argv, deadline)

    monkeypatch.setattr(soundtrack, "_run", capture)
    soundtrack.attach_soundtrack(*map(str, media))
    mp4_commands = [argv for argv in commands if "mov" in argv]
    assert len(mp4_commands) == 6
    for argv in mp4_commands:
        mov = argv.index("mov")
        assert argv[mov + 1 : mov + 5] == ["-enable_drefs", "0", "-use_absolute_path", "0"]


def test_short_soundtrack_pads_only_the_tail(media):
    video, audio, output = media
    ffmpeg("-y", "-f", "lavfi", "-i", "sine=f=440:r=44100:d=0.6", "-c:a", "pcm_s16le", audio)
    before = [digest(video), digest(audio)]
    planned = cli(media, "--audio-fit", "pad", "--dry-run")
    assert planned.returncode == 0 and not output.exists(), planned.stderr
    plan = json.loads(planned.stdout)
    assert plan["status"] == "planned" and plan["padded_audio_samples"] == 17640
    completed = cli(media, "--audio-fit", "pad")
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["planned_audio_seconds"] == 1 and report["input_audio_seconds"] == 0.6
    assert report["padded_audio_samples"] == 17640
    assert report["output_audio_seconds"] == pytest.approx(1.0, abs=0.02)
    assert report["verified"] == "both output tracks fully decoded"
    assert [digest(video), digest(audio)] == before
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(output),
            "-map",
            "0:a",
            "-c:a",
            "pcm_s16le",
            "-f",
            "s16le",
            "-",
        ],
        timeout=8,
    )
    samples = array("h", raw)
    if sys.byteorder != "little":
        samples.byteswap()
    assert 44000 <= len(samples) <= 45200
    signal = samples[4410:22050]
    assert math.sqrt(sum(v * v for v in signal) / len(signal)) > 1000
    assert max(abs(v) for v in samples[35280:]) <= 8
    for path in (video, output):
        packets = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                "0:v",
                "-c:v",
                "copy",
                "-f",
                "hash",
                "-hash",
                "sha256",
                "-",
            ],
            text=True,
            timeout=8,
        ).strip()
        assert packets == f"SHA256={report['video_packet_sha256']}"


def test_padding_refuses_even_slightly_longer_input(media):
    _, audio, output = media
    ffmpeg("-y", "-f", "lavfi", "-i", "sine=f=440:r=48000:d=1.01", "-c:a", "pcm_s16le", audio)
    strict = cli(media, "--dry-run")
    assert strict.returncode == 0, strict.stderr  # legacy 20 ms tolerance stays intact
    refused = cli(media, "--audio-fit", "pad", "--dry-run")
    assert refused.returncode == 2 and "longer than the video" in refused.stderr
    assert not output.exists()


def test_padding_refuses_more_than_thirty_seconds(media):
    video, _, output = media
    ffmpeg(
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=black:size=160x96:rate=1",
        "-t",
        "32",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        video,
    )
    refused = cli(media, "--audio-fit", "pad")
    assert refused.returncode == 2 and "at most 30 seconds of silence" in refused.stderr
    assert not output.exists()


def test_padding_rounds_up_by_less_than_one_audio_sample():
    video = {"duration_ts": 1001, "time_base": "1/1000"}
    audio = {"duration_ts": 44100, "time_base": "1/44100"}
    count, planned = soundtrack._padding(video, audio, 44100)
    assert count == 45 and planned >= 1.001 and planned < 1.001 + 1 / 44100


def test_padding_does_not_replace_existing_audio_or_destination(media):
    video, audio, dest = media
    mixed = dest.with_name("has-audio.mp4")
    ffmpeg("-i", video, "-i", audio, "-c:v", "copy", "-c:a", "aac", mixed)
    assert cli((mixed, audio, dest), "--audio-fit", "pad").returncode == 2
    assert not dest.exists()
    dest.write_bytes(b"keep existing")
    rejected = cli(media, "--audio-fit", "pad")
    assert rejected.returncode == 2 and "never overwritten" in rejected.stderr
    assert dest.read_bytes() == b"keep existing"


def test_explicit_replacement_omits_old_audio_and_preserves_sources(media):
    video, new_wav, dest = media
    old_wav, mixed = dest.with_name("old.wav"), dest.with_name("source.mp4")
    ffmpeg("-f", "lavfi", "-i", "sine=f=440:r=44100:d=1", old_wav)
    ffmpeg("-i", video, "-i", old_wav, "-c:v", "copy", "-c:a", "aac", mixed)
    inputs = (mixed, new_wav, dest)
    hashes = [digest(mixed), digest(new_wav)]
    assert cli(inputs).returncode == 2 and not dest.exists()
    planned = cli(inputs, "--replace-audio", "--dry-run")
    assert planned.returncode == 0 and not dest.exists(), planned.stderr
    assert json.loads(planned.stdout)["source_audio_policy"] == "replace"
    done = cli(inputs, "--replace-audio")
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout)
    assert report["source_audio_policy"] == "replace"
    assert report["verified"] == "both output tracks fully decoded"
    assert [digest(mixed), digest(new_wav)] == hashes
    for path in (mixed, dest):
        packets = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                "0:v",
                "-c:v",
                "copy",
                "-f",
                "hash",
                "-hash",
                "sha256",
                "-",
            ],
            text=True,
            timeout=8,
        ).strip()
        assert packets == f"SHA256={report['video_packet_sha256']}"
    for path, wanted, unwanted in ((mixed, 440, 1000), (dest, 1000, 440)):
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                "0:a",
                "-ac",
                "1",
                "-ar",
                "48000",
                "-f",
                "s16le",
                "-",
            ],
            timeout=8,
        )
        samples = array("h", raw)
        if sys.byteorder != "little":
            samples.byteswap()
        window = samples[9600:19200]
        assert len(window) == 9600

        def strength(hz):
            return abs(sum(v * math.sin(math.tau * hz * i / 48000) for i, v in enumerate(window)))

        assert strength(wanted) > 1_000_000 and strength(wanted) > 20 * strength(unwanted)


def test_replacement_refuses_silent_multitrack_and_non_aac_sources(media):
    video, audio, dest = media
    rejected = cli(media, "--replace-audio")
    assert (
        rejected.returncode == 2
        and "requires exactly one H.264 video and one AAC" in rejected.stderr
    )
    multi = dest.with_name("multi.mp4")
    ffmpeg(
        "-i",
        video,
        "-i",
        audio,
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-map",
        "1:a",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        multi,
    )
    rejected = cli((multi, audio, dest), "--replace-audio", "--dry-run")
    assert rejected.returncode == 2 and "no extra streams" in " ".join(rejected.stderr.split())
    alac = dest.with_name("alac.mp4")
    ffmpeg("-i", video, "-i", audio, "-c:v", "copy", "-c:a", "alac", alac)
    rejected = cli((alac, audio, dest), "--replace-audio")
    assert rejected.returncode == 2 and "requires exactly one source AAC" in rejected.stderr
    assert not dest.exists()


def test_replacement_declines_existing_destination_or_source_alias(media):
    video, audio, dest = media
    source = dest.with_name("existing-audio.mp4")
    ffmpeg("-i", video, "-i", audio, "-c:v", "copy", "-c:a", "aac", source)
    before = digest(source)
    reject_in_place = cli((source, audio, source), "--replace-audio")
    assert reject_in_place.returncode == 2 and "never overwritten" in reject_in_place.stderr
    dest.write_bytes(b"do not overwrite")
    rejected = cli((source, audio, dest), "--replace-audio")
    assert rejected.returncode == 2 and "never overwritten" in rejected.stderr
    assert dest.read_bytes() == b"do not overwrite" and digest(source) == before


def test_real_vfr_preserves_each_timestamp(media):
    video, audio, output = media
    ffmpeg(
        "-y", "-f", "lavfi", "-i", "testsrc2=size=160x96:rate=20:duration=1",
        "-vf", r"select=not(eq(n\,5)+eq(n\,12))", "-fps_mode", "vfr",
        "-c:v", "libx264", "-threads", "2", video,
    )

    def timeline(path):
        data = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_packets",
            "-show_entries", "packet=pts,dts,duration:stream=time_base", "-of", "json", path,
        ], timeout=10))
        tb = Fraction(data["streams"][0]["time_base"])
        return [tuple(packet[key] * tb for key in ("pts", "dts", "duration"))
                for packet in data["packets"]]

    original = timeline(video)
    ordered = sorted(pts for pts, _, _ in original)
    assert len({b - a for a, b in zip(ordered, ordered[1:])}) > 1
    result = cli(media)
    assert result.returncode == 0, result.stderr
    assert timeline(output) == original
    assert json.loads(result.stdout)["video_packet_count"] == len(original) == 18


def test_real_retimed_packet_refuses_to_publish_with_unchanged_payload(media, monkeypatch):
    video, audio, output = media
    run = soundtrack._run

    def nudge_pts(argv, deadline):
        if "-movflags" in argv and argv[-1].endswith("/muxed.mp4"):
            argv = argv[:-1] + ["-bsf:v", r"setts=pts=PTS+if(eq(N\,5)\,10\,0)", argv[-1]]
        return run(argv, deadline)

    monkeypatch.setattr(soundtrack, "_run", nudge_pts)
    with pytest.raises(RuntimeError, match="timestamps differ"):
        soundtrack.attach_soundtrack(*map(str, media))
    assert not output.exists()
    assert not list(output.parent.glob(".soundtrack-*"))


def test_timing_probe_uses_exact_units_bounded_output_and_local_mp4(media, monkeypatch):
    video, _, _ = media
    probes = []
    payload = "pts=2|dts=-1|duration=1\n"

    def probe(argv, deadline):
        probes.append(argv)
        return payload

    monkeypatch.setattr(soundtrack, "_read_bounded_probe", probe)
    first = soundtrack._video_timeline("ffprobe", video, {"time_base": "1/10"}, 0)
    payload = "pts=4|dts=-2|duration=2\n"
    assert first == soundtrack._video_timeline("ffprobe", video, {"time_base": "1/20"}, 0)
    assert all(argv[3:11] == [
        "-protocol_whitelist", "file", "-f", "mov",
        "-enable_drefs", "0", "-use_absolute_path", "0",
    ] for argv in probes)
    payload = "pts=N/A|dts=0|duration=2\n"
    with pytest.raises(RuntimeError, match="missing exact"):
        soundtrack._video_timeline("ffprobe", video, {"time_base": "1/20"}, 0)
    payload = "pts=4|dts=-2|duration=2\n" * 3
    monkeypatch.setattr(soundtrack, "MAX_VIDEO_PACKETS", 2)
    with pytest.raises(RuntimeError, match="validation limit"):
        soundtrack._video_timeline("ffprobe", video, {"time_base": "1/20"}, 0)


def test_real_timing_probe_bounds_output_and_deadline(monkeypatch):
    import time

    monkeypatch.setattr(soundtrack, "MAX_TIMELINE_BYTES", 16)
    with pytest.raises(RuntimeError, match="validation limit"):
        soundtrack._read_bounded_probe(
            [sys.executable, "-c", "import sys; sys.stdout.write('x' * 32)"],
            time.monotonic() + 5,
        )
    with pytest.raises(subprocess.TimeoutExpired):
        soundtrack._read_bounded_probe(
            [sys.executable, "-c", "import time; time.sleep(10)"], time.monotonic() + 0.15,
        )


def test_trim_removes_pcm_tail_without_time_shift_or_video_changes(media):
    video, audio, output = media
    # First second is 440 Hz; the explicitly dropped tail is 1760 Hz.
    ffmpeg("-y", "-f", "lavfi", "-i", "sine=f=440:r=48000:d=1",
           "-f", "lavfi", "-i", "sine=f=1760:r=48000:d=0.25",
           "-filter_complex", "[0:a][1:a]concat=n=2:v=0:a=1", "-c:a", "pcm_s24le", audio)
    before = [digest(video), digest(audio)]
    assert cli(media).returncode == 2  # default remains strict
    plan = cli(media, "--audio-fit", "trim", "--dry-run")
    assert plan.returncode == 0 and not output.exists()
    assert json.loads(plan.stdout)["trimmed_audio_samples"] == 12000
    made = cli(media, "--audio-fit", "trim")
    assert made.returncode == 0, made.stderr
    report = json.loads(made.stdout)
    assert report["trimmed_audio_samples"] == 12000 and not report["padded_audio_samples"]
    assert report["planned_audio_seconds"] == 1.0 and report["video_packet_count"] == 20
    assert [digest(video), digest(audio)] == before
    data = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(output), "-map", "0:a:0",
                                   "-f", "s16le", "-acodec", "pcm_s16le", "-"], timeout=10)
    pcm = array("h")
    pcm.frombytes(data)
    assert 48000 <= len(pcm) <= 49024  # AAC may expose a partial codec frame at the end
    for a, b in ((3000, 12000), (36000, 47000)):
        crossings = sum(pcm[i-1] <= 0 < pcm[i] for i in range(a+1,b))
        assert crossings * 48000 / (b-a) == pytest.approx(440, abs=12)


def test_trim_is_bounded_no_padding_and_floors_fractional_endpoints(media):
    video, audio, output = media
    ffmpeg("-y", "-f", "lavfi", "-i", "sine=f=440:r=44100:d=0.8", "-c:a", "pcm_s16le", audio)
    bad = cli(media, "--audio-fit", "trim")
    assert bad.returncode == 2 and "shorter than the video" in bad.stderr
    assert not output.exists()
    with pytest.raises(ValueError, match="at most 30"):
        soundtrack._trimming({"duration_ts": 1, "time_base": "1/1"},
                              {"duration_ts": 32, "time_base": "1/1"}, 48000)
    assert soundtrack._trimming({"duration_ts": 1, "time_base": "1/7"},
                                {"duration_ts": 48000, "time_base": "1/48000"}, 48000) == (
                                    41143, 6857,
                                )
