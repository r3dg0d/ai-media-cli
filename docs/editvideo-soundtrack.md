# Edit a soundtrack offline

```sh
editvideo soundtrack ./silent.mp4 --audio ./mix.wav -o ./with-soundtrack.mp4
```

Use an indexed MP4 with exactly one silent H.264 video track, and a local
PCM16 or PCM24 WAV (mono or stereo, 44.1 or 48 kHz). A matching PCM24 WAV
from Prompt2Music's project mix can be used directly. Use `--dry-run` to
check the inputs and timing without writing an output.

Both tracks must start at zero and be at most five minutes long. By default,
`--audio-fit strict` requires reported durations within 20 ms; it does not
trim or pad either track. For a shorter WAV, explicitly append tail silence:

```sh
editvideo soundtrack ./silent.mp4 --audio ./short-mix.wav --audio-fit pad -o ./padded.mp4
```

Pad mode uses exact reported track durations and adds only enough whole audio
samples to reach the end of the video, rounding up by less than one sample.
It refuses audio longer than the video or a gap greater than 30 seconds.
For a longer WAV, explicitly trim only the end:

```sh
editvideo soundtrack ./silent.mp4 --audio ./long-mix.wav --audio-fit trim -o ./trimmed.mp4
```

Trim mode keeps as many whole starting PCM samples as fit on the exact video
ruler, rounding down by less than one sample. It refuses a shorter input or
a trim greater than 30 seconds. The dry run reports planned duration, padded
and trimmed sample counts without writing output. Neither mode stretches or
delays the original waveform. Output audio is AAC, not a bit-for-bit WAV
copy; encoder framing and reported final durations can differ slightly. The
compressed H.264 payload is checked against the original. Every video packet's
presentation timestamp, decode timestamp, and duration must also match exactly
after conversion to rational seconds (the container tick rate may differ).
Both staged output tracks must fully decode. Verification fails closed if
timestamps are missing or over 100,000 packets / 8 MiB of timing data are
needed. A dry run does not scan packets. The final JSON includes packet count
and a video timeline checksum. This is a check that the picture's timing
did not shift; it does not establish that separately recorded audio is in sync.

If the source already has audio, the default refuses it. Explicitly replace
exactly one AAC track (with no other streams besides the one H.264 picture)
in a new file:

```sh
editvideo soundtrack ./with-old-audio.mp4 --replace-audio --audio ./new-mix.wav -o ./revised.mp4
```

The old track is omitted, not mixed or re-encoded. The original video file
and WAV remain untouched. Replacement still follows the same duration, padding or
trimming rules for the new WAV, and the dry run reports the selected
`source_audio_policy`.

The command only uses local files and FFmpeg/ffprobe. It leaves the originals
untouched, requires a new output path on a hard-link-capable filesystem, and
does not play or publish media. It does not repair an unindexed MP4 or mix
multiple audio tracks.

MP4 external track references and absolute media aliases are explicitly
disabled. Use a stable private directory for the source files: processing
opens them by pathname, and this is not protection against another process
replacing input paths or changing their contents during the command.
