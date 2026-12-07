# Local frame-rate interpolation

```sh
editvideo interpolate ./input.mp4 --fps 60 --output ./interpolated.mp4
```

This CPU-only operation uses FFmpeg's motion-compensated filter with scene-cut
detection, not a generative model. It accepts bounded, local MP4/MKV/MOV/WebM
inputs, preserves dimensions and the first audio track (AAC re-encode), and
publishes a new MP4 only after probing its frame rate and duration. It drops
source metadata, subtitles, and additional tracks. Normalize rotated camera
inputs separately. The filter pads the tail and trims back to the source
duration. A timeout or interruption leaves no published partial file.

This is a practical frame-rate conversion, not proof of artifact-free motion
or native model throughput. Rapid movement, cuts, and changing text can still
produce visual artifacts. Use a short clip before processing a long one.
