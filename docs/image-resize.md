# Resize a local still image on CPU

A reproducible, non-learned baseline for restoration comparisons:

```sh
ai-media image resize ./input.jpg --scale 4 --method bicubic -o ./baseline.png
ai-media image resize ./input.jpg --scale 4 --method lanczos -o ./lanczos.png
```

The command accepts one local PNG, JPEG or WebP still under 32 MiB and
scales each side by 2, 3 or 4. It applies EXIF orientation, converts to
8-bit RGB or RGBA, preserves alpha when present, and does not copy image
metadata or profiles. Convert high-bit-depth or color-managed images
explicitly first if exact color reproduction matters. Output is limited
to 8192 pixels on a side and 16,777,216 total.

It verifies the decoded PNG, emits dimensions, mode and SHA-256, and
publishes to a new path without overwriting. No model, checkpoint,
downloads, GPU, job daemon or trusted external runner is involved.
Ctrl+C normally cleans unpublished staged work. This interpolates the
existing pixels; it does not recover missing details, denoise, or show
real-ESRGAN or other learned restoration quality.

A compatible learned model can be supplied separately via the
[trusted local runner contract](image-upscale.md); it is never downloaded
or selected automatically.
