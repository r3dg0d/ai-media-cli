# Local Wan2.2 TI2V 5B text and image to video

`editvideo generate-wan` runs an explicitly selected local stable-diffusion.cpp
`sd-cli`. It never fetches or installs models or sends prompts to a service.
Use a runner and weight files you obtained from trusted sources. The wrapper
does not sandbox the runner or verify weight provenance.

Required split files: a Wan2.2 TI2V 5B diffusion model (GGUF or safetensors), a
compatible UMT5-XXL text encoder (GGUF or safetensors), and the matching **Wan 2.2**
VAE in safetensors format. The Wan 2.1 VAE does not match this model. Install
FFmpeg with libx264 and ffprobe separately. The reference runner is
[stable-diffusion.cpp master-1173-95bb623](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1173-95bb623);
its local help lists native AVI, video generation, FPS and frame-count options.

```sh
editvideo generate-wan \
  --sd-cli /path/to/sd-cli \
  --diffusion-model /path/to/Wan2.2-TI2V-5B-Q4_K_M.gguf \
  --t5xxl /path/to/umt5-xxl-encoder-Q4_K_M.gguf \
  --vae /path/to/wan2.2_vae.safetensors \
  -p 'A red paper boat passes floating lanterns on a still pond.' \
  -o ./wan.mp4
```

This example is a short smoke test, not a recommended quality preset. Add
`--dry-run` to print the plan without executing the runner, even if the
local executable and weight files have not been prepared. Bounds: dimensions
128–832 and divisible by 32, at most 832×480 total pixels; 5–81 frames in
increments of four; 4–24 FPS; 1–40 sampling steps. CPU offload is on by default;
it moves memory pressure to RAM. GPU/CPU placement is determined by your runner.

The runner generates a private native AVI, which FFmpeg transcodes to silent
H.264 MP4 without duplicating or dropping frames to force the requested FPS.
The wrapper checks the actual decoded frame count, duration, resolution and FPS
before atomically publishing the new file. It does not assess visual quality.
The destination filesystem must support hard links. Existing paths are never
replaced; failed, timed-out or interrupted runs do not publish partial output.

## Share the GPU reservation with music jobs (Linux)

Add `--gpu-lock` when your chosen runner will use a GPU. This opts in to the
same local advisory `gpu.lock` used by Prompt2Music and AI Media Music, under
`$PROMPT2MUSIC_DATA_DIR` when set or the default XDG music data directory.
Use the same data directory for each client. A busy reservation makes Wan
exit before launching the runner or staging output. It does not terminate,
unload or queue the competing job. Remove the flag for the previous behavior;
dry runs never open or create the lock.

The reservation covers the model runner; after it exits, CPU encoding does
not hold the lock. Wan does not change the GPU selection of your executable,
read or clear the lock's PID text, or delete the file. Older clients may show
a missing or stale PID while Wan owns the lock. Use a user-owned data
directory without symlink components and without group/world write access on
the lock directory or file. This is a single advisory reservation on Linux
for cooperating clients, not per-device scheduling or protection from tools
that do not participate. Filesystems must honor local `flock` semantics.

## Observed RTX 4090 quality check

One offline run of the 5B Q4_K_M weights with the matching 2.2 VAE and UMT5
Q4_K_M, 832×480, 33 frames, 8 FPS and 28 steps produced a recognizable
4.125-second orange tabby clip on Vulkan. The runner automatically retried
VAE decoding with tiling after a larger allocation failed. The smaller
320×192, 17-frame visual smoke produced severe streaking despite passing
MP4 validation. Treat the small preset as a pipeline smoke, not a quality
benchmark. A subsequent A/B held the tabby prompt, seed, 33 frames, 28 steps and
all other explicit options constant: 320×192 again produced heavy streaking.
This establishes a reproducible low-resolution failure on this configuration,
not the underlying cause. The default is therefore the measured 832×480,
33-frame, 28-step profile. A low-resolution override is useful only for
debugging unless independently verified.


## Image conditioning

Add `--image ./reference.png` to condition the starting frame on a local
PNG, JPEG or WebP. Use a single still image up to 32 MiB, with the exact output
dimensions (after honoring EXIF orientation). The command rejects animations,
invalid data and mismatched dimensions rather than silently cropping or
upscaling. It copies decoded pixels into a private metadata-free RGB PNG
(transparent pixels are composited on white) and gives only that copy to
`sd-cli`. With `--image`, dry-run also checks that the local image can be decoded.
The reference file is not changed. Conditioned generation can still drift from
the original subject or fail to follow the requested motion.

### Headless NVIDIA Vulkan preflight

Before starting a long hardware render, run your **exact local runner wrapper**
with `--list-devices` from the same process environment that will launch
`editvideo`. Confirm the intended Vulkan device is in the output (for example,
`Vulkan0    NVIDIA GeForce RTX 4090`). A zero exit code or a CPU entry alone
does not establish GPU availability. This check does not load weights.

On one NixOS system with NVIDIA 620.73.04, the packaged Vulkan ICD pointed to
`libGLX_nvidia.so.0`. The runner listed Vulkan with an X display but listed
only CPU when `DISPLAY` was unset. With `VK_LOADER_DEBUG=error,warn`, the
loader reported it could not obtain `vkCreateInstance` for that ICD. A private
Xvfb display restored device enumeration. For a display-free preflight, a
temporary **process-local copy** of the matching ICD JSON worked when its
`ICD.library_path` pointed to the same driver's `libEGL_nvidia.so.0`
instead, selected through `VK_DRIVER_FILES` in the local wrapper. Use only
matching user-space and kernel components; do not edit system manifests.
If your wrapper already sets `VK_DRIVER_FILES`, it must select the temporary
copy itself. These were device enumeration checks, not a test of inference
using the alternate ICD.

## Stop an opted-in render

On Linux, add `--cancellable` to `editvideo generate-wan`. In another
terminal, `ai-media jobs --json` shows the running `wan` job ID and whether
it is cancellable. Request a stop with:

```sh
ai-media jobs cancel JOB_ID --kind wan --json
```

A request is not an exit confirmation. Wait for the job's `cancelled` state
or exit status 130. Stop applies to the owned runner, conversion and
verification processes and leaves no published MP4 or staging output when
accepted. It is refused after the atomic publication cutoff. The command
never signals a PID from history. Dry-runs create no job; jobs started
without opt-in still support Ctrl+C. This does not cover children that
deliberately detach from the runner's process group or hard-killed
controllers, and does not control non-cooperating GPU jobs.
