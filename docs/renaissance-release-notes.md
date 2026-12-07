# Renaissance release notes

Local engineering snapshot, including Python job control through `8a626dc`. No tag, publication, package namespace change, or live desktop activation.

## Verified workflows

- [Offline mesh exchange](mesh-export.md) includes binary little-endian PLY,
  ASCII USD and binary FBX for geometry-only, pinned local GLB inputs.
  Blender reopens the USDA and FBX files to compare triangles and world-space
  positions. OpenUSD independently reopened a relocated two-mesh fixture.
  Use portable glTF when you need materials and embedded textures.
- [Local images](local-image.md): pinned SDXL Turbo/stable-diffusion.cpp generation and PNG edits (`fcc9b5c`). With the synthetic robot in the `17c2f85` masked test, final compositing changed **0 of 228,364 protected decoded pixels**; edit quality and the mask boundary still depend on the input. This is not general segmentation or restoration.
- [Static 3D](3dai.md): a local SDXL Turbo → TripoSR run through `3dai from-text` (`6f2982b`, `ef1043d`) produced an independently inspected 742,252-byte vertex-colored GLB with 37,068 triangles. This was a rough synthetic robot, not evidence of general mesh quality or TRELLIS model acceptance.
- [Wan video](wan-video.md): one bounded headless RTX 4090 image-to-video run at `0320e77` with the pinned Wan 2.2 TI2V 5B Q4_K_M model, UMT5 Q4_K_M text encoder and matched Wan 2.2 VAE, documented runner, 832×480, 33 frames, 8 fps, 28 steps and seed 431. The locked run took **76.352 s** wall and published a 4.125-second silent MP4 with 33 independently decoded unique frames. It matched the accepted unlocked clip byte-for-byte. Motion was subtle; requested lateral travel was not clear. This does not retroactively turn the earlier launch failure or timeout into a successful render.
- Linux `--gpu-lock` is opt-in for local image, Wan and both local 3D paths (`190bff3`, `66d0f13`, `ef1043d`). In the real locked Wan and text-to-3D fixtures, cooperating music clients saw Busy during runner ownership and availability after release. It neither schedules GPU memory nor constrains uncooperative applications.

## Local job history and cancellation

On Linux, `3dai prepare --cancellable` offers Stop for its owned Blender
process through `ai-media jobs cancel ID --kind 3dai`. The request
can cancel preparation or stop publication before the asset directory is
committed. The Blender log and cancelled job receipt stay available.

Use `ai-media jobs --json --limit 5` to inspect redacted recent image, 3D and
video job states. Rows expose an ID, kind and status, not prompts, paths or
raw errors. The schema 1 envelope may include `scan_limited: true` if the scan
could not establish complete coverage, and `has_more: true` if more valid rows
were actually examined than requested. These flags are independent. The
command returns at most 50 rows, bounds state reads to 128 KiB per record, and
skips a tool directory wholesale if it contains more than 256 entries,
including unrelated names. With `scan_limited`, neither an empty result nor
the order shown establishes global absence or recency.

On Linux, explicitly start an image command with `--cancellable` to accept a
local cancellation request during image processing, including final PNG
verification and mask compositing. The flag works with
`ai-media image generate` and `ai-media image edit`; it is off by default.
For example:

```sh
ai-media image generate "One toy robot" --cancellable \
  --runner ./sd-cli --device Vulkan0 --model ./model.safetensors --output ./robot.png
# In another terminal, use the image job's ID:
ai-media jobs --json --limit 5
ai-media jobs cancel JOB_ID --json
```

Only a verifiably live opted-in image controller with an owned private
control marker is eligible; history exposes `cancellable: true` while that
control is offered. A pending stop wins before the atomic output link; after
that cutoff a stop is refused. A decode/composite already in progress can finish
before cleanup reports cancellation. The cancel command queues a marker request. It does not
signal a PID read from disk. Only the controller can stop the child it
launched. The response `"status": "requested"` is not a stopped job: refresh
history and look for `"state": "cancelled"`. An `interrupted` row means the
original controller is gone, not that a surviving worker necessarily stopped.
Older jobs or jobs from a different PID namespace may have unknown live state
and are not eligible. For the separate Wan lane, use
`editvideo generate-wan --cancellable` and
`ai-media jobs cancel JOB_ID --kind wan --json`; the Wan route does not cancel 3D,
other editvideo operations, or music jobs. On Linux, opt in separately for
`3dai from-text --cancellable` and use `--kind 3dai` for that workflow only.

The Python cancellation slice passed 62 focused CPU tests in a sealed
namespace, including actual cooperative cancellation, clean output staging,
and refusal of unopted-in, stale and symlinked records. These checks do not
constitute live iNiR rollout or GPU cancellation acceptance.

## Packaging and operating limits

The exact locked Nix package at `ef1043d` passed **440 tests**, with five skipped and four opt-in tests deselected. Earlier clean-wheel checks verified nine existing entry points and new command help; a prior installed snapshot ran the [CPU interpolation path](video-interpolate.md) outside its source tree. These are packaging and targeted acceptance checks, not a full real-model matrix.

For an offline package check with cached Nix inputs and dependencies:

```sh
nix build --offline --no-link -L
```

Model weights and external runners are separate. Use the recipe-specific CLI flags and trusted matching local files. The pinned headless acceptance used a temporary Vulkan ICD pointing to the matching NVIDIA EGL library, selected only for that runner process, with no display variables or system manifest changes. As explained in [the Wan preflight](wan-video.md#headless-nvidia-vulkan-preflight), first check that the exact wrapper enumerates the GPU; not every system needs this workaround. The [optional QuickShell panel](quickshell-image.md) is not an installed live-widget acceptance. Longer video, wider model coverage, on-device UI and publication remain separate release gates.

On Linux, job history recognizes an interrupted job from a previous
boot when its cached owner record has a matching local machine marker.
The marker is derived from the machine ID and stays in the private job
record. Older records without a marker remain unknown across reboots.
