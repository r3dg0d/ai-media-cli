# 3dai

Local 3D asset packaging. No cloud URLs are accepted.

```bash
3dai run ./input.png     # Requires local TRELLIS and model weights
3dai run ./input.glb     # Package an existing self-contained GLB without a GPU
3dai status <job_id>
```

The job's `asset/` directory contains `model.glb` and a `manifest.json` with its
size and SHA-256. Packaging checks the GLB container, mesh metadata, and local
resources; it does not validate topology or render quality. Files with
external dependencies are rejected. A missing reconstruction backend or
unsupported stage fails explicitly instead of reporting a JSON placeholder
as a 3D asset.

Jobs live under `$XDG_CACHE_HOME/ai-media/jobs/3dai/<id>/` (default
`~/.cache/ai-media/jobs/3dai/<id>/`). Retopology, UV unwrapping, baking,
texturing, and critique are not implemented. The separate
`--stages ingest reconstruct` path still runs only TRELLIS reconstruction.

## Generate one static object from text

```bash
3dai from-text "One matte cobalt blue toy robot with yellow eyes and blocky limbs" \
  --image-model /path/to/sd_xl_turbo_1.0_fp16.safetensors \
  --image-runner /path/to/sd-cli --image-device Vulkan0 --seed 431 \
  --triposr-python /path/to/triposr-venv/bin/python \
  --triposr-source /path/to/TripoSR --triposr-weights /path/to/triposr-weights
```

Bring a trusted local stable-diffusion.cpp runner and an SDXL Turbo checkpoint.
This workflow uses Turbo settings: 512×512, four Euler ancestral steps and
guidance 1. It exits that runner before starting the TripoSR process. Use a
separate trusted Python environment with the selected TripoSR checkout's
dependencies, including PyTorch, Pillow, NumPy, trimesh and scikit-image.
The worker uses scikit-image marching cubes on the CPU, so it doesn't require
a compiled torchmcubes extension. Tested with TripoSR commit
`107cefdc244c39106fa830359024f6a2f1c78871` and model snapshot
`5b521936b01fbe1890f6f9baed0254ab6351c04a`. The weights directory must
contain `model.ckpt` and `config.yaml`. TripoSR also needs its DINOv1 image
encoder in the local Hugging Face cache. The worker runs with Hugging Face
offline and Torch's weights-only loading enabled. It does not download
missing models. Model and runner licensing is separate from this CLI.

On NixOS, if the runner or worker needs process-local NVIDIA userspace paths,
pass trusted executable wrappers that set them and then exec the original
binary/interpreter. Use `--mesh-device cpu` to request CPU reconstruction;
default is `cuda:0`. Choose the extraction grid with `--resolution`
(default 144). The command emits a JSON job result with the generated image,
the actual conditioned input, and `asset/model.glb` with its integrity
manifest. Failed jobs retain the input image when available, but do not
publish an invalid mesh.

Use one distinct, matte-colored object on a light plain backdrop, with margins
on each side. The conditioning pass uses a simple border-connected color key,
not a segmentation model. It can fail on pale objects, strong shadows or
busy scenes; try changing the prompt or seed if it rejects the image. The
result is a single-view reconstruction with vertex colors, not a textured
or rigged asset. Unseen surfaces and fine details are inferred and may be
wrong. A packaged GLB is not a quality guarantee. The image-to-3D
`3dai run ./input.png` route still uses TRELLIS, not this worker.

## Coordinate local GPU jobs (Linux, opt-in)

Add `--gpu-lock` to `3dai from-text` or `3dai run INPUT.png` when the other
local GPU jobs on your machine cooperate with the same Prompt2Music/Wan/image
advisory lock. A busy lock stops the CLI before any job or asset is created.
GLB-only packaging and ingest-only runs do not need a reservation; requesting
one for `run` without a reconstruction stage is rejected.

`from-text` holds one lease across image generation, reference conditioning
and mesh reconstruction. Both workers inherit the same descriptor. On a
normal interrupt the active worker is stopped; if its CLI is killed
unexpectedly, the worker can keep the lock until it exits. The in-process
TRELLIS route holds the same lock while the command runs. Without the flag,
workflows start as before.

This is an advisory lock for cooperating commands sharing the same
Prompt2Music data directory, not a per-device driver reservation. It does
not detect VRAM availability or block uncoordinated applications. It never
changes your requested backend or device.

## Prepare a static GLB with Blender

```sh
3dai prepare ./Robot.glb --blender /absolute/path/to/blender \
  --ratio 0.25 --texture-size 512
```

Use a trusted headless Blender with Cycles. The output is a separate
checksummed GLB in the job's `asset/` directory; the input is never modified.
`--ratio` requests a fraction of the original triangle count. Blender's
collapse decimator is not semantic or animation-ready retopology.
`--texture-size 0` skips baking. At a nonzero size, the worker unwraps
the simplified mesh and bakes its retained vertex colors into an embedded
base-color atlas; it does not project high-poly detail, generate new
textures, or transfer an existing UV material. This path requires one
static mesh and an input vertex-color attribute for baking.

### Stop an opted-in 3D job

On Linux, add `--cancellable` to `3dai from-text` or `3dai prepare`. Find the running
`3dai` job in `ai-media jobs --json`, then request a stop with
`ai-media jobs cancel JOB_ID --kind 3dai --json`. The request is not
confirmation; wait for `cancelled` or exit status 130.

The owned reference, reconstruction or Blender preparation subprocess is
stopped when active. Local reference cleanup or hashing that has already started may
finish before the stop is observed. A request accepted before the asset
directory is committed leaves no published GLB or temporary asset staging.
Existing job diagnostics, including generated reference images and logs,
are retained in the job cache. After the commit cutoff a Stop is refused.
`3dai prepare` retains the Blender log and the cancelled job receipt.
`3dai run` still uses its normal interrupt behavior.
