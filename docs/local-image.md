# Local images with stable-diffusion.cpp

This optional adapter provides `ai-media image generate` and `ai-media image edit`. Existing Qwen commands
and system wrappers are unchanged. Bring your own trusted `sd-cli` executable
and a local full-model GGUF or safetensors checkpoint; the command never
downloads weights, launches a service, or calls a remote inference API.

```sh
sd-cli --list-devices
ai-media image generate "A lantern outside a desert observatory" \
  --runner /path/to/sd-cli --device Vulkan0 --model /path/to/model.safetensors \
  --width 512 --height 512 --steps 4 --guidance 1 --sampler euler_a \
  --seed 12345 --output ./observatory.png
```

Use the example's four steps and guidance 1 for a compatible Turbo
checkpoint, not as universal defaults. Guidance 1 disables classifier-free
guidance in this runner. Check your checkpoint's own license; runner and model
licenses are separate. The driver override used on NixOS, if any, belongs in
an explicit trusted executable wrapper that `exec`s the runner. Do not change
system libraries just to run this optional path.

The command emits a JSON result after validating a single PNG of the
requested dimensions. It publishes the file atomically and never overwrites an
existing destination, including a file created during generation. A failed
encoder, invalid output, timeout or interruption leaves no final image. The
reported `runner_seconds` includes model startup and backend PNG writing; it
excludes validation and publishing by the parent CLI.

## Split checkpoints

For compatible checkpoints that ship the diffusion model, text encoder and VAE
separately, add `--text-encoder` and `--vae` together. For example, with
[Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512):

```sh
ai-media image generate "A brass robot and a cactus at an observatory" \
  --model ./qwen-image-2512-Q4_K_S.gguf \
  --text-encoder ./Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf \
  --vae ./qwen_image_vae.safetensors --runner ./sd-vulkan --device Vulkan0 \
  --width 512 --height 512 --steps 25 --guidance 5 --seed 431 \
  --output ./observatory.png
```

Use matching components for the chosen checkpoint. No model files are
downloaded by this command. `--offload-to-cpu` moves model weights to
host RAM to trade transfer overhead for reduced VRAM. The renderer still
uses the explicitly selected device. The older Qwen-Image-2512
Apache-licensed release is distinct from Qwen-Image-2.1 and its Research
License Agreement. These split-checkpoint examples cover text-to-image; img2img requires separate support from the chosen model and runner.

## Transform an existing PNG

Use a compatible init-image checkpoint, such as
[SDXL Turbo](https://huggingface.co/stabilityai/sdxl-turbo), and a trusted runner
that supports `--init-img` and `--strength`. This route is separate from the
Qwen image-edit command.

```sh
ai-media image edit ./robot.png \
  "A vermilion toy robot with gold eyes in a white studio" \
  --runner /path/to/sd-cli --device Vulkan0 --model ./sd_xl_turbo_1.0_fp16.safetensors \
  --steps 4 --guidance 1 --sampler euler_a --strength 0.8 --seed 431 \
  --output ./robot-red.png
```

The source must be a single local PNG with dimensions that are multiples of
64 (64–2048 per side). It keeps its original dimensions; transparent source
pixels are composited onto white in the worker's private copy. The source is
not modified, and output must be a new path. `--strength` must be above zero
and at most one, with `steps × strength ≥ 1`. Higher strengths generally give
the prompt more influence but can move shapes or change details. With few
steps, nearby strengths can produce the same effective schedule.

The tested local SDXL Turbo edit turned the blue robot's head, torso and
shoulders red at strength 0.8 while preserving the overall pose and scene.
Several limbs stayed blue, and antenna and hand details changed. This is a
generative variation, not lossless recoloring, fidelity restoration or evidence
enhancement. The adapter rejects an exact pixel
no-op; passing that check does not guarantee the requested edit happened.

### Restrict a change with a mask

Add `--mask ./selected.png` to the edit command. The mask must be a same-size,
single-frame grayscale PNG with at least one selected pixel. Black preserves
the input, white selects the generated edit, and gray blends between them.
The CLI passes a private copy to the runner's native `--mask` option, then
composites the output so every black-mask pixel retains its original decoded
RGBA values. The result is a new RGBA PNG, not a byte-for-byte copy of the
input or its metadata. A runner without the native mask option fails rather
than falling back to an unmasked run.

The pinned stable-diffusion.cpp and ordinary SDXL Turbo checkpoint were
tested together on a toy robot. The red edit changed the head and chest while
all 228,364 black-mask pixels stayed exact when decoded. Direct native masking
without the final composite still changed pixels outside the mask. This is
masked img2img with an output boundary guarantee, not a dedicated inpainting
checkpoint or automatic object selection. Hard masks can leave visible seams;
a grayscale transition can soften the join.

### Opt in to the shared GPU reservation (Linux)

Add `--gpu-lock` to either `ai-media image generate` or `ai-media image edit`
to coordinate with Prompt2Music and Wan launches that honor the same advisory
lock. If another cooperating command owns it, image generation fails immediately
before starting the runner or creating the output directory. A successful
opted-in command includes `"gpu_lock": "shared"` in its JSON.

This uses the Prompt2Music data directory's `gpu.lock` (respecting
`PROMPT2MUSIC_DATA_DIR`), not a per-device or driver-level reservation. It does
not measure VRAM, change device/settings, stop other jobs, or block apps that
do not use this lock. Without the flag, runner behavior is unchanged. The
worker inherits the reservation descriptor, so it can keep the lock after an
unexpected CLI exit until it closes the descriptor or exits. Do not remove a
lock file to work around a running job.
