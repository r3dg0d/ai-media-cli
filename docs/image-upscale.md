# Local CPU upscaling with a trusted runner

The CLI verifies input and output around your own trusted local executable.
It does not ship a learned architecture, obtain checkpoints, or prove
that the executable actually performs learned inference. Use it only
with an executable you trust as much as running it directly.

```sh
ai-media image upscale ./picture.png --scale 4 --runner /absolute/path/to/adapter \
  --weights ./model.safetensors --weights-sha256 EXPECTED_SHA256 -o ./upscaled.png
```

The adapter receives these literal flags (no shell interpretation):

```text
--input STAGED_RGB_PNG --output STAGED_RESULT_PNG --weights STAGED_SAFETENSORS --scale 4 --device cpu
```

Supply the expected SHA-256 from a separately trusted source. The CLI
validates a bounded, contiguous safetensors layout and passes a staged
read-only snapshot of the exact bytes. The supported subset covers common
integer, floating-point, and Boolean tensors, up to rank 8 and a 512 MiB
file; it excludes empty tensors, unsupported dtypes, and ambiguous data
ranges. This is not validation of architecture compatibility, checkpoint
origin, terms, tensor values, or executable behavior.

Input must be one opaque 8-bit PNG/JPEG/WebP; the CPU resize limits apply.
The adapter must return one RGB8 PNG at exactly the selected integer scale.
The command decodes it, re-encodes without copied metadata, and publishes
to a new path atomically. Ctrl+C or a timeout terminates the owned runner
group; on Linux `--cancellable` opts into `ai-media jobs cancel` through
validation until the output commit. The runner timeout is 1–300 seconds.
Do not run untrusted executables: CPU/offline environment flags are hints,
not an OS sandbox, and detached children are not covered.

For a built-in deterministic baseline that requires neither a runner nor
weights, use [`image resize`](image-resize.md). No specific Real-ESRGAN,
Kornia, or other learned inference backend is claimed here.

## Built-in small CPU checkpoint profile

`ai-media image upscale INPUT --backend espcn-rgb-v1 --weights LOCAL.safetensors --weights-sha256 APPROVED_SHA256 --scale 2 -o NEW.png`

Use this instead of `--runner` for a fixed RGB ESPCN-style convolutional
architecture with no extra runtime dependencies, device or repository code.
It is for small patch/adapter verification, not whole-photo restoration:
128 pixels per input edge, 8,192 input pixels total, and 32 KiB checkpoint.
The package provides no weights, converter, or training pipeline, and does
not load generic ESPCN, Real-ESRGAN, Torch, or pickle checkpoints. A model
author must supply the exact profile below and publish a trusted digest.
Different scales require the corresponding checkpoint.

- F32 little-endian safetensors, six exact keys; convolution layouts are
  `[out_channels, in_channels, kernel_height, kernel_width]`.
- `conv1.weight` [4,3,3,3] and `conv1.bias` [4], cross-correlation with
  one zero pixel of padding and ReLU. Input opaque RGB8 normalized by 255.
- `conv2.weight` [4,4,1,1] and `conv2.bias` [4], pointwise, then ReLU.
- `conv3.weight` [3S²,4,3,3] and `conv3.bias` [3S²], one zero pixel of
  padding and no activation before pixel shuffle. Output channel index
  `c*S*S + dy*S + dx` becomes RGB channel `c` at subpixel `(dx, dy)`,
  then clamp to [0,1] and round to [0,255].
- Coefficients must be finite and magnitude ≤64. No remote code or weights
  are resolved. A child runs with the same timeout and cancellation fence
  as the trusted adapter; output still receives full PNG verification and
  no-overwrite publication.

The built-in path reports `architecture_executed: true`.
`learned_inference_verified` remains false: the executable cannot
establish that caller-supplied tensors were trained, that their origin
is trustworthy, or that the output reconstructs detail. Synthetic tap
fixtures test numeric execution, not restoration quality.

## Opt-in standalone Linux CPU RRDB runner

Use the runner only with a trusted preexisting Python executable and
Torch, Safetensors, and Pillow already importable in that interpreter.
The application does not install or run setup, depend on those packages
by default, include a model, or read a hub/config/remote Python module.

    AI_MEDIA_RRDB_PYTHON=/absolute/local/venv/bin/python ai-media image upscale INPUT.png --runner /absolute/path/to/ai-media-rrdb-x4plus --weights /absolute/local/weights.safetensors --weights-sha256 EXPECTED_SHA256 --scale 4 --timeout 90 -o NEW.png

The worker accepts Linux CPU only, F32 only, exact native 4×, and
opaque RGB8 PNG staged by the outer command. The maximum is 128 pixels
per input edge and 8,192 total input pixels (131,072 decoded output
pixels), 2 MiB staged input PNG, and 68 MiB staged tensor file.
It uses one intra-op/interop thread, preflights input and output sizes
before model allocation, and requests a six-GiB address-space ceiling
(or keeps an existing lower process limit). This is not a measured RSS
or GPU memory guarantee. Standard runtime/library files may be loaded
by the specifically trusted interpreter; no downloaded executable,
dynamic architecture discovery, pickle, TorchScript, or network is used
by the worker. The parent retains staged hash verification, timeout,
optional Linux cooperative cancel with child cleanup, verified PNG,
and atomic no-overwrite publication. The direct runner is a worker,
not the trusted-digest user entrypoint.

The schema is an exact 702-key state dict, each finite little-endian
F32 and no unexpected or missing keys. Per layer: 3×3
cross-correlation weight in [OUT, IN, 3, 3] order, plus bias [OUT].
Names and channels:

- conv_first: 3→64; conv_body, conv_up1, conv_up2, conv_hr: 64→64;
  conv_last: 64→3.
- body.{0…22}.rdb{1…3}.conv{1…5}: input channels
  64, 96, 128, 160, 192, and output channels 32, 32, 32, 32, 64.
- Native RGB 0–1 CPU FP32 forward with residual scaling and nearest
  ×2 twice; finite output is clamped and rounded to RGB8 PNG.

A complete synthetic tensor layout checks the format and runnable
architecture only. No pretrained checkpoint, authenticity, trained
quality, throughput for real inputs, tiling, CUDA, EXIF handling in
the standalone worker, or other Real-ESRGAN profiles are inferred.
A digest is a byte-identity check against an independent trusted source,
not authentication of a model's author or license rights.
