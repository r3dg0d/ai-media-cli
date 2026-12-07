# TRELLIS.2

Image → textured 3D (O-Voxel → GLB) via `microsoft/TRELLIS.2-4B` (MIT).

## Setup on NixOS

```bash
# Prepare Python dependencies and the DINOv3 compatibility patch.
# This phase does not import the pipeline or download any model weights.
bash scripts/setup_trellis_env.sh --deps-only

# Native CUDA extensions (once). Use a toolkit and compiler compatible with
# the CUDA version of the installed PyTorch wheel.
export CUDA_HOME=$(nix-build '<nixpkgs>' -A cudaPackages.cudatoolkit --no-out-link)
GCC13=$(nix-build '<nixpkgs>' -A gcc13 --no-out-link)
export PATH="$GCC13/bin:$CUDA_HOME/bin:$PATH"
export CC="$GCC13/bin/gcc" CXX="$GCC13/bin/g++"
export CUDAHOSTCXX="$CXX"
export TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=4 ATTN_BACKEND=xformers
# Install CuMesh, FlexGEMM, nvdiffrast and O-Voxel using upstream's build
# instructions, targeting the TRELLIS environment's bin/python (see below).

# Re-run setup and check pipeline and O-Voxel imports (no weights).
bash scripts/setup_trellis_env.sh

# Optional: fetch the very large main snapshot, after imports pass.
bash scripts/setup_trellis_env.sh --download-weights
```

Environment: `${XDG_DATA_HOME:-$HOME/.local/share}/ai-media/envs/trellis`.
To choose the upstream checkout, set `TRELLIS2_REPO` (default:
`~/Projects/TRELLIS.2`) before both setup and backend use. `AI_MEDIA_PYTHON`
selects the interpreter for a new environment (default: `python3.11`).
If the default `/run/opengl-driver/lib` does not match the loaded NVIDIA
kernel driver, set `AI_MEDIA_NVIDIA_LIB_DIR` for setup to a directory
containing the matching userspace libraries. The script leaves an explicit
`TRITON_LIBCUDA_PATH` override intact. These shell settings are process-local,
not system graphics changes.

## Usage

```bash
3dai doctor
3dai run ./input.png --stages ingest reconstruct
```

RTX 4090: start at 512³. Wrapper sets `ATTN_BACKEND=xformers`.


## Gated dependency: DINOv3

TRELLIS.2 image encoder loads `facebook/dinov3-vitl16-pretrain-lvd1689m` (gated on Hugging Face).

1. Accept access at https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m
2. `hf auth login` (or set `HF_TOKEN`)
3. Re-run `3dai run ./input.png --stages ingest reconstruct`

## Background removal (rembg)

Microsoft's `pipeline.json` pins gated `briaai/RMBG-2.0`. The ai-media TRELLIS backend
overrides rembg to ungated [`ZhengPeng7/BiRefNet`](https://huggingface.co/ZhengPeng7/BiRefNet)
so reconstruct works without Bria approval. Accept Meta DINOv3 access for the image
conditioner (`facebook/dinov3-*`). Optional: accept RMBG-2.0 if you want the upstream default.

## DINOv3 + transformers 5.x

`DinoV3FeatureExtractor` in upstream TRELLIS.2 expects `model.layer`. transformers 5.x
moved layers to `model.model.layer` and added `model.norm`. Setup applies
`patches/trellis2-dinov3-transformers5.patch` to the chosen checkout before
imports and skips an already-applied patch. If neither direction matches,
setup stops for review rather than altering an incompatible checkout.
Patch applicability was checked against upstream revision
`75fbf0183001ed9876c8dbb35de6b68552ee08bd`; this does not verify native
extensions, GPU availability or DINOv3 feature output.

`3dai doctor` requires both an accessible CUDA device and the TRELLIS.2 and
O-Voxel imports before reporting runtime readiness. It does not verify or
download the checkpoints. If PyTorch cannot initialize CUDA, fix that in the
backend Python environment before attempting image reconstruction.
