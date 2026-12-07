#!/usr/bin/env bash
# NixOS TRELLIS.2 env. Weights only with --download-weights.
set -euo pipefail

usage() {
  cat <<'HELP'
Usage: bash scripts/setup_trellis_env.sh [--deps-only | --download-weights]
  --deps-only         Prepare dependencies and patch TRELLIS.2; skip imports.
  --download-weights  After imports pass, fetch the main TRELLIS.2 snapshot.
Environment:
  XDG_DATA_HOME          Parent of the ai-media data directory.
  TRELLIS2_REPO          TRELLIS.2 checkout (default: ~/Projects/TRELLIS.2).
  AI_MEDIA_PYTHON        Interpreter for a new venv (default: python3.11).
  AI_MEDIA_NVIDIA_LIB_DIR NVIDIA userspace directory (default: /run/opengl-driver/lib).
HELP
}

case "$#:${1:-}" in
  0:|1:--deps-only|1:--download-weights) ;;
  1:-h|1:--help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac

DATA="${XDG_DATA_HOME:-$HOME/.local/share}/ai-media"
ENV="$DATA/envs/trellis"
PYTHON="$ENV/bin/python"
REPO="${TRELLIS2_REPO:-$HOME/Projects/TRELLIS.2}"
NVIDIA_LIB_DIR="${AI_MEDIA_NVIDIA_LIB_DIR:-/run/opengl-driver/lib}"
PATCH_FILE="$(cd "$(dirname "$0")/.." && pwd -P)/patches/trellis2-dinov3-transformers5.patch"

mkdir -p "$DATA/logs" "$DATA/envs"
echo "[trellis] env=$ENV repo=$REPO"

if [[ ! -e "$REPO/.git" ]]; then
  git clone --depth 1 -b main https://github.com/microsoft/TRELLIS.2.git "$REPO"
  git -C "$REPO" submodule update --init --recursive
fi
REPO="$(cd "$REPO" && pwd -P)"
if [[ "$REPO" == *$'\n'* || "$REPO" == *$'\r'* ]]; then
  echo "[trellis] TRELLIS2_REPO cannot contain a line break" >&2
  exit 1
fi

# The tracked hunk ends at a changed line inside the module, not at EOF.
if git -C "$REPO" apply --unidiff-zero --reverse --check "$PATCH_FILE" 2>/dev/null; then
  echo "[trellis] DINOv3 compatibility patch already applied"
elif git -C "$REPO" apply --unidiff-zero --check "$PATCH_FILE"; then
  git -C "$REPO" apply --unidiff-zero "$PATCH_FILE"
  echo "[trellis] Applied DINOv3 compatibility patch"
else
  echo "[trellis] DINOv3 patch does not match this checkout; inspect local changes or upstream compatibility before retrying." >&2
  exit 1
fi

if [[ ! -x "$PYTHON" ]]; then
  uv venv "$ENV" --python "${AI_MEDIA_PYTHON:-python3.11}"
fi

export LD_LIBRARY_PATH="$NVIDIA_LIB_DIR${AI_MEDIA_EXTRA_LD_PATH:+:$AI_MEDIA_EXTRA_LD_PATH}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TRITON_LIBCUDA_PATH="${TRITON_LIBCUDA_PATH:-$NVIDIA_LIB_DIR}"
export UV_LINK_MODE=copy
export ATTN_BACKEND="${ATTN_BACKEND:-xformers}"
export TRELLIS2_REPO="$REPO"

uv pip install --python "$PYTHON" torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$PYTHON" einops imageio imageio-ffmpeg tqdm easydict opencv-python-headless ninja trimesh transformers tensorboard pandas lpips zstandard kornia timm pillow 'git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8'
if [[ "$ATTN_BACKEND" == xformers ]]; then
  uv pip install --python "$PYTHON" xformers --index-url https://download.pytorch.org/whl/cu128
fi
SITE="$("$PYTHON" -c 'import site; print(site.getsitepackages()[0])')"
printf '%s\n' "$REPO" > "$SITE/trellis2_repo.pth"

if [[ -z "${CUDA_HOME:-}" ]]; then
  echo "[trellis] For extension builds, set CUDA_HOME to a CUDA toolkit with nvcc. See docs/trellis.md."
fi

if [[ "${1:-}" == "--deps-only" ]]; then
  echo "[trellis] Dependencies prepared; native extensions and imports not verified."
  exit 0
fi

if ! "$PYTHON" - <<'PY'
import os
import sys

sys.path.insert(0, os.environ["TRELLIS2_REPO"])
from trellis2.pipelines import Trellis2ImageTo3DPipeline
import o_voxel

print("TRELLIS.2 pipeline and O-Voxel imports passed (weights and CUDA not tested)")
PY
then
  echo "[trellis] Imports failed. Check CUDA userspace and install the required native extensions; see docs/trellis.md." >&2
  exit 1
fi

if [[ "${1:-}" == "--download-weights" ]]; then
  echo "[trellis] Downloading microsoft/TRELLIS.2-4B …"
  "$PYTHON" -c 'from huggingface_hub import snapshot_download; print(snapshot_download("microsoft/TRELLIS.2-4B"))'
fi
