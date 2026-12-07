"""Entry point for the opt-in RRDB worker; no training runtime imports."""

from __future__ import annotations

import os
from pathlib import Path
import sys


def main() -> None:
    runtime = Path(os.environ.get("AI_MEDIA_RRDB_PYTHON", ""))
    if not runtime.is_absolute() or not runtime.is_file() or not os.access(runtime, os.X_OK):
        sys.exit("RRDB x4plus: set AI_MEDIA_RRDB_PYTHON to a trusted absolute local Python executable "
                 "with Torch, Safetensors and Pillow already available")
    worker = Path(__file__).with_name("rrdb_x4plus.py")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON") and k != "LD_PRELOAD"}
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    try:
        os.execve(runtime, [str(runtime), "-I", "-B", "-X", "faulthandler", str(worker), *sys.argv[1:]], env)
    except OSError as exc:
        sys.exit(f"RRDB x4plus could not launch local Python: {exc}")
