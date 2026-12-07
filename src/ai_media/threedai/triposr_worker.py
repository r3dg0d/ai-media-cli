"""Executed only by the caller-supplied, dependency-isolated TripoSR Python."""

from __future__ import annotations

import json
import os
import sys
import time
import types
from pathlib import Path


def main() -> None:
    source, weights, image, output, device, resolution = sys.argv[1:]
    # TripoSR's image encoder uses Hugging Face. Missing cached files must fail,
    # and Torch may not deserialize arbitrary objects from the checkpoint.
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",
    )
    sys.path.insert(0, source)

    import numpy as np
    import torch
    import trimesh
    from PIL import Image
    from skimage.measure import marching_cubes

    def extract_surface(level, threshold):
        vertices, faces, _, _ = marching_cubes(
            level.detach().float().cpu().numpy(),
            level=threshold,
            allow_degenerate=False,
        )
        # TripoSR's isosurface helper reverses the returned x/z columns.
        return torch.from_numpy(vertices[:, ::-1].copy()), torch.from_numpy(faces.copy()).long()

    adapter = types.ModuleType("torchmcubes")
    adapter.marching_cubes = extract_surface
    sys.modules["torchmcubes"] = adapter

    from tsr.system import TSR

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the TripoSR environment")
    started = time.perf_counter()
    model = TSR.from_pretrained(weights, config_name="config.yaml", weight_name="model.ckpt")
    model.eval().to(device)
    model.renderer.set_chunk_size(8192)
    with Image.open(image, formats=["PNG"]) as source_picture, torch.inference_mode():
        codes = model([source_picture.convert("RGB")], device=device)
        mesh = model.extract_mesh(codes, True, resolution=int(resolution))[0]
    if (
        not len(mesh.vertices)
        or not len(mesh.faces)
        or not np.isfinite(mesh.vertices).all()
        or not np.isfinite(mesh.area)
        or mesh.area <= 0
    ):
        raise RuntimeError("TripoSR returned empty or non-finite geometry")
    if mesh.is_watertight and mesh.volume < 0:
        mesh.invert()
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    mesh.export(Path(output))
    print(
        json.dumps(
            {
                "vertices": len(mesh.vertices),
                "triangles": len(mesh.faces),
                "watertight": bool(mesh.is_watertight),
                "up_axis": "Y",
                "seconds": round(time.perf_counter() - started, 3),
            }
        )
    )


if __name__ == "__main__":
    main()
