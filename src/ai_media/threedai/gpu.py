"""Opt-in coordination for 3D operations using the shared local GPU lock."""

from __future__ import annotations

import sys
from contextlib import AbstractContextManager, nullcontext


def gpu_reservation(enabled: bool) -> AbstractContextManager[int | None]:
    if not enabled:
        return nullcontext()
    if sys.platform != "linux":
        raise ValueError("--gpu-lock is available on Linux only")
    from ai_media.shared.resources import reserve_gpu

    return reserve_gpu()
