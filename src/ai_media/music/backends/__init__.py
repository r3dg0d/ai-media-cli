"""Backend registry: maps backend names to classes, imported lazily.

Importing a backend module never imports its heavy dependencies; those load
inside ``MusicBackend.load`` in the worker process.
"""

from __future__ import annotations

import importlib

from ai_media.music.backends.base import MusicBackend
from ai_media.music.errors import BackendNotReadyError

BACKEND_CLASSES: dict[str, str] = {
    "tone": "ai_media.music.backends.tone:ToneBackend",
    "musicgen": "ai_media.music.backends.musicgen:MusicGenBackend",
    "ace-step": "ai_media.music.backends.ace_step:AceStepBackend",
    "stable-audio": "ai_media.music.backends.stable_audio:StableAudioBackend",
    "heartmula": "ai_media.music.backends.heartmula:HeartMuLaBackend",
    "yue": "ai_media.music.backends.yue:YuEBackend",
    "demucs": "ai_media.music.backends.demucs_stems:DemucsBackend",
}


def load_backend_class(name: str) -> type[MusicBackend]:
    target = BACKEND_CLASSES.get(name)
    if target is None:
        raise BackendNotReadyError(f"unknown backend {name!r}")
    module_name, _, cls_name = target.partition(":")
    module = importlib.import_module(module_name)
    cls = getattr(module, cls_name)
    assert issubclass(cls, MusicBackend)
    return cls
