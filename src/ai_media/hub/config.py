"""Hub settings: ``~/.config/ai-media/hub.toml`` (all keys optional)."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ai_media.shared.config import xdg_cache_home, xdg_config_home, xdg_data_home

DEFAULTS: dict[str, Any] = {
    "output_dir": "~/Pictures/AI/hub",
    "allowed_input_dirs": ["~/Pictures", "~/Videos", "~/Music", "~/Downloads", "~/Documents"],
    "allowed_output_dirs": ["~/Pictures/AI", "~/Videos/AI", "~/Music/AI"],
    "max_input_file_mb": 2048,
    "gpu_lock_timeout_s": 6 * 3600,
    # Local LLM servers (OpenAI-compatible). Only loopback addresses are used unless allow_remote is true.
    "llm_endpoints": {"ollama": "http://127.0.0.1:11434", "llamacpp": "http://127.0.0.1:8080"},
    "llm_allow_remote": False,
    "gguf_dirs": ["~/models", "~/.cache/llama.cpp", "~/.local/share/ai-media/models/llm"],
    "refresh_timeout_s": 12,
}


def expand(path: str | Path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(path))))


@dataclass
class HubConfig:
    data: dict[str, Any] = field(default_factory=lambda: dict(DEFAULTS))

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    @property
    def output_dir(self) -> Path:
        return expand(self.data["output_dir"])


def config_path() -> Path:
    return xdg_config_home() / "ai-media" / "hub.toml"


def load_hub_config() -> HubConfig:
    data = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    path = config_path()
    if path.is_file():
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        for key, value in raw.items():
            if key not in DEFAULTS:
                raise ValueError(f"{path}: unknown key {key!r}")
            if isinstance(DEFAULTS[key], dict):
                data[key].update(value)
            else:
                data[key] = value
    return HubConfig(data)


def cache_dir() -> Path:
    path = xdg_cache_home() / "ai-media" / "hub"
    path.mkdir(parents=True, exist_ok=True)
    return path


def data_dir() -> Path:
    path = xdg_data_home() / "ai-media"
    path.mkdir(parents=True, exist_ok=True)
    return path
