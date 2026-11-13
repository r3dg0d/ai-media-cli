"""File-scope policy and audit log for hub requests (MCP callers are untrusted agents)."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from ai_media.hub.config import HubConfig, cache_dir, expand
from ai_media.hub.errors import InvalidRequest, SecurityError

_LOCK = threading.Lock()
SENSITIVE = ("prompt", "lyrics", "negative_prompt", "messages", "content", "system", "text")


def _inside(path: Path, roots: list[Path]) -> bool:
    return any(path == root or root in path.parents for root in roots)


class Policy:
    def __init__(self, cfg: HubConfig) -> None:
        self.cfg = cfg
        self.output_roots = [
            expand(p).resolve() for p in [cfg["output_dir"], *cfg["allowed_output_dirs"]]
        ]
        self.input_roots = self.output_roots + [
            expand(p).resolve() for p in cfg["allowed_input_dirs"]
        ]
        self.max_input_bytes = int(cfg["max_input_file_mb"]) * 1024**2

    @staticmethod
    def _clean(raw: Any) -> str:
        if not isinstance(raw, str) or not raw.strip():
            raise InvalidRequest("path must be a non-empty string")
        if "\x00" in raw:
            raise SecurityError("path contains a NUL byte")
        if "://" in raw.split("/")[0] + "//" and raw.split(":", 1)[0].lower() in (
            "http",
            "https",
            "file",
            "ftp",
            "s3",
        ):
            raise SecurityError("URLs are not accepted; pass a local path")
        return raw.strip()

    def resolve_input(self, raw: str) -> Path:
        path = expand(self._clean(raw))
        if not path.is_absolute():
            path = self.output_roots[0] / path
        path = path.resolve()
        if not _inside(path, self.input_roots):
            raise SecurityError(
                f"input {path} is outside the allowed input directories",
                hint="allowed: "
                + ", ".join(map(str, self.input_roots))
                + " (edit allowed_input_dirs in ~/.config/ai-media/hub.toml)",
            )
        if not path.is_file():
            raise InvalidRequest(f"input file not found: {path}")
        if path.stat().st_size > self.max_input_bytes:
            raise SecurityError(f"input exceeds {self.max_input_bytes // 1024**2} MB")
        return path

    def resolve_output(self, raw: str | None) -> Path | None:
        if not raw:
            return None
        path = expand(self._clean(raw))
        if not path.is_absolute():
            path = self.output_roots[0] / path
        if path.is_symlink():
            raise SecurityError(f"refusing to write through symlink {path}")
        path = path.resolve()
        if not _inside(path, self.output_roots):
            raise SecurityError(
                f"output {path} is outside the allowed output directories",
                hint="allowed: " + ", ".join(map(str, self.output_roots)),
            )
        if path.exists():
            raise InvalidRequest(f"output {path} already exists; choose a new name")
        return path


def redact(value: Any, key: str = "") -> Any:
    """Audit-safe view of arguments: prompts and message bodies become lengths, never content."""
    if isinstance(value, dict):
        return {k: redact(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v, key) for v in value[:20]]
    if isinstance(value, str) and (key in SENSITIVE or len(value) > 200):
        return f"<{len(value)} chars>"
    return value


def audit(tool: str, arguments: dict[str, Any], outcome: str, detail: Any = None) -> None:
    record = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "pid": os.getpid(),
        "tool": tool,
        "arguments": redact(arguments),
        "outcome": outcome,
    }
    if detail is not None:
        record["detail"] = redact(detail)
    with _LOCK, (cache_dir() / "audit.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=str) + "\n")
