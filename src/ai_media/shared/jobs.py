"""XDG cache job directories and JSON state files."""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_media.shared.config import xdg_cache_home
from ai_media.shared.job_history import local_owner


def jobs_root(tool: str) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", tool):
        raise ValueError("invalid local job tool name")
    root = xdg_cache_home() / "ai-media" / "jobs" / tool
    root.mkdir(parents=True, exist_ok=True)
    return root


@dataclass
class Job:
    tool: str
    job_id: str
    status: str = "created"
    created_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    updated_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    meta: dict[str, Any] = field(default_factory=dict)
    stages: list[dict[str, Any]] = field(default_factory=list)
    owner: dict[str, Any] | None = None

    @property
    def dir(self) -> Path:
        if not re.fullmatch(r"[0-9a-f]{12}", self.job_id):
            raise FileNotFoundError("invalid local job ID")
        directory = jobs_root(self.tool) / self.job_id
        if directory.is_symlink():
            raise FileNotFoundError("invalid local job directory")
        return directory

    def state_path(self) -> Path:
        return self.dir / "state.json"

    def save(self) -> Path:
        self.updated_at = datetime.now(UTC).isoformat()
        self.dir.mkdir(parents=True, exist_ok=True)
        data = {
            "tool": self.tool,
            "job_id": self.job_id,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "meta": self.meta,
            "stages": self.stages,
            "owner": self.owner,
        }
        path = self.state_path()
        # A reader either sees the previous complete status or the new one.
        # Failed serialization/replacement must leave the old state untouched.
        pending = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                             prefix=".state-", delete=False) as file:
                pending = Path(file.name)
                json.dump(data, file, indent=2)
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())
            os.replace(pending, path)
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)
        return path

    def add_stage(self, name: str, status: str, **extra: Any) -> None:
        entry = {"name": name, "status": status, **extra}
        self.stages.append(entry)
        self.status = status if status in {"failed", "cancelled"} else self.status
        if status == "running":
            self.status = "running"
        if status == "done" and name == self.stages[-1]["name"]:
            # caller may set completed explicitly
            pass
        self.save()

    @contextmanager
    def cancel_on_interrupt(self) -> Iterator[None]:
        """Persist cancellation of active work, then preserve the interrupt."""
        try:
            yield
        except KeyboardInterrupt:
            if self.status not in {"completed", "done", "planned", "dry_run"}:
                try:
                    self.add_stage("interrupt", "cancelled")
                except Exception as error:
                    # Storage errors must not hide the original cancellation.
                    print(f"warning: could not record cancelled job: {error}", file=sys.stderr)
            raise

    @classmethod
    def create(cls, tool: str, **meta: Any) -> Job:
        job = cls(tool=tool, job_id=uuid.uuid4().hex[:12], meta=dict(meta), owner=local_owner())
        job.save()
        return job

    @classmethod
    def load(cls, tool: str, job_id: str) -> Job:
        path = cls(tool=tool, job_id=job_id).state_path()
        if path.is_symlink():
            raise FileNotFoundError("invalid local job state")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("tool") != tool or data.get("job_id") != job_id:
            raise FileNotFoundError("local job state does not match its ID")
        return cls(
            tool=data["tool"],
            job_id=data["job_id"],
            status=data.get("status", "unknown"),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            meta=data.get("meta", {}),
            stages=data.get("stages", []),
            owner=data.get("owner"),
        )
