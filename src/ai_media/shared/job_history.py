"""Read bounded, redacted summaries without creating or mutating local jobs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import sys
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import xdg_cache_home

_TOOLS = ("image", "3dai", "editvideo", "wan")
_ID = re.compile(r"[0-9a-f]{12}\Z")
_MAX_STATE = 128 * 1024
_MAX_ENTRIES_PER_TOOL = 256
_TERMINAL = {
    "completed": "completed",
    "done": "completed",
    "failed": "failed",
    "cancelled": "cancelled",
    "planned": "planned",
    "dry_run": "planned",
}
_ACTIVE = {
    "created",
    "running",
    "init",
    "ingest",
    "reconstruct",
    "retopo",
    "uv",
    "bake",
    "texture",
    "critique",
    "package",
}


def _process(pid: int) -> tuple[int, str]:
    line = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    fields = line.rsplit(")", 1)[1].split()  # process names may contain spaces or parentheses
    return int(fields[19]), fields[0]  # fields 22 (starttime) and 3 (state)


def _scope() -> tuple[str, str]:
    return (
        Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip(),
        os.readlink("/proc/self/ns/pid"),
    )


def _machine_marker() -> str | None:
    try:
        machine = Path("/etc/machine-id").read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return None
    if not re.fullmatch(r"[0-9a-f]{32}", machine) or machine == "0" * 32:
        return None
    return hashlib.sha256(f"ai-media-job-owner:{machine}".encode("ascii")).hexdigest()


def local_owner() -> dict[str, str | int] | None:
    if sys.platform != "linux":
        return None
    try:
        boot, namespace = _scope()
        pid = os.getpid()
        ticks, _ = _process(pid)
    except (OSError, ValueError, IndexError):
        return None
    owner = {"pid": pid, "boot": boot, "namespace": namespace, "start_ticks": ticks}
    if marker := _machine_marker():
        owner["machine_marker"] = marker
    return owner


def _state(doc: dict[str, Any]) -> str:
    raw = doc.get("status")
    if not isinstance(raw, str):
        return "unknown"
    if raw in _TERMINAL:
        return _TERMINAL[raw]
    if raw not in _ACTIVE:
        return "unknown"
    owner = doc.get("owner")
    if not isinstance(owner, dict) or sys.platform != "linux":
        return "unknown"
    pid = owner.get("pid")
    ticks = owner.get("start_ticks")
    if type(pid) is not int or not 0 < pid < 2**31 or type(ticks) is not int or ticks < 0:
        return "unknown"
    try:
        boot, namespace = _scope()
        recorded_boot = owner.get("boot")
        if boot != recorded_boot:
            marker = _machine_marker()
            if (marker and marker == owner.get("machine_marker") and isinstance(recorded_boot, str)
                    and re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", recorded_boot)):
                return "interrupted"
            return "unknown"
        if namespace != owner.get("namespace"):
            return "unknown"
    except (OSError, ValueError):
        return "unknown"
    try:
        actual, state = _process(pid)
    except FileNotFoundError:
        return "interrupted"
    except (OSError, ValueError, IndexError):
        return "unknown"
    return "interrupted" if actual != ticks or state in ("Z", "X", "x") else "running"


def _read(directory: int, job_id: str, tool: str) -> dict[str, Any] | None:
    dirs = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        job = os.open(job_id, dirs, dir_fd=directory)
        stack.callback(os.close, job)
        return _read_state(job, job_id, tool)


def _read_state(job: int, job_id: str, tool: str) -> dict[str, Any] | None:
    fd = os.open("state.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=job)
    with os.fdopen(fd, "rb") as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_STATE:
            return None
        raw = f.read(_MAX_STATE + 1)
    if len(raw) > _MAX_STATE:
        return None
    doc = json.loads(raw)
    if isinstance(doc, dict) and (doc.get("tool"), doc.get("job_id")) == (tool, job_id):
        return doc
    return None


def _updated(doc: dict[str, Any]) -> datetime:
    raw = doc.get("updated_at")
    try:
        date = datetime.fromisoformat(raw) if isinstance(raw, str) else None
        if date is not None and date.tzinfo is not None:
            return date.astimezone(UTC)
    except (ValueError, OverflowError):
        pass
    return datetime.min.replace(tzinfo=UTC)


@dataclass
class JobScan:
    jobs: list[dict[str, object]]
    scan_limited: bool = False
    has_more: bool = False

    def payload(self) -> dict[str, object]:
        result: dict[str, object] = {"schema": 1, "jobs": self.jobs}
        if self.scan_limited:
            result["scan_limited"] = True
        if self.has_more:
            result["has_more"] = True
        return result


def _names(directory: int) -> list[str] | None:
    names = []
    with os.scandir(directory) as entries:
        for i, entry in enumerate(entries):
            if i == _MAX_ENTRIES_PER_TOOL:
                # readdir order is filesystem-specific. Do not use a prefix
                # as a sample of this tool's newest records.
                return None
            if _ID.fullmatch(entry.name):
                names.append(entry.name)
    return names


def scan_jobs(limit: int = 10) -> JobScan:
    if not 1 <= limit <= 50:
        raise ValueError("jobs limit must be 1–50")
    if os.name != "posix":
        return JobScan([], scan_limited=True)
    dirs = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    found: list[tuple[datetime, str, str, str]] = []
    partial = False
    with ExitStack() as stack:
        try:
            cache = os.open(xdg_cache_home(), os.O_RDONLY | os.O_DIRECTORY)
            stack.callback(os.close, cache)
            app = os.open("ai-media", dirs, dir_fd=cache)
            stack.callback(os.close, app)
            jobs = os.open("jobs", dirs, dir_fd=app)
            stack.callback(os.close, jobs)
        except FileNotFoundError:
            return JobScan([])
        except OSError:
            return JobScan([], scan_limited=True)

        for kind in _TOOLS:
            try:
                with ExitStack() as tool_stack:
                    directory = os.open(kind, dirs, dir_fd=jobs)
                    tool_stack.callback(os.close, directory)
                    names = _names(directory)
                    if names is None:
                        partial = True
                        continue
                    for job_id in names:
                        try:
                            doc = _read(directory, job_id, kind)
                            if doc is not None:
                                found.append((_updated(doc), job_id, kind, _state(doc)))
                        except PermissionError:
                            partial = True
                        except (OSError, ValueError, RecursionError):
                            continue
            except FileNotFoundError:
                continue
            except OSError:
                partial = True
    found.sort(reverse=True)
    from ai_media.shared.cancellation import CANCELLABLE_KINDS, cancellation_offered

    rows: list[dict[str, object]] = []
    for _, job_id, kind, state in found[:limit]:
        row: dict[str, object] = {"id": job_id, "state": state, "kind": kind}
        if kind in CANCELLABLE_KINDS and state == "running" and cancellation_offered(job_id, kind=kind):
            row["cancellable"] = True
        rows.append(row)
    return JobScan(rows, scan_limited=partial, has_more=len(found) > limit)


def list_jobs(limit: int = 10) -> list[dict[str, object]]:
    """Compatibility helper for callers only interested in known rows."""
    return scan_jobs(limit).jobs
