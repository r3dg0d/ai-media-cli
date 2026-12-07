"""Read-only integrity check for an already-published 3dai GLB."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import struct
from contextlib import ExitStack
from pathlib import Path
from typing import Any, BinaryIO

from .config import xdg_cache_home

_JOB_ID = re.compile(r"[0-9a-f]{12}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_MAX_STATE = 128 * 1024
_MAX_MANIFEST = 16 * 1024
_MAX_GLB = 128 * 1024 * 1024
_HEADER = struct.Struct("<4sII")


def _owned(info: os.stat_result) -> bool:
    return info.st_uid == os.geteuid() and not info.st_mode & 0o022


def _directory(stack: ExitStack, name: str | Path, parent: int | None) -> int:
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    stack.callback(os.close, fd)
    if not _owned(os.fstat(fd)):
        raise ValueError("unsafe artifact directory ownership or permissions")
    return fd


def _file(
    stack: ExitStack,
    name: str,
    directory: int,
    max_size: int,
) -> tuple[BinaryIO, os.stat_result]:
    before = os.stat(name, dir_fd=directory, follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode) or not _owned(before) or before.st_nlink != 1:
        raise ValueError("unsafe artifact file type, ownership or permissions")
    if not 0 < before.st_size <= max_size:
        raise ValueError("artifact or metadata exceeds its verification size limit")
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    stream = stack.enter_context(os.fdopen(fd, "rb"))
    _unchanged(stream, name, directory, before)
    return stream, before


def _identity(info: os.stat_result) -> tuple[int, ...]:
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_uid,
        info.st_nlink,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _unchanged(
    stream: BinaryIO,
    name: str,
    directory: int,
    before: os.stat_result,
) -> None:
    candidate = os.stat(name, dir_fd=directory, follow_symlinks=False)
    identity = _identity(before)
    if _identity(os.fstat(stream.fileno())) != identity or _identity(candidate) != identity:
        raise ValueError("artifact changed during verification")


def _metadata(stream: BinaryIO, max_size: int) -> dict[str, Any]:
    raw = stream.read(max_size + 1)
    if len(raw) > max_size:
        raise ValueError("artifact metadata exceeds its verification size limit")
    try:
        doc = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError("invalid artifact metadata") from exc
    if not isinstance(doc, dict):
        raise ValueError("invalid artifact metadata")
    return doc


def _digest(stream: BinaryIO, count: int) -> str:
    header = stream.read(_HEADER.size)
    if len(header) != _HEADER.size or _HEADER.unpack(header) != (b"glTF", 2, count):
        raise ValueError("invalid GLB 2 header or declared length")
    digest = hashlib.sha256(header)
    remaining = count - len(header)
    while remaining:
        block = stream.read(min(remaining, 1024 * 1024))
        if not block:
            raise ValueError("artifact ended early during verification")
        digest.update(block)
        remaining -= len(block)
    if stream.read(1):
        raise ValueError("artifact grew during verification")
    return digest.hexdigest()


def verify_artifact(job_id: str) -> dict[str, object]:
    if not _JOB_ID.fullmatch(job_id):
        raise ValueError("invalid 3dai job ID")
    if os.name != "posix":
        raise ValueError("local artifact verification is available on POSIX only")
    try:
        with ExitStack() as stack:
            directory = _directory(stack, xdg_cache_home(), None)
            links = []
            for name in ("ai-media", "jobs", "3dai", job_id):
                parent = directory
                directory = _directory(stack, name, parent)
                links.append((name, parent, directory))
            state, state_at_open = _file(stack, "state.json", directory, _MAX_STATE)
            job = _metadata(state, _MAX_STATE)
            if (job.get("tool"), job.get("job_id"), job.get("status")) != (
                "3dai",
                job_id,
                "done",
            ):
                raise ValueError("no completed 3dai artifact with that ID")
            assets = _directory(stack, "asset", directory)
            manifest_file, manifest_at_open = _file(
                stack,
                "manifest.json",
                assets,
                _MAX_MANIFEST,
            )
            manifest = _metadata(manifest_file, _MAX_MANIFEST)
            expected, count = manifest.get("sha256"), manifest.get("size")
            if (
                manifest.get("file") != "model.glb"
                or manifest.get("format") != "glb"
                or not isinstance(expected, str)
                or not _SHA256.fullmatch(expected)
                or type(count) is not int
                or not _HEADER.size < count <= _MAX_GLB
            ):
                raise ValueError("invalid or over-limit GLB integrity manifest")
            glb, glb_at_open = _file(stack, "model.glb", assets, _MAX_GLB)
            if glb_at_open.st_size != count:
                raise ValueError("artifact size does not match the manifest")
            if _digest(glb, count) != expected:
                raise ValueError("artifact digest does not match the manifest")
            _unchanged(state, "state.json", directory, state_at_open)
            _unchanged(manifest_file, "manifest.json", assets, manifest_at_open)
            _unchanged(glb, "model.glb", assets, glb_at_open)
            links.append(("asset", directory, assets))
            for name, parent, opened in links:
                entry = os.stat(name, dir_fd=parent, follow_symlinks=False)
                prior = os.fstat(opened)
                if (
                    not stat.S_ISDIR(entry.st_mode)
                    or not _owned(entry)
                    or (entry.st_dev, entry.st_ino) != (prior.st_dev, prior.st_ino)
                ):
                    raise ValueError("artifact directory changed during verification")
    except OSError as exc:
        raise ValueError("no readable completed 3dai artifact with that ID") from exc
    return {
        "schema": 1,
        "id": job_id,
        "kind": "3dai",
        "status": "verified",
        "format": "glb",
        "bytes": count,
        "sha256": expected,
    }
