"""Opt-in, Linux advisory coordination for local model processes."""

from __future__ import annotations

import fcntl
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


class GpuBusyError(RuntimeError):
    """Another cooperating local process currently owns the shared reservation."""


def _validated_directory(info: os.stat_result, *, leaf: bool) -> bool:
    euid = os.geteuid()
    # Sticky parents (for example /tmp) protect entries owned by us or root.
    # Elsewhere do not traverse a directory an unrelated user could replace.
    if leaf:
        return info.st_uid == euid and not info.st_mode & 0o022
    return info.st_uid in {0, euid} and (
        not info.st_mode & 0o022 or bool(info.st_mode & stat.S_ISVTX)
    )


@contextmanager
def _lock_directory(path: Path) -> Iterator[int]:
    path = path.expanduser().absolute()
    if ".." in path.parts or len(path.parts) <= 1:
        raise ValueError("unsafe GPU lock directory")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(path.anchor, flags)
    try:
        # The namespace root itself cannot be replaced relative to a parent.
        # A Nix/user-namespace root can have an unmapped owner (e.g. 65534).
        # Still require safe root permissions and validate every named child.
        root_mode = os.fstat(fd).st_mode
        if root_mode & 0o022 and not root_mode & stat.S_ISVTX:
            raise ValueError("unsafe GPU lock root permissions")
        for index, part in enumerate(path.parts[1:], 1):
            try:
                child = os.open(part, flags, dir_fd=fd)
            except FileNotFoundError:
                try:
                    os.mkdir(part, mode=0o700, dir_fd=fd)
                except FileExistsError:
                    pass
                child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
            if not _validated_directory(os.fstat(fd), leaf=index == len(path.parts) - 1):
                raise ValueError("unsafe GPU lock directory ownership or permissions")
        yield fd
    finally:
        os.close(fd)


@contextmanager
def reserve_gpu() -> Iterator[int]:
    """Share the existing music lock, without trusting or modifying its contents."""
    from ai_media.music.paths import data_dir

    with _lock_directory(data_dir()) as directory:
        name = "gpu.lock"
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        # Check before open to avoid opening a known non-regular object; check
        # the descriptor again to close rename/race gaps.
        try:
            before = os.stat(name, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            try:
                fd = os.open(name, flags | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
            except FileExistsError:
                fd = os.open(name, flags, dir_fd=directory)
        else:
            if not stat.S_ISREG(before.st_mode):
                raise ValueError("unsafe GPU lock file: expected a regular file")
            fd = os.open(name, flags, dir_fd=directory)
        try:
            info = os.fstat(fd)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.geteuid()
                or info.st_nlink != 1
                or info.st_mode & 0o022
            ):
                raise ValueError("unsafe GPU lock file ownership, link count, or permissions")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise GpuBusyError(
                    "GPU reservation busy; another job holds the shared music/Wan lock"
                ) from exc
            current = os.stat(name, dir_fd=directory, follow_symlinks=False)
            if (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino):
                raise ValueError("GPU lock file changed during acquisition")
            yield fd
        finally:
            # No unlink, truncate or explicit unlock: if a runner inherited
            # the open description, it may still be using the reservation.
            os.close(fd)
