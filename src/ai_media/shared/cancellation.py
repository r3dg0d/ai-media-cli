"""Private cooperative stop requests for opted-in controllers, never PID signaling."""

from __future__ import annotations

import os
import re
import stat
import sys
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager

from ai_media.shared.config import xdg_cache_home

_MARKER = "cancel.control"
_ID = re.compile(r"[0-9a-f]{12}\Z")
CANCELLABLE_KINDS = ("image", "wan", "3dai")


def _refused(kind: str) -> str:
    return f"no live cancellable {kind} job with that ID"


class JobCancelled(RuntimeError):
    """A supported controller accepted and handled a stop request."""


@contextmanager
def _job_directory(job_id: str, kind: str) -> Iterator[int]:
    if sys.platform != "linux":
        raise ValueError(f"{kind} job cancellation is available on Linux only")
    if kind not in CANCELLABLE_KINDS:
        raise ValueError("unsupported cancellation job kind")
    if not _ID.fullmatch(job_id):
        raise ValueError(f"invalid {kind} job ID")
    dirs = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        parent = os.open(xdg_cache_home(), os.O_RDONLY | os.O_DIRECTORY)
        stack.callback(os.close, parent)
        for name in ("ai-media", "jobs", kind, job_id):
            parent = os.open(name, dirs, dir_fd=parent)
            stack.callback(os.close, parent)
            info = os.fstat(parent)
            if info.st_uid != os.geteuid() or info.st_mode & 0o022:
                raise ValueError(_refused(kind))
        yield parent


def _marker_matches(directory: int, fd: int) -> bool:
    opened = os.fstat(fd)
    try:
        entry = os.stat(_MARKER, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return (
        stat.S_ISREG(opened.st_mode)
        and opened.st_uid == os.geteuid()
        and opened.st_nlink == 1
        and not opened.st_mode & 0o077
        and (opened.st_ino, opened.st_dev) == (entry.st_ino, entry.st_dev)
    )


class CancellationControl:
    def __init__(self, directory: int, fd: int) -> None:
        self.directory = directory
        self.fd = fd
        self.closed = False

    def requested(self) -> bool:
        return os.pread(self.fd, 1, 0) == b"1"

    def finish(self) -> bool:
        if self.closed:
            return False
        import fcntl

        # Serialize retirement with a request. A writer with an earlier
        # descriptor checks the directory entry again under this same lock.
        deadline = time.monotonic() + 0.25
        locked = False
        while not locked:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.01)
        try:
            matches = _marker_matches(self.directory, self.fd)
            if matches:
                os.unlink(_MARKER, dir_fd=self.directory)
            # A suspended client must not block cleanup or race a successful
            # publication; uncertainty at retirement is treated as cancelled.
            return not locked or not matches or self.requested()
        finally:
            self.closed = True
            if locked:
                fcntl.flock(self.fd, fcntl.LOCK_UN)


@contextmanager
def offer_cancellation(job_id: str, *, kind: str = "image") -> Iterator[CancellationControl]:
    with _job_directory(job_id, kind) as directory:
        fd = os.open(
            _MARKER,
            os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=directory,
        )
        control = CancellationControl(directory, fd)
        try:
            os.write(fd, b"0")
            yield control
        finally:
            try:
                control.finish()
            finally:
                os.close(fd)


def cancellation_offered(job_id: str, *, kind: str = "image") -> bool:
    try:
        with _job_directory(job_id, kind) as directory:
            fd = os.open(
                _MARKER,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                dir_fd=directory,
            )
            try:
                return (
                    _marker_matches(directory, fd)
                    and os.fstat(fd).st_size == 1
                    and os.pread(fd, 1, 0) in (b"0", b"1")
                )
            finally:
                os.close(fd)
    except (OSError, ValueError):
        return False


def request_cancellation(job_id: str, *, kind: str = "image") -> None:
    if sys.platform != "linux":
        raise ValueError(f"{kind} job cancellation is available on Linux only")
    import fcntl

    from ai_media.shared.job_history import _read_state, _state

    try:
        with _job_directory(job_id, kind) as directory:
            fd = os.open(_MARKER, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            try:
                if not _marker_matches(directory, fd):
                    raise ValueError(_refused(kind))
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                doc = _read_state(directory, job_id, kind)
                if (
                    doc is None
                    or _state(doc) != "running"
                    or not _marker_matches(directory, fd)
                    or os.fstat(fd).st_size != 1
                    or os.pread(fd, 1, 0) not in (b"0", b"1")
                ):
                    raise ValueError(_refused(kind))
                if os.pwrite(fd, b"1", 0) != 1:
                    raise ValueError(_refused(kind))
            finally:
                os.close(fd)
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError(_refused(kind)) from exc
