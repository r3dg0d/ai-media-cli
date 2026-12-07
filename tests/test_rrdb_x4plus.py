"""Cheap profile regression; Torch and full synthetic checkpoint stay opt-in."""

import math
from pathlib import Path

import pytest

from ai_media.image import rrdb_launcher, rrdb_x4plus


def test_fixed_schema():
    schema = rrdb_x4plus.schema()
    assert len(schema) == 702
    assert sum(math.prod(shape) for shape in schema.values()) == 16_697_987
    assert schema["conv_first.weight"] == (64, 3, 3, 3)
    assert schema["body.22.rdb3.conv5.weight"] == (64, 192, 3, 3)
    assert schema["conv_last.bias"] == (3,)


def test_no_runtime_install_or_fallback(monkeypatch):
    monkeypatch.delenv("AI_MEDIA_RRDB_PYTHON", raising=False)
    with pytest.raises(SystemExit, match="trusted absolute"):
        rrdb_launcher.main()


@pytest.mark.skipif(not hasattr(__import__("os"), "O_NOFOLLOW"), reason="Linux-oriented file checks")
def test_no_symlink_or_fifo_in_runner(tmp_path):
    import os

    p = tmp_path / "regular"
    p.write_bytes(b"data")
    alias = tmp_path / "alias"
    alias.symlink_to(p)
    with pytest.raises(OSError):
        rrdb_x4plus._open(alias, 1024)
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="bounded regular"):
        rrdb_x4plus._open(Path(fifo), 1024)
