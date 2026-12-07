from __future__ import annotations

import hashlib
import json
import os

import pytest
from PIL import Image, PngImagePlugin

from ai_media.image import resize
from ai_media.shared.diagnostics import main


def test_cpu_resize_preserves_alpha_strips_metadata_and_repeats(tmp_path, xdg_tmp, capsys):
    src = tmp_path / "alpha.png"
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    with Image.new("RGBA", (32, 17), (50, 90, 150, 110)) as image:
        note = PngImagePlugin.PngInfo()
        note.add_text("private", "synthetic fixture")
        image.save(src, pnginfo=note)
    before = src.read_bytes()
    for output in (a, b):
        main(["image", "resize", str(src), "--scale", "3", "-o", str(output)])
        result = json.loads(capsys.readouterr().out)
        assert result["learned_model"] is False and result["mode"] == "RGBA"
        assert (result["width"], result["height"]) == (96, 51)
        assert result["sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    with Image.open(a) as output:
        assert output.getpixel((42, 25))[3] == 110
        assert "private" not in output.info
    assert a.read_bytes() == b.read_bytes() and src.read_bytes() == before


def test_cpu_resize_honors_orientation_and_refuses_animation(tmp_path):
    src, out = tmp_path / "sideways.jpg", tmp_path / "up.png"
    with Image.new("RGB", (27, 11), "blue") as image:
        exif = Image.Exif()
        exif[274] = 6
        image.save(src, exif=exif)
    result = resize.resize_still(str(src), str(out), scale=2, method="bicubic")
    assert (result["width"], result["height"]) == (22, 54)
    with Image.open(out) as image:
        assert not image.getexif() and image.size == (22, 54)
    animated = tmp_path / "multi.png"
    with Image.new("RGB", (20, 20), "blue") as one, Image.new("RGB", (20, 20), "red") as two:
        one.save(animated, save_all=True, append_images=[two], duration=50, loop=0)
    with pytest.raises(ValueError, match="one still"):
        resize.resize_still(str(animated), str(tmp_path / "bad.png"), scale=2)


def test_cpu_resize_refuses_racing_output_and_interrupt_cleans(tmp_path, monkeypatch):
    src, dest = tmp_path / "fixture.png", tmp_path / "out.png"
    Image.new("RGB", (16, 16), "orange").save(src)
    os_link = os.link

    def racer(stage, output, **kwargs):
        output.write_bytes(b"existing from another writer")
        return os_link(stage, output, **kwargs)

    monkeypatch.setattr(resize.os, "link", racer)
    with pytest.raises(ValueError, match="refusing to overwrite"):
        resize.resize_still(str(src), str(dest), scale=2)
    assert dest.read_bytes() == b"existing from another writer"
    assert not list(tmp_path.glob(".image-resize-*"))
    dest.unlink()
    monkeypatch.setattr(resize.os, "link", os_link)
    def interrupt(*_a, **_kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(Image.Image, "save", interrupt)
    with pytest.raises(SystemExit) as exit_info:
        main(["image", "resize", str(src), "--scale", "2", "-o", str(dest)])
    assert exit_info.value.code == 130 and not dest.exists()
    assert not list(tmp_path.glob(".image-resize-*"))


def test_cpu_resize_bounded_before_decode_and_fails_on_writerless_fifo(tmp_path, monkeypatch):
    src, dest = tmp_path / "fixture.png", tmp_path / "out.png"
    Image.new("RGB", (18, 18), "orange").save(src)
    monkeypatch.setattr(resize, "_MAX_OUTPUT_PIXELS", 200)
    with pytest.raises(ValueError, match="would exceed"):
        resize.resize_still(str(src), str(dest), scale=2)
    assert not dest.exists()
    fifo = tmp_path / "pipe.png"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="regular file"):
        resize.resize_still(str(fifo), str(dest), scale=2)


def test_cpu_resize_refuses_explicit_16_bit_png(tmp_path):
    source, output = tmp_path / "16bit.png", tmp_path / "preview.png"
    Image.new("I;16", (12, 12), 20000).save(source)
    with pytest.raises(ValueError, match="higher bit depth"):
        resize.resize_still(str(source), str(output), scale=2)
    assert not output.exists()
