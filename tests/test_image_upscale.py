from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

import pytest
from PIL import Image

from ai_media.shared.diagnostics import main


@pytest.fixture
def fixture(tmp_path, xdg_tmp):
    source = tmp_path / "raw.png"
    Image.new("RGB", (32, 24), "tomato").save(source)
    tensor = tmp_path / "test.safetensors"
    header = json.dumps({"fixture": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}})
    tensor.write_bytes(struct.pack("<Q", len(header)) + header.encode() + struct.pack("<f", 1))
    runner = tmp_path / "stand-in"
    runner.write_text(f"#!{sys.executable}\n" + """
from PIL import Image, PngImagePlugin
import os, time, sys
from pathlib import Path
def v(key): return sys.argv[sys.argv.index(key)+1]
image, result, weights = [Path(v(k)) for k in ('--input','--output','--weights')]
assert image.parent == result.parent == weights.parent
assert weights.stat().st_mode & 0o777 == 0o400
assert v('--device') == 'cpu'
assert os.environ['HF_HUB_OFFLINE'] == os.environ['TRANSFORMERS_OFFLINE'] == '1'
assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
mode = os.environ.get('UPSCALE_FIXTURE','ok')
if mode == 'slow': time.sleep(12)
if mode == 'symlink': result.symlink_to(image); sys.exit(0)
if mode == 'broken': result.write_bytes(b'bad PNG'); sys.exit(0)
if mode == 'race': Path(os.environ['UPSCALE_DEST']).write_bytes(b'prior')
with Image.open(image) as work:
    assert not work.info
    width, height = work.size
    n = 1 if mode == 'wrong-size' else int(v('--scale'))
    meta = PngImagePlugin.PngInfo()
    meta.add_text('ignore', 'fixture only')
    work.resize((width*n,height*n)).save(result,pnginfo=meta)
""")
    runner.chmod(0o700)
    output = tmp_path / "out.png"
    digest = hashlib.sha256(tensor.read_bytes()).hexdigest()
    args = ["image", "upscale", str(source), "-o", str(output), "--runner", str(runner),
            "--weights", str(tensor), "--weights-sha256", digest, "--scale", "2", "--timeout", "1"]
    return args, source, tensor, output


def test_upscale_adapter_verifies_rgb_and_redacts_staged_metadata(fixture, capsys):
    args, source, weights, output = fixture
    preserved = (source.read_bytes(), weights.read_bytes())
    main(args)
    report = json.loads(capsys.readouterr().out)
    assert report["device_requested"] == "cpu" and not report["learned_inference_verified"]
    assert report["sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    with Image.open(output) as image:
        assert image.size == (64, 48) and "ignore" not in image.info
    assert preserved == (source.read_bytes(), weights.read_bytes())
    assert not list(output.parent.glob(".image-upscale-*"))


@pytest.mark.parametrize("flavor", ["wrong-size", "broken", "symlink", "race", "slow", "hash",
                                   "overlap", "foreign-type"])
def test_upscale_never_publishes_unverified_or_racing_result(fixture, monkeypatch, flavor):
    args, _, weights, output = fixture
    monkeypatch.setenv("UPSCALE_FIXTURE", flavor)
    monkeypatch.setenv("UPSCALE_DEST", str(output))
    if flavor == "hash":
        args[args.index("--weights-sha256") + 1] = "0" * 64
        expected = "does not match"
    elif flavor in {"overlap", "foreign-type"}:
        dtype = "PYTORCH_PICKLE" if flavor == "foreign-type" else "F32"
        header = {k: {"dtype": dtype, "shape": [1], "data_offsets": [0, 4]} for k in ("a", "b")}
        raw = json.dumps(header).encode()
        malformed = struct.pack("<Q", len(raw)) + raw + b"ABCD"
        weights.write_bytes(malformed)
        args[args.index("--weights-sha256") + 1] = hashlib.sha256(malformed).hexdigest()
        expected = "safetensors"
    elif flavor == "slow":
        expected = "exceeded"
    elif flavor == "race":
        expected = "refusing to overwrite"
    elif flavor == "wrong-size":
        expected = "requested scale"
    else:
        expected = "runner.png|identify image"
    with pytest.raises(SystemExit, match=expected):
        main(args)
    assert not list(output.parent.glob(".image-upscale-*"))
    if flavor == "race":
        assert output.read_bytes() == b"prior"
    else:
        assert not output.exists()
