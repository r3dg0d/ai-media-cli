from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from PIL import Image

from ai_media.shared.diagnostics import main


@pytest.fixture
def setup(tmp_path, xdg_tmp):
    model = tmp_path / "local.gguf"
    model.write_bytes(b"fixture")
    runner = tmp_path / "fake-runner"
    runner.write_text(
        f"#!{sys.executable}\n"
        "from PIL import Image\nimport os, sys, time\n"
        "args = sys.argv[1:]\n"
        "def get(k): return args[args.index(k) + 1]\n"
        "mode = os.environ.get('TEST_IMAGE_MODE', 'ok')\n"
        "if mode == 'split':\n"
        "    assert '-m' not in args and '--offload-to-cpu' in args\n"
        "    assert get('--diffusion-model').endswith('/local.gguf')\n"
        "    assert get('--llm').endswith('/text.gguf')\n"
        "    assert get('--vae').endswith('/vae.safetensors')\n"
        "if mode in ('edit', 'no-op'):\n"
        "    assert get('--strength') == '0.65' and get('--steps') == '4'\n"
        "    assert get('-W') == '128' and get('-H') == '64'\n"
        "    assert get('--init-img') != os.environ['TEST_IMAGE_SOURCE']\n"
        "    assert Image.open(get('--init-img')).getpixel((0,0)) == (255,255,255)\n"
        "    if mode == 'no-op':\n"
        "        Image.open(get('--init-img')).save(get('-o')); sys.exit(0)\n"
        "if mode in ('masked', 'masked-noop'):\n"
        "    assert get('--mask') != os.environ['TEST_EDIT_MASK']\n"
        "    mask = Image.open(get('--mask'))\n"
        "    assert mask.mode == 'L' and mask.size == (128,64)\n"
        "    assert mask.getpixel((64,32)) == 255 and mask.getpixel((0,0)) == 0\n"
        "    if mode == 'masked-noop':\n"
        "        src = Image.open(get('--init-img')).copy()\n"
        "        src.putpixel((0,0), (1,2,3))\n"
        "        src.save(get('-o')); sys.exit(0)\n"
        "if mode == 'slow': time.sleep(10)\n"
        "if mode == 'missing': sys.exit(0)\n"
        "if mode == 'invalid': open(get('-o'), 'wb').write(b'bad'); sys.exit(0)\n"
        "if mode == 'error': print('fixture backend failed'); sys.exit(42)\n"
        "if mode == 'race': open(os.environ['TEST_IMAGE_TARGET'], 'wb').write(b'keep me')\n"
        "Image.new('RGB', (128, 64), (52, 101, 172)).save(get('-o'))\n"
    )
    runner.chmod(0o755)
    dest = tmp_path / "result.png"
    argv = [
        "image",
        "generate",
        "fixture prompt",
        "--model",
        str(model),
        "--output",
        str(dest),
        "--runner",
        str(runner),
        "--device",
        "Vulkan0",
        "--width",
        "128",
        "--height",
        "64",
        "--seed",
        "777",
    ]
    return dest, argv


def test_generate(setup, capsys):
    dest, argv = setup
    main(argv)
    payload = json.loads(capsys.readouterr().out)
    assert payload["seed"] == 777
    assert payload["device"] == "Vulkan0"
    assert payload["output"] == str(dest)
    with Image.open(dest) as image:
        assert image.size == (128, 64)


def test_never_overwrite(setup):
    dest, argv = setup
    dest.write_bytes(b"keep me")
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        main(argv)
    assert dest.read_bytes() == b"keep me"


@pytest.mark.parametrize(
    ("mode", "error"),
    [
        ("missing", "did not produce a PNG"),
        ("invalid", "invalid PNG"),
        ("error", "fixture backend failed"),
        ("slow", "runner exceeded"),
        ("race", "refusing to overwrite"),
    ],
)
def test_fail_closed(setup, monkeypatch, mode, error):
    dest, argv = setup
    monkeypatch.setenv("TEST_IMAGE_MODE", mode)
    monkeypatch.setenv("TEST_IMAGE_TARGET", str(dest))
    with pytest.raises(SystemExit, match=error):
        main([*argv, "--timeout", "1"])
    if mode == "race":
        assert dest.read_bytes() == b"keep me"
    else:
        assert not dest.exists()
    assert not list(dest.parent.glob(".ai-media-image-*"))


def test_no_remote_or_multi_device(setup):
    _, argv = setup
    with pytest.raises(SystemExit, match="existing local"):
        main([*argv, "--model", "https://example.invalid/model.gguf"])
    with pytest.raises(SystemExit, match="select one local device"):
        main([*argv, "--device", "Vulkan0&rpc0"])


def test_local_split_checkpoint(setup, monkeypatch, capsys):
    dest, argv = setup
    text = dest.with_name("text.gguf")
    vae = dest.with_name("vae.safetensors")
    for f in (text, vae):
        f.touch()
    monkeypatch.setenv("TEST_IMAGE_MODE", "split")
    main([*argv, "--text-encoder", str(text), "--vae", str(vae), "--offload-to-cpu"])
    result = json.loads(capsys.readouterr().out)
    assert result["components"] == {"text_encoder": str(text), "vae": str(vae)}
    assert result["offload_to_cpu"] is True and dest.is_file()


def test_split_checkpoint_needs_both_local_distinct_components(setup):
    dest, argv = setup
    with pytest.raises(SystemExit, match="require both"):
        main([*argv, "--text-encoder", "text.gguf"])
    with pytest.raises(SystemExit, match="text encoder must be an existing local"):
        main(
            [
                *argv,
                "--text-encoder",
                "https://example.invalid/text.gguf",
                "--vae",
                "vae.safetensors",
            ]
        )
    wt = dest.with_name("local.gguf")
    with pytest.raises(SystemExit, match="must be distinct"):
        main([*argv, "--text-encoder", str(wt), "--vae", str(wt)])
    assert not dest.exists()


@pytest.fixture
def edit_setup(setup, monkeypatch):
    dest, generation = setup
    source = dest.with_name("source.png")
    original = Image.new("RGBA", (128, 64), (60, 100, 30, 0))
    original.save(source)
    settings = generation[3 : generation.index("--width")]
    argv = ["image", "edit", str(source), "red toy", *settings]
    monkeypatch.setenv("TEST_IMAGE_SOURCE", str(source))
    return source, dest, argv


def test_edit_normalises_snapshot_and_preserves_source(edit_setup, monkeypatch, capsys):
    source, dest, argv = edit_setup
    before = source.read_bytes()
    monkeypatch.setenv("TEST_IMAGE_MODE", "edit")
    main(argv)
    result = json.loads(capsys.readouterr().out)
    assert result["input"] == str(source) and result["strength"] == 0.65
    assert result["output"] == str(dest) and result["width"] == 128
    assert source.read_bytes() == before
    assert not list(dest.parent.glob(".ai-media-image-*"))


def test_edit_refuses_noop(edit_setup, monkeypatch):
    _, dest, argv = edit_setup
    monkeypatch.setenv("TEST_IMAGE_MODE", "no-op")
    with pytest.raises(SystemExit, match="did not change"):
        main(argv)
    assert not dest.exists()


@pytest.mark.parametrize("strength", ["-0.1", "0", "1.2", "nan", "inf", "0.12"])
def test_edit_refuses_unusable_strength(edit_setup, strength):
    _, dest, argv = edit_setup
    with pytest.raises(SystemExit, match="strength"):
        main([*argv, "--strength", strength])
    assert not dest.exists()


@pytest.mark.parametrize("mode", ["corrupt", "wrong geometry", "animated"])
def test_edit_refuses_unsupported_source(edit_setup, mode):
    source, dest, argv = edit_setup
    if mode == "corrupt":
        source.write_bytes(b"invalid")
        expected = "not a valid PNG"
    elif mode == "wrong geometry":
        Image.new("RGB", (129, 64)).save(source)
        expected = "multiples of 64"
    else:
        a, b = (Image.new("RGB", (128, 64), color) for color in ("white", "black"))
        a.save(source, save_all=True, append_images=[b], duration=100)
        expected = "single-frame PNG"
    with pytest.raises(SystemExit, match=expected):
        main(argv)
    assert not dest.exists()


@pytest.fixture
def mask_setup(edit_setup, monkeypatch):
    source, dest, argv = edit_setup
    mask_path = dest.with_name("mask.png")
    mask = Image.new("L", (128, 64))
    mask.putpixel((64, 32), 255)
    mask.putpixel((65, 32), 128)
    mask.save(mask_path)
    monkeypatch.setenv("TEST_EDIT_MASK", str(mask_path))
    return source, dest, mask_path, [*argv, "--mask", str(mask_path)]


def test_mask_passes_native_and_restores_exact_decoded_rgba(mask_setup, monkeypatch, capsys):
    source, dest, mask, argv = mask_setup
    before = source.read_bytes(), mask.read_bytes()
    monkeypatch.setenv("TEST_IMAGE_MODE", "masked")
    main(argv)
    result = json.loads(capsys.readouterr().out)
    assert result["mask_mode"] == "native-and-output-composite"
    assert result["mask"] == str(mask)
    with Image.open(source) as original, Image.open(dest) as edited:
        assert edited.getpixel((0, 0)) == original.getpixel((0, 0)) == (60, 100, 30, 0)
        assert edited.getpixel((64, 32)) == (52, 101, 172, 255)
        assert edited.getpixel((65, 32)) == (56, 101, 101, 128)
    assert (source.read_bytes(), mask.read_bytes()) == before


def test_discarded_outside_only_changes_do_not_count(mask_setup, monkeypatch):
    source, dest, _, argv = mask_setup
    original = Image.new("RGBA", (128, 64), "white")
    original.save(source)
    monkeypatch.setenv("TEST_IMAGE_MODE", "masked-noop")
    with pytest.raises(SystemExit, match="did not change pixels inside the mask"):
        main(argv)
    assert not dest.exists()


@pytest.mark.parametrize("kind", ["size", "RGB", "black", "broken", "animated"])
def test_mask_rejects_invalid_inputs(mask_setup, kind):
    _, dest, mask, argv = mask_setup
    if kind == "size":
        Image.new("L", (64, 64), 255).save(mask)
    elif kind == "RGB":
        Image.new("RGB", (128, 64), "white").save(mask)
    elif kind == "black":
        Image.new("L", (128, 64)).save(mask)
    elif kind == "broken":
        mask.write_bytes(b"bad")
    else:
        a, b = (Image.new("L", (128, 64), value) for value in (0, 255))
        a.save(mask, save_all=True, append_images=[b])
    with pytest.raises(SystemExit, match="mask"):
        main(argv)
    assert not dest.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux cancellation marker")
@pytest.mark.parametrize("inject_error", [False, True])
def test_cancels_during_png_validation_after_runner_exit(setup, monkeypatch, inject_error):
    from ai_media.image.cancellation import request_cancellation
    from ai_media.shared.job_history import list_jobs

    dest, argv = setup
    real_open = Image.open
    seen = []

    def cancel_after_inference(path, *args, **kwargs):
        (job,) = list_jobs(10)
        assert job["state"] == "running" and job["cancellable"]
        assert not dest.exists()
        request_cancellation(job["id"])
        seen.append(job["id"])
        if inject_error:
            raise OSError("injected decode failure after accepted stop")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Image, "open", cancel_after_inference)
    with pytest.raises(SystemExit) as caught:
        main([*argv, "--cancellable"])
    assert caught.value.code == 130
    assert seen and len(set(seen)) == 1
    (state,) = list_jobs(10)
    assert state == {"id": seen[0], "state": "cancelled", "kind": "image"}
    assert not dest.exists() and not list(dest.parent.glob(".ai-media-image-*"))


@pytest.mark.skipif(sys.platform != "linux", reason="Linux cancellation marker")
def test_cancel_after_cutoff_is_refused_at_atomic_link(setup, monkeypatch):
    from ai_media.image.cancellation import request_cancellation
    from ai_media.shared.job_history import list_jobs

    dest, argv = setup
    real_link = os.link
    marks = []

    def try_late_cancel(source, target, *args, **kwargs):
        if target == dest:
            (job,) = list_jobs(10)
            assert job["state"] == "running" and not job.get("cancellable", False)
            with pytest.raises(ValueError, match="no live cancellable"):
                request_cancellation(job["id"])
            marks.append(job["id"])
        return real_link(source, target, *args, **kwargs)

    monkeypatch.setattr(os, "link", try_late_cancel)
    main([*argv, "--cancellable"])
    (state,) = list_jobs(10)
    assert marks and state["id"] == marks[0] and state["state"] == "completed"
    assert dest.is_file()


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="requires procfs for staged-file inspection")
@pytest.mark.parametrize("failure", [False, True])
def test_syncs_verified_staged_png_before_publication(setup, monkeypatch, failure):
    dest, argv = setup
    sync = os.fsync
    observed = []

    def sync_stage(fd):
        path = Path(os.readlink(f"/proc/self/fd/{fd}"))
        if path.name == "image.png" and path.parent.name.startswith(".ai-media-image-"):
            assert not dest.exists()
            with Image.open(path) as image:
                assert image.size == (128, 64)
                image.verify()
            observed.append(path)
            if failure:
                raise OSError("injected PNG sync failure")
        return sync(fd)

    monkeypatch.setattr(os, "fsync", sync_stage)
    if failure:
        with pytest.raises(SystemExit, match="injected PNG sync failure"):
            main(argv)
    else:
        main(argv)
    assert len(observed) == 1
    assert dest.exists() is not failure
    assert not list(dest.parent.glob(".ai-media-image-*"))
