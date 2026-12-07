import hashlib
import json
import os
import subprocess
import sys

import pytest

from tests.test_portable_gltf import _digest, _verified_bundle

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="portable glTF verification uses Linux reads")


def invoke(bundle, record):
    env = dict(os.environ)
    if binary := env.get("GLTF_TEST_PACKAGE"):
        command = [binary + "/bin/3dai"]
        env.pop("PYTHONPATH", None)
    else:
        command = [sys.executable, "-m", "ai_media.threedai.cli"]
    return subprocess.run([*command, "verify-gltf", str(bundle), "--trusted-manifest", str(record)],
                          env=env, capture_output=True, text=True, timeout=8)


def prepared(tmp_path):
    source, bundle, receipt = _verified_bundle(tmp_path)
    pin = tmp_path / "known-manifest.json"
    pin.write_bytes((bundle / "manifest.json").read_bytes())
    source.unlink()
    return bundle, pin, receipt


def test_consumer_can_verify_moved_artifact_read_only(tmp_path):
    bundle, pin, expected = prepared(tmp_path)
    bundle = bundle.rename(tmp_path / "received geometry")
    before = {p: (p.stat().st_mtime_ns, _digest(p)) for p in (*bundle.iterdir(), pin)}
    result = invoke(bundle, pin)
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    assert receipt == {"schema": 1, "verified": True, "format": expected["format"],
                       "trusted_manifest_sha256": _digest(pin), "input_sha256": expected["input_sha256"],
                       "files": expected["files"], "embedded_textures": 1,
                       "scope": "trusted fixed companion bytes and bounded resource layout"}
    assert str(tmp_path) not in result.stdout and not result.stderr
    assert before == {p: (p.stat().st_mtime_ns, _digest(p)) for p in before}
    assert set(tmp_path.iterdir()) == {bundle, pin}
    print("Consumer receipt " + json.dumps(receipt, sort_keys=True))


@pytest.mark.parametrize(("mutation", "expected"), [
    ("internal", "must be separate"), ("hardlink", "hardlink"), ("trust_symlink", "symbolic links"),
    ("bundle_symlink", "not a directory"), ("member_symlink", "symbolic links"),
    ("manifest_symlink", "symbolic links"), ("member_fifo", "bounded regular"),
    ("extra", "exactly"), ("missing", "exactly"), ("local_manifest", "differs from the trusted copy"),
    ("shortened_bin", "size differs"), ("changed_bin", "sha-256 differs"),
    ("changed_descriptor", "sha-256 differs"), ("manifest_oversize", "bounded regular"),
])
def test_quarantines_untrusted_layout_and_mutation(tmp_path, mutation, expected):
    bundle, pin, _ = prepared(tmp_path)
    ship, data, doc = [bundle / n for n in ("manifest.json", "model.bin", "model.gltf")]
    if mutation in ("internal", "hardlink"):
        if mutation == "internal":
            pin = ship
        else:
            pin.unlink()
            pin.hardlink_to(ship)
    if mutation == "trust_symlink":
        alias = tmp_path / "record-link"
        alias.symlink_to(pin)
        pin = alias
    if mutation == "bundle_symlink":
        alias = tmp_path / "bundle-link"
        alias.symlink_to(bundle, target_is_directory=True)
        bundle = alias
    if mutation in ("member_symlink", "manifest_symlink"):
        target = data if mutation == "member_symlink" else ship
        parked = target.rename(tmp_path / "parked")
        target.symlink_to(parked)
    if mutation in ("member_fifo", "missing"):
        data.unlink()
        if mutation == "member_fifo":
            os.mkfifo(data)
    if mutation == "extra":
        (bundle / "extra").write_bytes(b"unexpected")
    if mutation == "local_manifest":
        ship.write_bytes(ship.read_bytes() + b" ")
    if mutation == "shortened_bin":
        data.write_bytes(data.read_bytes()[:-1])
    if mutation in ("changed_bin", "changed_descriptor"):
        target = data if mutation == "changed_bin" else doc
        original = target.read_bytes()
        target.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    if mutation == "manifest_oversize":
        pin.write_bytes(b" " * 9000)
    result = invoke(bundle, pin)
    assert result.returncode != 0 and expected in result.stderr.lower(), result
    assert result.stdout == "" and not list(tmp_path.glob(".portable-gltf-*"))


@pytest.mark.parametrize(("mutation", "expected"), [
    ("unknown_file", "manifest layout"), ("bool_size", "manifest entry"), ("huge_size", "manifest entry"),
    ("bad_digest", "manifest entry"), ("texture_tally", "texture count"), ("uri", "literal model.bin"),
    ("extra_uri", "does not allow uris"), ("bad_view", "buffer view"),
    ("noncanonical", "canonical pack-gltf"), ("duplicate", "duplicate key"), ("invalid_asset", "gltf 2.0"),
])
def test_refuses_hash_consistent_but_unsupported_artifacts(tmp_path, mutation, expected):
    bundle, pin, _ = prepared(tmp_path)
    record = json.loads(pin.read_text())
    descriptor = bundle / "model.gltf"
    doc = json.loads(descriptor.read_text())
    if mutation == "unknown_file":
        record["files"]["escape.txt"] = dict(record["files"]["model.bin"])
    if mutation == "bool_size":
        record["files"]["model.bin"]["size"] = True
    if mutation == "huge_size":
        record["files"]["model.bin"]["size"] = 50 * 1024 * 1024
    if mutation == "bad_digest":
        record["files"]["model.bin"]["sha256"] = "ZZ"
    if mutation == "texture_tally":
        record["embedded_textures"] = 0
    if mutation == "uri":
        doc["buffers"][0]["uri"] = "../model.bin"
    if mutation == "extra_uri":
        doc["images"][0]["uri"] = "http://invalid.local/texture.png"
    if mutation == "bad_view":
        doc["bufferViews"][3]["byteLength"] += 1
    if mutation == "invalid_asset":
        doc["asset"]["version"] = "1.0"
    raw = json.dumps(doc, indent=None if mutation == "noncanonical" else 2).encode() + b"\n"
    if mutation == "duplicate":
        raw = raw[:1] + b'"asset":{"version":"2.0"},' + raw[1:]
    descriptor.write_bytes(raw)
    record["files"]["model.gltf"] = {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    manifest = (json.dumps(record, indent=2) + "\n").encode()
    pin.write_bytes(manifest)
    (bundle / "manifest.json").write_bytes(manifest)
    result = invoke(bundle, pin)
    assert result.returncode != 0 and expected in result.stderr.lower(), result
    assert result.stdout == ""
