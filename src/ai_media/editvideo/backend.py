"""Invoke SCAIL-2 generate.py with offload-friendly defaults."""

from __future__ import annotations

import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ai_media.editvideo import paths
from ai_media.editvideo.models import default_model
from ai_media.shared.nixos import nixos_ld_library_path as shared_nixos_ld_library_path


class ScailNotReadyError(RuntimeError):
    """Raised when env/weights/repo are insufficient — fail closed, never fake."""


@dataclass
class GenerateRequest:
    image: Path
    mask_image: Path
    pose: Path
    mask_video: Path
    prompt: str = ""
    save_file: Path | None = None
    model: str = "SCAIL-14B"
    target_h: int = 512
    target_w: int = 896
    sample_steps: int = 40
    sample_shift: float = 3.0
    sample_guide_scale: float = 5.0
    offload_model: bool = True
    t5_cpu: bool = True
    replace_flag: bool = False
    seed: int = -1
    segment_len: int | None = None
    dry_run: bool = False


def nixos_ld_library_path() -> str:
    """Prepend typical NixOS CUDA / driver libs like other ai-media wrappers."""
    return shared_nixos_ld_library_path()


def python_for_scail() -> Path:
    venv_py = paths.scail_venv() / "bin" / "python"
    if venv_py.is_file():
        return venv_py
    return Path(sys.executable)


def build_generate_argv(req: GenerateRequest) -> list[str]:
    repo = paths.scail_repo()
    if repo is None:
        raise ScailNotReadyError("SCAIL-2 repo not found (set AI_MEDIA_SCAIL_REPO)")
    ckpt = paths.find_ckpt_dir()
    if ckpt is None:
        raise ScailNotReadyError("SCAIL-2 checkpoint dir not found")
    st = paths.find_safetensors(ckpt)
    if st is None:
        raise ScailNotReadyError(
            "Converted SCAIL-2.safetensors not found. "
            "Run: python convert.py --scail-dir CKPT --save-path "
            f"{paths.models_root() / 'SCAIL-2.safetensors'}"
        )

    model = req.model.upper()
    if model == "SCAIL-1.3B":
        # Refuse unless a dedicated 1.3B weight file is clearly present
        # (official SCAIL-2 HF card is 14B-only).
        raise ScailNotReadyError(
            "SCAIL-1.3B weights are not published for SCAIL-2 (HF is 14B-only). "
            "Use --model SCAIL-14B with --offload-model."
        )

    py = python_for_scail()
    gen = repo / "generate.py"
    argv = [
        str(py),
        str(gen),
        "--model",
        model,
        "--ckpt_dir",
        str(ckpt),
        "--scail_path",
        str(st),
        "--target_h",
        str(req.target_h),
        "--target_w",
        str(req.target_w),
        "--image",
        str(req.image.resolve()),
        "--mask_image",
        str(req.mask_image.resolve()),
        "--pose",
        str(req.pose.resolve()),
        "--mask_video",
        str(req.mask_video.resolve()),
        "--prompt",
        req.prompt,
        "--offload_model",
        "true" if req.offload_model else "false",
        "--sample_steps",
        str(req.sample_steps),
        "--sample_shift",
        str(req.sample_shift),
        "--sample_guide_scale",
        str(req.sample_guide_scale),
        "--base_seed",
        str(req.seed),
    ]
    if req.t5_cpu:
        argv.append("--t5_cpu")
    if req.replace_flag:
        argv.append("--replace_flag")
    if req.segment_len is not None:
        argv.extend(["--segment_len", str(req.segment_len)])
    if req.save_file is not None:
        argv.extend(["--save_file", str(req.save_file)])
    return argv


def _run_process(argv: list[str], repo: Path, env: dict[str, str]) -> dict[str, Any]:
    with subprocess.Popen(
        argv, cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, errors="replace", start_new_session=os.name == "posix",
    ) as proc:
        try:
            stdout, stderr = proc.communicate()
        except KeyboardInterrupt:
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except ProcessLookupError:
                pass
            proc.wait()
            raise
    meta = {"returncode": proc.returncode, "stdout_tail": stdout[-8000:],
            "stderr_tail": stderr[-8000:]}
    if proc.returncode != 0:
        raise RuntimeError(
            f"generate.py failed (exit {proc.returncode}). "
            f"stderr_tail:\n{meta['stderr_tail']}"
        )
    return meta


def _validate_video(path: Path, ffprobe: str) -> None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        raise RuntimeError("generation returned success but output video is missing or empty") from None
    if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
        raise RuntimeError("generation returned success but output video is missing or empty (a regular file is required)")

    # Smoke-decode a bounded sample rather than trusting container metadata or
    # decoding the entire render. Uppercase V excludes cover art and thumbnails.
    argv = [ffprobe, "-v", "error", "-protocol_whitelist", "file", "-select_streams", "V:0",
            "-read_intervals", "%+#256", "-count_frames",
            "-show_entries", "stream=width,height,nb_read_frames", "-of", "json", str(path)]
    try:
        probe = subprocess.run(argv, capture_output=True, text=True, errors="replace",
                               timeout=30, check=False)
        if probe.returncode or probe.stderr.strip():
            raise ValueError(probe.stderr.strip()[-1000:] or f"ffprobe exit {probe.returncode}")
        streams = json.loads(probe.stdout).get("streams", [])
        if any(int(s["width"]) > 0 and int(s["height"]) > 0 and
               int(s["nb_read_frames"]) > 0 for s in streams):
            return
    except (OSError, subprocess.TimeoutExpired, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"generation output is not a decodable video: {exc}") from exc
    raise RuntimeError("generation output is not a decodable video: no video frames decoded")


def run_generate(req: GenerateRequest, *, env: dict[str, str] | None = None) -> dict[str, Any]:
    repo = paths.scail_repo()
    if repo is None:
        raise ScailNotReadyError("SCAIL-2 repo not found (set AI_MEDIA_SCAIL_REPO)")
    meta: dict[str, Any] = {"cwd": str(repo), "dry_run": req.dry_run}
    if req.dry_run:
        return {**meta, "argv": build_generate_argv(req)}
    if req.save_file is None:
        raise ValueError("real generation requires an explicit output path")

    # Do not resolve the final filename: an existing symlink is also occupied.
    target = req.save_file.absolute()
    if os.path.lexists(target):
        raise FileExistsError(f"output already exists; choose another path: {target}")
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe is required to verify generated video before publication")
    target.parent.mkdir(parents=True, exist_ok=True)

    run_env = os.environ.copy()
    run_env["LD_LIBRARY_PATH"] = nixos_ld_library_path()
    pp = run_env.get("PYTHONPATH", "")
    run_env["PYTHONPATH"] = str(repo) + (os.pathsep + pp if pp else "")
    if env:
        run_env.update(env)

    # A private staging directory on the destination filesystem isolates this
    # invocation and keeps partial output out of the requested path.
    with tempfile.TemporaryDirectory(prefix=".scail-output-", dir=target.parent) as stage:
        working = Path(stage) / target.name
        argv = build_generate_argv(replace(req, save_file=working))
        meta["argv"] = argv
        meta.update(_run_process(argv, repo, run_env))
        _validate_video(working, ffprobe)
        try:
            # Unlike rename/replace, link is atomic AND refuses an occupied
            # destination, including one created after the early check.
            os.link(working, target, follow_symlinks=False)
        except FileExistsError:
            raise FileExistsError(f"output appeared during generation; refusing to overwrite: {target}") from None
        except OSError as exc:
            raise RuntimeError(f"could not publish video without overwriting: {exc}") from exc
    meta["output"] = str(target)
    return meta


def default_model_name() -> str:
    return default_model()
