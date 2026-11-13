"""Adapters: how a catalog model is run through the CLIs that already exist.

An adapter never reimplements inference. It builds the argument list for an
existing command (``text2img-qwen``, ``img2img-qwen``, ``3dai``, ``editvideo``,
``prompt2music``, or the system ``text2img``/``img2img`` when those are
LLaDA), validates parameters against a typed schema, and can say exactly what
is missing when the model cannot run here.

Name safety: the Qwen adapters only ever call the ``*-qwen`` wrappers. The bare
``text2img`` / ``img2img`` names belong to the system LLaDA CLI; the LLaDA
adapter refuses to use them if they turn out to be a Qwen wrapper shadowing it.
"""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ai_media.hub.config import HubConfig, expand
from ai_media.hub.errors import InvalidRequest, NotFound


@dataclass(frozen=True)
class Param:
    name: str
    type: str  # str | text | int | float | bool | choice | file
    help: str = ""
    required: bool = False
    default: Any = None
    choices: tuple[str, ...] = ()
    min: float | None = None
    max: float | None = None

    def as_dict(self) -> dict[str, Any]:
        out = {
            "name": self.name,
            "type": self.type,
            "help": self.help,
            "required": self.required,
            "default": self.default,
        }
        if self.choices:
            out["choices"] = list(self.choices)
        if self.min is not None:
            out["min"] = self.min
        if self.max is not None:
            out["max"] = self.max
        return out


@dataclass
class Adapter:
    id: str
    capability: str
    label: str
    executables: tuple[str, ...]
    params: tuple[Param, ...]
    build: Callable[[dict[str, Any], Path], list[str]]  # arguments after the executable
    output_ext: str
    subtasks: tuple[str, ...] = ()
    gpu_lock: str = (
        "hub"  # hub = the worker holds the shared GPU lock; self = the command locks; none = no GPU
    )
    hosted_service: str | None = None  # set when prompts/files would leave this machine
    weights: Callable[[dict[str, Any]], list[dict[str, str]]] = field(default=lambda model: [])
    install_hint: str = ""
    notes: str = ""
    progress_total_key: str | None = (
        None  # parameter that holds the step count, for progress parsing
    )
    default_output_dir: str | None = None

    @property
    def local(self) -> bool:
        return self.hosted_service is None


# --------------------------------------------------------------------------- probes
def which(name: str) -> str | None:
    return shutil.which(name)


def is_qwen_wrapper(path: str) -> bool:
    """True when an executable is one of this project's Qwen entry points (wrapper script or venv script)."""
    try:
        real = os.path.realpath(path)
        with open(real, "rb") as fh:
            head = fh.read(4096).decode("utf-8", "replace")
    except OSError:
        return False
    return "envs/qwen" in head or "ai_media.qwen" in head or "ai-media/envs/qwen" in real


@functools.lru_cache(maxsize=32)
def help_text(exe: str, *sub: str) -> str:
    try:
        res = subprocess.run(
            [exe, *sub, "--help"], capture_output=True, text=True, timeout=20, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return res.stdout + res.stderr


def hf_cached(repo: str) -> Path | None:
    """Snapshot directory of a Hugging Face repo in the local cache, if any files are there."""
    roots = [
        os.environ.get("HF_HUB_CACHE"),
        os.path.join(os.environ.get("HF_HOME", ""), "hub") if os.environ.get("HF_HOME") else None,
        "~/.cache/huggingface/hub",
    ]
    for root in filter(None, roots):
        snap = expand(root) / ("models--" + repo.replace("/", "--")) / "snapshots"
        if snap.is_dir():
            for rev in sorted(snap.iterdir()):
                if any(rev.iterdir()):
                    return rev
    return None


def _need_hf(model: dict[str, Any]) -> list[dict[str, str]]:
    repo = model.get("release", {}).get("hf_repo")
    if not repo or hf_cached(repo):
        return []
    size = model.get("weights_gb")
    return [
        {
            "kind": "weights",
            "what": f"{repo} is not in the Hugging Face cache" + (f" (~{size} GB)" if size else ""),
            "fix": f"hf download {repo}"
            + (
                ""
                if not model.get("license", {}).get("gated")
                else "  (gated: accept the licence on the model page first)"
            ),
        }
    ]


def _need_path(path: str, what: str, fix: str) -> Callable[[dict[str, Any]], list[dict[str, str]]]:
    def check(model: dict[str, Any]) -> list[dict[str, str]]:
        return (
            []
            if expand(path).exists()
            else [{"kind": "weights", "what": f"{what} not found at {path}", "fix": fix}]
        )

    return check


def _need_music(model: dict[str, Any]) -> list[dict[str, str]]:
    name = model.get("adapter_model") or model["id"]
    try:
        from ai_media.music.config import load_music_config
        from ai_media.music.manager import ModelManager
        from ai_media.music.registry import get_model as music_model

        if not music_model(name).needs_download:
            return []
        if name in {
            m.spec.id for m in ModelManager(load_music_config(create=False)).list_installed()
        }:
            return []
    except Exception as exc:  # noqa: BLE001 - report, never crash a listing
        return [
            {
                "kind": "dependency",
                "what": f"prompt2music is not usable: {exc}",
                "fix": "prompt2music doctor",
            }
        ]
    return [
        {
            "kind": "weights",
            "what": f"music model {name} is not installed",
            "fix": f"prompt2music models download {name}",
        }
    ]


# --------------------------------------------------------------------------- argument builders
def _flag(args: list[str], flag: str, value: Any) -> None:
    if value is not None and value != "":
        args += [flag, str(value)]


def _qwen_t2i(p: dict[str, Any], out: Path) -> list[str]:
    args = [p["prompt"], "-o", str(out), "--no-preview", "-q"]
    for flag, key in (
        ("--seed", "seed"),
        ("--steps", "steps"),
        ("--width", "width"),
        ("--height", "height"),
        ("--negative-prompt", "negative_prompt"),
        ("--guidance-scale", "guidance_scale"),
        ("--memory", "memory"),
    ):
        _flag(args, flag, p.get(key))
    return args


def _qwen_i2i(p: dict[str, Any], out: Path) -> list[str]:
    args = [p["prompt"], "-i", p["image"], "-o", str(out), "--no-preview", "-q"]
    for flag, key in (
        ("--seed", "seed"),
        ("--steps", "steps"),
        ("--strength", "strength"),
        ("--negative-prompt", "negative_prompt"),
        ("--guidance-scale", "guidance_scale"),
        ("--memory", "memory"),
    ):
        _flag(args, flag, p.get(key))
    return args


def _llada_t2i(p: dict[str, Any], out: Path) -> list[str]:
    args = [p["prompt"], "-o", str(out)]
    for flag, key in (
        ("--seed", "seed"),
        ("--steps", "steps"),
        ("--width", "width"),
        ("--height", "height"),
    ):
        _flag(args, flag, p.get(key))
    return args


def _llada_i2i(p: dict[str, Any], out: Path) -> list[str]:
    args = [p["prompt"], "-i", p["image"], "-o", str(out)]
    for flag, key in (("--seed", "seed"), ("--steps", "steps")):
        _flag(args, flag, p.get(key))
    return args


def _threedai(p: dict[str, Any], out: Path) -> list[str]:
    args = ["run", p["image"]]
    if p.get("stages"):
        args += ["--stages", *str(p["stages"]).split(",")]
    return args


def _editvideo(p: dict[str, Any], out: Path) -> list[str]:
    args = [
        "run",
        "--image",
        p["image"],
        "--pose",
        p["driving_video"],
        "-o",
        str(out),
        "--no-open",
        "--model",
        p.get("variant") or "SCAIL-14B",
    ]
    for flag, key in (
        ("-p", "prompt"),
        ("--steps", "steps"),
        ("--seed", "seed"),
        ("--target-h", "height"),
        ("--target-w", "width"),
        ("--mask-video", "mask_video"),
    ):
        _flag(args, flag, p.get(key))
    if p.get("replace"):
        args.append("--replace")
    args.append("--offload-model" if p.get("offload", True) else "--no-offload-model")
    return args


def _music(p: dict[str, Any], out: Path) -> list[str]:
    args = ["generate", p["prompt"], "-o", str(out), "--no-daemon"]
    for flag, key in (
        ("-m", "_model"),
        ("-d", "duration"),
        ("--seed", "seed"),
        ("--steps", "steps"),
        ("--guidance", "guidance"),
        ("--bpm", "bpm"),
        ("--key", "key"),
        ("--lyrics", "lyrics"),
    ):
        _flag(args, flag, p.get(key))
    if p.get("lyrics"):
        args.append("--vocals")
    elif p.get("instrumental", True):
        args.append("--instrumental")
    return args


def _selftest(p: dict[str, Any], out: Path) -> list[str]:
    code = (
        "import sys,time\n"
        "from PIL import Image\n"
        "n=int(sys.argv[2]);d=float(sys.argv[3])\n"
        "for i in range(n):\n"
        "    print(f'step {i+1}/{n}',flush=True);time.sleep(d)\n"
        "if sys.argv[4]=='1': sys.exit('selftest: simulated failure')\n"
        "Image.new('RGB',(64,64),(180,107,255)).save(sys.argv[1])\n"
    )
    return [
        "-c",
        code,
        str(out),
        str(p.get("steps") or 4),
        str(p.get("delay") or 0.05),
        "1" if p.get("fail") else "0",
    ]


SEED = Param("seed", "int", "Random seed", min=0, max=2**32 - 1)
STEPS = Param("steps", "int", "Sampling steps", min=1, max=200)
MEMORY = Param(
    "memory", "choice", "Memory profile", choices=("auto", "performance", "balanced", "low-vram")
)

ADAPTERS: dict[str, Adapter] = {
    a.id: a
    for a in [
        Adapter(
            id="qwen-text2img",
            capability="text-to-image",
            subtasks=("generation",),
            label="Qwen-Image (text2img-qwen)",
            executables=("text2img-qwen",),
            output_ext="png",
            build=_qwen_t2i,
            weights=_need_hf,
            progress_total_key="steps",
            params=(
                Param("prompt", "text", "What to generate", required=True),
                SEED,
                STEPS,
                Param("width", "int", "Width in pixels", min=256, max=4096),
                Param("height", "int", "Height in pixels", min=256, max=4096),
                Param("negative_prompt", "text", "What to avoid"),
                Param("guidance_scale", "float", "CFG scale", min=0, max=20),
                MEMORY,
            ),
            install_hint="scripts/setup_qwen_env.sh && scripts/install_qwen_wrappers.sh",
            default_output_dir="~/Pictures/AI/text2img",
        ),
        Adapter(
            id="qwen-img2img",
            capability="image-to-image",
            subtasks=("editing", "image-conditioned"),
            label="Qwen-Image edit (img2img-qwen)",
            executables=("img2img-qwen",),
            output_ext="png",
            build=_qwen_i2i,
            weights=_need_hf,
            progress_total_key="steps",
            params=(
                Param("prompt", "text", "Edit instruction", required=True),
                Param("image", "file", "Input image", required=True),
                SEED,
                STEPS,
                Param("strength", "float", "How far to move from the input", min=0, max=1),
                Param("negative_prompt", "text", "What to avoid"),
                Param("guidance_scale", "float", "CFG scale", min=0, max=20),
                MEMORY,
            ),
            install_hint="scripts/setup_qwen_env.sh && scripts/install_qwen_wrappers.sh",
            default_output_dir="~/Pictures/AI/img2img",
        ),
        Adapter(
            id="llada-text2img",
            capability="text-to-image",
            subtasks=("generation",),
            label="LLaDA-Image (system text2img)",
            executables=("text2img",),
            output_ext="png",
            build=_llada_t2i,
            progress_total_key="steps",
            params=(
                Param("prompt", "text", "What to generate", required=True),
                SEED,
                STEPS,
                Param("width", "int", "Width in pixels", min=256, max=4096),
                Param("height", "int", "Height in pixels", min=256, max=4096),
            ),
            install_hint="provided by the system llada-cli package",
            notes="Uses the system `text2img`. Flags are checked against its --help before every run; unsupported ones are refused.",
        ),
        Adapter(
            id="llada-img2img",
            capability="image-to-image",
            subtasks=("editing",),
            label="LLaDA-Image edit (system img2img)",
            executables=("img2img",),
            output_ext="png",
            build=_llada_i2i,
            progress_total_key="steps",
            params=(
                Param("prompt", "text", "Edit instruction", required=True),
                Param("image", "file", "Input image", required=True),
                SEED,
                STEPS,
            ),
            install_hint="provided by the system llada-cli package",
            notes="Uses the system `img2img`. Flags are checked against its --help before every run.",
        ),
        Adapter(
            id="3dai",
            capability="3d",
            subtasks=("image-to-3d",),
            label="3dai pipeline (TRELLIS.2)",
            executables=("3dai",),
            output_ext="dir",
            build=_threedai,
            weights=_need_hf,
            params=(
                Param("image", "file", "Input image", required=True),
                Param("stages", "str", "Comma-separated stages (default: all)"),
            ),
            install_hint="scripts/setup_trellis_env.sh",
            notes="Output is the 3dai job directory. Stages past reconstruction are scaffolding in ai-media-cli 0.1 (see STATUS.md).",
        ),
        Adapter(
            id="editvideo",
            capability="video-edit",
            subtasks=("motion-transfer", "video-editing"),
            label="editvideo (SCAIL-2)",
            executables=("editvideo",),
            output_ext="mp4",
            build=_editvideo,
            progress_total_key="steps",
            weights=_need_path(
                "~/.local/share/ai-media/models/scail-2/SCAIL-2.safetensors",
                "converted SCAIL-2 checkpoint",
                "hf download zai-org/SCAIL-2, then scripts/convert_scail_streaming.py (see docs/editvideo.md)",
            ),
            params=(
                Param("image", "file", "Reference character image", required=True),
                Param("driving_video", "file", "Driving / pose video", required=True),
                Param("prompt", "text", "Scene description"),
                STEPS,
                SEED,
                Param("width", "int", "Target width", min=256, max=1920),
                Param("height", "int", "Target height", min=256, max=1920),
                Param("mask_video", "file", "Mask video (replacement mode)"),
                Param(
                    "replace",
                    "bool",
                    "Replace the character in the driving video instead of animating the reference",
                    default=False,
                ),
                Param(
                    "offload",
                    "bool",
                    "Offload model parts to CPU between stages (needed on 24 GB)",
                    default=True,
                ),
                Param(
                    "variant",
                    "choice",
                    "SCAIL config",
                    choices=("SCAIL-14B", "SCAIL-1.3B"),
                    default="SCAIL-14B",
                ),
            ),
            install_hint="scripts/setup_scail_env.sh && scripts/install_editvideo_wrapper.sh",
            default_output_dir="~/Videos/AI/editvideo",
        ),
        Adapter(
            id="prompt2music",
            capability="music",
            subtasks=("instrumental", "vocal"),
            label="prompt2music",
            executables=("prompt2music",),
            output_ext="wav",
            build=_music,
            gpu_lock="self",
            weights=_need_music,
            params=(
                Param("prompt", "text", "Music description", required=True),
                Param("duration", "float", "Seconds of audio", min=1, max=600, default=20),
                Param("lyrics", "text", "Lyrics (vocal models only)"),
                Param("instrumental", "bool", "No vocals", default=True),
                SEED,
                STEPS,
                Param("guidance", "float", "CFG scale", min=0, max=20),
                Param("bpm", "int", "Tempo", min=30, max=300),
                Param("key", "str", "Musical key, e.g. Fm"),
            ),
            install_hint="scripts/install_music_wrappers.sh; prompt2music backends install NAME",
            default_output_dir="~/Music/AI",
            notes="prompt2music takes the shared GPU lock itself, so hub jobs and music jobs never overlap on the GPU.",
        ),
    ]
}

if os.environ.get("AI_MEDIA_HUB_SELFTEST") == "1":
    # A labelled mock for exercising the job machinery without any model. Never registered by default.
    ADAPTERS["selftest"] = Adapter(
        id="selftest",
        capability="text-to-image",
        subtasks=("generation",),
        label="MOCK self-test (no model)",
        executables=(sys.executable,),
        output_ext="png",
        build=_selftest,
        gpu_lock="hub",
        progress_total_key="steps",
        params=(
            Param("prompt", "text", "Ignored", required=True),
            STEPS,
            Param("delay", "float", "Seconds per step", min=0, max=5),
            Param("fail", "bool", "Exit with an error", default=False),
        ),
        notes="Mock adapter: writes a 64x64 placeholder. Not inference.",
    )


def get_adapter(adapter_id: str) -> Adapter:
    if adapter_id not in ADAPTERS:
        raise NotFound(f"unknown adapter {adapter_id!r}", hint="one of: " + ", ".join(ADAPTERS))
    return ADAPTERS[adapter_id]


def resolve_executable(adapter: Adapter) -> tuple[str | None, list[dict[str, str]]]:
    """Path of the command to run, plus anything wrong with it."""
    for name in adapter.executables:
        path = name if os.path.isabs(name) else which(name)
        if not path:
            continue
        if adapter.id.startswith("llada-") and is_qwen_wrapper(path):
            return None, [
                {
                    "kind": "conflict",
                    "what": f"`{name}` at {path} is the Qwen wrapper, not LLaDA (it shadows the system command)",
                    "fix": "re-run scripts/install_qwen_wrappers.sh without INSTALL_AS_TEXT2IMG=1; it moves the shadowing wrapper aside",
                }
            ]
        return path, []
    return None, [
        {
            "kind": "dependency",
            "what": f"command `{adapter.executables[0]}` is not on PATH",
            "fix": adapter.install_hint or "install it",
        }
    ]


def check(
    adapter: Adapter,
    model: dict[str, Any] | None = None,
    *,
    hw: dict[str, Any] | None = None,
    fit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Can this adapter run this model here? Lists every missing dependency, weight and hardware resource."""
    exe, missing = resolve_executable(adapter)
    if model is not None:
        missing += adapter.weights(model)
    cpu_ok = bool(model and model.get("cpu_ok"))  # e.g. the prompt2music diagnostic tone
    if (
        adapter.gpu_lock != "none"
        and hw is not None
        and not hw.get("gpus")
        and adapter.id != "selftest"
        and not cpu_ok
    ):
        missing.append(
            {
                "kind": "hardware",
                "what": "no NVIDIA GPU detected (nvidia-smi missing or failed)",
                "fix": "run on the GPU workstation; check the driver with `nvidia-smi`",
            }
        )
    if fit and fit.get("status") == "no-fit" and not any(m["kind"] == "hardware" for m in missing):
        missing.append(
            {
                "kind": "hardware",
                "what": fit["reason"],
                "fix": "use a quantized variant or a smaller model",
            }
        )
    return {
        "adapter": adapter.id,
        "executable": exe,
        "runnable": not missing,
        "missing": missing,
        "local": adapter.local,
        "hosted_service": adapter.hosted_service,
    }


def validate(
    adapter: Adapter, raw: dict[str, Any], *, resolve_input: Callable[[str], Path] | None = None
) -> dict[str, Any]:
    """Typed, bounded parameters. Unknown keys and out-of-range values are errors, not silently dropped."""
    known = {p.name: p for p in adapter.params}
    unknown = sorted(set(raw) - set(known))
    if unknown:
        raise InvalidRequest(
            f"unknown parameter(s) for {adapter.id}: {', '.join(unknown)}",
            hint="accepted: " + ", ".join(known),
        )
    out: dict[str, Any] = {}
    for p in adapter.params:
        value = raw.get(p.name)
        if value is None or value == "":
            if p.required:
                raise InvalidRequest(f"{p.name} is required for {adapter.id}", hint=p.help)
            if p.default is not None:
                out[p.name] = p.default
            continue
        try:
            if p.type == "int":
                if isinstance(value, bool) or (isinstance(value, float) and value != int(value)):
                    raise ValueError
                value = int(value)
            elif p.type == "float":
                if isinstance(value, bool):
                    raise ValueError
                value = float(value)
            elif p.type == "bool":
                if isinstance(value, str):
                    if value.lower() not in ("true", "false", "1", "0", "yes", "no", "on", "off"):
                        raise ValueError
                    value = value.lower() in ("true", "1", "yes", "on")
                elif not isinstance(value, bool):
                    raise ValueError
            elif not isinstance(value, str):
                raise ValueError
        except (TypeError, ValueError):
            raise InvalidRequest(f"{p.name} must be {p.type}", hint=p.help) from None
        if p.type in ("int", "float"):
            if (p.min is not None and value < p.min) or (p.max is not None and value > p.max):
                raise InvalidRequest(f"{p.name}={value} is outside {p.min}..{p.max}")
        if p.type in ("str", "text", "file", "choice"):
            if "\x00" in value:
                raise InvalidRequest(f"{p.name} contains a NUL byte")
            if len(value) > (20000 if p.type == "text" else 4096):
                raise InvalidRequest(f"{p.name} is too long")
            if (
                p.type != "file"
                and p.name != "prompt"
                and value.startswith("-")
                and p.type == "str"
            ):
                raise InvalidRequest(f"{p.name} may not start with '-'")
        if p.type == "choice" and value not in p.choices:
            raise InvalidRequest(f"{p.name} must be one of: {', '.join(p.choices)}")
        if p.type == "file":
            path = resolve_input(value) if resolve_input else expand(value).resolve()
            if not path.is_file():
                raise InvalidRequest(f"{p.name}: file not found: {path}")
            value = str(path)
        out[p.name] = value
    return out


def build_argv(adapter: Adapter, exe: str, params: dict[str, Any], out: Path) -> list[str]:
    """Final argument list. Arguments are passed as a list (no shell), and a leading '-' in the prompt is neutralised."""
    p = dict(params)
    if isinstance(p.get("prompt"), str) and p["prompt"].startswith("-"):
        p["prompt"] = " " + p["prompt"]  # argparse would read it as an option
    args = adapter.build(p, out)
    if adapter.id.startswith("llada-"):
        text = help_text(exe)
        unsupported = (
            [a for a in args if a.startswith("--") and a not in text]
            + (["-i"] if "-i" in args and "-i" not in text else [])
            + (["-o"] if "-o" not in text else [])
        )
        if not text or unsupported:
            raise InvalidRequest(
                f"the installed `{os.path.basename(exe)}` does not accept: {', '.join(unsupported) or '(no --help output)'}",
                hint="run it directly, or remove those settings",
            )
    return [exe, *args]


def default_output(adapter: Adapter, cfg: HubConfig, job_id: str) -> Path:
    base = (
        expand(adapter.default_output_dir)
        if adapter.default_output_dir
        else cfg.output_dir / adapter.capability
    )
    return base / (
        f"hub-{job_id}" + ("" if adapter.output_ext == "dir" else f".{adapter.output_ext}")
    )
