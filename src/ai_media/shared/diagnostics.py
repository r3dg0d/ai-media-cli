"""ai-media doctor — environment diagnostics CLI entry."""

from __future__ import annotations

import argparse
import json
import shutil
import sys

from ai_media import __version__
from ai_media.shared.config import load_config
from ai_media.shared.gpu import nvidia_smi_available, query_gpus
from ai_media.shared.hardware import probe_hardware
from ai_media.shared.memory import resolve_profile
from ai_media.shared.terminal_graphics import TerminalImageRenderer
from ai_media.shared.ui import banner, get_console, info_panel


def run_doctor(*, as_json: bool = False) -> int:
    hw = probe_hardware()
    caps = TerminalImageRenderer.detect().capabilities()
    mem = resolve_profile("auto")
    cfg = load_config(create=True)

    report = {
        "version": __version__,
        "hardware": hw.as_dict(),
        "nvidia_smi": nvidia_smi_available(),
        "gpus": [g.as_dict() for g in query_gpus()],
        "memory_profile": mem.as_dict(),
        "terminal_graphics": caps.as_dict(),
        "tools": {
            "chafa": shutil.which("chafa") is not None,
            "imv": shutil.which("imv") is not None,
            "xdg-open": shutil.which("xdg-open") is not None,
        },
        "config_path": str(cfg.config_path()),
        "qwen": _qwen_status(),
        "music": _music_status(),
    }

    if as_json:
        print(json.dumps(report, indent=2))
        return 0

    console = get_console()
    banner("ai-media doctor", f"v{__version__}", console=console)
    info_panel("Hardware", {
        "system": hw.system,
        "machine": hw.machine,
        "python": hw.python,
        "cpus": hw.cpu_count,
        "ram_mb": hw.ram_total_mb,
        "gpus": len(hw.gpus),
    }, console=console)
    info_panel("Terminal graphics", caps.as_dict(), console=console)
    info_panel("Memory (auto)", mem.as_dict(), console=console)
    info_panel("Qwen backend", report["qwen"], console=console)
    info_panel("prompt2music", report["music"], console=console)
    return 0


def _music_status() -> dict[str, object]:
    """Cheap summary; `prompt2music doctor` has the full report."""
    try:
        from ai_media.music.config import load_music_config
        from ai_media.music.manager import ModelManager

        cfg = load_music_config(create=False)
        installed = [m.spec.id for m in ModelManager(cfg).list_installed()]
    except Exception as exc:  # music config errors must not break the umbrella doctor
        return {"error": str(exc)}
    return {
        "installed_models": ", ".join(installed) or "none",
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "details": "run `prompt2music doctor` (or `ai-media music doctor`)",
    }


def _qwen_status() -> dict[str, object]:
    status: dict[str, object] = {
        "diffusers": False,
        "transformers": False,
        "torch": False,
        "cuda": False,
        "hint": "run scripts/setup_qwen_env.sh",
    }
    try:
        import torch  # noqa: F401

        status["torch"] = True
        status["cuda"] = bool(torch.cuda.is_available())
    except ImportError:
        pass
    try:
        import diffusers  # noqa: F401

        status["diffusers"] = True
    except ImportError:
        pass
    try:
        import transformers  # noqa: F401

        status["transformers"] = True
    except ImportError:
        pass
    return status


def main(argv: list[str] | None = None) -> None:
    raw = sys.argv[1:] if argv is None else list(argv)
    if raw and raw[0] == "image":
        from ai_media.image.cli import main as image_main

        image_main(raw[1:])
        return
    if raw and raw[0] == "music":
        # Router: `ai-media music ...` is the prompt2music CLI.
        from ai_media.music.cli import main as music_main_for

        music_main_for(raw[1:], prog="ai-media music")
        return
    parser = argparse.ArgumentParser(prog="ai-media", description="ai-media utilities")
    sub = parser.add_subparsers(dest="cmd")
    doctor = sub.add_parser("doctor", help="Environment diagnostics")
    doctor.add_argument("--json", action="store_true", help="JSON output")
    sub.add_parser("image", help="Local generation and img2img via a trusted sd-cli runner")
    sub.add_parser("music", help="Music generation (prompt2music); see `ai-media music --help`")
    jobs = sub.add_parser("jobs", help="Redacted recent image, 3D and video job states")
    jobs.add_argument("--json", action="store_true", help="JSON output (also the default)")
    jobs.add_argument(
        "--limit", type=int, default=10, metavar="1..50",
        help="maximum rows; oversized histories are reported as partial",
    )
    job_actions = jobs.add_subparsers(dest="job_action")
    cancel = job_actions.add_parser("cancel", help="Request cooperative cancellation of an opted-in image, Wan or 3D job")
    cancel.add_argument("id", metavar="JOB_ID")
    cancel.add_argument("--kind", choices=["image", "wan", "3dai"], default="image",
                        help="job kind (default: image)")
    cancel.add_argument("--json", action="store_true", help="JSON output (also the default)")
    artifact = job_actions.add_parser(
        "artifact", help="Verify a completed local 3dai GLB against its integrity manifest",
    )
    artifact.add_argument("id", metavar="JOB_ID")
    artifact.add_argument("--json", action="store_true", help="JSON output (also the default)")
    parser.add_argument("--version", action="store_true", help="Print version")
    args = parser.parse_args(argv)
    if args.version or args.cmd is None:
        if args.cmd is None and not args.version:
            # default to doctor when no subcommand? print help-ish
            if args.version:
                print(__version__)
                sys.exit(0)
            parser.print_help()
            sys.exit(0)
        print(__version__)
        sys.exit(0)
    if args.cmd == "jobs":
        if args.job_action == "artifact":
            from ai_media.shared.job_artifact import verify_artifact

            try:
                result = verify_artifact(args.id)
            except ValueError as exc:
                parser.error(str(exc))
            print(json.dumps(result))
            return
        if args.job_action == "cancel":
            from ai_media.shared.cancellation import request_cancellation

            try:
                request_cancellation(args.id, kind=args.kind)
            except ValueError as exc:
                parser.error(str(exc))
            print(json.dumps({"schema": 1, "id": args.id, "status": "requested"}))
            return
        from ai_media.shared.job_history import scan_jobs

        try:
            result = scan_jobs(args.limit)
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(result.payload()))
        return
    if args.cmd == "doctor":
        sys.exit(run_doctor(as_json=args.json))
    parser.print_help()
    sys.exit(2)


if __name__ == "__main__":
    main()
