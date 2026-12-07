"""Local 3D asset CLI."""

from __future__ import annotations

import argparse
import json
import sys

from ai_media import __version__
from ai_media.shared.cancellation import JobCancelled
from ai_media.shared.jobs import Job
from ai_media.shared.signals import install_sigint_handler, interruptible_cli
from ai_media.shared.ui import banner, error, success
from ai_media.threedai.from_text import configure, from_text
from ai_media.threedai.from_text import report as text_report
from ai_media.threedai.pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="3dai", description="Local 3D AI asset pipeline")
    p.add_argument("--version", action="store_true")
    sub = p.add_subparsers(dest="cmd")

    run_p = sub.add_parser("run", help="Run pipeline on a local input")
    run_p.add_argument("input", help="Local image/mesh path")
    run_p.add_argument("--stages", nargs="*", default=None)
    run_p.add_argument(
        "--gpu-lock",
        action="store_true",
        help="Linux: require the shared advisory GPU reservation for reconstruction",
    )

    text = sub.add_parser(
        "from-text", help="Generate an SDXL Turbo reference and a local TripoSR GLB"
    )
    configure(text)

    prepare = sub.add_parser(
        "prepare", help="Simplify a static GLB and optionally bake vertex colors"
    )
    prepare.add_argument("input")
    prepare.add_argument("--blender", required=True)
    prepare.add_argument("--ratio", type=float, default=0.5)
    prepare.add_argument("--texture-size", type=int, default=0, choices=(0, 256, 512, 1024, 2048))
    prepare.add_argument("--timeout", type=int, default=300)
    prepare.add_argument("--cancellable", action="store_true",
                         help="Linux: allow requests from ai-media jobs cancel --kind 3dai")

    from ai_media.threedai.export import configure as configure_export

    configure_export(sub.add_parser("export", help="Export local static GLB triangle geometry as OBJ, STL, PLY, FBX or USDA"))

    from ai_media.threedai.portable import configure as configure_portable

    configure_portable(sub.add_parser("pack-gltf", help="Pack static GLB mesh and textures into a portable glTF folder"))

    from ai_media.threedai.verify_portable import configure as configure_verify

    configure_verify(sub.add_parser("verify-gltf", help="Check a portable glTF folder against a separate manifest"))

    status_p = sub.add_parser("status", help="Show job status")
    status_p.add_argument("job_id")

    sub.add_parser("doctor", help="3dai diagnostics")
    return p


@interruptible_cli
def main(argv: list[str] | None = None) -> None:
    install_sigint_handler()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.version:
        print(__version__)
        sys.exit(0)
    if args.cmd is None:
        parser.print_help()
        sys.exit(0)
    if args.cmd == "doctor":
        from ai_media.trellis.backend import TrellisBackend

        report = {"tool": "3dai", "cloud": False, "trellis": TrellisBackend().doctor()}
        print(json.dumps(report, indent=2))
        sys.exit(0)
    if args.cmd == "status":
        try:
            job = Job.load("3dai", args.job_id)
        except FileNotFoundError:
            error(f"job not found: {args.job_id}")
            sys.exit(1)
        print(
            json.dumps(
                {
                    "job_id": job.job_id,
                    "status": job.status,
                    "stages": job.stages,
                    "dir": str(job.dir),
                },
                indent=2,
            )
        )
        sys.exit(0)
    if args.cmd == "from-text":
        try:
            job = from_text(args)
        except JobCancelled:
            print("3dai: job cancelled", file=sys.stderr)
            sys.exit(130)
        except (OSError, RuntimeError, ValueError) as exc:
            error(str(exc))
            sys.exit(2)
        print(text_report(job))
        sys.exit(0)
    if args.cmd == "export":
        from ai_media.threedai.export import convert

        try:
            result = convert(args)
        except (OSError, RuntimeError, ValueError) as exc:
            error(str(exc))
            sys.exit(2)
        print(json.dumps(result, indent=2))
        sys.exit(0)
    if args.cmd == "pack-gltf":
        from ai_media.threedai.portable import convert as pack_gltf

        try:
            result = pack_gltf(args)
        except (OSError, RuntimeError, ValueError) as exc:
            error(str(exc))
            sys.exit(2)
        print(json.dumps(result, indent=2))
        sys.exit(0)
    if args.cmd == "verify-gltf":
        from ai_media.threedai.verify_portable import verify

        try:
            result = verify(args)
        except (OSError, RuntimeError, ValueError) as exc:
            error(str(exc))
            sys.exit(2)
        print(json.dumps(result, indent=2))
        sys.exit(0)
    if args.cmd == "prepare":
        from ai_media.threedai.prepare import prepare_asset

        try:
            job = prepare_asset(
                args.input, args.blender, args.ratio, args.texture_size, args.timeout,
                cancellable=args.cancellable,
            )
        except JobCancelled:
            print("3dai: job cancelled", file=sys.stderr)
            sys.exit(130)
        except (OSError, RuntimeError, ValueError) as exc:
            error(str(exc))
            sys.exit(2)
        print(json.dumps({"job_id": job.job_id, "status": job.status, **job.meta}, indent=2))
        sys.exit(0)
    if args.cmd == "run":
        banner("3dai", "local pipeline")
        try:
            job = run_pipeline(args.input, stages=args.stages, gpu_lock=args.gpu_lock)
        except (OSError, RuntimeError, ValueError) as e:
            error(str(e))
            sys.exit(2)
        success(f"job {job.job_id} → {job.status} ({job.dir})")
        sys.exit(0)
    parser.print_help()
    sys.exit(2)


if __name__ == "__main__":
    main()
