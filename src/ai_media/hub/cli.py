"""``ai-media`` hub subcommands: catalog, run, jobs, llm, chat, bench, state, adapters.

Every command has ``--json``; the Quickshell widget and scripts use that. Prompts
for ``chat`` are read from stdin so they never appear in a process listing.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from typing import Any

from ai_media.hub import adapters as A
from ai_media.hub import bench
from ai_media.hub import catalog as C
from ai_media.hub import jobs as J
from ai_media.hub import llm as L
from ai_media.hub import service as S
from ai_media.hub.capabilities import CAPABILITIES
from ai_media.hub.errors import HubError, InvalidRequest

COMMANDS = ("catalog", "run", "jobs", "llm", "chat", "bench", "state", "adapters", "caps")


def _emit(obj: Any, as_json: bool, text: str | None = None) -> None:
    print(
        json.dumps(obj, indent=1, default=str, ensure_ascii=False)
        if as_json or text is None
        else text
    )


def _row(d: dict[str, Any]) -> str:
    mark = "ready" if d["runnable"] else ("installed" if d["installed"] else "-")
    fit = d["fit"]["status"] + (
        "" if d["fit"]["basis"] in ("n/a", "unknown") else f" ({d['fit']['basis']})"
    )
    return f"{d['id']:34} {d['capability']:15} {mark:10} {fit:24} {d.get('license', {}).get('name', '?')[:26]}"


def _parse_params(items: list[str], params_json: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if params_json:
        text = sys.stdin.read() if params_json == "-" else params_json
        try:
            loaded = json.loads(text)
        except ValueError as exc:
            raise InvalidRequest(f"--params-json is not valid JSON: {exc}") from None
        if not isinstance(loaded, dict):
            raise InvalidRequest("--params-json must be a JSON object")
        out.update(loaded)
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise InvalidRequest(f"parameter {item!r} must be key=value")
        out[key] = value
    return out


def _coerce(adapter: A.Adapter, raw: dict[str, Any]) -> dict[str, Any]:
    """key=value strings from the command line become the declared types."""
    types = {p.name: p.type for p in adapter.params}
    out = {}
    for k, v in raw.items():
        if isinstance(v, str) and types.get(k) in ("int", "float"):
            try:
                v = int(v) if types[k] == "int" else float(v)
            except ValueError:
                pass
        out[k] = v
    return out


def _wait(job_id: str, as_json: bool, timeout: float | None = None) -> dict[str, Any]:
    last = None
    t0 = time.monotonic()
    while True:
        st = J.brief(J.read_state(job_id))
        if not as_json:
            pr = st.get("progress") or {}
            line = f"{st['status']:12} {pr.get('pct', 0):5.1f}%  {pr.get('stage', '')}"
            if line != last:
                print(line, file=sys.stderr, flush=True)
                last = line
        if st["status"] in J.FINAL:
            return st
        if timeout is not None and time.monotonic() - t0 > timeout:
            return st
        time.sleep(0.3)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ai-media", description="ai-media hub: catalog, runners, jobs, local LLM"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def js(sp: argparse.ArgumentParser) -> argparse.ArgumentParser:
        sp.add_argument("--json", action="store_true", help="JSON output")
        return sp

    js(sub.add_parser("state", help="hardware, catalog, jobs and LLM servers in one document"))
    js(sub.add_parser("caps", help="capabilities and their sub-tasks"))
    cat = sub.add_parser("catalog", help="model catalog").add_subparsers(dest="sub", required=True)
    ls = js(cat.add_parser("list", help="browse and filter"))
    ls.add_argument("--capability", choices=list(CAPABILITIES))
    ls.add_argument("--subtask")
    ls.add_argument("--installed", action="store_true", default=None)
    ls.add_argument("--not-installed", dest="installed", action="store_false")
    ls.add_argument("--fit", choices=list(C.FIT_ORDER))
    ls.add_argument("--benchmarked", action="store_true", default=None)
    js(
        cat.add_parser("show", help="details, memory, licence, evidence, what is missing")
    ).add_argument("model")
    js(cat.add_parser("refresh", help="update upstream metadata (never downloads weights or code)"))
    js(cat.add_parser("status", help="last refresh and per-source results"))

    run = js(sub.add_parser("run", help="run a model (queues a job)"))
    run.add_argument("model")
    run.add_argument("-p", "--param", action="append", default=[], metavar="KEY=VALUE")
    run.add_argument(
        "--params-json", metavar="JSON|-", help="parameters as a JSON object ('-' reads stdin)"
    )
    run.add_argument("-o", "--output")
    run.add_argument("--wait", action="store_true", help="follow the job until it ends")
    run.add_argument(
        "--allow-hosted",
        action="store_true",
        help="permit an adapter that sends data to a hosted service",
    )

    jobs = sub.add_parser("jobs", help="job state").add_subparsers(dest="sub", required=True)
    jl = js(jobs.add_parser("list"))
    jl.add_argument("--status")
    jl.add_argument("--limit", type=int, default=30)
    for name, hlp in (
        ("status", "one job"),
        ("cancel", "stop a job and free its resources"),
        ("artifacts", "output files of a completed job"),
        ("wait", "follow until it ends"),
        ("log", "print the job log"),
        ("open", "open the output (xdg-open)"),
        ("folder", "open the output folder"),
    ):
        js(jobs.add_parser(name, help=hlp)).add_argument("job_id")

    llm = sub.add_parser("llm", help="local LLM servers and models").add_subparsers(
        dest="sub", required=True
    )
    js(llm.add_parser("list", help="servers, served models, GGUF files on disk"))
    lb = js(
        llm.add_parser("bench", help="bounded benchmark: speed, structured output, tool calling")
    )
    lb.add_argument("model", help="provider:name, e.g. ollama:qwen3.8:27b")
    for opt in ("context", "gpu-layers"):
        lb.add_argument(f"--{opt}", type=int)

    chat = sub.add_parser("chat", help="chat with a local LLM (streams)")
    chat.add_argument("model", help="provider:name")
    chat.add_argument("-m", "--message", help="single user message (otherwise read from stdin)")
    chat.add_argument(
        "--stdin-json", action="store_true", help="read {messages:[...], options:{...}} from stdin"
    )
    chat.add_argument("--stream-json", action="store_true", help="emit one JSON event per line")
    chat.add_argument("--system")
    chat.add_argument("--temperature", type=float)
    chat.add_argument("--top-p", type=float)
    chat.add_argument("--max-tokens", type=int)
    chat.add_argument(
        "--context",
        type=int,
        help="context length (ollama: per request; llama-server: fixed at start)",
    )
    chat.add_argument(
        "--gpu-layers", type=int, help="layers offloaded to the GPU (ollama only; -1 = all)"
    )
    chat.add_argument("--seed", type=int)

    be = sub.add_parser("bench", help="benchmarks").add_subparsers(dest="sub", required=True)
    bl = js(be.add_parser("list", help="published and local numbers side by side"))
    bl.add_argument("--model")
    bl.add_argument("--capability", choices=list(CAPABILITIES))
    br = js(be.add_parser("rank", help="rank by a local metric (fixture runs only)"))
    br.add_argument("capability", choices=list(CAPABILITIES))
    br.add_argument("--by", choices=["speed", "memory", "throughput"], default="speed")
    bx = js(be.add_parser("run", help="run the fixture through one or more models, one at a time"))
    bx.add_argument("models", nargs="+")
    bx.add_argument("--timeout", type=float, default=900.0, help="per-model limit in seconds")

    ad = js(sub.add_parser("adapters", help="adapters and whether each can run here"))
    ad.add_argument("adapter", nargs="?")
    return p


def run(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)
    as_json = getattr(args, "json", False)
    try:
        return _dispatch(args, as_json)
    except HubError as exc:
        if as_json or getattr(args, "stream_json", False):
            print(
                json.dumps(
                    {"error": exc.as_dict()} if as_json else {"type": "error", **exc.as_dict()}
                )
            )
        else:
            print(
                f"ai-media: {exc.message}" + (f"\n  hint: {exc.hint}" if exc.hint else ""),
                file=sys.stderr,
            )
            for m in exc.details.get("missing", []) if exc.details else []:
                print(f"  missing {m['kind']}: {m['what']}\n    fix: {m['fix']}", file=sys.stderr)
        return 3 if exc.code in ("not_runnable", "confirmation_required") else 2
    except KeyboardInterrupt:
        return 130


def _dispatch(args: argparse.Namespace, as_json: bool) -> int:
    if args.cmd == "state":
        st = S.state()
        hw = st["hardware"]
        _emit(
            st,
            as_json,
            f"GPU: {hw['gpus'][0]['name'] if hw['gpus'] else 'none detected'}  VRAM {hw['vram_total_gb']} GB  "
            f"RAM {hw['ram_gb']} GB  disk free {hw['disk_free_gb']} GB\ncatalog: {st['catalog']['models']} models "
            f"({st['catalog']['origin']}), last refresh {st['refresh'].get('last_success') or 'never'}\n"
            f"active jobs: {sum(j['status'] in J.ACTIVE for j in st['jobs'])}",
        )
    elif args.cmd == "caps":
        _emit(
            CAPABILITIES,
            as_json,
            "\n".join(
                f"{k:15} {v['label']}: " + ", ".join(v["subtasks"]) for k, v in CAPABILITIES.items()
            ),
        )
    elif args.cmd == "catalog":
        if args.sub == "list":
            rows = S.models(
                capability=args.capability,
                installed=args.installed,
                fit=args.fit,
                benchmarked=args.benchmarked,
                subtask=args.subtask,
            )
            _emit(
                rows,
                as_json,
                f"{'model':34} {'capability':15} {'state':10} {'GPU fit':24} licence\n"
                + "\n".join(map(_row, rows)),
            )
        elif args.sub == "show":
            d = S.describe(C.get_model(args.model), C.hardware(), L.discover())
            if as_json:
                _emit(d, True)
            else:
                rel, lic = d.get("release", {}), d.get("license", {})
                print(
                    f"{d['name']}  [{d['id']}]\n  capability: {d['capability']} ({', '.join(d.get('subtasks', []))})\n"
                    f"  release: {rel.get('hf_repo') or rel.get('url')}  rev {rel.get('pinned_revision') or rel.get('revision') or 'unverified'}"
                    f"  date {rel.get('date')}\n  licence: {lic.get('name')} ({lic.get('access')})\n"
                    f"  runtime: {', '.join(d.get('runtime', []))}  precision: {d.get('precision')}  weights: {d.get('weights_gb')} GB\n"
                    f"  GPU fit: {d['fit']['status']} [{d['fit']['basis']}] {d['fit']['reason']}\n"
                    f"  runnable here: {'yes' if d['runnable'] else 'no'}"
                )
                for m in d["missing"]:
                    print(f"    missing {m['kind']}: {m['what']}\n      fix: {m['fix']}")
                for b in d.get("benchmarks", []):
                    print(
                        f"  published: {b['metric']} = {b['value']}  ({b.get('settings')}; {b.get('source')}; {b.get('date')})"
                    )
                for u in d.get("sources", []):
                    print(f"  source: {u}")
        elif args.sub == "refresh":
            r = C.refresh()
            _emit(
                r,
                as_json,
                f"updated {r['updated']}, failed {r['failed']}; last successful refresh: {r['last_success'] or 'never'}\n"
                + r["note"]
                + ("\n(existing catalog kept for the failed sources)" if r["failed"] else ""),
            )
            return 0 if r["updated"] or not r["failed"] else 1
        else:
            _emit(C.refresh_state(), True)
    elif args.cmd == "run":
        raw = _parse_params(args.param, args.params_json)
        model = (
            {"adapter": "selftest"}
            if args.model == "selftest" and "selftest" in A.ADAPTERS
            else C.get_model(args.model)
        )
        if model.get("adapter") in A.ADAPTERS:
            raw = _coerce(A.ADAPTERS[model["adapter"]], raw)
        st = J.submit(args.model, raw, output=args.output, allow_hosted=args.allow_hosted)
        if args.wait:
            st = _wait(st["job_id"], as_json)
        _emit(
            st,
            as_json,
            f"job {st['job_id']} {st['status']}"
            + (f" -> {', '.join(st['outputs'])}" if st["outputs"] else "")
            + (
                f"\n  {st['error']['message']}\n  hint: {st['error'].get('hint')}"
                if st.get("error")
                else ""
            ),
        )
        return 0 if st["status"] in (*J.ACTIVE, "completed") else 1
    elif args.cmd == "jobs":
        if args.sub == "list":
            rows = [J.brief(s) for s in J.list_jobs(status=args.status, limit=args.limit)]
            _emit(
                rows,
                as_json,
                "\n".join(
                    f"{r['job_id']}  {r['status']:11} {(r['progress'] or {}).get('pct', 0):5.1f}%  "
                    f"{r['model']:28} {', '.join(r['outputs'])}"
                    for r in rows
                )
                or "no jobs",
            )
        elif args.sub == "status":
            _emit(J.brief(J.read_state(args.job_id)), True)
        elif args.sub == "cancel":
            st = J.cancel(args.job_id)
            _emit(st, as_json, f"job {st['job_id']} {st['status']}")
        elif args.sub == "artifacts":
            _emit(J.artifacts(args.job_id), True)
        elif args.sub == "wait":
            st = _wait(args.job_id, as_json)
            _emit(st, as_json, f"job {st['job_id']} {st['status']}")
            return 0 if st["status"] == "completed" else 1
        elif args.sub == "log":
            try:
                sys.stdout.write(
                    open(
                        J.read_state(args.job_id)["meta"]["log"], encoding="utf-8", errors="replace"
                    ).read()
                )
            except OSError:
                print("(no log yet)")
        else:
            from pathlib import Path

            paths = J.artifacts(args.job_id)["artifacts"]
            target = Path(paths[0]["path"])
            target = target.parent if args.sub == "folder" and target.is_file() else target
            subprocess.Popen(
                ["xdg-open", str(target)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            _emit({"opened": str(target)}, as_json, f"opened {target}")
    elif args.cmd == "llm":
        if args.sub == "list":
            d = L.discover()
            lines = [
                f"{k}: {'up' if v.get('up') else 'down'} {v.get('url', '')} {v.get('error', '')}"
                for k, v in d["servers"].items()
            ]
            lines += [
                f"  {m['ref']:40} {m.get('size_gb') or '?'} GB  {m.get('quantization') or ''}"
                for m in d["models"]
            ]
            lines += [
                f"  on disk (not served): {g['path']}  {g['size_gb']} GB" for g in d["gguf_on_disk"]
            ]
            _emit(d, as_json, "\n".join(lines))
        else:
            r = L.benchmark(
                args.model,
                options={
                    k: v
                    for k, v in (("context", args.context), ("gpu_layers", args.gpu_layers))
                    if v is not None
                },
            )
            _emit(
                r,
                as_json,
                f"{r['model']}: TTFT {r['ttft_s']} s, prompt {r['prompt_tps']} tok/s, generation {r['gen_tps']} tok/s, "
                f"context {r['context']}, structured output {'pass' if r['structured_output']['pass'] else 'FAIL'}, "
                f"tool calling {'pass' if r['tool_calling']['pass'] else 'FAIL'}, VRAM {r['peak_vram_gb']} GB",
            )
    elif args.cmd == "chat":
        return _chat(args)
    elif args.cmd == "bench":
        cat = C.load_catalog()
        if args.sub == "list":
            _emit(bench.lookup(cat, model=args.model, capability=args.capability), True)
        elif args.sub == "rank":
            rows = bench.rank(cat, args.capability, args.by)
            _emit(
                rows,
                as_json,
                "\n".join(
                    f"{i + 1}. {r['model']:30} runtime {r.get('runtime_s')} s  peak VRAM {r.get('peak_vram_gb')} GB  "
                    f"gen {r.get('gen_tps')} tok/s"
                    for i, r in enumerate(rows)
                )
                or "no comparable local measurements yet (run: ai-media bench run MODEL...)",
            )
        else:
            results = []
            for mid in args.models:  # strictly one at a time: no competing GPU jobs
                if ":" in mid and mid.split(":", 1)[0] in L.PROVIDERS:
                    results.append(L.benchmark(mid))
                    continue
                model = C.get_model(mid)
                fx = bench.FIXTURES.get(model["capability"])
                if fx is None:
                    results.append(
                        {
                            "model": mid,
                            "skipped": f"no fixture for {model['capability']}; needs your own input files",
                        }
                    )
                    continue
                accepted = (
                    {p.name for p in A.get_adapter(model["adapter"]).params}
                    if model.get("adapter")
                    else set()
                )
                try:
                    st = J.submit(
                        mid,
                        {k: v for k, v in fx.items() if k in accepted},
                        fixture=f"{model['capability']}-v1",
                    )
                except HubError as exc:
                    results.append(
                        {
                            "model": mid,
                            "skipped": exc.message,
                            "missing": exc.details.get("missing"),
                        }
                    )
                    continue
                st = _wait(st["job_id"], as_json, timeout=args.timeout)
                if st["status"] in J.ACTIVE:
                    st = J.cancel(st["job_id"])
                    st["error"] = {
                        "message": f"exceeded the {args.timeout:.0f} s limit and was cancelled"
                    }
                results.append(st)
            _emit(results, True)
    elif args.cmd == "adapters":
        hw = C.hardware()
        rows = [
            {
                **A.check(a, hw=hw),
                "capability": a.capability,
                "label": a.label,
                "notes": a.notes,
                "params": [p.as_dict() for p in a.params],
            }
            for a in A.ADAPTERS.values()
            if not args.adapter or a.id == args.adapter
        ]
        _emit(
            rows,
            as_json,
            "\n".join(
                f"{r['adapter']:16} {'ok' if r['runnable'] else 'missing: ' + '; '.join(m['what'] for m in r['missing'])}"
                for r in rows
            ),
        )
    return 0


def _chat(args: argparse.Namespace) -> int:
    options = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "context": args.context,
        "gpu_layers": args.gpu_layers,
        "seed": args.seed,
    }
    if args.stdin_json:
        try:
            doc = json.loads(sys.stdin.read())
        except ValueError as exc:
            raise InvalidRequest(f"stdin is not valid JSON: {exc}") from None
        messages = doc.get("messages")
        options.update(doc.get("options") or {})
    else:
        text = args.message if args.message is not None else sys.stdin.read()
        messages = ([{"role": "system", "content": args.system}] if args.system else []) + [
            {"role": "user", "content": text}
        ]
    for ev in L.chat_stream(args.model, messages, options):
        if args.stream_json:
            print(json.dumps(ev, ensure_ascii=False), flush=True)
        elif ev["type"] == "token":
            sys.stdout.write(ev["text"])
            sys.stdout.flush()
        else:
            s = ev["stats"]
            print(
                f"\n[{s.get('gen_tokens')} tokens, TTFT {s.get('ttft_s')} s, {s.get('gen_tps')} tok/s, context {s.get('context')}]",
                file=sys.stderr,
            )
    return 0
