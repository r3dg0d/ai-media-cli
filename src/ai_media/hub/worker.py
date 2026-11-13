"""Detached job worker: ``python -m ai_media.hub.worker <job_id>``.

Holds the shared GPU lock for the whole run (so two jobs never load models onto
one GPU), streams the command's output to the job log, turns it into progress,
samples VRAM, and on SIGTERM ends the model's process group before exiting.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from ai_media.hub.jobs import job_dir, read_state, write_state

STEP = re.compile(r"(?<!\d)(\d{1,5})\s*/\s*(\d{1,5})(?!\d)")
PCT = re.compile(r"(?<!\d)(\d{1,3})(?:\.\d+)?\s?%")
ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def parse_progress(line: str, total_hint: int | None = None) -> float | None:
    """Percentage from a progress line such as ``12/30``, ``step 12/30`` or ``40%``."""
    line = ANSI.sub("", line)
    best = None
    for m in STEP.finditer(line):
        a, b = int(m.group(1)), int(m.group(2))
        if 0 < b <= 100000 and a <= b and (total_hint is None or b == total_hint or best is None):
            best = 100.0 * a / b
            if total_hint is not None and b == total_hint:
                return best
    if best is not None:
        return best
    m = PCT.search(line)
    if m and 0 <= int(m.group(1)) <= 100:
        return float(m.group(1))
    return None


def _group_vram_mb(pgid: int) -> int:
    """VRAM used by processes in the job's process group, per nvidia-smi."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return 0
    total = 0
    for row in res.stdout.splitlines():
        try:
            pid, used = (int(x.strip()) for x in row.split(","))
            if os.getpgid(pid) == pgid:
                total += used
        except (ValueError, ProcessLookupError, PermissionError):
            continue
    return total


class Worker:
    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        self.state = read_state(job_id, reconcile=False)
        self.meta: dict[str, Any] = self.state["meta"]
        self.child: subprocess.Popen[bytes] | None = None
        self.cancelled = threading.Event()
        self.peak_mb = 0
        self._save_lock = threading.Lock()

    def save(self, status: str | None = None, **meta: Any) -> None:
        with self._save_lock:
            if status:
                self.state["status"] = status
            self.meta.update(meta)
            write_state(self.state)

    def on_term(self, *_: Any) -> None:
        self.cancelled.set()
        self.stop_child()

    def stop_child(self, grace: float = 8.0) -> None:
        child = self.child
        if child is None or child.poll() is not None:
            return
        for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 3.0)):
            try:
                os.killpg(child.pid, sig)
            except (ProcessLookupError, PermissionError):
                return
            try:
                child.wait(timeout=wait)
                return
            except subprocess.TimeoutExpired:
                continue

    def wait_for_gpu(self):
        if self.meta.get("gpu_lock") != "hub":
            return None
        from ai_media.music.gpu import GpuLock  # the same lock file prompt2music uses

        lock = GpuLock()
        deadline = time.monotonic() + float(self.meta.get("lock_timeout_s") or 3600)
        announced = False
        while not lock.acquire(timeout=0):
            if self.cancelled.is_set() or (job_dir(self.job_id) / "cancel").exists():
                self.cancelled.set()
                return None
            if time.monotonic() > deadline:
                raise TimeoutError("timed out waiting for the GPU lock")
            if not announced:
                self.save(
                    "waiting-gpu",
                    queue_reason=f"another job holds the GPU ({lock.holder() or 'unknown'})",
                    progress={"pct": 0, "stage": "waiting for the GPU"},
                )
                announced = True
            time.sleep(0.5)
        return lock

    def run(self) -> int:
        signal.signal(signal.SIGTERM, self.on_term)
        signal.signal(signal.SIGINT, self.on_term)
        self.save(worker_pid=os.getpid())
        lock = None
        t0 = time.monotonic()
        try:
            lock = self.wait_for_gpu()
            if self.cancelled.is_set():
                self.save("cancelled", progress={"pct": 0, "stage": "cancelled"}, queue_reason=None)
                return 130
            out = Path(self.meta["output"])
            if out.suffix:
                out.parent.mkdir(parents=True, exist_ok=True)
            env = {**os.environ, "PYTHONUNBUFFERED": "1", "NO_COLOR": "1", "TERM": "dumb"}
            with open(self.meta["log"], "ab") as log:
                self.child = subprocess.Popen(
                    self.meta["argv"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    env=env,
                )
                self.save(
                    "running",
                    child_pid=self.child.pid,
                    queue_reason=None,
                    started=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    progress={"pct": 0, "stage": "starting"},
                )
                sampler = threading.Thread(target=self.sample_vram, daemon=True)
                sampler.start()
                self.pump(log)
                code = self.child.wait()
            runtime = round(time.monotonic() - t0, 2)
            peak = round(self.peak_mb / 1024, 2) if self.peak_mb else None
            if self.cancelled.is_set():
                self.save(
                    "cancelled",
                    runtime_s=runtime,
                    peak_vram_gb=peak,
                    progress={**self.meta.get("progress", {}), "stage": "cancelled"},
                )
                return 130
            outputs = [str(out)] if out.exists() else []
            if code == 0 and not outputs and self.meta.get("adapter") == "3dai":
                outputs = self.threedai_outputs()
            if code == 0 and outputs:
                self.save(
                    "completed",
                    outputs=outputs,
                    runtime_s=runtime,
                    peak_vram_gb=peak,
                    progress={"pct": 100, "stage": "done"},
                )
                self.record(runtime, peak)
                return 0
            self.save(
                "failed",
                runtime_s=runtime,
                peak_vram_gb=peak,
                error=self.diagnose(code, bool(outputs)),
            )
            return 1
        except Exception as exc:  # noqa: BLE001 - the state file must always get an outcome
            self.stop_child()
            self.save(
                "failed", error={"code": "worker_error", "message": f"{type(exc).__name__}: {exc}"}
            )
            return 1
        finally:
            if lock is not None:
                lock.release()

    def pump(self, log) -> None:
        assert self.child is not None and self.child.stdout is not None
        total = self.meta.get("progress_total")
        last_write = 0.0
        buf = b""
        while True:
            chunk = self.child.stdout.read1(4096)
            if not chunk:
                break
            log.write(chunk)
            log.flush()
            buf += chunk
            parts = re.split(rb"[\r\n]", buf)
            buf = parts.pop()
            for raw in parts:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                pct = parse_progress(line, int(total) if total else None)
                now = time.monotonic()
                if pct is not None and now - last_write > 0.25:
                    self.save(progress={"pct": round(min(pct, 99.0), 1), "stage": "running"})
                    last_write = now

    def sample_vram(self) -> None:
        while self.child is not None and self.child.poll() is None:
            self.peak_mb = max(self.peak_mb, _group_vram_mb(self.child.pid))
            time.sleep(1.0)

    def threedai_outputs(self) -> list[str]:
        from ai_media.shared.jobs import jobs_root

        dirs = sorted(
            (d for d in jobs_root("3dai").iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime
        )
        return [str(dirs[-1])] if dirs else []

    def diagnose(self, code: int, has_output: bool) -> dict[str, Any]:
        """Turn a failed run into something actionable, from the tail of its own log."""
        try:
            tail = ANSI.sub(
                "", Path(self.meta["log"]).read_bytes()[-6000:].decode("utf-8", "replace")
            )
        except OSError:
            tail = ""
        lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
        low = tail.lower()
        hint = None
        if "out of memory" in low or "cuda oom" in low:
            hint = "the GPU ran out of memory: lower the resolution/steps, use the low-vram memory profile, or close other GPU apps"
        elif "no module named" in low or "notinstalled" in low or "not installed" in low:
            hint = "a dependency or model environment is missing: run the adapter's setup script (see `ai-media catalog show MODEL`)"
        elif "no such file" in low or "not found" in low:
            hint = "a file or weight path is missing: check `ai-media catalog show MODEL` for what is expected where"
        elif "cuda" in low and ("not available" in low or "required" in low):
            hint = "CUDA is not available to this command: check `nvidia-smi` and the environment's torch build"
        message = lines[-1][:400] if lines else f"exited with status {code}"
        if code == 0 and not has_output:
            message = (
                "the command succeeded but did not write the expected output: "
                + self.meta["output"]
            )
        return {
            "code": "runner_failed",
            "message": message,
            "exit_status": code,
            "hint": hint or f"full log: {self.meta['log']}",
            "log_tail": lines[-8:],
        }

    def record(self, runtime: float, peak: float | None) -> None:
        from ai_media.hub import bench

        m = self.meta
        bench.record(
            {
                "model": m["model"],
                "capability": m["capability"],
                "adapter": m["adapter"],
                "job_id": self.job_id,
                "revision": m.get("revision"),
                "runtime_s": runtime,
                "peak_vram_gb": peak,
                "settings": {
                    k: v
                    for k, v in m["params"].items()
                    if k not in ("prompt", "lyrics", "negative_prompt")
                },
                "fixture": m.get("fixture"),
                "outputs": m.get("outputs"),
                "mock": bool(m.get("mock")),
            }
        )


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m ai_media.hub.worker JOB_ID", file=sys.stderr)
        return 2
    return Worker(args[0]).run()


if __name__ == "__main__":
    sys.exit(main())
