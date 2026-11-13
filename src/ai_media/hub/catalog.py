"""Model catalog: a shipped seed, a refreshable local copy, and hardware fit.

Refresh fetches *metadata only* (Hugging Face model-info JSON): revision, dates,
file sizes, licence tag, gating. It never downloads weights and never runs
anything it finds. A failed source leaves the previous entry untouched, and the
catalog on disk is replaced only after a refresh produced a valid document.
Adapter revisions (``pinned_revision``) are never changed by a refresh; a newer
upstream revision is only reported.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from importlib import resources
from pathlib import Path
from typing import Any

from ai_media.hub.capabilities import CAPABILITIES
from ai_media.hub.config import HubConfig, cache_dir, load_hub_config
from ai_media.hub.errors import NotFound

SCHEMA = 1
HF_API = "https://huggingface.co/api/models/"
FIT_ORDER = {"gpu": 0, "gpu-offload": 1, "cpu": 2, "no-fit": 3, "unknown": 4, "n/a": 5}


def seed_path() -> Path:
    return Path(str(resources.files("ai_media.hub") / "data" / "catalog.json"))


def local_path() -> Path:
    return cache_dir() / "catalog.json"


def refresh_state_path() -> Path:
    return cache_dir() / "refresh.json"


def _valid(doc: Any) -> bool:
    return (
        isinstance(doc, dict)
        and doc.get("schema") == SCHEMA
        and isinstance(doc.get("models"), list)
        and all(
            isinstance(m, dict) and m.get("id") and m.get("capability") in CAPABILITIES
            for m in doc["models"]
        )
    )


def _read(path: Path) -> dict[str, Any] | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if _valid(doc) else None


def music_entries() -> list[dict[str, Any]]:
    """Music models come from the prompt2music registry, the single source of truth for that subsystem."""
    try:
        from ai_media.music.registry import all_models
    except Exception:  # noqa: BLE001 - the catalog must load even if the music package is broken
        return []
    out = []
    for i, spec in enumerate(m for m in all_models() if m.kind == "music"):
        caps = spec.capabilities
        src = spec.sources[0] if spec.sources else None
        out.append(
            {
                "id": spec.id,
                "name": spec.name,
                "capability": "music",
                "subtasks": [
                    t
                    for t, ok in (("instrumental", caps.instrumental), ("vocal", caps.vocals))
                    if ok
                ],
                "availability": "weights",
                "adapter": "prompt2music",
                "adapter_model": spec.id,
                "rank": i + 1,
                "aliases": list(spec.aliases),
                "diagnostic": spec.diagnostic,
                "cpu_ok": spec.diagnostic,
                "release": {
                    "hf_repo": src.repo_id if src else None,
                    "revision": src.revision if src else None,
                    "pinned_revision": src.revision if src and len(src.revision) == 40 else None,
                    "date": None,
                    "url": spec.upstream,
                    "revision_status": "from the prompt2music registry"
                    + (
                        ""
                        if not src or len(src.revision) == 40
                        else f" (tracks '{src.revision}', not a pinned commit)"
                    ),
                },
                "license": {
                    "name": spec.license,
                    "url": spec.license_url,
                    "commercial": spec.commercial_use,
                    "gated": spec.gated,
                    "access": "gated download" if spec.gated else "open download",
                },
                "runtime": [f"prompt2music backend '{spec.backend}' (own venv)"],
                "precision": "per backend (bf16/fp16)",
                "weights_gb": spec.approx_size_gb,
                "memory": {
                    "gpu_resident_gb": spec.recommended_vram_gb or None,
                    "gpu_offload_gb": spec.min_vram_gb or None,
                    "cpu_ram_gb": 4 if spec.cpu_capable else None,
                    "documented": f"registry: min {spec.min_vram_gb} GB, recommended {spec.recommended_vram_gb} GB",
                    "basis": spec.verification,
                },
                "inputs": ["text"]
                + (["lyrics"] if caps.lyrics else [])
                + (["reference audio"] if caps.reference_audio else []),
                "outputs": [
                    f"audio {caps.sample_rate} Hz, {caps.channels} ch, up to {caps.max_duration:g} s"
                ],
                "benchmarks": [],
                "notes": spec.description + (" " + " ".join(spec.notes) if spec.notes else ""),
                "sources": [
                    u for u in (spec.upstream, spec.license_url) if u and u.startswith("http")
                ],
            }
        )
    return out


def load_catalog() -> dict[str, Any]:
    """Refreshed local copy when present and valid, else the shipped seed. Never needs the network."""
    seed = _read(seed_path())
    if seed is None:
        raise RuntimeError(f"shipped catalog is invalid: {seed_path()}")
    local = _read(local_path())
    doc = {**seed, "origin": "seed"} if local is None else {**local, "origin": "refreshed"}
    doc["models"] = list(doc["models"])
    known = {m["id"] for m in doc["models"]}
    # Entries added to the seed by a newer release appear even with an older refreshed copy.
    doc["models"] += [m for m in seed["models"] + music_entries() if m["id"] not in known]
    return doc


def refresh_state() -> dict[str, Any]:
    try:
        return json.loads(refresh_state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"last_success": None, "last_attempt": None, "sources": {}}


def get_model(model_id: str, catalog: dict[str, Any] | None = None) -> dict[str, Any]:
    cat = catalog or load_catalog()
    wanted = model_id.lower()
    for m in cat["models"]:
        if m["id"].lower() == wanted or wanted in [a.lower() for a in m.get("aliases", [])]:
            return m
    raise NotFound(
        f"model {model_id!r} is not in the catalog", hint="list ids with: ai-media catalog list"
    )


def _atomic_write(path: Path, doc: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _fetch_json(url: str, timeout: float) -> dict[str, Any]:
    if not url.startswith(HF_API):  # the only host a refresh may contact
        raise ValueError(f"refusing to fetch {url}")
    req = urllib.request.Request(
        url, headers={"User-Agent": "ai-media-catalog/1", "Accept": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https host
        if "json" not in resp.headers.get("Content-Type", ""):
            raise ValueError("unexpected content type")
        return json.loads(resp.read(8 * 1024 * 1024).decode("utf-8"))


def _apply_upstream(model: dict[str, Any], info: dict[str, Any]) -> None:
    files = info.get("siblings") or []
    size = sum(int(f.get("size") or 0) for f in files)
    card = info.get("cardData") or {}
    model["upstream"] = {
        "revision": info.get("sha"),
        "last_modified": info.get("lastModified"),
        "created": info.get("createdAt"),
        "gated": info.get("gated", False),
        "license_tag": card.get("license")
        or next(
            (t.split(":", 1)[1] for t in info.get("tags", []) if t.startswith("license:")), None
        ),
        "repo_size_gb": round(size / 1024**3, 2) if size else None,
        "files": len(files),
        "checked": time.strftime("%Y-%m-%d"),
    }
    pinned = model.get("release", {}).get("pinned_revision")
    model["update_available"] = bool(pinned and info.get("sha") and pinned != info.get("sha"))


def refresh(cfg: HubConfig | None = None, *, fetch=_fetch_json) -> dict[str, Any]:
    """Update upstream metadata. Returns a per-source report; the catalog stays usable whatever happens."""
    cfg = cfg or load_hub_config()
    cat = load_catalog()
    state = refresh_state()
    sources: dict[str, Any] = {}
    ok = failed = 0
    for model in cat["models"]:
        repo = model.get("release", {}).get("hf_repo")
        if not repo:
            continue
        try:
            _apply_upstream(
                model, fetch(HF_API + repo + "?blobs=true", float(cfg["refresh_timeout_s"]))
            )
            sources[model["id"]] = {"ok": True}
            ok += 1
        except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError) as exc:
            sources[model["id"]] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}
            failed += 1
    now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    state.update({"last_attempt": now, "sources": sources, "updated": ok, "failed": failed})
    if ok:
        doc = {k: v for k, v in cat.items() if k != "origin"}
        doc["models"] = [
            m for m in doc["models"] if m.get("adapter") != "prompt2music"
        ]  # always rebuilt from the registry
        doc["refreshed"] = now
        if _valid(doc):
            _atomic_write(local_path(), doc)
            state["last_success"] = now
    _atomic_write(refresh_state_path(), state)
    return {
        "updated": ok,
        "failed": failed,
        "last_success": state.get("last_success"),
        "last_attempt": now,
        "sources": sources,
        "note": "metadata only; no weights or code were downloaded",
    }


# --------------------------------------------------------------------------- hardware fit
def hardware() -> dict[str, Any]:
    from ai_media.shared.gpu import query_gpus
    from ai_media.shared.hardware import probe_hardware

    hw = probe_hardware()
    gpus = query_gpus()
    disk = None
    try:
        st = os.statvfs(str(Path.home()))
        disk = round(st.f_bavail * st.f_frsize / 1024**3, 1)
    except OSError:
        pass
    return {
        "gpus": [g.as_dict() for g in gpus],
        "vram_total_gb": round(gpus[0].memory_total_mb / 1024, 1) if gpus else None,
        "vram_free_gb": round(gpus[0].memory_free_mb / 1024, 1) if gpus else None,
        "ram_gb": round(hw.ram_total_mb / 1024, 1) if hw.ram_total_mb else None,
        "disk_free_gb": disk,
        "cpus": hw.cpu_count,
    }


def fit(
    model: dict[str, Any], hw: dict[str, Any], measured: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Where the model can run here: gpu | gpu-offload | cpu | no-fit | unknown, and on what basis."""
    if model.get("availability", "weights") != "weights":
        return {
            "status": "n/a",
            "basis": "n/a",
            "reason": f"no downloadable weights ({model.get('availability')})",
        }
    peaks = [
        m["peak_vram_gb"]
        for m in (measured or [])
        if m.get("model") == model["id"] and m.get("peak_vram_gb")
    ]
    vram = hw.get("vram_total_gb")
    if peaks and vram:
        mode = (
            next(
                (m.get("placement") for m in measured or [] if m.get("model") == model["id"]), None
            )
            or "gpu"
        )
        return {
            "status": mode,
            "basis": "measured",
            "peak_vram_gb": max(peaks),
            "reason": f"measured locally: peak {max(peaks):.1f} GB of {vram:.1f} GB",
        }
    mem = model.get("memory") or {}
    full, offload, cpu_ok = (
        mem.get("gpu_resident_gb"),
        mem.get("gpu_offload_gb"),
        mem.get("cpu_ram_gb"),
    )
    if vram is None:
        ram = hw.get("ram_gb") or 0
        if cpu_ok and ram >= cpu_ok:
            return {
                "status": "cpu",
                "basis": "estimated",
                "reason": f"no GPU detected; needs ~{cpu_ok} GB RAM on CPU",
            }
        return {
            "status": "no-fit" if (full or offload) else "unknown",
            "basis": "estimated" if (full or offload) else "unknown",
            "reason": "no NVIDIA GPU detected (nvidia-smi missing or failed)",
        }
    if full and vram >= full:
        return {
            "status": "gpu",
            "basis": "estimated",
            "reason": f"documented ~{full} GB fully on GPU; {vram} GB present",
        }
    if offload and vram >= offload:
        return {
            "status": "gpu-offload",
            "basis": "estimated",
            "reason": f"needs CPU offload: ~{offload} GB VRAM with offload"
            + (f" (~{full} GB resident)" if full else ""),
        }
    if full or offload:
        need = offload or full
        return {
            "status": "no-fit",
            "basis": "estimated",
            "reason": f"needs ~{need} GB VRAM; {vram} GB present",
        }
    return {
        "status": "unknown",
        "basis": "unknown",
        "reason": "upstream documents no memory requirement",
    }
