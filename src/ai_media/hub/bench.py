"""Local measurements, kept apart from published numbers.

Every completed hub job appends one record (runtime, peak VRAM, exact settings).
``ai-media bench run`` produces comparable records by running the same fixture
with the same settings through several models. Mock runs are stored with
``mock: true`` and never mixed into hardware results.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from ai_media.hub.config import data_dir

FIXTURES: dict[str, dict[str, Any]] = {
    "text-to-image": {
        "prompt": "a red fox sitting in fresh snow at dawn, 35mm photograph",
        "seed": 7,
        "steps": 8,
        "width": 1024,
        "height": 1024,
    },
    "music": {
        "prompt": "warm lo-fi hip hop, mellow electric piano, vinyl crackle, 82 bpm",
        "duration": 10,
        "seed": 7,
    },
    "llm": {
        "prompt": "Explain in exactly three sentences why the sky is blue.",
        "max_tokens": 160,
        "seed": 7,
        "temperature": 0.0,
    },
}


def store_path() -> Path:
    return data_dir() / "benchmarks.jsonl"


def record(entry: dict[str, Any]) -> dict[str, Any]:
    entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **entry}
    with store_path().open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")
    return entry


def load(
    *, model: str | None = None, capability: str | None = None, include_mock: bool = False
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    try:
        lines = store_path().read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("mock") and not include_mock:
            continue
        if model and e.get("model") != model:
            continue
        if capability and e.get("capability") != capability:
            continue
        out.append(e)
    return out


def lookup(
    catalog: dict[str, Any], *, model: str | None = None, capability: str | None = None
) -> dict[str, Any]:
    """Published benchmarks (with source, metric, settings, date) beside local measurements."""
    published = []
    for m in catalog["models"]:
        if (model and m["id"] != model) or (capability and m["capability"] != capability):
            continue
        published += [{"model": m["id"], **b} for b in m.get("benchmarks", [])]
    return {
        "published": published,
        "local": load(model=model, capability=capability),
        "note": "published numbers come from the cited source and its settings; local numbers were measured on this machine",
    }


def rank(catalog: dict[str, Any], capability: str, by: str = "speed") -> list[dict[str, Any]]:
    """Rank models of one capability by a local metric. Only models with a comparable local measurement appear."""
    key = {"speed": "runtime_s", "memory": "peak_vram_gb", "throughput": "gen_tps"}.get(by)
    if key is None:
        from ai_media.hub.errors import InvalidRequest

        raise InvalidRequest(
            f"cannot rank by {by!r}",
            hint="speed | memory | throughput (quality has no local metric; "
            "see published benchmarks)",
        )
    best: dict[str, dict[str, Any]] = {}
    for e in load(capability=capability):
        if e.get(key) is None or not e.get("fixture"):
            continue  # only fixture runs are comparable with each other
        cur = best.get(e["model"])
        better = cur is None or (e[key] > cur[key] if by == "throughput" else e[key] < cur[key])
        if better:
            best[e["model"]] = e
    return sorted(best.values(), key=lambda e: e[key], reverse=(by == "throughput"))
