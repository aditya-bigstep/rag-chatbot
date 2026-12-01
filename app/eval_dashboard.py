"""What the Evaluation page shows: the two saved eval runs, compared on the measures that matter.

Reads evals/results/v1.json and v2.json (written by `python -m evals.run`) and returns plain dicts for the
template. Nothing here calls a model. Whether a measure "improved" is worked out from the numbers, so the
page stays right when the evals are run again.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

RESULTS_DIR = Path(__file__).resolve().parent.parent / "evals" / "results"
BASELINE, CANDIDATE = "v1", "v2"

# A change smaller than this counts as "no real change": 3 points for shares, 10% for times and counts.
# With 12 topics and one run per version, smaller differences are noise.
SHARE_NOISE = 0.03
RELATIVE_NOISE = 0.10

COST = "Speed and cost"


@dataclass(frozen=True)
class Measure:
    group: str  # where it sits in a result row: report | chat | system
    key: str
    name: str
    area: str  # Report | Chatbot | Speed and cost
    kind: str  # share (0..1, shown as %) | seconds | count
    better: str  # higher | lower
    what: str  # one short line a newcomer can read


# The measures worth a reader's time. The full table is in docs/EVALUATION.md.
_ROWS = [
    ("report", "hallucination_rate", "Unsupported sentences", "Report", "share", "lower", "Not backed by sources"),
    ("report", "uncited_sentences", "Sentences with no citation", "Report", "count", "lower", "Per report, no source"),
    ("chat", "answer_relevancy", "Chatbot answers the question", "Chatbot", "share", "higher", "Answers on point"),
    ("chat", "faithfulness", "Chatbot sticks to the report", "Chatbot", "share", "higher", "Nothing made up"),
    ("chat", "answered_rate", "Answerable questions answered", "Chatbot", "share", "higher", "Not wrongly refused"),
    ("report", "citation_url_valid", "Cited links that open", "Report", "share", "higher", "The sources are real"),
    ("chat", "idk_correct", "Off-topic questions refused", "Chatbot", "share", "higher", "Says so, does not guess"),
    ("report", "coverage", "Topic coverage", "Report", "share", "higher", "Key aspects covered"),
    ("chat", "context_precision", "Retrieval precision", "Chatbot", "share", "higher", "From the right section"),
    ("report", "readability", "Readability", "Report", "share", "higher", "Clarity, organisation, flow"),
    ("system", "latency_seconds", "Time to write a report", COST, "seconds", "lower", "Seconds per report"),
    ("system", "llm_calls", "Model calls per report", COST, "count", "lower", "More calls cost more"),
]
MEASURES = [Measure(*row) for row in _ROWS]

# The four figures the page leads with, in this order.
HIGHLIGHTS = ("hallucination_rate", "answer_relevancy", "uncited_sentences", "latency_seconds")


def _load(label: str, results_dir: Path) -> dict[str, Any] | None:
    path = results_dir / f"{label}.json"
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    data["topics"] = [row for row in data.get("topics", []) if "error" not in row]
    data["run_at"] = datetime.fromtimestamp(path.stat().st_mtime)
    return data


def _average(rows: list[dict[str, Any]], group: str, key: str) -> float | None:
    values = [row[group][key] for row in rows if row.get(group, {}).get(key) is not None]
    return sum(values) / len(values) if values else None


def _status(measure: Measure, old: float, new: float) -> str:
    """better | same | worse, from the candidate's point of view."""
    change = new - old
    if measure.kind == "share":
        small = abs(change) < SHARE_NOISE
    else:
        small = abs(change) < RELATIVE_NOISE * max(old, new, 1e-9)
    if small:
        return "same"
    return "better" if (change > 0) == (measure.better == "higher") else "worse"


def _show(kind: str, value: float) -> str:
    if kind == "share":
        return f"{value * 100:.0f}%"
    if kind == "seconds":
        return f"{value:.0f} s"
    return f"{value:.0f}" if value >= 10 or float(value).is_integer() else f"{value:.1f}"


def _change(measure: Measure, old: float, new: float) -> str:
    """The size of the change in words a reader can use: "+17 points", "2.2× as long", "down to 0"."""
    if measure.kind == "share":
        points = round(new * 100) - round(old * 100)  # from the rounded figures, so it matches what is shown
        if points == 0:
            return "no change"
        return f"{points:+d} point{'s' if abs(points) != 1 else ''}".replace("-", "−")
    if old > 0 and new > 0:
        ratio = new / old
        if abs(ratio - 1) < 0.05:
            return "no change"
        return f"{ratio:.1f}× as {'long' if measure.kind == 'seconds' else 'many'}"
    return "no change" if old == new else f"{'down' if new < old else 'up'} to {_show(measure.kind, new)}"


def _row(measure: Measure, old: float, new: float) -> dict[str, Any]:
    # Shares sit on a common 0..100% scale. Times and counts are scaled to the larger of the two.
    top = 1.0 if measure.kind == "share" else max(old, new, 1e-9)
    return {
        "key": measure.key,
        "name": measure.name,
        "area": measure.area,
        "what": measure.what,
        "lower_is_better": measure.better == "lower",
        "status": _status(measure, old, new),
        "change": _change(measure, old, new),
        "old": _show(measure.kind, old),
        "new": _show(measure.kind, new),
        "old_width": round(old / top * 100, 1),
        "new_width": round(new / top * 100, 1),
    }


def _verdict(rows: list[dict[str, Any]]) -> dict[str, Any]:
    quality = [row for row in rows if row["area"] != COST]
    count = {status: sum(row["status"] == status for row in quality) for status in ("better", "same", "worse")}
    if count["better"] > count["worse"]:
        answer = "Yes"
    elif count["better"] < count["worse"]:
        answer = "No"
    else:
        answer = "Mixed"
    return {
        "answer": answer,
        "total": len(quality),
        **count,
    }


def _by_topic(old_rows: list[dict[str, Any]], new_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The headline measure (unsupported sentences) for each topic, so the average can be checked against them."""
    new_by_topic = {row["topic"]: row for row in new_rows}
    pairs = []
    for row in old_rows:
        old = row.get("report", {}).get("hallucination_rate")
        new = new_by_topic[row["topic"]].get("report", {}).get("hallucination_rate")
        if old is not None and new is not None:
            pairs.append((row["topic"], old, new))
    if not pairs:
        return {"rows": [], "ticks": [], "lower": 0, "level": 0, "higher": 0}
    highest = max(max(old, new) for _, old, new in pairs)
    top = max(1, math.ceil(highest * 10 - 1e-9)) / 10  # the axis ends at the next 10% up
    rows = []
    for topic, old, new in pairs:
        points = round(new * 100) - round(old * 100)
        direction = "level" if abs(new - old) < SHARE_NOISE else "lower" if new < old else "higher"
        rows.append(
            {
                "topic": topic,
                "old": f"{old * 100:.0f}%",
                "new": f"{new * 100:.0f}%",
                "old_at": round(old / top * 100, 1),
                "new_at": round(new / top * 100, 1),
                "direction": direction,
                "points": abs(points),
            }
        )
    steps = round(top * 10)
    ticks = [{"at": round(i / steps * 100, 1), "label": f"{i * 10}%"} for i in range(steps + 1)]
    tally = {name: sum(row["direction"] == name for row in rows) for name in ("lower", "level", "higher")}
    return {"rows": rows, "ticks": ticks, **tally}


def _version(label: str, name: str, data: dict[str, Any]) -> dict[str, Any]:
    config = data.get("config", {})
    return {
        "label": label,
        "name": name,
        "verify": bool(config.get("verify")),
        "retrieval": str(config.get("retrieval", "")),
        "model": str(config.get("model", "")),
        "judge": str(config.get("judge", "")),
        "sections": config.get("sections"),
    }


def build(results_dir: Path | None = None) -> dict[str, Any] | None:
    """Everything the page needs, or None when the two runs have no finished topic in common."""
    results_dir = results_dir or RESULTS_DIR
    old_run, new_run = _load(BASELINE, results_dir), _load(CANDIDATE, results_dir)
    if old_run is None or new_run is None:
        return None
    shared = {row["topic"] for row in old_run["topics"]} & {row["topic"] for row in new_run["topics"]}
    old_rows = [row for row in old_run["topics"] if row["topic"] in shared]
    new_rows = [row for row in new_run["topics"] if row["topic"] in shared]
    if not shared:
        return None

    rows = []
    for measure in MEASURES:
        old, new = _average(old_rows, measure.group, measure.key), _average(new_rows, measure.group, measure.key)
        if old is not None and new is not None:
            rows.append(_row(measure, old, new))

    def total(run_rows: list[dict[str, Any]], group: str, key: str) -> int:
        return int(sum(row.get(group, {}).get(key) or 0 for row in run_rows))

    return {
        "topics": len(shared),
        "run_at": max(old_run["run_at"], new_run["run_at"]),
        "versions": [_version(BASELINE, "Baseline", old_run), _version(CANDIDATE, "Full system", new_run)],
        "sentences": total(old_rows, "report", "sentences") + total(new_rows, "report", "sentences"),
        "questions": total(old_rows, "chat", "questions") + total(new_rows, "chat", "questions"),
        "highlights": [row for key in HIGHLIGHTS for row in rows if row["key"] == key],
        "verdict": _verdict(rows),
        "groups": [
            {"status": "better", "title": "What improved", "rows": [r for r in rows if r["status"] == "better"]},
            {"status": "same", "title": "What did not change", "rows": [r for r in rows if r["status"] == "same"]},
            {
                "status": "worse",
                "title": "What got worse or costs more",
                "rows": [r for r in rows if r["status"] == "worse"],
            },
        ],
        "by_topic": _by_topic(old_rows, new_rows),
        "noise_points": round(SHARE_NOISE * 100),
    }
