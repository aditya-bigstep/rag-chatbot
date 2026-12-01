"""Precision and recall of the conflict check on the seeded cases (evals/conflict_cases.py).

    uv run python -m evals.conflicts          # scripted LLM: measures the code around the model (no API calls)
    uv run python -m evals.conflicts --live   # the LLM and embedder from .env: measures the whole agent

A conflict counts as correct only when its resolution is right, and for RESOLVED also its winning source.
"Detection" precision/recall ignore the resolution: was a conflict found where one exists, and only there?
"""

from __future__ import annotations

import argparse
import time

from evals.conflict_cases import CASES, run_case, score_cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action="store_true", help="use the configured LLM and embedder (costs API calls)")
    args = parser.parse_args()

    llm = embedder = None
    if args.live:
        from app.chat.llm import get_llm
        from app.vectordb.embeddings import get_embedder

        llm, embedder = get_llm(), get_embedder()

    results = {}
    print(f"{'case':38} {'expected':12} {'got':12} claims  dropped  seconds")
    for case in CASES:
        started = time.time()
        items, stats, _ = run_case(case, llm=llm, embedder=embedder)
        results[case.name] = items
        want = ",".join(e.resolution for e in case.expected) or "-"
        got = ",".join(i["resolution"] for i in items) or "-"
        dropped = stats.get("rejected_quotes", 0) + stats.get("rejected_values", 0)
        mark = "" if want == got else "  <-- differs"
        print(
            f"{case.name:38} {want:12} {got:12} {stats.get('claims', 0):6}  {dropped:7}  "
            f"{time.time() - started:7.1f}{mark}"
        )
    scores = score_cases(results)
    print()
    print(
        f"precision {scores['precision']:.2f}   recall {scores['recall']:.2f}   "
        f"({scores['correct']} correct of {scores['detected']} found, {scores['expected']} expected)"
    )
    print(
        f"detection precision {scores['detection_precision']:.2f}   detection recall {scores['detection_recall']:.2f}"
    )


if __name__ == "__main__":
    main()
