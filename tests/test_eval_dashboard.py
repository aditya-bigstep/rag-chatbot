from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app import eval_dashboard


def _topic(name: str, hallucination: float, relevancy: float, seconds: float) -> dict[str, Any]:
    return {
        "topic": name,
        "system": {"latency_seconds": seconds, "llm_calls": 4},
        "report": {"hallucination_rate": hallucination, "readability": 0.7, "sentences": 30},
        "chat": {"answer_relevancy": relevancy, "idk_correct": 1.0, "questions": 4},
    }


def _write(folder: Path, label: str, topics: list[dict[str, Any]], verify: bool) -> None:
    config = {"verify": verify, "retrieval": "hybrid" if verify else "dense", "model": "writer", "judge": "judge"}
    (folder / f"{label}.json").write_text(json.dumps({"config": config, "topics": topics}))


def _rows(page: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["name"]: row for group in page["groups"] for row in group["rows"]}


def test_build_sorts_measures_into_better_same_and_worse(tmp_path: Path) -> None:
    _write(tmp_path, "v1", [_topic("a", 0.20, 0.5, 20), _topic("b", 0.10, 0.7, 20)], verify=False)
    _write(tmp_path, "v2", [_topic("a", 0.10, 0.9, 50), _topic("b", 0.14, 0.9, 50)], verify=True)

    page = eval_dashboard.build(tmp_path)

    assert page is not None and page["topics"] == 2
    rows = _rows(page)
    # lower is better for unsupported sentences: 15% -> 12% is an improvement
    assert rows["Unsupported sentences"]["status"] == "better"
    assert (rows["Unsupported sentences"]["old"], rows["Unsupported sentences"]["new"]) == ("15%", "12%")
    assert rows["Unsupported sentences"]["change"] == "−3 points"
    assert rows["Chatbot answers the question"]["change"] == "+30 points"
    assert rows["Off-topic questions refused"]["status"] == "same"
    assert rows["Time to write a report"]["status"] == "worse"
    assert rows["Time to write a report"]["change"] == "2.5× as long"
    # speed and cost do not count towards the quality verdict
    assert page["verdict"]["answer"] == "Yes" and page["verdict"]["worse"] == 0
    # the figures the page leads with, in a fixed order (only the ones this run has)
    assert [row["name"] for row in page["highlights"]] == [
        "Unsupported sentences",
        "Chatbot answers the question",
        "Time to write a report",
    ]
    by_topic = page["by_topic"]
    assert (by_topic["lower"], by_topic["higher"], by_topic["level"]) == (1, 1, 0)


def test_build_compares_only_topics_both_runs_finished(tmp_path: Path) -> None:
    failed = {"topic": "b", "error": "RateLimitError"}
    _write(tmp_path, "v1", [_topic("a", 0.2, 0.5, 20), _topic("b", 0.9, 0.5, 20)], verify=False)
    _write(tmp_path, "v2", [_topic("a", 0.1, 0.5, 20), failed], verify=True)

    page = eval_dashboard.build(tmp_path)

    assert page is not None and page["topics"] == 1
    assert _rows(page)["Unsupported sentences"]["old"] == "20%"


def test_build_returns_none_without_both_runs(tmp_path: Path) -> None:
    assert eval_dashboard.build(tmp_path) is None
    _write(tmp_path, "v1", [_topic("a", 0.2, 0.5, 20)], verify=False)
    assert eval_dashboard.build(tmp_path) is None


def test_evals_page_shows_the_comparison(client: TestClient, tmp_path: Path, monkeypatch: Any) -> None:
    _write(tmp_path, "v1", [_topic("Solar power", 0.20, 0.5, 20)], verify=False)
    _write(tmp_path, "v2", [_topic("Solar power", 0.10, 0.9, 50)], verify=True)
    monkeypatch.setattr(eval_dashboard, "RESULTS_DIR", tmp_path)

    response = client.get("/evals")

    assert response.status_code == 200
    assert "Yes, v2 is better." in response.text
    assert "Unsupported sentences" in response.text and "Solar power" in response.text


def test_evals_page_explains_itself_when_there_are_no_results(
    client: TestClient, tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setattr(eval_dashboard, "RESULTS_DIR", tmp_path)

    response = client.get("/evals")

    assert response.status_code == 200
    assert "No evaluation results yet" in response.text
