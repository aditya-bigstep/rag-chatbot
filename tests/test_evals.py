"""The evaluation code, checked without an LLM or the network: a fake judge and fake URL check."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from evals import compare, judges, metrics, run


def test_report_metrics_counts_uncited_sentences_as_not_grounded(monkeypatch: pytest.MonkeyPatch) -> None:
    report = {
        "outline": [{"id": "s1"}],
        "sources": {
            "a": {"url": "https://a.example/1", "domain": "a.example"},
            "b": {"url": "https://b.example/1", "domain": "b.example"},
        },
        "sections": {
            "s1": {
                "title": "Market",
                "text": "",
                "evidence": [{"source_id": "a", "text": "Sales doubled."}, {"source_id": "b", "text": "Other."}],
                "claims": [
                    {"text": "Sales doubled.", "source_ids": ["a"]},
                    {"text": "Prices fell.", "source_ids": ["b"]},
                    {"text": "Nobody knows why.", "source_ids": []},
                ],
            }
        },
    }
    monkeypatch.setattr(metrics, "number_sources", lambda report: {"a": 1, "b": 2})
    monkeypatch.setattr(metrics, "url_alive", lambda url: True)
    # The judge backs the first sentence, rejects the second, and wrongly backs the uncited third.
    monkeypatch.setattr(judges, "judge_claims", lambda judge, pairs: [True, False, True])

    scores = metrics.report_metrics(report, ["market size"], judge=None)

    assert scores["sentences"] == 3
    assert scores["uncited_sentences"] == 1
    assert scores["groundedness"] == 0.333
    assert scores["hallucination_rate"] == 0.667
    assert scores["citation_supports_claim"] == 0.5
    assert scores["citation_url_valid"] == 1.0
    assert scores["source_diversity"] == 1.0
    assert scores["coverage"] == 0.0  # the report has no text, so no aspect is covered


def test_compare_averages_only_topics_without_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "results").mkdir()
    run = {
        "config": {"verify": True},
        "topics": [
            {"topic": "one", "report": {"groundedness": 0.5}, "chat": {}, "system": {"latency_seconds": 10}},
            {"topic": "two", "report": {"groundedness": 1.0}, "chat": {}, "system": {"latency_seconds": 30}},
            {"topic": "three", "error": "RateLimitError"},
        ],
    }
    (tmp_path / "results" / "v2.json").write_text(json.dumps(run))
    monkeypatch.setattr(compare, "ROOT", tmp_path)

    config, values, topics = compare.averages("v2")

    assert config == {"verify": True}
    assert topics == {"one", "two"}
    assert values[("report", "groundedness")] == 0.75
    assert values[("system", "latency_seconds")] == 20


def test_missing_keys_are_named_before_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVAL_JUDGE", "groq:some-judge")
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    settings = SimpleNamespace(llm_provider="google", llm_model="gemini-test", search_provider="tavily")

    problems, warnings = run.missing_settings(settings)

    assert problems == ["judge (EVAL_JUDGE): GROQ_API_KEY is empty in .env."]
    assert any("TAVILY_API_KEY" in line for line in warnings)


def test_refusals_are_recognised() -> None:
    assert metrics.is_refusal("I couldn't find that in the documents.")
    assert not metrics.is_refusal("Sales doubled in 2024 [1].")
