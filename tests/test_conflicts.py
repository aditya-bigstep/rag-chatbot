"""Conflict check tests. The LLM, search and pages are scripted, so no network or API key is needed.

Seeded cases live in evals/conflict_cases.py (also used by `python -m evals.conflicts` for precision/recall).
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import MemorySaver
from pydantic import Field

from app.config import Settings, load_settings
from app.deps import Components
from app.main import create_app
from app.research.conflict_trust import WEIGHTS, domain_kind, named_as_owner, recency, score_position
from app.research.conflict_values import grounded, parse_period, parse_value, same_value
from app.research.conflicts import (
    BOTH,
    after_apply,
    choices_for,
    default_choice,
    options_for,
    patches_for,
    verbatim,
    wording_for,
)
from app.research.deps import Deps
from app.research.llm_json import with_backoff
from app.research.render import report_markdown
from app.research.schemas import ConflictResult
from app.research.service import ResearchService, stable_labels
from app.research.usage import BudgetExceeded
from evals.conflict_cases import CASES, ScriptedConflictLLM, build_report, run_case, score_cases
from tests.fakes import HashEmbedder

CASE = {case.name: case for case in CASES}


# ------------------------------------------------------------------------------------------------ values
@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        ("USD 4.8 billion", "$4,800 million", True),
        ("1.1 million units", "1.12 million units", True),  # rounding
        ("35%", "35 percent", True),
        ("35%", "40%", False),
        ("USD 5 billion", "EUR 5 billion", False),  # no exchange rates are guessed
        ("Rs 2 lakh crore", "INR 2 trillion", True),
        ("June 2022", "2022", True),
        ("June 2022", "2023", False),
    ],
)
def test_values_are_compared_with_units(a: str, b: str, same: bool) -> None:
    assert same_value(parse_value(a), parse_value(b)) is same


def test_periods_and_grounding() -> None:
    assert parse_period("FY2024") == "2024"
    assert parse_period("from 2025 to 2033") == "2025-2033"
    assert parse_period("Q1 2024") == "2024-q1"
    assert parse_period("") == ""
    assert grounded("USD 4.8 billion", "valued at USD 4.8 billion in 2025")
    assert not grounded("USD 5.1 billion", "valued at USD 4.8 billion in 2025")


# ------------------------------------------------------------------------------------------------ trust
def test_trust_weights_and_domain_kinds() -> None:
    assert sum(WEIGHTS.values()) == pytest.approx(1.0)
    assert domain_kind("www.ons.gov.uk")[0] == "official"
    assert domain_kind("pubmed.ncbi.nlm.nih.gov")[0] == "official"  # .gov comes first
    assert domain_kind("www.prnewswire.com")[0] == "press release"
    assert domain_kind("someone.medium.com")[0] == "blog"
    assert domain_kind("global-market-insights-news.com")[0] == "content farm"  # shape, not on any list
    assert domain_kind("example.org")[0] == "unknown"


def test_recency_and_data_owner() -> None:
    today = date(2026, 11, 30)
    assert recency("2026-05-01", today) == 1.0
    assert recency("2019-01-01", today) == 0.3
    assert recency("", today) == 0.5
    quotes = ["The market will reach USD 16 billion, according to Grand View Research."]
    assert named_as_owner("www.grandviewresearch.com", quotes)
    assert not named_as_owner("www.example.com", quotes)


def test_official_first_hand_beats_second_hand_blog() -> None:
    today = date(2026, 11, 30)
    official = score_position(
        {"domain": "ons.gov.uk", "published": "2026-01-01"},
        "35% of firms adopted AI",
        ["Our survey of 8,000 respondents"],
        [],
        [],
        today,
    )
    blog = score_position(
        {"domain": "x.blogspot.com", "published": "2026-01-01"},
        "according to a survey, 60% of firms adopted AI",
        [],
        [],
        [],
        today,
    )
    assert official["primary"] and not blog["primary"]
    assert official["total"] - blog["total"] >= 0.15
    assert set(WEIGHTS) <= set(official)


# ------------------------------------------------------------------------------------------------ the agent
@pytest.mark.parametrize("case", CASES, ids=[case.name for case in CASES])
def test_seeded_case(case: Any) -> None:
    items, _, _ = run_case(case)
    assert [i["resolution"] for i in items] == [e.resolution for e in case.expected]
    for item, want in zip(items, case.expected, strict=True):
        ConflictResult.model_validate(item)  # every result is valid structured output
        if want.winner:
            winner = next(p for p in item["positions"] if p["claim_id"] == item["winning_claim_id"])
            assert winner["domain"] == want.winner
        else:
            assert item["winning_claim_id"] is None


def test_official_report_wins_and_says_why() -> None:
    [item], _, _ = run_case(CASE["official_report_vs_blog"])
    assert item["type"] == "NUMERIC" and item["confidence"] == "high"
    assert "ons.gov.uk" in item["rationale"] and "primary owner" in item["rationale"]
    assert 2 <= item["rationale"].count(". ") + 1 <= 4
    trust = item["positions"][0]["trust"]
    assert {"authority", "recency", "proximity", "corroboration", "transparency", "total"} <= set(trust)


def test_a_shared_entity_does_not_merge_different_metrics_or_years() -> None:
    [item], _, _ = run_case(CASE["same_entity_different_metrics_not_merged"])
    assert sorted(p["value"] for p in item["positions"]) == ["USD 2.65 billion", "USD 2.95 billion"]


def test_values_that_cannot_be_compared_never_clash() -> None:
    from app.research.conflicts import agrees

    base = {"stance": "", "value": "USD 2.65 billion"}
    assert agrees(base, {"stance": "up", "value": "substantial market growth"})
    assert not agrees(base, {"stance": "", "value": "USD 2.95 billion"})
    assert not agrees({"stance": "steady", "value": ""}, {"stance": "down", "value": ""})


def test_a_claim_without_a_comparable_value_takes_no_side() -> None:
    from app.research.conflicts import candidate_for

    def claim(source: str, value: str, stance: str = "") -> dict[str, Any]:
        return {"source_id": source, "value": value, "stance": stance, "period": "2025", "quote": value}

    group = [
        claim("a", "USD 2.65 billion"),
        claim("b", "USD 2.95 billion"),
        claim("b", "substantial market growth beyond 2025", "up"),
    ]
    candidate = candidate_for(group)
    assert candidate is not None
    sides = [[c["value"] for c in side] for side in candidate["positions"]]
    assert sides == [["USD 2.65 billion"], ["USD 2.95 billion"]]


def test_two_wordings_without_figures_are_not_reported_as_reconciled() -> None:
    from app.research.conflicts import settle
    from app.research.schemas import GroupVerdict

    def side(source: str, value: str) -> dict[str, Any]:
        claim = {"value": value, "stance": "", "entity": "productivity", "metric": "variation", "period": ""}
        trust = {"total": 0.5, "primary": False}
        return {
            "claim_id": source,
            "source_id": source,
            "value": value,
            "period": "",
            "_claims": [claim],
            "trust": trust,
            "sentences": [],
        }

    candidate = {
        "kind": "conflict",
        "sections": ["s1"],
        "sides": [side("a", "varies enormously"), side("b", "varies significantly")],
    }
    assert settle(candidate, GroupVerdict(group=0, type="DEFINITIONAL", scope_difference=True)) is None


def test_fabricated_quote_is_rejected() -> None:
    items, stats, _ = run_case(CASE["fabricated_quote_is_rejected"])
    assert items == []
    assert stats["rejected_quotes"] == 1


def test_every_quote_is_verbatim_from_the_stored_source() -> None:
    for case in CASES:
        report = build_report(case)
        items, _, _ = run_case(case)
        for item in items:
            for side in item["positions"]:
                passages = [
                    p["text"]
                    for s in report["sections"].values()
                    for p in s["evidence"]
                    if p["source_id"] == side["source_id"]
                ]
                assert verbatim(side["quote"], passages)


def test_wording_with_an_invented_or_averaged_number_is_not_used() -> None:
    case = replace(
        CASE["official_report_vs_blog"],
        judge={"resolved_wording": "Around 47.5% of UK firms adopted AI in 2024, on average."},
    )
    [item], _, _ = run_case(case)
    assert "47.5" not in item["report_wording"]
    assert item["report_wording"] == "The ONS found that 35% of UK firms had adopted AI in 2024."


def test_precision_and_recall_on_the_seeded_set() -> None:
    scores = score_cases({case.name: run_case(case)[0] for case in CASES})
    assert scores["precision"] == 1.0 and scores["recall"] == 1.0


def test_nothing_to_compare_makes_no_judge_call() -> None:
    _, _, llm = run_case(CASE["rounding_is_not_a_conflict"])
    assert [c for c in llm.calls if "review" in c] == []


# ------------------------------------------------------------------------------------------------ retries
class Flaky:
    def __init__(self, failures: int, error: Exception | None = None) -> None:
        self.failures = failures
        self.error = error or RuntimeError("429 rate limited")
        self.calls = 0

    def invoke(self, messages: Any, *args: Any, **kwargs: Any) -> str:
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error
        return "ok"


def test_backoff_retries_then_succeeds() -> None:
    delays: list[float] = []
    llm = with_backoff(Flaky(2), attempts=3, base_delay=1.0, sleep=delays.append)
    assert llm.invoke([]) == "ok"
    assert len(delays) == 2 and delays[1] > delays[0]


def test_backoff_gives_up_and_never_retries_a_spent_budget() -> None:
    with pytest.raises(RuntimeError):
        with_backoff(Flaky(5), attempts=3, sleep=lambda _: None).invoke([])
    budget = Flaky(5, BudgetExceeded("limit"))
    with pytest.raises(BudgetExceeded):
        with_backoff(budget, attempts=3, sleep=lambda _: None).invoke([])
    assert budget.calls == 1


# ------------------------------------------------------------------------------------------------ service
def _service(tmp_path: Path, llm: Any, search: Any = None, fetch: Any = None, verify: bool = True) -> ResearchService:
    from app.vectordb.chunking import get_chunker
    from tests.test_research import ChunkStore

    settings: Settings = replace(
        load_settings(),
        data_dir=tmp_path,
        research_verify=verify,
        research_max_llm_calls=40,
        research_synthesis=False,
        research_auto_analysis=False,
    )
    deps = Deps(
        llm=llm,
        fast_llm=llm,
        search=search or (lambda q, n: []),
        fetch=fetch or (lambda u: None),
        embedder=HashEmbedder(),
        settings=settings,
    )
    return ResearchService(settings, deps, MemorySaver(), get_chunker("recursive", 800, 100), ChunkStore())


class ChatModel(BaseChatModel):
    """A real LangChain chat model around the scripted one, so usage callbacks (Activity, LangSmith) fire."""

    script: Any = Field(exclude=True)

    @property
    def _llm_type(self) -> str:
        return "scripted-conflicts"

    @property
    def calls(self) -> list[str]:
        return self.script.calls  # type: ignore[no-any-return]

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        reply = self.script.invoke(messages)
        usage = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply.content, usage_metadata=usage))])


@pytest.fixture()
def seeded(tmp_path: Path) -> tuple[ResearchService, Any, str]:
    case = CASE["official_report_vs_blog"]
    llm = ChatModel(script=ScriptedConflictLLM(case))
    service = _service(tmp_path, llm)
    report = build_report(case)
    service.store.save(report)
    return service, llm, report["id"]


def test_toggle_off_makes_no_llm_call_and_leaves_the_report_unchanged(seeded: Any) -> None:
    service, llm, report_id = seeded
    before = service.get(report_id)
    markdown = report_markdown(before)
    assert before["conflicts"]["enabled"] is False
    with pytest.raises(ValueError, match="off"):
        service.run_conflicts(report_id, {"kind": "all"})
    service.set_conflicts_enabled(report_id, True)
    service.set_conflicts_enabled(report_id, False)
    after = service.get(report_id)
    assert llm.calls == []
    assert report_markdown(after) == markdown
    assert after["sections"] == before["sections"] and after["sources"] == before["sources"]
    assert after["conflicts"]["items"] == []


def test_results_are_cached_until_text_or_scope_changes(seeded: Any) -> None:
    service, llm, report_id = seeded
    service.set_conflicts_enabled(report_id, True)
    view = service.run_conflicts(report_id, {"kind": "all"})
    assert view["summary"]["total"] == 1 and view["summary"]["RESOLVED"] == 1
    assert view["per_section"] == {"sec1": 1}
    calls = len(llm.calls)
    assert calls == 2  # one extraction batch + one judge call

    again = service.run_conflicts(report_id, {"kind": "all"})
    assert len(llm.calls) == calls and again["checked_at"] == view["checked_at"]  # cached: no LLM call
    service.run_conflicts(report_id, {"kind": "section", "section_id": "sec1"})
    assert len(llm.calls) == calls + 1  # new scope: the section's claims are cached, only the judge runs
    service.run_conflicts(report_id, {"kind": "section", "section_id": "sec1"}, force=True)
    assert len(llm.calls) == calls + 2  # Re-run forces the judge again

    runs = [r for r in service.store.get(report_id)["runs"] if r["kind"] == "conflicts"]
    assert len(runs) == 3 and runs[0]["llm_calls"] == 2 and runs[0]["input_tokens"] == 200 and "seconds" in runs[0]


def test_a_saved_topic_scope_falls_back_to_the_whole_report(seeded: Any) -> None:
    service, llm, report_id = seeded
    service.set_conflicts_enabled(report_id, True)
    record = service.store.get(report_id)["conflicts"]
    record["scope"] = {"kind": "topic", "section_id": "", "topic": "AI adoption"}  # from before it was removed
    service.store.update(report_id, conflicts=record)
    assert service.conflicts(report_id)["scope"] == {"kind": "all", "section_id": ""}
    with pytest.raises(ValueError, match="Unknown scope"):
        service.run_conflicts(report_id, {"kind": "topic", "topic": "AI adoption"})
    assert llm.calls == []


def test_dismiss_survives_a_rerun(seeded: Any) -> None:
    service, _, report_id = seeded
    service.set_conflicts_enabled(report_id, True)
    [item] = service.run_conflicts(report_id, {"kind": "all"})["items"]
    view = service.dismiss_conflict(report_id, item["conflict_id"])
    assert view["summary"]["total"] == 0 and view["summary"]["dismissed"] == 1 and view["per_section"] == {}
    view = service.run_conflicts(report_id, {"kind": "all"}, force=True)
    assert view["items"][0]["dismissed"] is True


def test_find_primary_source_only_suggests_and_quotes_the_page(seeded: Any) -> None:
    service, _, report_id = seeded
    pages = {
        "https://www.ons.gov.uk/ai": {
            "url": "https://www.ons.gov.uk/ai",
            "title": "ONS",
            "text": "Business survey. In 2024, 35% of UK firms used AI. Other text.",
        }
    }
    service.deps.search = lambda q, n: [
        {"url": "https://spam.blogspot.com/a", "title": "Blog"},
        {"url": "https://www.ons.gov.uk/ai", "title": "ONS"},
    ]
    service.deps.fetch = lambda url: pages.get(url)
    service.set_conflicts_enabled(report_id, True)
    [item] = service.run_conflicts(report_id, {"kind": "all"})["items"]
    before = service.store.get(report_id)["sections"]
    view = service.find_primary_source(report_id, item["conflict_id"])
    leads = view["items"][0]["leads"]
    assert leads[0]["domain"] == "ons.gov.uk" and leads[0]["kind"] == "official"  # primary sources first
    assert leads[0]["supports"] == item["positions"][0]["claim_id"]
    assert leads[0]["quote"] == "In 2024, 35% of UK firms used AI."
    assert service.store.get(report_id)["sections"] == before  # suggestions only
    assert service.store.get(report_id)["runs"][-1]["search_calls"] == 1


# ------------------------------------------------------------------------------------------------ apply (real graph)
OFFICIAL = CASE["official_report_vs_blog"]
PAGES = {
    f"https://{src.domain}/page": {
        "url": f"https://{src.domain}/page",
        "title": src.title or src.domain,
        "text": "\n".join(src.passages * 2),
        "published": src.published,
    }
    for src in OFFICIAL.sources.values()
}
SENTENCES = [s.text for s in OFFICIAL.sections[0][1]]


class ResearchThenConflictLLM:
    """Plays the research prompts (one section citing both pages), then the conflict prompts."""

    def __init__(self) -> None:
        self.conflict = ScriptedConflictLLM(OFFICIAL)

    def invoke(self, messages: list[Any], *args: Any, **kwargs: Any) -> AIMessage:
        system, user = str(messages[0].content), str(messages[-1].content)
        if "plan research reports" in system:
            plan = {"sections": [{"title": "AI adoption", "questions": ["How many firms use AI?"], "queries": ["ai"]}]}
            return AIMessage(content=json.dumps(plan))
        if "write one section" in system:
            order = re.findall(r"^\[(\d+)\] .*\((\S+)\)$", user, re.MULTILINE)
            number = {domain: n for n, domain in order}
            ons, blog = number["ons.gov.uk"], number["aitrends.blogspot.com"]
            return AIMessage(content=f"{SENTENCES[0][:-1]} [{ons}]. {SENTENCES[1][:-1]} [{blog}].")
        if "check research claims" in system:
            ids = [int(n) for n in re.findall(r"^id (\d+)", user, re.MULTILINE)]
            return AIMessage(content=json.dumps({"verdicts": [{"id": i, "supported": True} for i in ids]}))
        return self.conflict.invoke(messages)


def _wait(service: ResearchService, report_id: str, status: str) -> dict[str, Any]:
    for _ in range(200):
        report = service.get(report_id)
        if report["status"] == status and report_id not in service.active:
            return report
        time.sleep(0.05)
    raise AssertionError(f"report never reached {status}")


def test_apply_rewrites_only_the_conflicting_sentence(tmp_path: Path) -> None:
    llm = ResearchThenConflictLLM()
    hits = [{"url": url, "title": page["title"], "snippet": ""} for url, page in PAGES.items()]
    # verification off: this test is about applying a fix, and the toy embedder would drop the blog sentence
    service = _service(tmp_path, llm, search=lambda q, n: hits, fetch=PAGES.get, verify=False)
    report = service.create("AI adoption in UK firms")
    report = _wait(service, report["id"], "awaiting_outline")
    service.approve_outline(report["id"], report["outline"])
    report = _wait(service, report["id"], "ready")
    sid = report["outline"][0]["id"]
    assert [c["text"] for c in report["sections"][sid]["claims"]] == SENTENCES

    service.set_conflicts_enabled(report["id"], True)
    [item] = service.run_conflicts(report["id"], {"kind": "all"})["items"]
    assert item["resolution"] == "RESOLVED"
    calls = len(llm.conflict.calls)
    service.apply_conflict(report["id"], item["conflict_id"])
    after = _wait(service, report["id"], "ready")

    section = after["sections"][sid]
    # the resolved wording is the ONS sentence itself, so the blog's sentence is removed rather than repeated
    assert item["report_wording"] == SENTENCES[0]
    assert [c["text"] for c in section["claims"]] == [SENTENCES[0]]
    ons = next(s for s, src in after["sources"].items() if src["domain"] == "ons.gov.uk")
    assert section["claims"][0]["source_ids"] == [ons]
    assert all(sid_ in after["numbers"] for c in section["claims"] for sid_ in c["source_ids"])
    assert section["version"] == report["sections"][sid]["version"] + 1
    assert after["history"][-1]["request"].startswith("Apply conflict C1")
    assert after["runs"][-1]["kind"] == "conflict_fix" and after["runs"][-1]["search_calls"] == 0
    assert len(llm.conflict.calls) == calls  # applying needs no LLM call
    view = after["conflicts"]
    assert view["stale"] is True and view["items"][0]["applied_at"]

    # the user changes their mind: the conflict is still listed after the re-check (the report now states one
    # value, so it is not detected again) and the other source can be applied over the first fix
    view = service.run_conflicts(report["id"], {"kind": "all"})
    [kept] = view["items"]
    assert kept["conflict_id"] == item["conflict_id"] and kept["applied_choice"] == item["winning_claim_id"]
    blog = next(p for p in kept["positions"] if p["claim_id"] != item["winning_claim_id"])
    assert next(o for o in kept["options"] if o["choice"] == item["winning_claim_id"])["changes"] == 0
    assert next(o for o in kept["options"] if o["choice"] == blog["claim_id"])["changes"] == 1
    service.apply_conflict(report["id"], item["conflict_id"], blog["claim_id"])
    again = _wait(service, report["id"], "ready")
    [claim] = again["sections"][sid]["claims"]
    assert blog["value"] in claim["text"] and claim["source_ids"] == [blog["source_id"]]
    assert again["conflicts"]["items"][0]["applied_choice"] == blog["claim_id"]


# ------------------------------------------------------------------------------------------------ user's pick
def test_the_user_can_apply_any_source_not_only_the_recommended_one() -> None:
    case = CASE["official_report_vs_blog"]
    report = build_report(case)
    [item], _, _ = run_case(case)
    winner = next(p for p in item["positions"] if p["claim_id"] == item["winning_claim_id"])
    loser = next(p for p in item["positions"] if p is not winner)
    assert default_choice(item) == winner["claim_id"]
    assert choices_for(item) == [p["claim_id"] for p in item["positions"]]  # resolved: no "keep both" option

    # no choice = the recommended source, exactly as before
    assert patches_for(report, item) == patches_for(report, item, winner["claim_id"])

    # picking the other source rewrites the winner's sentences instead, with that source's own verified sentence
    patches = patches_for(report, item, loser["claim_id"])
    assert [(p["section_id"], p["claim_index"]) for p in patches] == [
        (s["section_id"], s["claim_index"]) for s in winner["sentences"]
    ]
    # the picked source's own sentence is already in that section, so the other one is removed, not duplicated
    assert all(p["new_text"] is None for p in patches)
    assert wording_for(item, loser["claim_id"]) == loser["sentences"][0]["text"]

    with pytest.raises(ValueError):
        patches_for(report, item, "both")  # only offered when a balanced wording exists
    with pytest.raises(ValueError):
        patches_for(report, item, "k-not-a-side")


def test_keep_both_is_offered_and_recommended_when_both_can_be_true() -> None:
    case = CASE["date_scope_difference"]
    [item], _, _ = run_case(case)
    assert item["resolution"] == "RECONCILED"
    assert default_choice(item) == BOTH and BOTH in choices_for(item)
    patches = patches_for(build_report(case), item, BOTH)
    assert patches[0]["new_text"] == item["report_wording"]
    assert sorted(patches[0]["source_ids"]) == sorted(p["source_id"] for p in item["positions"])


def test_a_sentence_citing_both_sources_is_judged_by_its_figure() -> None:
    """One report sentence cites both sources but states only one value (42.3%). Picking that value changes
    nothing; picking the other (56%) must rewrite that sentence, with a sentence that states 56%."""
    text = "North America held 42.3% of the market in 2025."
    ref = {"section_id": "s1", "claim_index": 0, "text": text}
    report = {
        "outline": [{"id": "s1", "title": "Regions"}],
        "sections": {"s1": {"claims": [{"text": text, "source_ids": ["a", "b"]}], "evidence": []}},
        "sources": {"a": {"domain": "a.example"}, "b": {"domain": "www.b.example"}},
    }

    def side(cid: str, src: str, value: str, trust: float) -> dict[str, Any]:
        quote = f"North America accounted for {value} in 2025."
        domain = report["sources"][src]["domain"]
        return {
            "claim_id": cid,
            "source_id": src,
            "domain": domain,
            "value": value,
            "period": "2025",
            "quote": quote,
            "sentences": [ref],
            "trust": {"total": trust},
        }

    item = {
        "label": "C1",
        "topic": "North America market share",
        "resolution": "RESOLVED",
        "winning_claim_id": "ka",
        "report_wording": text,
        "positions": [side("ka", "a", "42.3%", 0.52), side("kb", "b", "56%", 0.27)],
    }
    options = {o["choice"]: o for o in options_for(report, item)}
    assert options["ka"]["changes"] == 0  # the report already says 42.3%
    assert options["kb"]["changes"] == 1
    assert options["kb"]["wording"] == "North America market share: 56% in 2025, according to b.example."
    [patch] = patches_for(report, item, "kb")
    assert patch["old_text"] == text and patch["source_ids"] == ["b"]
    with pytest.raises(ValueError):
        patches_for(report, item, "ka")  # nothing to change

    # a sentence that states both values (an earlier "keep both" fix) is rewritten for either pick
    both = "North America held 56% according to b.example, while a.example puts it at 42.3%."
    report["sections"]["s1"]["claims"][0]["text"] = both
    ref["text"] = both
    options = {o["choice"]: o for o in options_for(report, item)}
    assert options["ka"]["changes"] == 1 and options["kb"]["changes"] == 1


def test_after_apply_points_the_conflict_at_the_new_sentences() -> None:
    def ref(index: int, text: str, section: str = "s1") -> dict[str, Any]:
        return {"section_id": section, "claim_index": index, "text": text}

    item = {
        "positions": [
            {"claim_id": "ka", "sentences": [ref(0, "A says 10."), ref(3, "Later A says 10.")]},
            {"claim_id": "kb", "sentences": [ref(1, "B says 20."), ref(2, "B again: 20."), ref(0, "Other.", "s2")]},
        ]
    }
    patches = [
        {"section_id": "s1", "claim_index": 1, "new_text": "Both: 10 and 20."},
        {"section_id": "s1", "claim_index": 2, "new_text": None},
    ]
    moved = after_apply(item, patches)
    a, b = (p["sentences"] for p in moved["positions"])
    assert a == [ref(0, "A says 10."), ref(2, "Later A says 10.")]  # index 3 moves up past the removed one
    assert b == [ref(1, "Both: 10 and 20."), ref(0, "Other.", "s2")]  # other sections are untouched


def test_a_conflict_keeps_its_label_across_re_checks() -> None:
    earlier = {"cf-a": {"label": "C2"}, "cf-b": {"label": "C1"}}
    items = [{"conflict_id": "cf-new"}, {"conflict_id": "cf-a"}, {"conflict_id": "cf-new2"}, {"conflict_id": "cf-b"}]
    stable_labels(items, earlier)
    assert [i["label"] for i in items] == ["C3", "C2", "C4", "C1"]


def test_apply_with_a_choice_records_it_and_rejects_unknown_ones(seeded: Any) -> None:
    service, _, report_id = seeded
    service.set_conflicts_enabled(report_id, True)
    [item] = service.run_conflicts(report_id, {"kind": "all"})["items"]
    with pytest.raises(ValueError):
        service.apply_conflict(report_id, item["conflict_id"], "k-not-a-side")
    assert service.store.get(report_id)["status"] == "ready"  # a bad pick changes nothing
    assert not service.conflicts(report_id)["items"][0].get("applied_at")


# ------------------------------------------------------------------------------------------------ HTTP API
@pytest.fixture()
def api(settings: Settings, tmp_path: Path) -> Iterator[tuple[TestClient, ScriptedConflictLLM, str]]:
    llm = ScriptedConflictLLM(OFFICIAL)
    service = _service(tmp_path, llm)
    report = build_report(OFFICIAL)
    service.store.save(report)
    app = create_app(settings)
    with TestClient(app) as client:
        app.state.components = Components(engine=None, research=service)  # type: ignore[arg-type]
        yield client, llm, report["id"]


def test_conflict_endpoints(api: Any) -> None:
    client, llm, report_id = api
    base = f"/api/research/{report_id}/conflicts"
    assert client.get(base).json()["enabled"] is False
    assert client.post(base + "/run", json={"scope": "all"}).status_code == 409  # off
    assert llm.calls == []
    assert client.put(base + "/toggle", json={"enabled": True}).json()["enabled"] is True
    assert client.get(base).json()["enabled"] is True  # persisted: survives a page refresh
    view = client.post(base + "/run", json={"scope": "all"}).json()
    assert view["summary"] == {
        "total": 1,
        "dismissed": 0,
        "RESOLVED": 1,
        "RECONCILED": 0,
        "UNRESOLVED": 0,
        "ESCALATE": 0,
    }
    conflict_id = view["items"][0]["conflict_id"]
    assert client.post(base + "/run", json={"scope": "section"}).status_code == 409  # no section picked
    assert client.post(base + "/run", json={"scope": "topic", "topic": "AI"}).status_code == 422  # no topic scope
    assert client.post(f"{base}/nope/dismiss", json={}).status_code == 404
    bad_pick = client.post(f"{base}/{conflict_id}/apply", json={"choice": "k-not-a-side"})
    assert bad_pick.status_code == 409 and "Pick one of the sources" in bad_pick.json()["detail"]
    assert client.post(f"{base}/{conflict_id}/apply", json={"choice": "x" * 41}).status_code == 422
    assert client.post(f"{base}/{conflict_id}/dismiss", json={}).json()["summary"]["total"] == 0
    assert client.get(f"/api/research/{report_id}").json()["conflicts"]["summary"]["dismissed"] == 1
