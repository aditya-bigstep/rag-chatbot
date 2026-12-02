"""Report generation and analysis features. The LLM, search and pages are scripted (no network).

Covers: Executive Summary / Conclusion (synthesis sections), citation traceability, selective regeneration,
sentiment evidence, opportunities / risks / recommendations grounding, the automatic finishing pass, the
Markdown export and the API.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from app.config import Settings, load_settings
from app.deps import Components
from app.main import create_app
from app.research.deps import Deps
from app.research.render import report_markdown
from app.research.service import ResearchService
from app.research.synthesis import CONCLUSION_ID, SUMMARY_ID
from tests.fakes import HashEmbedder

FACT_A = "Electric scooter sales in the region reached two million units during the last financial year according to dealers."  # noqa: E501
FACT_B = (
    "Battery swapping stations expanded quickly across large cities which reduced charging time for delivery riders."  # noqa: E501
)
PAGES = {
    "https://www.ons.gov.uk/scooters": {
        "url": "https://www.ons.gov.uk/scooters",
        "title": "Scooter sales &amp; trends",
        "text": f"{FACT_A}\nSales grew well and buyers were happy with the range.",
        "published": "2026-03-01",
    },
    "https://citynews.example.com/batteries": {
        "url": "https://citynews.example.com/batteries",
        "title": "Batteries",
        "text": f"{FACT_B}\nRiders complained about long queues and poor maintenance at some stations.",
        "published": "",
    },
}
UNSUPPORTED = "Unicorns built every scooter by hand in a secret mountain factory"


class PipelineLLM:
    """Plays every prompt of the research pipeline. `analysis` can be replaced per test."""

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.analysis: dict[str, Any] | None = None

    def count(self, text: str) -> int:
        return sum(text in prompt for prompt in self.prompts)

    def invoke(self, messages: list[Any], *args: Any, **kwargs: Any) -> AIMessage:
        system, user = str(messages[0].content), str(messages[-1].content)
        self.prompts.append(system)
        handlers = (
            ("plan research reports", self.plan),
            ("write one section", self.write),
            ("check research claims", self.check),
            ("already checked against their sources", self.synthesis),
            ("analyse a research report", self.analyse),
        )
        for marker, handler in handlers:
            if marker in system:
                return AIMessage(content=handler(system, user))
        raise AssertionError(f"unexpected prompt: {system[:60]}")

    @staticmethod
    def plan(system: str, user: str) -> str:
        plan = [
            {"title": t, "questions": [f"What about {t}?"], "queries": [t]}
            for t in ("Introduction and background", "Charging")
        ]
        return json.dumps({"sections": plan})

    @staticmethod
    def write(system: str, user: str) -> str:
        number = {domain: n for n, domain in re.findall(r"^\[(\d+)\] .*\((\S+)\)$", user, re.MULTILINE)}
        parts = []
        if "ons.gov.uk" in number:
            parts.append(f"{FACT_A[:-1]} [{number['ons.gov.uk']}].")
        if "citynews.example.com" in number:
            parts.append(f"{FACT_B[:-1]} [{number['citynews.example.com']}].")
        return " ".join(parts)

    @staticmethod
    def check(system: str, user: str) -> str:
        claims = dict(re.findall(r"^id (\d+)\nCLAIM: (.*)$", user, re.MULTILINE))
        ids = [int(n) for n in re.findall(r"^id (\d+)", user, re.MULTILINE)]
        return json.dumps({"verdicts": [{"id": i, "supported": "Unicorns" not in claims.get(str(i), "")} for i in ids]})

    @staticmethod
    def synthesis(system: str, user: str) -> str:  # executive summary / conclusion
        statements = re.findall(r"^- (.*?) ((?:\[\d+\])+)$", user, re.MULTILINE)
        if "conclusion" in system:
            statements = statements[::-1]
        sentences = [f"{text.rstrip('.')} {marks}." for text, marks in statements[:2]]
        return " ".join([*sentences, f"{UNSUPPORTED} [1]."])

    def analyse(self, system: str, user: str) -> str:
        ids = re.findall(r"^## (\S+) \|", user, re.MULTILINE)
        return json.dumps(self.analysis or default_analysis(ids))


def default_analysis(ids: list[str]) -> dict[str, Any]:
    first, second = ids[0], ids[-1]
    return {
        "overall": {"id": "overall", "label": "positive", "score": 0.4, "why": "Sales grew."},
        "sections": [{"id": first, "label": "positive", "score": 0.5, "why": "Sales grew."}],
        "takeaways": [
            {
                "text": "Scooter sales reached two million units.",
                "kind": "finding",
                "sections": [first],
                "sources": [1],
            },
            {"text": "A guess with no source.", "kind": "trend", "sections": [first], "sources": []},
        ],
        "opportunities": [
            {"text": "Fleet charging", "detail": "Shorter charging stops.", "sections": [second], "sources": [2]}
        ],
        "risks": [
            {"text": "Station queues", "detail": "Riders lose time.", "sections": [second], "sources": [2]},
            {"text": "Made up", "detail": "", "sections": ["nope"], "sources": [1]},
        ],
        "recommendations": [
            {
                "text": "Add swapping stations near depots",
                "why": "Swapping cut charging time.",
                "detail": "Less downtime.",
                "limits": "Needs station upkeep.",
                "sections": [second],
                "sources": [2, 99],
            }
        ],
    }


def make_service(tmp_path: Path, llm: Any, synthesis: bool = True, auto: bool = False) -> ResearchService:
    from app.vectordb.chunking import get_chunker
    from tests.test_research import ChunkStore

    settings: Settings = replace(
        load_settings(),
        data_dir=tmp_path,
        research_verify=True,
        research_max_llm_calls=60,
        research_synthesis=synthesis,
        research_auto_analysis=auto,
    )
    hits = [{"url": url, "title": page["title"], "snippet": ""} for url, page in PAGES.items()]
    deps = Deps(
        llm=llm, fast_llm=llm, search=lambda q, n: hits, fetch=PAGES.get, embedder=HashEmbedder(), settings=settings
    )
    return ResearchService(settings, deps, MemorySaver(), get_chunker("recursive", 800, 100), ChunkStore())


def wait(service: ResearchService, report_id: str, status: str, finished: bool = False) -> dict[str, Any]:
    for _ in range(300):
        report = service.get(report_id)
        done = not finished or (report.get("post") or {}).get("state") in ("done", "failed")
        if report["status"] == status and report_id not in service.active and done:
            return report
        time.sleep(0.05)
    raise AssertionError(f"report never reached {status}: {service.get(report_id)['status']}")


def ready(service: ResearchService, finished: bool = False) -> dict[str, Any]:
    report = service.create("Electric scooters in cities")
    report = wait(service, report["id"], "awaiting_outline")
    service.approve_outline(report["id"], report["outline"])
    return wait(service, report["id"], "ready", finished)


@pytest.fixture()
def llm() -> PipelineLLM:
    return PipelineLLM()


@pytest.fixture()
def service(tmp_path: Path, llm: PipelineLLM) -> ResearchService:
    return make_service(tmp_path, llm)


# ------------------------------------------------------------------------------------------------ report writing
def test_report_has_summary_first_and_conclusion_last(service: ResearchService) -> None:
    report = ready(service)
    ids = [item["id"] for item in report["outline"]]
    assert ids[0] == SUMMARY_ID and ids[-1] == CONCLUSION_ID and len(ids) == 4
    assert report["outline"][1]["title"] == "Introduction and background"
    summary = report["sections"][SUMMARY_ID]
    assert summary["kind"] == "synthesis" and summary["text"] and not summary["stale"]
    assert FACT_A[:40] in summary["text"]


def test_summary_cites_only_report_sources_and_drops_unsupported_sentences(service: ResearchService) -> None:
    report = ready(service)
    body_sources = {sid for item in report["outline"][1:-1] for sid in report["sections"][item["id"]]["source_ids"]}
    for sid in (SUMMARY_ID, CONCLUSION_ID):
        section = report["sections"][sid]
        assert UNSUPPORTED not in section["text"]
        assert section["stats"]["dropped"] == 1
        cited = {s for claim in section["claims"] for s in claim["source_ids"]}
        assert cited and cited <= body_sources  # no new or invented citations
        assert all(claim["status"] == "supported" for claim in section["claims"])


def test_every_citation_traces_to_a_fetched_page_with_metadata(service: ResearchService) -> None:
    report = ready(service)
    urls = set(PAGES)
    for section in report["sections"].values():
        for claim in section["claims"]:
            for sid in claim["source_ids"]:
                source = report["sources"][sid]
                assert source["url"] in urls and sid in report["numbers"]
                assert source["fetched_at"] and "published" in source
                assert any(p["source_id"] == sid for p in section["evidence"])  # the popover has evidence
    ons = next(s for s in report["sources"].values() if s["domain"] == "ons.gov.uk")
    assert ons["published"] == "2026-03-01"


# ------------------------------------------------------------------------------------------------ regeneration
def test_regenerating_the_summary_leaves_every_other_section_alone(service: ResearchService, llm: PipelineLLM) -> None:
    report = ready(service)
    versions = {sid: s["version"] for sid, s in report["sections"].items()}
    writes = llm.count("write one section")
    service.revise(report["id"], "Shorter please", SUMMARY_ID, "regenerate")
    after = wait(service, report["id"], "ready")
    assert llm.count("write one section") == writes  # no body section was researched or written again
    assert after["sections"][SUMMARY_ID]["version"] == versions[SUMMARY_ID] + 1
    for sid, version in versions.items():
        if sid != SUMMARY_ID:
            assert after["sections"][sid]["version"] == version
            assert after["sections"][sid]["claims"] == report["sections"][sid]["claims"]
    assert [c["id"] for c in after["history"][-1]["changed"]] == [SUMMARY_ID]


def test_a_body_edit_marks_the_summary_out_of_date_without_rewriting_it(
    service: ResearchService, llm: PipelineLLM
) -> None:
    report = ready(service)
    body = report["outline"][1]["id"]
    summaries = llm.count("already checked against their sources")
    service.revise(report["id"], "", body, "remove")
    after = wait(service, report["id"], "ready")
    assert llm.count("already checked against their sources") == summaries
    assert after["sections"][SUMMARY_ID]["stale"] is True
    assert after["sections"][SUMMARY_ID]["version"] == report["sections"][SUMMARY_ID]["version"]


def test_older_reports_can_add_a_summary_and_conclusion(tmp_path: Path, llm: PipelineLLM) -> None:
    service = make_service(tmp_path, llm, synthesis=False)
    report = ready(service)
    assert not report["has_synthesis"] and len(report["outline"]) == 2
    service.revise(report["id"], "", "", "add_synthesis")
    after = wait(service, report["id"], "ready")
    assert [i["id"] for i in after["outline"]][0] == SUMMARY_ID and after["outline"][-1]["id"] == CONCLUSION_ID
    assert after["sections"][SUMMARY_ID]["text"] and after["has_synthesis"]


def test_a_new_section_is_added_before_the_conclusion(service: ResearchService) -> None:
    from app.research.graph import ResearchGraph
    from app.research.schemas import EditOp, EditPlan

    report = ready(service)
    graph = ResearchGraph(service.deps)
    state = {"outline": report["outline"], "topic": report["topic"]}
    outline, todo, _ = graph.apply_ops(EditPlan(ops=[EditOp(action="add", title="Policy")]), state, "policy")
    assert outline[-1]["id"] == CONCLUSION_ID and outline[-2]["title"] == "Policy"


# ------------------------------------------------------------------------------------------------ analysis
def test_analysis_is_grounded_in_report_sentences(service: ResearchService) -> None:
    report = ready(service)
    analysis = service.analyze(report["id"])["analysis"]
    assert [t["text"] for t in analysis["takeaways"]] == ["Scooter sales reached two million units."]  # no source: out
    assert analysis["takeaways"][0]["kind"] == "finding"
    assert [r["text"] for r in analysis["risks"]] == ["Station queues"]  # unknown section: out
    for group in ("takeaways", "opportunities", "risks", "recommendations"):
        for item in analysis[group]:
            assert item["evidence"] and item["confidence"] in ("low", "medium", "high")
            for row in item["evidence"]:  # evidence = the report's own sentence, at its place
                assert report["sections"][row["section_id"]]["claims"][row["claim_index"]]["text"] == row["text"]
    rec = analysis["recommendations"][0]
    assert rec["sources"] == [2] and rec["why"] and rec["detail"] and rec["limits"]  # [99] does not exist: dropped
    assert analysis["opportunities"][0]["detail"] == "Shorter charging stops."


def test_confidence_counts_independent_publishers(service: ResearchService, llm: PipelineLLM) -> None:
    report = ready(service)
    ids = [i["id"] for i in report["outline"] if i.get("kind") != "synthesis"]
    analysis = default_analysis(ids)
    analysis["takeaways"] = [{"text": "Both", "kind": "consensus", "sections": ids, "sources": [1, 2]}]
    llm.analysis = analysis
    item = service.analyze(report["id"])["analysis"]["takeaways"][0]
    assert item["origins"] == 2 and item["confidence"] == "medium"


def test_an_unknown_sentiment_label_becomes_neutral(service: ResearchService, llm: PipelineLLM) -> None:
    """A model that answers "mixed" must not fail the whole analysis."""
    report = ready(service)
    ids = [i["id"] for i in report["outline"] if i.get("kind") != "synthesis"]
    analysis = default_analysis(ids)
    analysis["overall"]["label"] = "mixed"
    analysis["sections"][0]["label"] = " Positive "
    llm.analysis = analysis
    result = service.analyze(report["id"])["analysis"]
    assert result["overall"]["label"] == "neutral"
    assert result["sections"][0]["label"] == "positive"


def test_source_sentiment_comes_with_the_sentence_behind_it(service: ResearchService) -> None:
    report = ready(service)
    analysis = service.analyze(report["id"])["analysis"]
    for sid, tone in analysis["sources"].items():
        assert tone["label"] in ("positive", "neutral", "negative")
        passages = [p["text"] for s in report["sections"].values() for p in s["evidence"] if p["source_id"] == sid]
        assert any(tone["evidence"] in p for p in passages)
        assert sum(tone["sentences"].values()) >= 1
    labels = {analysis["sources"][s]["label"] for s in analysis["sources"]}
    assert labels  # sentiment is reported per source, not presented as a fact about the topic


def test_old_analyses_without_new_fields_still_render(service: ResearchService) -> None:
    report = ready(service)
    old = {
        "overall": {"id": "overall", "label": "neutral", "score": 0, "why": ""},
        "sections": [],
        "takeaways": [],
        "opportunities": [],
        "risks": [],
        "next_steps": [{"text": "Track it", "sections": [], "sources": [1]}],
        "sources": {},
        "fingerprint": "x",
    }
    service.store.update(report["id"], analysis=old)
    assert "## Recommendations" in report_markdown(service.get(report["id"]))


# ------------------------------------------------------------------------------------------------ the whole pipeline
def test_new_report_is_analysed_automatically(tmp_path: Path, llm: PipelineLLM) -> None:
    service = make_service(tmp_path, llm, auto=True)
    report = ready(service, finished=True)
    assert report["post"]["state"] == "done"
    assert report["analysis"]["recommendations"]
    kinds = [run["kind"] for run in report["runs"]]
    assert kinds[-1] == "analysis" and "verification" not in kinds  # no second fact-check pass
    calls = len(llm.prompts)
    service.revise(report["id"], "", report["outline"][2]["id"], "remove")  # later edits do not re-run them
    after = wait(service, report["id"], "ready")
    assert after["analysis_stale"]  # shown as out of date instead
    assert llm.count("analyse a research report") == 1 and len(llm.prompts) == calls


def test_markdown_export_has_the_full_report_structure(service: ResearchService) -> None:
    report = ready(service)
    service.analyze(report["id"])
    markdown = report_markdown(service.get(report["id"]))
    headings = re.findall(r"^## (.*)$", markdown, re.MULTILINE)
    assert headings == [
        "Executive Summary",
        "Introduction and background",
        "Charging",
        "Opportunities and Risks",
        "Recommendations",
        "Conclusion",
        "References",
    ]
    assert "published 2026-03-01, retrieved" in markdown
    assert "Expected benefit: Less downtime." in markdown


# ------------------------------------------------------------------------------------------------ API
@pytest.fixture()
def api(settings: Settings, tmp_path: Path, llm: PipelineLLM) -> Iterator[tuple[TestClient, str]]:
    service = make_service(tmp_path, llm)
    report = ready(service)
    app = create_app(settings)
    with TestClient(app) as client:
        app.state.components = Components(engine=None, research=service)  # type: ignore[arg-type]
        yield client, report["id"]


def test_api_analyse_regenerate_and_export(api: Any) -> None:
    client, report_id = api
    base = f"/api/research/{report_id}"
    assert client.post(base + "/verify").status_code in (404, 405)  # the separate fact-check pass was removed
    assert client.post(base + "/analysis").json()["analysis"]["recommendations"]
    assert client.post(base + "/feedback", json={"section_id": SUMMARY_ID, "action": "regenerate"}).status_code == 202
    for _ in range(200):
        if client.get(base).json()["status"] == "ready":
            break
        time.sleep(0.05)
    export = client.get(base + "/export.md").text
    assert export.startswith("# Electric scooters in cities") and "## Executive Summary" in export
    assert client.get(base).json()["sections"][SUMMARY_ID]["version"] == 2


def test_report_page_has_the_new_panels_and_scripts(api: Any) -> None:
    client, report_id = api
    page = client.get(f"/research/{report_id}").text
    tabs = re.findall(r'data-tab="(\w+)">([^<]+)<', page)
    assert tabs == [
        ("outline", "Overview"),
        ("sources", "Sources"),
        ("analysis", "Analysis"),
        ("conflicts", "Conflicts"),
        ("chat", "Chat"),
        ("activity", "Activity"),
    ]
    assert page.index("app/insights.js") < page.index("app/report.js")  # renderers load before the page script
    for script in ("insights.js", "report.js"):
        assert client.get(f"/static/app/{script}").status_code == 200
