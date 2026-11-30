"""Analysis agent: sentiment and recommendations for a finished report.

A separate graph from research on purpose: it only reads a finished report, it can be
re-run on its own after an edit, and a failure here never damages the report.

    START -> source_tone (local lexicon) --+
    START -> analyse (one LLM call) -------+-> check -> END
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from app.models import utc_now
from app.observability import traced_node
from app.research.conflict_trust import owner_key
from app.research.deps import Deps
from app.research.llm_json import ask_json
from app.research.render import number_sources, section_text
from app.research.schemas import Analysis

ANALYSIS_PROMPT = (
    "You analyse a research report. Use ONLY what the report says; never add generic advice it does not support.\n"
    "1. Sentiment: how favourable is the picture for the topic? Give an overall label and one per section "
    "(positive, neutral or negative), a score from -1 to 1 and a one sentence reason. Sentiment is how the "
    "sources talk about the topic, not a fact.\n"
    "2. takeaways: 3 to 5 key insights, each with kind = finding (an important result), trend (a pattern or "
    "direction), consensus (several sources say it), change (something that changed over time) or "
    "disagreement (sources differ).\n"
    "3. opportunities: 2 or 3, each with detail = the potential benefit.\n"
    "4. risks: 2 or 3, each with detail = the potential impact.\n"
    "5. recommendations: 2 to 4 actions for the reader, each with text = the action, why = the finding it "
    "follows from, detail = the expected benefit, limits = a limitation or risk of acting on it.\n"
    "For every item list the section ids it is based on and the [n] source numbers that back it.\n"
    'Shape: {"overall": {"id": "overall", "label": "...", "score": 0.0, "why": "..."}, '
    '"sections": [{"id": "<section id>", "label": "...", "score": 0.0, "why": "..."}], '
    '"takeaways": [{"text": "...", "kind": "finding", "sections": ["<section id>"], "sources": [1]}], '
    '"opportunities": [{"text": "...", "detail": "...", "sections": [], "sources": []}], '
    '"risks": [{"text": "...", "detail": "...", "sections": [], "sources": []}], '
    '"recommendations": [{"text": "...", "why": "...", "detail": "...", "limits": "...", "sections": [], '
    '"sources": []}]}'
)
GROUPS = ("takeaways", "opportunities", "risks", "recommendations", "next_steps")
KINDS = ("finding", "trend", "consensus", "change", "disagreement")
_vader = SentimentIntensityAnalyzer()
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


class AnalysisState(TypedDict, total=False):
    report: dict[str, Any]
    tone: dict[str, Any]
    raw: dict[str, Any]
    analysis: dict[str, Any]


def label_for(score: float) -> str:
    if score >= 0.15:
        return "positive"
    return "negative" if score <= -0.15 else "neutral"


def report_fingerprint(report: dict[str, Any]) -> str:
    texts = [report["sections"][item["id"]]["text"] for item in report["outline"] if item["id"] in report["sections"]]
    return hashlib.sha256("\n".join(texts).encode()).hexdigest()[:16]


def grounding(report: dict[str, Any], insight: dict[str, Any]) -> dict[str, Any]:
    """Evidence and confidence for one insight, computed in code: the report sentences (in the sections it names)
    that cite the sources it names, and how many independent publishers those sources are. A claim the fact
    check found contradicted caps the confidence at low."""
    numbers = number_sources(report)
    by_number = {n: sid for sid, n in numbers.items()}
    wanted = {by_number[n] for n in insight["sources"] if n in by_number}
    rows = []
    for section_id in insight["sections"]:
        for index, claim in enumerate(report["sections"][section_id]["claims"]):
            if wanted & set(claim["source_ids"]):
                rows.append(
                    {
                        "section_id": section_id,
                        "claim_index": index,
                        "text": claim["text"],
                        "sources": [numbers[s] for s in claim["source_ids"] if s in numbers],
                    }
                )
    origins = {owner_key(report["sources"][sid]["domain"]) for sid in wanted if sid in report["sources"]}
    checked = {
        (r["section_id"], r["claim_index"]): r["status"] for r in (report.get("verification") or {}).get("results", [])
    }
    disputed = any(checked.get((r["section_id"], r["claim_index"])) == "contradicted" for r in rows)
    level = "high" if len(origins) >= 3 else "medium" if len(origins) == 2 else "low"
    return {
        "evidence": rows[:3],
        "origins": len(origins),
        "confidence": "low" if disputed else level,
        "disputed": disputed,
    }


class AnalysisGraph:
    def __init__(self, deps: Deps) -> None:
        self.deps = deps

    def source_tone(self, state: AnalysisState) -> dict[str, Any]:
        """Per-source sentiment with the VADER lexicon: instant, no tokens."""
        report = state["report"]
        texts: dict[str, list[str]] = {}
        for section in report["sections"].values():
            for passage in section.get("evidence", []):
                texts.setdefault(passage["source_id"], []).append(passage["text"])
        sources = {}
        for sid, passages in texts.items():
            score = sum(_vader.polarity_scores(t)["compound"] for t in passages) / len(passages)
            # the sentence that drives the label, so the label can be checked against the page's own words
            sentences = [x for t in passages for x in _SENTENCE.split(t) if len(x.split()) >= 5]
            rated = [(_vader.polarity_scores(x)["compound"], x) for x in sentences]
            counts = {name: sum(label_for(v) == name for v, _ in rated) for name in ("positive", "neutral", "negative")}
            lean = [r for r in rated if label_for(r[0]) == label_for(score)] or rated
            evidence = max(lean, key=lambda r: abs(r[0]))[1][:300] if lean else ""
            sources[sid] = {
                "score": round(score, 2),
                "label": label_for(score),
                "evidence": evidence,
                "sentences": counts,
            }
        sections = {
            sid: round(_vader.polarity_scores(section["text"])["compound"], 2)
            for sid, section in report["sections"].items()
            if section["text"]
        }
        return {"tone": {"sources": sources, "sections": sections}}

    def analyse(self, state: AnalysisState) -> dict[str, Any]:
        report = state["report"]
        numbers = number_sources(report)
        parts = []
        for item in report["outline"]:
            section = report["sections"].get(item["id"])
            if section and section["text"] and item.get("kind") != "synthesis":  # the summary restates the body
                parts.append(f"## {item['id']} | {section['title']}\n{section_text(section, numbers)}")
        user = f"Topic: {report['topic']}\n\n" + "\n\n".join(parts)
        return {"raw": ask_json(self.deps.llm, ANALYSIS_PROMPT, user, Analysis).model_dump()}

    def check(self, state: AnalysisState) -> dict[str, Any]:
        """Keep only insights that point at real sections: every recommendation must be traceable."""
        report, raw, tone = state["report"], state["raw"], state["tone"]
        valid_sections = {sid for sid, s in report["sections"].items() if s["text"]}
        valid_numbers = set(number_sources(report).values())

        analysis: dict[str, Any] = {"overall": raw["overall"], "created_at": utc_now()}
        analysis["sections"] = []
        for row in raw["sections"]:
            if row["id"] not in valid_sections:
                continue
            lexicon = tone["sections"].get(row["id"], 0.0)
            row["lexicon_score"] = lexicon
            row["agrees"] = label_for(lexicon) == row["label"] or "neutral" in (label_for(lexicon), row["label"])
            analysis["sections"].append(row)
        for group in GROUPS:
            kept = []
            for insight in raw.get(group, []):
                insight["sections"] = [sid for sid in insight["sections"] if sid in valid_sections]
                insight["sources"] = [n for n in insight["sources"] if n in valid_numbers]
                if insight["sections"] and insight["sources"]:  # traceable to the research, or it is dropped
                    insight["kind"] = insight.get("kind") if insight.get("kind") in KINDS else ""
                    kept.append({**insight, **grounding(report, insight)})
            analysis[group] = kept
        analysis["sources"] = tone["sources"]
        analysis["fingerprint"] = report_fingerprint(report)
        return {"analysis": analysis}

    def build(self) -> Any:
        graph = StateGraph(AnalysisState)
        graph.add_node("source_tone", traced_node("analysis_source_tone")(self.source_tone))
        graph.add_node("analyse", traced_node("analysis_llm")(self.analyse))
        graph.add_node("check", traced_node("analysis_check")(self.check))
        graph.add_edge(START, "source_tone")
        graph.add_edge(START, "analyse")
        graph.add_edge(["source_tone", "analyse"], "check")
        graph.add_edge("check", END)
        return graph.compile()
