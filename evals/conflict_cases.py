"""Seeded conflict cases: small reports with known disagreements (and known non-disagreements).

Used by tests/test_conflicts.py and by `python -m evals.conflicts`, which prints precision and recall.
`ScriptedConflictLLM` plays the LLM for both prompts of the conflict check, from the data in each case,
so the code around the LLM (quote checks, grouping, unit handling, scoring, resolution rules) is what is measured.
Pass a real model to `run_case` instead to measure the whole agent.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage

TODAY = "2026-11-30"


@dataclass
class Claim:
    source: str  # key into Case.sources
    quote: str
    entity: str
    metric: str
    value: str
    period: str = ""
    scope: str = ""
    stance: str = ""


@dataclass
class Sentence:
    text: str
    cites: list[str]
    claims: list[Claim] = field(default_factory=list)


@dataclass
class Source:
    domain: str
    passages: list[str]
    published: str = ""
    title: str = ""


@dataclass
class Expect:
    resolution: str
    winner: str = ""  # domain of the winning source, for RESOLVED


@dataclass
class Case:
    name: str
    sections: list[tuple[str, list[Sentence]]]  # (title, sentences)
    sources: dict[str, Source]
    expected: list[Expect]
    judge: dict[str, Any] = field(default_factory=dict)  # overrides for the scripted judge's verdicts


def build_report(case: Case) -> dict[str, Any]:
    """A report in the exact shape the research service stores."""
    sources = {
        key: {
            "id": f"s{key}",
            "url": f"https://{src.domain}/{key}",
            "title": src.title or f"{src.domain} page",
            "domain": src.domain,
            "words": 1200,
            "trust": 0.5,
            "published": src.published,
            "fetched_at": "2026-11-01T00:00:00+00:00",
        }
        for key, src in case.sources.items()
    }
    outline, sections = [], {}
    for number, (title, sentences) in enumerate(case.sections, 1):
        sid = f"sec{number}"
        cited = list(dict.fromkeys(key for s in sentences for key in s.cites))
        outline.append({"id": sid, "title": title, "questions": [], "queries": []})
        sections[sid] = {
            "id": sid,
            "title": title,
            "text": " ".join(s.text for s in sentences),
            "claims": [
                {
                    "text": s.text,
                    "source_ids": [f"s{k}" for k in s.cites],
                    "para": 0,
                    "status": "supported",
                    "score": 0.8,
                    "quote": "",
                }
                for s in sentences
            ],
            "source_ids": [f"s{k}" for k in cited],
            "evidence": [
                {"source_id": f"s{k}", "text": text, "score": 0.8} for k in cited for text in case.sources[k].passages
            ],
            "trust": 0.7,
            "version": 1,
            "previous_text": "",
            "note": "",
            "updated_at": "2026-11-01T00:00:00+00:00",
            "stats": {},
        }
    return {
        "id": "abcdef123456",
        "user_id": None,
        "topic": case.name.replace("_", " "),
        "status": "ready",
        "error": "",
        "outline": outline,
        "sections": sections,
        "sources": {f"s{k}": v for k, v in sources.items()},
        "history": [],
        "runs": [],
        "analysis": None,
        "kb": None,
        "session_id": None,
        "created_at": "2026-11-01T00:00:00+00:00",
        "updated_at": "2026-11-01T00:00:00+00:00",
    }


class ScriptedConflictLLM:
    """Answers the extract and classify prompts of app/research/conflicts.py from a case's data."""

    def __init__(self, case: Case) -> None:
        self.case = case
        self.calls: list[str] = []

    def invoke(self, messages: list[Any], *args: Any, **kwargs: Any) -> AIMessage:
        system, user = str(messages[0].content), str(messages[-1].content)
        self.calls.append(system[:40])
        if "extract atomic" in system:
            return AIMessage(content=json.dumps(self._extract(user)))
        if "review groups of claims" in system:
            return AIMessage(content=json.dumps(self._classify(user)))
        raise AssertionError(f"unexpected prompt: {system[:60]}")

    def _extract(self, user: str) -> dict[str, Any]:
        numbers = {domain: int(n) for n, domain in re.findall(r"^SOURCE (\d+): (\S+) \|", user, re.MULTILINE)}
        by_text = {s.text: s for _, sentences in self.case.sections for s in sentences}
        claims = []
        for n, text in re.findall(r"^S(\d+)\. (.*) \(cites: [\d, ]+\)$", user, re.MULTILINE):
            for claim in by_text[text].claims if text in by_text else []:  # a sentence a fix wrote: no claims
                domain = self.case.sources[claim.source].domain
                claims.append(
                    {
                        "sentence": int(n),
                        "source": numbers[domain],
                        "quote": claim.quote,
                        "entity": claim.entity,
                        "metric": claim.metric,
                        "value": claim.value,
                        "period": claim.period,
                        "scope": claim.scope,
                        "stance": claim.stance,
                    }
                )
        return {"claims": claims}

    def _classify(self, user: str) -> dict[str, Any]:
        groups = []
        for match in re.finditer(r"^GROUP (\d+)( \(periods or scopes differ\))?$", user, re.MULTILINE):
            scope = bool(match.group(2))
            block = user[match.end() : user.find("GROUP", match.end()) if "GROUP" in user[match.end() :] else None]
            values = re.findall(r"value: (.*?) \|", block)
            kind = "NUMERIC" if any(re.search(r"\d", v) for v in values) else "FACTUAL"
            verdict = {
                "group": int(match.group(1)),
                "type": "DEFINITIONAL" if scope else kind,
                "conflict": not scope,
                "scope_difference": scope,
                "topic": self.case.name.replace("_", " "),
                "resolved_wording": "",
                "balanced_wording": "",
            }
            groups.append({**verdict, **self.case.judge})
        return {"groups": groups}


ONS = "In 2024, 35% of UK firms had adopted at least one AI technology, according to our Business Insights survey of 8,000 respondents."  # noqa: E501
BLOG_60 = "Honestly it feels like 60% of UK firms adopted AI in 2024, and the rest are catching up fast."
CASES: list[Case] = [
    Case(
        name="official_report_vs_blog",
        sections=[
            (
                "AI adoption",
                [
                    Sentence(
                        "The ONS found that 35% of UK firms had adopted AI in 2024.",
                        ["ons"],
                        [
                            Claim(
                                "ons",
                                "35% of UK firms had adopted at least one AI technology",
                                "UK firms",
                                "AI adoption rate",
                                "35%",
                                "2024",
                            )
                        ],
                    ),
                    Sentence(
                        "Another estimate puts AI adoption among UK firms at 60% in 2024.",
                        ["blog"],
                        [
                            Claim(
                                "blog",
                                "60% of UK firms adopted AI in 2024",
                                "UK firms",
                                "AI adoption rate",
                                "60%",
                                "2024",
                            )
                        ],
                    ),
                ],
            )
        ],
        sources={
            "ons": Source("ons.gov.uk", [ONS], "2025-06-12", "Business insights and impact on the UK economy"),
            "blog": Source("aitrends.blogspot.com", [BLOG_60], "2025-02-01", "My take on AI adoption"),
        },
        expected=[Expect("RESOLVED", winner="ons.gov.uk")],
    ),
    Case(
        name="date_scope_difference",
        sections=[
            (
                "Market size",
                [
                    Sentence(
                        "The market was valued at USD 4.8 billion in 2025.",
                        ["gv"],
                        [
                            Claim(
                                "gv",
                                "valued at USD 4.8 billion in 2025",
                                "generative AI in healthcare market",
                                "market size",
                                "USD 4.8 billion",
                                "2025",
                            )
                        ],
                    ),
                    Sentence(
                        "It is expected to reach USD 16.3 billion by 2032.",
                        ["fb"],
                        [
                            Claim(
                                "fb",
                                "expected to reach USD 16.3 billion by 2032",
                                "generative AI in healthcare market",
                                "market size",
                                "USD 16.3 billion",
                                "2032",
                            )
                        ],
                    ),
                ],
            )
        ],
        sources={
            "gv": Source(
                "grandviewresearch.com",
                ["The global market was valued at USD 4.8 billion in 2025 and is growing."],
                "2025-09-01",
            ),  # noqa: E501
            "fb": Source(
                "fortunebusinessinsights.com",
                ["The market is expected to reach USD 16.3 billion by 2032, driven by imaging."],
                "2025-08-01",
            ),  # noqa: E501
        },
        expected=[Expect("RECONCILED")],
    ),
    Case(
        name="two_equal_blogs",
        sections=[
            (
                "Commuting",
                [
                    Sentence(
                        "Remote workers save 40 minutes a day by not commuting.",
                        ["b1"],
                        [
                            Claim(
                                "b1",
                                "remote workers save 40 minutes a day",
                                "remote workers",
                                "daily time saved",
                                "40 minutes",
                            )
                        ],
                    ),
                    Sentence(
                        "Other writers say the saving is 55 minutes a day.",
                        ["b2"],
                        [
                            Claim(
                                "b2",
                                "the saving is 55 minutes a day for remote workers",
                                "remote workers",
                                "daily time saved",
                                "55 minutes",
                            )
                        ],
                    ),
                ],
            )
        ],
        sources={
            "b1": Source(
                "worklife.wordpress.com",
                ["From my notes: remote workers save 40 minutes a day, give or take."],
                "2025-03-01",
            ),  # noqa: E501
            "b2": Source(
                "remotely.substack.com",
                ["I would guess the saving is 55 minutes a day for remote workers."],
                "2025-03-10",
            ),  # noqa: E501
        },
        expected=[Expect("UNRESOLVED")],
    ),
    Case(
        name="fabricated_quote_is_rejected",
        sections=[
            (
                "Productivity",
                [
                    Sentence(
                        "Output per hour rose 22% in the pilot.",
                        ["p1"],
                        [
                            Claim(
                                "p1",
                                "output per hour rose 22% in the pilot",
                                "pilot firms",
                                "productivity change",
                                "22%",
                                "2023",
                            )
                        ],
                    ),
                    Sentence(
                        "A second report says output per hour fell 5%.",
                        ["p2"],
                        # this quote is NOT in the source text: the check must drop it, so no conflict exists
                        [
                            Claim(
                                "p2",
                                "output per hour fell 5% across every pilot firm",
                                "pilot firms",
                                "productivity change",
                                "5%",
                                "2023",
                                stance="down",
                            )
                        ],
                    ),
                ],
            )
        ],
        sources={
            "p1": Source(
                "autonomy.work",
                ["Across the pilot, output per hour rose 22% in the pilot compared with the year before."],
                "2024-02-01",
            ),  # noqa: E501
            "p2": Source(
                "newsdaily.example.com",
                ["The report discusses output per hour without giving a single figure."],
                "2024-03-01",
            ),  # noqa: E501
        },
        expected=[],
    ),
    Case(
        name="rounding_is_not_a_conflict",
        sections=[
            (
                "Sales",
                [
                    Sentence(
                        "About 1.1 million scooters were sold last year.",
                        ["r1"],
                        [
                            Claim(
                                "r1", "1.1 million scooters were sold", "scooters", "units sold", "1.1 million", "2025"
                            )
                        ],
                    ),
                    Sentence(
                        "Dealers counted 1.12 million scooters sold.",
                        ["r2"],
                        [Claim("r2", "1.12 million scooters sold", "scooters", "units sold", "1.12 million", "2025")],
                    ),
                ],
            )
        ],
        sources={
            "r1": Source(
                "reuters.com", ["About 1.1 million scooters were sold in 2025, the industry body said."], "2026-01-10"
            ),  # noqa: E501
            "r2": Source(
                "livemint.com", ["Dealers counted 1.12 million scooters sold through the year."], "2026-01-12"
            ),  # noqa: E501
        },
        expected=[],
    ),
    Case(
        name="weak_sources_high_impact_escalate",
        sections=[
            (
                "Trial design",
                [
                    Sentence(
                        "The trial involved 61 companies.",
                        ["w1"],
                        [
                            Claim(
                                "w1",
                                "The trial involved 61 companies",
                                "four-day week trial",
                                "number of companies",
                                "61 companies",
                                "2022",
                            )
                        ],
                    ),
                ],
            ),
            (
                "Results",
                [
                    Sentence(
                        "Results came from 160 companies in the trial.",
                        ["w2"],
                        [
                            Claim(
                                "w2",
                                "results from 160 companies",
                                "four-day week trial",
                                "number of companies",
                                "160 companies",
                                "2022",
                            )
                        ],
                    ),
                ],
            ),
        ],
        sources={
            "w1": Source("worldwidemarketreports.com", ["The trial involved 61 companies, a market report noted."]),
            "w2": Source(
                "einpresswire.com", ["Press release: results from 160 companies in the 2022 trial were shared."]
            ),  # noqa: E501
        },
        expected=[Expect("ESCALATE")],
    ),
    Case(
        name="cross_section_direction",
        sections=[
            (
                "Trial results",
                [
                    Sentence(
                        "Productivity held steady during the trial.",
                        ["t1"],
                        [
                            Claim(
                                "t1",
                                "productivity held steady during the trial",
                                "four-day week trial",
                                "productivity",
                                "no change",
                                "2022",
                                stance="steady",
                            )
                        ],
                    ),
                ],
            ),
            (
                "Criticism",
                [
                    Sentence(
                        "Critics say productivity fell under the schedule.",
                        ["t2"],
                        [
                            Claim(
                                "t2",
                                "productivity fell under the schedule",
                                "four-day week trial",
                                "productivity",
                                "fell",
                                "2022",
                                stance="down",
                            )
                        ],
                    ),
                ],
            ),
        ],
        sources={
            "t1": Source(
                "autonomy.work",
                [
                    "Our trial data show productivity held steady during the trial across 61 firms; "
                    "methodology: survey of employees and output records."
                ],
                "2023-02-21",
            ),
            "t2": Source(
                "hotakes.medium.com",
                ["Let's be real, productivity fell under the schedule at every place I know."],
                "2023-05-01",
            ),  # noqa: E501
        },
        expected=[Expect("RESOLVED", winner="autonomy.work")],
    ),
    Case(
        name="cell_vs_pack_prices_are_definitional",
        sections=[
            (
                "Batteries",
                [
                    Sentence(
                        "Battery pack prices were USD 115 per kWh.",
                        ["u1"],
                        [Claim("u1", "USD 115 per kWh", "battery packs", "price", "USD 115", "2024")],
                    ),
                    Sentence(
                        "Cell prices were USD 78 per kWh.",
                        ["u2"],
                        [Claim("u2", "cell prices were USD 78 per kWh", "battery packs", "price", "USD 78", "2024")],
                    ),
                ],
            )
        ],
        sources={
            "u1": Source(
                "about.bnef.com", ["Average battery pack prices fell to USD 115 per kWh in 2024."], "2024-12-10"
            ),
            "u2": Source("iea.org", ["Average cell prices were USD 78 per kWh in 2024."], "2025-03-01"),
        },
        expected=[Expect("RECONCILED")],
        judge={"conflict": False, "scope_difference": True},  # packs and cells: same word, different things
    ),
    Case(
        name="judge_vetoes_unrelated_pair",
        sections=[
            (
                "Running costs",
                [
                    Sentence(
                        "Battery packs cost USD 115 per kWh of capacity.",
                        ["v1"],
                        [
                            Claim(
                                "v1",
                                "packs cost USD 115 per kWh of capacity",
                                "battery packs",
                                "price",
                                "USD 115",
                                "2024",
                            )
                        ],
                    ),
                    # mislabelled by the extractor as a pack price: the judge must not call it a conflict
                    Sentence(
                        "Charging at home costs USD 0.16 per kWh.",
                        ["v2"],
                        [
                            Claim(
                                "v2",
                                "electricity averaged USD 0.16 per kWh",
                                "battery packs",
                                "price",
                                "USD 0.16",
                                "2024",
                            )
                        ],
                    ),
                ],
            )
        ],
        sources={
            "v1": Source(
                "about.bnef.com", ["In 2024 packs cost USD 115 per kWh of capacity on average."], "2024-12-10"
            ),
            "v2": Source(
                "eia.gov",
                ["Residential electricity averaged USD 0.16 per kWh across the country in 2024."],
                "2025-02-01",
            ),
        },
        expected=[],
        judge={"conflict": False},
    ),
    Case(
        name="same_entity_different_metrics_not_merged",
        sections=[
            (
                "Market size",
                [
                    Sentence(
                        "The market will grow at a compound annual growth rate of 30.1% to 2033.",
                        ["m1"],
                        [
                            Claim(
                                "m1",
                                "a CAGR of 30.1% from 2025 to 2033",
                                "generative AI in healthcare market",
                                "compound annual growth rate",
                                "30.1%",
                                "2025-2033",
                            )
                        ],
                    ),
                    Sentence(
                        "One estimate puts the 2025 market at USD 2.95 billion.",
                        ["m2"],
                        [
                            Claim(
                                "m2",
                                "valued at USD 2.95 billion in 2025",
                                "generative AI in healthcare market",
                                "market size",
                                "USD 2.95 billion",
                                "2025",
                            )
                        ],
                    ),
                    Sentence(
                        "Another puts the 2025 market at USD 2.65 billion.",
                        ["m3"],
                        [
                            Claim(
                                "m3",
                                "USD 2.65 billion in 2025",
                                "generative AI in healthcare market",
                                "market size",
                                "USD 2.65 billion",
                                "2025",
                            )
                        ],
                    ),
                    Sentence(
                        "The market should reach USD 5.85 billion by 2031.",
                        ["m4"],
                        [
                            Claim(
                                "m4",
                                "reach USD 5.85 billion by 2031",
                                "generative AI in healthcare market",
                                "market size",
                                "USD 5.85 billion",
                                "2031",
                            )
                        ],
                    ),
                ],
            )
        ],
        sources={
            "m1": Source("gvr.wordpress.com", ["Analysts expect a CAGR of 30.1% from 2025 to 2033 for the sector."]),
            "m2": Source("statifacts.com", ["The sector was valued at USD 2.95 billion in 2025, per the tracker."]),
            "m3": Source("towardshealthcare.com", ["Market size reached USD 2.65 billion in 2025 by our count."]),
            "m4": Source("researchandmarkets.com", ["Revenue is set to reach USD 5.85 billion by 2031 worldwide."]),
        },
        expected=[Expect("UNRESOLVED")],
    ),
]


def run_case(case: Case, llm: Any = None, embedder: Any = None) -> tuple[list[dict[str, Any]], dict[str, Any], Any]:
    """Run the conflict graph on one case. Returns (items, stats, llm)."""
    from app.config import load_settings
    from app.research.conflicts import ConflictGraph
    from app.research.deps import Deps

    if embedder is None:
        from tests.fakes import HashEmbedder

        embedder = HashEmbedder()
    llm = llm or ScriptedConflictLLM(case)
    deps = Deps(
        llm=llm, fast_llm=llm, search=lambda q, n: [], fetch=lambda u: None, embedder=embedder, settings=load_settings()
    )
    graph = ConflictGraph(deps).build()
    result = graph.invoke({"report": build_report(case), "scope": {"kind": "all"}, "today": TODAY, "cache": {}})
    return result.get("items", []), result.get("stats", {}), llm


def score_cases(results: dict[str, list[dict[str, Any]]]) -> dict[str, float]:
    """Precision and recall over all cases. A hit needs the right resolution (and winner, when resolved)."""
    hits = detected = expected = found_any = 0
    for case in CASES:
        items = results[case.name]
        expected += len(case.expected)
        detected += len(items)
        found_any += min(len(items), len(case.expected))
        pool = list(items)
        for want in case.expected:
            match = next(
                (
                    i
                    for i in pool
                    if i["resolution"] == want.resolution
                    and (
                        not want.winner
                        or any(
                            p["domain"] == want.winner and p["claim_id"] == i["winning_claim_id"]
                            for p in i["positions"]
                        )
                    )
                ),
                None,
            )
            if match:
                hits += 1
                pool.remove(match)
    return {
        "precision": hits / detected if detected else 1.0,
        "recall": hits / expected if expected else 1.0,
        "detection_precision": found_any / detected if detected else 1.0,
        "detection_recall": found_any / expected if expected else 1.0,
        "expected": expected,
        "detected": detected,
        "correct": hits,
    }
