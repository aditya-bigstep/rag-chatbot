"""Turn stored sections into readable text with numbered citations."""

from __future__ import annotations

from typing import Any


def number_sources(report: dict[str, Any]) -> dict[str, int]:
    """Source id -> citation number, in the order sources first appear in the report."""
    numbers: dict[str, int] = {}
    for item in report.get("outline", []):
        section = report.get("sections", {}).get(item["id"], {})
        for claim in section.get("claims", []):
            for sid in claim["source_ids"]:
                if sid in report.get("sources", {}):
                    numbers.setdefault(sid, len(numbers) + 1)
    return numbers


def cited_sentence(claim: dict[str, Any], numbers: dict[str, int]) -> str:
    marks = "".join(f"[{numbers[sid]}]" for sid in claim["source_ids"] if sid in numbers)
    text = claim["text"]
    if marks and text[-1:] in ".!?":
        return f"{text[:-1]} {marks}{text[-1]}"
    return f"{text} {marks}".strip()


def section_text(section: dict[str, Any], numbers: dict[str, int]) -> str:
    paragraphs: dict[int, list[str]] = {}
    for claim in section.get("claims", []):
        paragraphs.setdefault(claim["para"], []).append(cited_sentence(claim, numbers))
    return "\n\n".join(" ".join(lines) for lines in paragraphs.values())


def _derived_sections(report: dict[str, Any], numbers: dict[str, int]) -> list[str]:
    """Conflicting Information, Opportunities and Risks, Recommendations: rendered from the conflict check and
    the analysis (no new writing), only when those have results. Old analyses without these fields still work."""
    lines: list[str] = []
    marks = lambda ns: "".join(f"[{n}]" for n in ns)  # noqa: E731
    conflicts = report.get("conflicts") or {}
    live = [i for i in conflicts.get("items", []) if not i.get("dismissed")] if conflicts.get("enabled") else []
    if live:
        lines += ["## Conflicting Information", ""]
        for item in live:
            sides = "; ".join(
                f"{p['domain']}: {p['value'] or 'see quote'}" + (f" {marks([numbers[p['source_id']]])}"
                                                                 if p["source_id"] in numbers else "")
                for p in item["positions"])
            lines.append(f"- **{item['topic']}** ({item['resolution'].lower()}): {sides}. {item['rationale']}")
        lines.append("")
    analysis = report.get("analysis") or {}
    if analysis.get("opportunities") or analysis.get("risks"):
        lines += ["## Opportunities and Risks", ""]
        for group, label, field in (("opportunities", "Opportunity", "Benefit"), ("risks", "Risk", "Impact")):
            for item in analysis.get(group, []):
                extra = f" {field}: {item['detail']}." if item.get("detail") else ""
                level = f" (confidence: {item['confidence']})" if item.get("confidence") else ""
                lines.append(f"- **{label}:** {item['text']}{extra} {marks(item.get('sources', []))}{level}".rstrip())
        lines.append("")
    recommendations = analysis.get("recommendations") or analysis.get("next_steps") or []
    if recommendations:
        lines += ["## Recommendations", ""]
        for item in recommendations:
            parts = [f"- **{item['text']}** {marks(item.get('sources', []))}".rstrip()]
            for key, label in (("why", "Why"), ("detail", "Expected benefit"), ("limits", "Limitations")):
                if item.get(key):
                    parts.append(f"  - {label}: {item[key]}")
            lines += parts
        lines.append("")
    return lines


def report_markdown(report: dict[str, Any]) -> str:
    numbers = number_sources(report)
    lines = [f"# {report['topic']}", ""]
    outline = report.get("outline", [])
    closing = [item for item in outline if item.get("role") == "conclusion"]
    for item in [i for i in outline if i not in closing]:
        section = report.get("sections", {}).get(item["id"])
        if not section:
            continue
        body = section_text(section, numbers) or f"_{section.get('note', 'No content.')}_"
        lines += [f"## {section['title']}", "", body, ""]
    lines += _derived_sections(report, numbers)
    for item in closing:
        section = report.get("sections", {}).get(item["id"])
        if section:
            body = section_text(section, numbers) or f"_{section.get('note', '')}_"
            lines += [f"## {section['title']}", "", body, ""]
    verification = report.get("verification") or {}
    if verification.get("summary"):
        counts = ", ".join(f"{n} {name}" for name, n in verification["summary"].items())
        lines += ["## Fact verification", "", f"Claims checked against all sources in this report: {counts}.", ""]
    lines += ["## References", ""]
    for sid, number in numbers.items():
        source = report["sources"][sid]
        dates = [f"published {source['published']}" if source.get("published") else "",
                 f"retrieved {source['fetched_at'][:10]}" if source.get("fetched_at") else ""]
        extra = ", ".join(d for d in dates if d)
        where = f"{source['domain']}, {extra}" if extra else source["domain"]
        lines.append(f"{number}. [{source['title']}]({source['url']}) ({where})")
    return "\n".join(lines) + "\n"
