"""Shapes the LLM must return (validated with pydantic) and small helpers for report data."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class PlannedSection(BaseModel):
    title: str
    questions: list[str] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)


class Plan(BaseModel):
    sections: list[PlannedSection]


class EditOp(BaseModel):
    action: Literal["expand", "rewrite", "replace_sources", "add", "remove", "regenerate"]
    section_id: str = ""
    title: str = ""
    instruction: str = ""
    queries: list[str] = Field(default_factory=list)
    after: str = ""


class EditPlan(BaseModel):
    ops: list[EditOp] = Field(default_factory=list)
    note: str = ""


class Verdict(BaseModel):
    id: int
    supported: bool


class Verdicts(BaseModel):
    verdicts: list[Verdict] = Field(default_factory=list)


class SectionSentiment(BaseModel):
    id: str
    label: Literal["positive", "neutral", "negative"]
    score: float = 0.0
    why: str = ""

    @field_validator("label", mode="before")
    @classmethod
    def known_label(cls, value: object) -> str:
        """Models sometimes answer "mixed" or "balanced" when sources disagree. Anything that is not one of
        the three labels becomes neutral, so one odd word does not fail the whole analysis; the score and
        the reason still carry the nuance."""
        label = str(value).strip().lower()
        return label if label in ("positive", "neutral", "negative") else "neutral"


class Insight(BaseModel):
    text: str  # the insight / opportunity / risk, or for a recommendation the action to take
    sections: list[str] = Field(default_factory=list)
    sources: list[int] = Field(default_factory=list)
    kind: str = ""  # insights: finding | trend | consensus | change | disagreement
    detail: str = ""  # opportunity: potential benefit; risk: potential impact; recommendation: expected benefit
    why: str = ""  # recommendation: the finding it follows from
    limits: str = ""  # recommendation: limitations or risks of acting on it


class Analysis(BaseModel):
    overall: SectionSentiment
    sections: list[SectionSentiment] = Field(default_factory=list)
    takeaways: list[Insight] = Field(default_factory=list)  # shown as "Key insights"
    opportunities: list[Insight] = Field(default_factory=list)
    risks: list[Insight] = Field(default_factory=list)
    recommendations: list[Insight] = Field(default_factory=list)
    next_steps: list[Insight] = Field(default_factory=list)  # older analyses; new ones use recommendations


# --------------------------------------------------------------------------- conflict check (conflicts.py)
ConflictType = Literal["NUMERIC", "FACTUAL", "TEMPORAL", "DEFINITIONAL", "OPINION"]
Resolution = Literal["RESOLVED", "RECONCILED", "UNRESOLVED", "ESCALATE"]


class ExtractedClaim(BaseModel):
    """One atomic fact the LLM found in a report sentence, tied to the source text that states it."""

    sentence: int
    source: int
    quote: str
    entity: str = ""
    metric: str = ""
    value: str = ""
    period: str = ""
    scope: str = ""
    stance: str = ""


class ExtractedClaims(BaseModel):
    claims: list[ExtractedClaim] = Field(default_factory=list)


class GroupVerdict(BaseModel):
    group: int
    type: ConflictType = "FACTUAL"
    conflict: bool = False
    scope_difference: bool = False
    topic: str = ""
    resolved_wording: str = ""
    balanced_wording: str = ""


class GroupVerdicts(BaseModel):
    groups: list[GroupVerdict] = Field(default_factory=list)


class TrustBreakdown(BaseModel):
    authority: float = Field(ge=0, le=1)
    recency: float = Field(ge=0, le=1)
    proximity: float = Field(ge=0, le=1)
    corroboration: float = Field(ge=0, le=1)
    transparency: float = Field(ge=0, le=1)
    total: float = Field(ge=0, le=1)
    kind: str = "unknown"
    primary: bool = False
    weak: bool = False
    published: str = ""
    corroborating: list[str] = Field(default_factory=list)


class SentenceRef(BaseModel):
    section_id: str
    claim_index: int
    text: str


class Position(BaseModel):
    """One side of a conflict: a value, the source that states it best, and the report sentences that use it."""

    claim_id: str
    source_id: str
    title: str
    domain: str
    url: str
    quote: str  # verbatim substring of the stored source text
    value: str
    period: str = ""
    scope: str = ""
    sentences: list[SentenceRef] = Field(default_factory=list)
    also: list[str] = Field(default_factory=list)  # other source ids that state the same value
    trust: TrustBreakdown


class ConflictResult(BaseModel):
    conflict_id: str
    label: str  # "C1", "C2" ... in report order
    type: ConflictType
    topic: str
    sections: list[str]
    positions: list[Position] = Field(min_length=2)
    resolution: Resolution
    winning_claim_id: str | None = None
    rationale: str
    confidence: Literal["high", "medium", "low"]
    report_wording: str = ""
    search_query: str = ""
