from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from need_radar.schemas.content import RawFeedback


class EvidenceCard(BaseModel):
    aspect: str = Field(min_length=1)
    feedback_type: Literal[
        "praise",
        "pain_point",
        "feature_request",
        "comparison",
        "workaround",
        "overall_evaluation",
    ]
    writing_scenario: str | None = None
    pain_point: str | None = None
    user_need: str | None = None
    workaround: str | None = None
    sentiment: Literal["positive", "neutral", "negative", "mixed"]
    pain_intensity: int = Field(ge=0, le=5)
    evidence_quote: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)


class ExtractionResult(BaseModel):
    feedback_id: str
    is_relevant: bool
    relevance_reason: str
    evidence_cards: list[EvidenceCard] = Field(default_factory=list)


class FailedItem(BaseModel):
    feedback_id: str
    reason: str


class ReaderRequest(BaseModel):
    feedback: list[RawFeedback]


class ReaderResult(BaseModel):
    extractions: list[ExtractionResult] = Field(default_factory=list)
    failed_items: list[FailedItem] = Field(default_factory=list)
