from __future__ import annotations

from collections import Counter
from datetime import date, datetime

from pydantic import BaseModel, Field, HttpUrl

from need_radar.schemas.content import Platform, RawFeedback
from need_radar.schemas.evidence import EvidenceCard, ExtractionResult, FailedItem
from need_radar.schemas.research import QueryPlan, ResearchPlan, ResearchRequest


class EvidenceRecord(BaseModel):
    evidence_id: str
    feedback_id: str
    model_name: str
    published_at: datetime
    source_url: HttpUrl
    card: EvidenceCard


class TopicSummary(BaseModel):
    topic_id: str
    name: str
    evidence: list[EvidenceRecord] = Field(min_length=1)

    @property
    def size(self) -> int:
        return len(self.evidence)

    @property
    def feedback_type_counts(self) -> dict[str, int]:
        return dict(Counter(item.card.feedback_type for item in self.evidence))


class ClusteringRequest(BaseModel):
    feedback: list[RawFeedback]
    extractions: list[ExtractionResult]


class ReportRequest(BaseModel):
    request: ResearchRequest
    plan: ResearchPlan
    query_plan: QueryPlan
    feedback_count: int = Field(ge=0)
    topics: list[TopicSummary]
    failed_items: list[FailedItem]
    fixture_mode: bool = True


class DailyReport(BaseModel):
    platform: Platform
    report_date: date
    title: str
    markdown: str
