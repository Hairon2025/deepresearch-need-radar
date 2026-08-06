from __future__ import annotations

from datetime import datetime
from typing import Literal, TypedDict

from pydantic import BaseModel, Field, HttpUrl

Platform = Literal["reddit", "x", "youtube"]
ContentType = Literal["post", "comment"]


class RawFeedback(BaseModel):
    id: str
    platform: Platform
    content_type: ContentType
    author_alias: str | None = None
    model_name: str
    published_at: datetime
    title: str | None = None
    content: str = Field(min_length=1)
    source_url: HttpUrl
    engagement: int | None = Field(default=None, ge=0)
    parent_context: str | None = None
    manual_notes: str | None = None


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


class FailedExtraction(BaseModel):
    feedback_id: str
    stage: Literal["extract", "repair", "validate"]
    errors: list[str]
    attempts: int = Field(ge=1)


class RunMetrics(BaseModel):
    input_count: int = Field(ge=0)
    structured_output_count: int = Field(ge=0)
    completed_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    evidence_count: int = Field(ge=0)
    schema_valid_rate: float = Field(ge=0, le=1)
    quote_grounding_rate: float = Field(ge=0, le=1)
    task_completion_rate: float = Field(ge=0, le=1)


class EvidenceRecord(BaseModel):
    evidence_id: str
    feedback_id: str
    platform: Platform
    model_name: str
    published_at: datetime
    source_url: HttpUrl
    card: EvidenceCard
    embedding_text: str


class TopicLabel(BaseModel):
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)


class TopicSummary(BaseModel):
    topic_id: str
    name: str
    description: str
    size: int = Field(ge=1)
    evidence_ids: list[str]
    representative_evidence_ids: list[str]
    feedback_type_counts: dict[str, int]
    platforms: list[Platform]
    model_names: list[str]


class Stage2Metrics(BaseModel):
    evidence_count: int = Field(ge=0)
    topic_count: int = Field(ge=0)
    singleton_topic_count: int = Field(ge=0)
    singleton_rate: float = Field(ge=0, le=1)
    average_topic_size: float = Field(ge=0)


class RadarState(TypedDict, total=False):
    run_id: str
    input_path: str
    limit: int | None
    model_name: str
    prompt_version: str
    feedback: list[RawFeedback]
    raw_extractions: dict[str, ExtractionResult]
    valid_extractions: list[ExtractionResult]
    failed_items: list[FailedExtraction]
    metrics: RunMetrics
    output_paths: dict[str, str]
    errors: list[str]


class Stage2State(TypedDict, total=False):
    run_id: str
    evidence_path: str
    input_path: str
    distance_threshold: float
    evidence_records: list[EvidenceRecord]
    embedding_vectors: list[list[float]]
    cluster_labels: list[int]
    topics: list[TopicSummary]
    metrics: Stage2Metrics
    output_paths: dict[str, str]
    errors: list[str]
