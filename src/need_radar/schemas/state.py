from __future__ import annotations

from typing import TypedDict

from need_radar.schemas.content import RawFeedback
from need_radar.schemas.evidence import ReaderResult
from need_radar.schemas.research import QueryPlan, ResearchPlan, ResearchRequest
from need_radar.schemas.result import DailyReport, TopicSummary


class ResearchState(TypedDict, total=False):
    run_id: str
    fixture_mode: bool
    request: ResearchRequest
    plan: ResearchPlan
    query_plan: QueryPlan
    feedback: list[RawFeedback]
    reader_result: ReaderResult
    topics: list[TopicSummary]
    report: DailyReport
    output_paths: dict[str, str]
