from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field

from need_radar.schemas.content import Platform


class ResearchRequest(BaseModel):
    platform: Platform
    question: str = Field(min_length=1)
    report_date: date
    limit: int = Field(default=3, ge=1, le=100)


class ResearchDimension(BaseModel):
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)


class ResearchPlan(BaseModel):
    platform: Platform
    question: str
    dimensions: list[ResearchDimension] = Field(min_length=1)
    time_scope: str
    stop_condition: str


class QueryPlan(BaseModel):
    platform: Platform
    queries: list[str] = Field(min_length=1, max_length=12)


class CollectionRequest(BaseModel):
    query_plan: QueryPlan
    limit: int = Field(ge=1, le=100)
