from __future__ import annotations

from datetime import datetime
from typing import Literal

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
