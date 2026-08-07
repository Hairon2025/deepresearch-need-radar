from __future__ import annotations

from datetime import date
from typing import Annotated, Self

from pydantic import BaseModel, Field, field_validator, model_validator

from need_radar.schemas.content import Platform


class TargetModel(BaseModel):
    name: str = Field(min_length=1)
    aliases: list[Annotated[str, Field(min_length=1)]] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def normalize_name(cls, value: str) -> str:
        return " ".join(value.split())

    @field_validator("aliases")
    @classmethod
    def normalize_aliases(cls, values: list[str]) -> list[str]:
        normalized = [" ".join(value.split()) for value in values]
        keys = [value.casefold() for value in normalized]
        if len(keys) != len(set(keys)):
            raise ValueError("aliases must be unique within a target model")
        return normalized

    @model_validator(mode="after")
    def canonical_name_cannot_be_an_alias(self) -> Self:
        if self.name.casefold() in {alias.casefold() for alias in self.aliases}:
            raise ValueError("aliases must not repeat the canonical model name")
        return self


class TargetModelsConfig(BaseModel):
    models: list[TargetModel] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def names_and_aliases_must_not_conflict(self) -> Self:
        _validate_target_model_identities(self.models)
        return self


class ResearchRequest(BaseModel):
    platform: Platform
    question: str = Field(min_length=1)
    target_models: list[TargetModel] = Field(min_length=1, max_length=5)
    report_date: date
    sample_limit: int = Field(default=3, ge=1, le=100)
    max_query_rounds: int = Field(default=1, ge=1, le=2)

    @model_validator(mode="after")
    def target_models_must_not_conflict(self) -> Self:
        _validate_target_model_identities(self.target_models)
        return self


class ResearchDimension(BaseModel):
    dimension_id: str = Field(pattern=r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")
    research_question: str = Field(min_length=1)
    evidence_to_find: list[Annotated[str, Field(min_length=1)]] = Field(
        min_length=2,
        max_length=5,
    )


class ResearchPlan(BaseModel):
    platform: Platform
    question: str = Field(min_length=1)
    target_models: list[TargetModel] = Field(min_length=1, max_length=5)
    dimensions: list[ResearchDimension] = Field(min_length=3, max_length=5)

    @model_validator(mode="after")
    def dimension_ids_must_be_unique(self) -> Self:
        dimension_ids = [item.dimension_id for item in self.dimensions]
        if len(dimension_ids) != len(set(dimension_ids)):
            raise ValueError("dimension_id values must be unique")
        _validate_target_model_identities(self.target_models)
        return self


class QueryPlan(BaseModel):
    platform: Platform
    queries: list[str] = Field(min_length=1, max_length=12)


class CollectionRequest(BaseModel):
    query_plan: QueryPlan
    limit: int = Field(ge=1, le=100)


def _validate_target_model_identities(models: list[TargetModel]) -> None:
    seen: dict[str, str] = {}
    for model in models:
        for identity in [model.name, *model.aliases]:
            key = identity.casefold()
            if key in seen:
                raise ValueError(
                    f"target model name or alias {identity!r} conflicts with {seen[key]!r}"
                )
            seen[key] = model.name
