from datetime import date

import pytest
from pydantic import ValidationError

from need_radar.agents.planner import FixturePlannerAgent, ResearchPlannerAgent
from need_radar.agents.query import FixtureQueryAgent
from need_radar.schemas.research import (
    ResearchDimension,
    ResearchPlan,
    ResearchRequest,
    TargetModel,
)

TARGET_MODELS = [TargetModel(name="MiniMax-M3", aliases=["MiniMax M3"])]


def test_fixture_planner_and_query_keep_one_platform() -> None:
    request = ResearchRequest(
        platform="reddit",
        question="What do users need from AI creative-writing models?",
        target_models=TARGET_MODELS,
        report_date=date(2026, 8, 7),
        sample_limit=3,
        max_query_rounds=1,
    )

    plan = FixturePlannerAgent().run(request)
    queries = FixtureQueryAgent().run(plan)

    assert plan.platform == "reddit"
    assert plan.target_models == TARGET_MODELS
    assert 3 <= len(plan.dimensions) <= 5
    assert all(2 <= len(item.evidence_to_find) <= 5 for item in plan.dimensions)
    assert queries.platform == "reddit"
    assert queries.queries


def test_research_dimension_requires_snake_case_id() -> None:
    with pytest.raises(ValidationError):
        ResearchDimension(
            dimension_id="Long Form Memory",
            research_question="What does the model forget?",
            evidence_to_find=["forgotten character facts", "lost plot constraints"],
        )


def test_research_dimension_requires_multiple_evidence_signals() -> None:
    with pytest.raises(ValidationError):
        ResearchDimension(
            dimension_id="long_form_memory",
            research_question="What does the model forget?",
            evidence_to_find=["forgotten character facts"],
        )


def test_research_plan_rejects_duplicate_dimension_ids() -> None:
    dimension = ResearchDimension(
        dimension_id="long_form_memory",
        research_question="What does the model forget?",
        evidence_to_find=["forgotten character facts", "lost plot constraints"],
    )
    with pytest.raises(ValidationError):
        ResearchPlan(
            platform="reddit",
            question="What do users need?",
            target_models=TARGET_MODELS,
            dimensions=[dimension, dimension, dimension],
        )


def test_live_planner_cannot_change_platform_or_question() -> None:
    request = ResearchRequest(
        platform="reddit",
        question="What do Reddit users need?",
        target_models=TARGET_MODELS,
        report_date=date(2026, 8, 7),
        sample_limit=3,
        max_query_rounds=1,
    )
    generated = (
        FixturePlannerAgent()
        .run(request)
        .model_copy(
            update={
                "platform": "youtube",
                "question": "A different question",
                "target_models": [TargetModel(name="Invented-Model")],
            }
        )
    )

    bound = ResearchPlannerAgent._bind_request(generated, request)

    assert bound.platform == "reddit"
    assert bound.question == "What do Reddit users need?"
    assert bound.target_models == TARGET_MODELS
