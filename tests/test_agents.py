from datetime import date

from need_radar.agents.planner import FixturePlannerAgent
from need_radar.agents.query import FixtureQueryAgent
from need_radar.schemas.research import ResearchRequest


def test_fixture_planner_and_query_keep_one_platform() -> None:
    request = ResearchRequest(
        platform="reddit",
        question="What do users need from AI creative-writing models?",
        report_date=date(2026, 8, 7),
        limit=3,
    )

    plan = FixturePlannerAgent().run(request)
    queries = FixtureQueryAgent().run(plan)

    assert plan.platform == "reddit"
    assert queries.platform == "reddit"
    assert queries.queries
