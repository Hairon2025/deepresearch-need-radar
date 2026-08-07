from pathlib import Path

from need_radar.agents.collector import FixtureCollectorAgent
from need_radar.schemas.research import CollectionRequest, QueryPlan


def test_collector_returns_only_selected_platform() -> None:
    project_root = Path(__file__).resolve().parents[1]
    agent = FixtureCollectorAgent(project_root / "data" / "raw" / "feedback.csv")
    request = CollectionRequest(
        query_plan=QueryPlan(platform="reddit", queries=["creative writing"]),
        limit=2,
    )

    feedback = agent.run(request)

    assert len(feedback) == 2
    assert {item.platform for item in feedback} == {"reddit"}
