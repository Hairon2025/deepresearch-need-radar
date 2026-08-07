from pathlib import Path

from need_radar.agents.collector import FixtureCollectorAgent
from need_radar.agents.reader import FixtureReaderAgent
from need_radar.schemas.evidence import ReaderRequest
from need_radar.schemas.research import CollectionRequest, QueryPlan


def test_fixture_reader_returns_grounded_evidence() -> None:
    project_root = Path(__file__).resolve().parents[1]
    feedback = FixtureCollectorAgent(project_root / "data" / "raw" / "feedback.csv").run(
        CollectionRequest(
            query_plan=QueryPlan(platform="reddit", queries=["creative writing"]),
            limit=2,
        )
    )
    result = FixtureReaderAgent(project_root / "data" / "annotated" / "gold_evidence.jsonl").run(
        ReaderRequest(feedback=feedback)
    )

    assert not result.failed_items
    assert len(result.extractions) == 2
    for extraction in result.extractions:
        source = next(item for item in feedback if item.id == extraction.feedback_id)
        assert all(card.evidence_quote in source.content for card in extraction.evidence_cards)
