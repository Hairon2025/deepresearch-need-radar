from datetime import date
from pathlib import Path

from need_radar.agents.cluster import ClusterAgent
from need_radar.agents.collector import FixtureCollectorAgent
from need_radar.agents.planner import FixturePlannerAgent
from need_radar.agents.query import FixtureQueryAgent
from need_radar.agents.reader import FixtureReaderAgent
from need_radar.agents.report import TemplateReportAgent
from need_radar.config import Settings
from need_radar.schemas.research import ResearchRequest, TargetModel
from need_radar.workflow import build_research_graph


def test_mvp_graph_creates_single_platform_report(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    test_settings = Settings(
        raw_data_path=project_root / "data" / "raw" / "feedback.csv",
        gold_evidence_path=project_root / "data" / "annotated" / "gold_evidence.jsonl",
        processed_dir=tmp_path / "processed",
        reports_dir=tmp_path / "reports",
        runs_dir=tmp_path / "runs",
    )
    graph = build_research_graph(
        planner=FixturePlannerAgent(),
        query_agent=FixtureQueryAgent(),
        collector=FixtureCollectorAgent(test_settings.raw_data_path),
        reader=FixtureReaderAgent(test_settings.gold_evidence_path),
        clusterer=ClusterAgent(),
        reporter=TemplateReportAgent(),
        settings=test_settings,
    )

    result = graph.invoke(
        {
            "run_id": "test_run",
            "fixture_mode": True,
            "request": ResearchRequest(
                platform="reddit",
                question="What needs do creative-writing users report?",
                target_models=[TargetModel(name="MiniMax-M3", aliases=["MiniMax M3"])],
                report_date=date(2026, 8, 7),
                sample_limit=3,
                max_query_rounds=1,
            ),
        }
    )

    report_path = Path(result["output_paths"]["report"])
    assert report_path.exists()
    assert report_path.parent.name == "reddit"
    markdown = report_path.read_text(encoding="utf-8")
    assert "Reddit AI 创意写作用户反馈日报" in markdown
    assert "https://example.com/reddit" in markdown
    assert {item.platform for item in result["feedback"]} == {"reddit"}
