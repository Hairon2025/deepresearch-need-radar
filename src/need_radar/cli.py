from __future__ import annotations

import argparse
import json
from datetime import UTC, date, datetime

from pydantic import ValidationError

from need_radar.agents.cluster import ClusterAgent
from need_radar.agents.collector import FixtureCollectorAgent
from need_radar.agents.planner import FixturePlannerAgent, ResearchPlannerAgent
from need_radar.agents.query import FixtureQueryAgent, QueryAgent
from need_radar.agents.reader import FixtureReaderAgent, ReaderAgent
from need_radar.agents.report import ReportAgent, TemplateReportAgent
from need_radar.config import settings
from need_radar.model import build_chat_model
from need_radar.schemas.content import Platform
from need_radar.schemas.research import ResearchRequest
from need_radar.tools.fixture_collector import read_feedback_fixture
from need_radar.workflow import build_research_graph

DEFAULT_QUESTION = "What needs and pain points do users report about AI creative writing models?"


def validate_fixture(platform: Platform, limit: int) -> int:
    try:
        records = read_feedback_fixture(settings.raw_data_path, platform, limit)
    except (FileNotFoundError, ValidationError, ValueError) as exc:
        print(f"Fixture validation failed: {exc}")
        return 1
    print(f"Fixture validation passed: {len(records)} {platform} rows")
    return 0


def run_research(
    *,
    platform: Platform,
    question: str,
    report_date: date,
    limit: int,
    dry_run: bool,
) -> int:
    try:
        if dry_run:
            planner = FixturePlannerAgent()
            query_agent = FixtureQueryAgent()
            reader = FixtureReaderAgent(settings.gold_evidence_path)
            reporter = TemplateReportAgent()
        else:
            model = build_chat_model(settings)
            planner = ResearchPlannerAgent(model)
            query_agent = QueryAgent(model)
            reader = ReaderAgent(model)
            reporter = ReportAgent(model)

        graph = build_research_graph(
            planner=planner,
            query_agent=query_agent,
            collector=FixtureCollectorAgent(settings.raw_data_path),
            reader=reader,
            clusterer=ClusterAgent(),
            reporter=reporter,
            settings=settings,
        )
        result = graph.invoke(
            {
                "run_id": datetime.now(UTC).strftime("%Y%m%d_%H%M%S"),
                "fixture_mode": True,
                "request": ResearchRequest(
                    platform=platform,
                    question=question,
                    report_date=report_date,
                    limit=limit,
                ),
            }
        )
    except Exception as exc:  # noqa: BLE001 - CLI is the final error boundary.
        print(f"Research run failed: {exc}")
        return 1

    summary = {
        "mode": "dry-run" if dry_run else "minimax",
        "platform": platform,
        "feedback_count": len(result["feedback"]),
        "evidence_count": sum(topic.size for topic in result["topics"]),
        "topic_count": len(result["topics"]),
        "failed_count": len(result["reader_result"].failed_items),
        "output_paths": result["output_paths"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="need-radar")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser(
        "validate", help="Validate fixture data without any model call"
    )
    validate_parser.add_argument("--platform", choices=["reddit", "x", "youtube"], default="reddit")
    validate_parser.add_argument("--limit", type=int, default=3)

    run_parser = subparsers.add_parser(
        "run", help="Run the single-platform DeepResearch MVP with MiniMax"
    )
    run_parser.add_argument("--platform", choices=["reddit", "x", "youtube"], default="reddit")
    run_parser.add_argument("--question", default=DEFAULT_QUESTION)
    run_parser.add_argument("--date", default=datetime.now(UTC).date().isoformat())
    run_parser.add_argument(
        "--limit",
        type=int,
        default=3,
        help="Maximum fixture items; defaults to 3 to control MiniMax token usage",
    )
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use fixture agents and human annotations; makes zero model calls",
    )
    args = parser.parse_args()

    if args.limit < 1 or args.limit > 100:
        parser.error("--limit must be between 1 and 100")
    platform: Platform = args.platform

    if args.command == "validate":
        return validate_fixture(platform, args.limit)
    if args.command == "run":
        try:
            report_date = date.fromisoformat(args.date)
        except ValueError:
            parser.error("--date must use YYYY-MM-DD")
        if not args.dry_run:
            print("MiniMax enabled: Planner, Query, Reader, and Report will each make one call.")
        return run_research(
            platform=platform,
            question=args.question,
            report_date=report_date,
            limit=args.limit,
            dry_run=args.dry_run,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
