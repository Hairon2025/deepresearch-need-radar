from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

from pydantic import ValidationError

from need_radar.agents import PROMPT_VERSION, LangChainEvidenceExtractor
from need_radar.config import settings
from need_radar.embeddings import build_embedding_model
from need_radar.evaluation import evaluate_run
from need_radar.model import build_chat_model
from need_radar.schemas import ExtractionResult
from need_radar.stage2 import build_stage2_graph
from need_radar.storage import read_jsonl
from need_radar.topics import AspectTopicNamer, LangChainTopicNamer
from need_radar.workflow import build_stage1_graph, build_validation_graph, read_feedback_csv


def validate_data() -> int:
    graph = build_validation_graph()
    try:
        result = graph.invoke({"input_path": str(settings.raw_data_path)})
    except (FileNotFoundError, ImportError, ValidationError, ValueError) as exc:
        print(f"Data validation failed: {exc}")
        return 1
    print(f"Data validation passed: {len(result['feedback'])} rows")
    return 0


def run_stage1(limit: int) -> int:
    try:
        model = build_chat_model(settings)
        extractor = LangChainEvidenceExtractor(model)
        graph = build_stage1_graph(extractor, settings)
        result = graph.invoke(
            {
                "run_id": datetime.now(UTC).strftime("%Y%m%d_%H%M%S"),
                "input_path": str(settings.raw_data_path),
                "limit": limit,
                "model_name": settings.model_name,
                "prompt_version": PROMPT_VERSION,
            }
        )
    except (FileNotFoundError, ImportError, ValidationError, ValueError) as exc:
        print(f"Stage 1 run failed: {exc}")
        return 1

    print(json.dumps(result["metrics"].model_dump(mode="json"), ensure_ascii=False, indent=2))
    print(json.dumps(result["output_paths"], ensure_ascii=False, indent=2))
    return 0


def evaluate_saved() -> int:
    try:
        feedback = read_feedback_csv(settings.raw_data_path)
        evidence_path = settings.processed_dir / "model_evidence.jsonl"
        if not evidence_path.exists():
            raise FileNotFoundError("No saved extraction found; run stage 1 first")
        raw_records = read_jsonl(evidence_path)
        results = [ExtractionResult.model_validate(item) for item in raw_records]
    except (FileNotFoundError, ValidationError, ValueError) as exc:
        print(f"Evaluation failed: {exc}")
        return 1

    metrics = evaluate_run(feedback, results, results, failed_count=len(feedback) - len(results))
    print(json.dumps(metrics.model_dump(mode="json"), ensure_ascii=False, indent=2))
    return 0


def run_stage2(distance_threshold: float, label_with_llm: bool) -> int:
    evidence_path = settings.processed_dir / "model_evidence.jsonl"
    if not evidence_path.exists():
        print("Stage 2 run failed: no model_evidence.jsonl; run stage 1 first")
        return 1
    try:
        embedding_model = build_embedding_model(settings)
        if label_with_llm:
            topic_namer = LangChainTopicNamer(build_chat_model(settings))
        else:
            topic_namer = AspectTopicNamer()
        graph = build_stage2_graph(embedding_model, topic_namer, settings)
        result = graph.invoke(
            {
                "run_id": f"stage2_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}",
                "input_path": str(settings.raw_data_path),
                "evidence_path": str(evidence_path),
                "distance_threshold": distance_threshold,
            }
        )
    except (FileNotFoundError, ImportError, ValidationError, ValueError) as exc:
        print(f"Stage 2 run failed: {exc}")
        return 1

    print(json.dumps(result["metrics"].model_dump(mode="json"), ensure_ascii=False, indent=2))
    print(json.dumps(result["output_paths"], ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="need-radar")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("validate-data", help="Validate the raw feedback CSV without an API call")
    run_parser = subparsers.add_parser("run", help="Run stage 1 extraction")
    run_parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="Number of rows to process; defaults to 1 to control API cost",
    )
    subparsers.add_parser(
        "evaluate", help="Evaluate the latest saved extraction without an API call"
    )
    cluster_parser = subparsers.add_parser(
        "cluster", help="Run stage 2 embedding, clustering, and topic construction"
    )
    cluster_parser.add_argument(
        "--distance-threshold",
        type=float,
        default=settings.cluster_distance_threshold,
        help="Maximum cosine distance for merging evidence; default comes from config",
    )
    cluster_parser.add_argument(
        "--label-with-llm",
        action="store_true",
        help="Use the configured chat model to name topics; default uses zero-cost aspect labels",
    )
    args = parser.parse_args()

    if args.command == "validate-data":
        return validate_data()
    if args.command == "run":
        if args.limit < 1:
            parser.error("--limit must be at least 1")
        return run_stage1(args.limit)
    if args.command == "evaluate":
        return evaluate_saved()
    if args.command == "cluster":
        if not 0 < args.distance_threshold < 2:
            parser.error("--distance-threshold must be between 0 and 2")
        return run_stage2(args.distance_threshold, args.label_with_llm)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
