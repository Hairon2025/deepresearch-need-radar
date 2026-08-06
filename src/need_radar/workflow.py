from __future__ import annotations

import csv
from pathlib import Path

from langgraph.graph import END, START, StateGraph

from need_radar.agents import Extractor
from need_radar.config import Settings
from need_radar.config import settings as default_settings
from need_radar.evaluation import evaluate_run
from need_radar.schemas import ExtractionResult, FailedExtraction, RadarState, RawFeedback
from need_radar.storage import save_run_artifacts
from need_radar.validators import deduplicate_extraction, validate_extraction


def read_feedback_csv(path: Path, limit: int | None = None) -> list[RawFeedback]:
    with path.open(newline="", encoding="utf-8") as file:
        records = []
        for row in csv.DictReader(file):
            normalized = {key: (value if value != "" else None) for key, value in row.items()}
            if normalized.get("engagement") is not None:
                normalized["engagement"] = int(normalized["engagement"])
            records.append(RawFeedback.model_validate(normalized))
            if limit is not None and len(records) >= limit:
                break
    return records


def load_feedback(state: RadarState) -> RadarState:
    feedback = read_feedback_csv(Path(state["input_path"]), state.get("limit"))
    return {"feedback": feedback, "errors": []}


def build_validation_graph():
    graph = StateGraph(RadarState)
    graph.add_node("load_feedback", load_feedback)
    graph.add_edge(START, "load_feedback")
    graph.add_edge("load_feedback", END)
    return graph.compile()


def build_stage1_graph(
    extractor: Extractor,
    settings: Settings = default_settings,
):
    def extract_evidence(state: RadarState) -> RadarState:
        results: dict[str, ExtractionResult] = {}
        failures: list[FailedExtraction] = []
        for feedback in state["feedback"]:
            try:
                results[feedback.id] = extractor.extract(feedback)
            except Exception as exc:  # noqa: BLE001 - isolate provider failures per item.
                failures.append(
                    FailedExtraction(
                        feedback_id=feedback.id,
                        stage="extract",
                        errors=[str(exc)],
                        attempts=1,
                    )
                )
        return {"raw_extractions": results, "failed_items": failures}

    def validate_and_repair(state: RadarState) -> RadarState:
        feedback_by_id = {item.id: item for item in state["feedback"]}
        valid: list[ExtractionResult] = []
        failures = list(state.get("failed_items", []))

        for source_feedback_id, result in state.get("raw_extractions", {}).items():
            feedback = feedback_by_id[source_feedback_id]
            issues = validate_extraction(feedback, result)
            if not issues:
                valid.append(deduplicate_extraction(result))
                continue

            try:
                repaired = extractor.extract(feedback, repair_issues=issues)
            except Exception as exc:  # noqa: BLE001 - isolate provider failures per item.
                failures.append(
                    FailedExtraction(
                        feedback_id=feedback.id,
                        stage="repair",
                        errors=[*issues, str(exc)],
                        attempts=2,
                    )
                )
                continue

            repaired_issues = validate_extraction(feedback, repaired)
            if repaired_issues:
                failures.append(
                    FailedExtraction(
                        feedback_id=feedback.id,
                        stage="validate",
                        errors=repaired_issues,
                        attempts=2,
                    )
                )
            else:
                valid.append(deduplicate_extraction(repaired))
        return {"valid_extractions": valid, "failed_items": failures}

    def evaluate_results(state: RadarState) -> RadarState:
        metrics = evaluate_run(
            feedback=state["feedback"],
            raw_extractions=list(state.get("raw_extractions", {}).values()),
            valid_extractions=state.get("valid_extractions", []),
            failed_count=len(state.get("failed_items", [])),
        )
        return {"metrics": metrics}

    def save_results(state: RadarState) -> RadarState:
        return {"output_paths": save_run_artifacts(state, settings)}

    graph = StateGraph(RadarState)
    graph.add_node("load_feedback", load_feedback)
    graph.add_node("extract_evidence", extract_evidence)
    graph.add_node("validate_and_repair", validate_and_repair)
    graph.add_node("evaluate_results", evaluate_results)
    graph.add_node("save_results", save_results)
    graph.add_edge(START, "load_feedback")
    graph.add_edge("load_feedback", "extract_evidence")
    graph.add_edge("extract_evidence", "validate_and_repair")
    graph.add_edge("validate_and_repair", "evaluate_results")
    graph.add_edge("evaluate_results", "save_results")
    graph.add_edge("save_results", END)
    return graph.compile()
