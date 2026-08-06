from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from need_radar.config import Settings
from need_radar.schemas import RadarState


def write_jsonl(path: Path, records: Iterable[BaseModel | dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            payload = record.model_dump(mode="json") if isinstance(record, BaseModel) else record
            file.write(json.dumps(payload, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def save_run_artifacts(state: RadarState, settings: Settings) -> dict[str, str]:
    run_id = state["run_id"]
    run_dir = settings.runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    evidence_path = settings.processed_dir / "model_evidence.jsonl"
    failed_path = run_dir / "failed_items.jsonl"
    evaluation_path = run_dir / "evaluation.json"
    summary_path = run_dir / "run_summary.json"

    write_jsonl(evidence_path, state.get("valid_extractions", []))
    write_jsonl(failed_path, state.get("failed_items", []))

    metrics = state["metrics"].model_dump(mode="json")
    evaluation_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary = {
        "run_id": run_id,
        "model_name": state.get("model_name", ""),
        "prompt_version": state.get("prompt_version", ""),
        **metrics,
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "evidence": str(evidence_path),
        "failed": str(failed_path),
        "evaluation": str(evaluation_path),
        "summary": str(summary_path),
    }
