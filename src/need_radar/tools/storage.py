from __future__ import annotations

import json

from pydantic import BaseModel

from need_radar.config import Settings
from need_radar.schemas.state import ResearchState


def save_research_run(state: ResearchState, settings: Settings) -> dict[str, str]:
    request = state["request"]
    report = state["report"]
    run_dir = settings.runs_dir / state["run_id"]
    report_dir = settings.reports_dir / request.platform
    run_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    report_path = report_dir / f"{request.report_date.isoformat()}.md"
    result_path = run_dir / "result.json"
    report_path.write_text(report.markdown, encoding="utf-8")

    payload = {
        "run_id": state["run_id"],
        "fixture_mode": state["fixture_mode"],
        "request": state["request"],
        "plan": state["plan"],
        "query_plan": state["query_plan"],
        "feedback_count": len(state["feedback"]),
        "reader_result": state["reader_result"],
        "topics": state["topics"],
        "report_path": str(report_path),
    }
    result_path.write_text(
        json.dumps(_to_json(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {"report": str(report_path), "result": str(result_path)}


def _to_json(value: object) -> object:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {key: _to_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_json(item) for item in value]
    return value
