from pathlib import Path

from need_radar.config import Settings
from need_radar.schemas import EvidenceCard, ExtractionResult, RawFeedback
from need_radar.storage import read_jsonl
from need_radar.workflow import build_stage1_graph


class RepairingFakeExtractor:
    def __init__(self) -> None:
        self.calls = 0

    def extract(
        self,
        feedback: RawFeedback,
        repair_issues: list[str] | None = None,
    ) -> ExtractionResult:
        self.calls += 1
        quote = (
            "It is hard to make it follow detailed instructions"
            if repair_issues
            else "This quote was invented"
        )
        return ExtractionResult(
            feedback_id=feedback.id,
            is_relevant=True,
            relevance_reason="Instruction-following feedback",
            evidence_cards=[
                EvidenceCard(
                    aspect="instruction_following",
                    feedback_type="pain_point",
                    pain_point="Detailed instructions are difficult to enforce.",
                    user_need="More reliable instruction following.",
                    sentiment="negative",
                    pain_intensity=4,
                    evidence_quote=quote,
                    confidence=0.9,
                )
            ],
        )


def test_stage1_repairs_invalid_quote_and_saves_artifacts(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    fake = RepairingFakeExtractor()
    test_settings = Settings(
        raw_data_path=project_root / "data" / "raw" / "feedback.csv",
        processed_dir=tmp_path / "processed",
        reports_dir=tmp_path / "reports",
        runs_dir=tmp_path / "runs",
    )
    graph = build_stage1_graph(fake, test_settings)
    result = graph.invoke(
        {
            "run_id": "test_run",
            "input_path": str(test_settings.raw_data_path),
            "limit": 1,
            "model_name": "fake-model",
            "prompt_version": "test-prompt",
        }
    )

    assert fake.calls == 2
    assert result["metrics"].completed_count == 1
    assert result["metrics"].quote_grounding_rate == 1.0
    saved = read_jsonl(Path(result["output_paths"]["evidence"]))
    assert saved[0]["evidence_cards"][0]["evidence_quote"] in result["feedback"][0].content
