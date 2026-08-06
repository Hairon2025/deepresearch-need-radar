import csv
import json
from pathlib import Path

from langchain_core.embeddings import Embeddings

from need_radar.config import Settings
from need_radar.schemas import EvidenceCard, ExtractionResult
from need_radar.stage2 import build_stage2_graph
from need_radar.topics import AspectTopicNamer


class KeywordEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0] if "dialogue" in text.lower() else [0.0, 1.0]


def test_stage2_builds_topics_and_saves_outputs(tmp_path: Path) -> None:
    raw_path = tmp_path / "feedback.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "id",
                "platform",
                "content_type",
                "author_alias",
                "model_name",
                "published_at",
                "title",
                "content",
                "source_url",
                "engagement",
                "parent_context",
                "manual_notes",
            ]
        )
        writer.writerow(
            [
                "one",
                "reddit",
                "comment",
                "user",
                "ModelA",
                "2026-08-01T00:00:00Z",
                "",
                "The dialogue is generic and the plot repeats.",
                "https://example.com/one",
                "1",
                "",
                "",
            ]
        )

    extraction = ExtractionResult(
        feedback_id="one",
        is_relevant=True,
        relevance_reason="Creative-writing feedback",
        evidence_cards=[
            EvidenceCard(
                aspect="dialogue quality",
                feedback_type="pain_point",
                pain_point="Dialogue is generic.",
                sentiment="negative",
                pain_intensity=3,
                evidence_quote="The dialogue is generic",
                confidence=0.9,
            ),
            EvidenceCard(
                aspect="plot repetition",
                feedback_type="pain_point",
                pain_point="Plot repeats.",
                sentiment="negative",
                pain_intensity=3,
                evidence_quote="the plot repeats",
                confidence=0.9,
            ),
        ],
    )
    evidence_path = tmp_path / "model_evidence.jsonl"
    evidence_path.write_text(
        json.dumps(extraction.model_dump(mode="json")) + "\n",
        encoding="utf-8",
    )
    test_settings = Settings(
        raw_data_path=raw_path,
        processed_dir=tmp_path / "processed",
        reports_dir=tmp_path / "reports",
        runs_dir=tmp_path / "runs",
    )
    graph = build_stage2_graph(KeywordEmbeddings(), AspectTopicNamer(), test_settings)
    result = graph.invoke(
        {
            "run_id": "stage2_test",
            "input_path": str(raw_path),
            "evidence_path": str(evidence_path),
            "distance_threshold": 0.1,
        }
    )

    assert result["metrics"].evidence_count == 2
    assert result["metrics"].topic_count == 2
    assert Path(result["output_paths"]["topics"]).exists()
    assert Path(result["output_paths"]["evidence_index"]).exists()
