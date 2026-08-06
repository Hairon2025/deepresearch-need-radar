from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langgraph.graph import END, START, StateGraph

from need_radar.clustering import (
    build_evidence_records,
    cluster_vectors,
    representative_indices,
)
from need_radar.config import Settings
from need_radar.config import settings as default_settings
from need_radar.schemas import (
    ExtractionResult,
    Stage2Metrics,
    Stage2State,
    TopicSummary,
)
from need_radar.storage import read_jsonl, write_jsonl
from need_radar.topics import TopicNamer
from need_radar.workflow import read_feedback_csv

NEED_FEEDBACK_TYPES = {"pain_point", "feature_request", "workaround"}


def build_stage2_graph(
    embedding_model: Embeddings,
    topic_namer: TopicNamer,
    settings: Settings = default_settings,
):
    def load_evidence(state: Stage2State) -> Stage2State:
        feedback = read_feedback_csv(Path(state["input_path"]))
        extractions = [
            ExtractionResult.model_validate(item)
            for item in read_jsonl(Path(state["evidence_path"]))
        ]
        records = build_evidence_records(
            feedback,
            extractions,
            include_feedback_types=NEED_FEEDBACK_TYPES,
        )
        if not records:
            raise ValueError("No evidence cards are available for clustering")
        return {"evidence_records": records, "errors": []}

    def embed_evidence(state: Stage2State) -> Stage2State:
        texts = [record.embedding_text for record in state["evidence_records"]]
        vectors = embedding_model.embed_documents(texts)
        if len(vectors) != len(texts):
            raise ValueError("Embedding provider returned a different number of vectors")
        return {"embedding_vectors": vectors}

    def cluster_evidence(state: Stage2State) -> Stage2State:
        labels = cluster_vectors(
            state["embedding_vectors"],
            distance_threshold=state["distance_threshold"],
        )
        return {"cluster_labels": labels}

    def build_topics(state: Stage2State) -> Stage2State:
        grouped: dict[int, list[int]] = defaultdict(list)
        for index, label in enumerate(state["cluster_labels"]):
            grouped[label].append(index)

        topics: list[TopicSummary] = []
        ordered_groups = sorted(grouped.values(), key=lambda indices: (-len(indices), indices[0]))
        for topic_number, member_indices in enumerate(ordered_groups, start=1):
            records = [state["evidence_records"][index] for index in member_indices]
            representatives = representative_indices(
                member_indices,
                state["embedding_vectors"],
            )
            representative_records = [state["evidence_records"][index] for index in representatives]
            label = topic_namer.name_topic(representative_records)
            type_counts = Counter(record.card.feedback_type for record in records)
            topics.append(
                TopicSummary(
                    topic_id=f"topic_{topic_number:03d}",
                    name=label.name,
                    description=label.description,
                    size=len(records),
                    evidence_ids=[record.evidence_id for record in records],
                    representative_evidence_ids=[
                        record.evidence_id for record in representative_records
                    ],
                    feedback_type_counts=dict(sorted(type_counts.items())),
                    platforms=sorted({record.platform for record in records}),
                    model_names=sorted({record.model_name for record in records}),
                )
            )
        return {"topics": topics}

    def evaluate_topics(state: Stage2State) -> Stage2State:
        topics = state["topics"]
        singleton_count = sum(topic.size == 1 for topic in topics)
        evidence_count = len(state["evidence_records"])
        topic_count = len(topics)
        return {
            "metrics": Stage2Metrics(
                evidence_count=evidence_count,
                topic_count=topic_count,
                singleton_topic_count=singleton_count,
                singleton_rate=singleton_count / topic_count if topic_count else 0.0,
                average_topic_size=evidence_count / topic_count if topic_count else 0.0,
            )
        }

    def save_topics(state: Stage2State) -> Stage2State:
        run_dir = settings.runs_dir / state["run_id"]
        run_dir.mkdir(parents=True, exist_ok=True)
        evidence_index_path = settings.processed_dir / "evidence_index.jsonl"
        topics_path = settings.processed_dir / "topics.json"
        summary_path = run_dir / "stage2_summary.json"

        write_jsonl(evidence_index_path, state["evidence_records"])
        topics_path.parent.mkdir(parents=True, exist_ok=True)
        topics_path.write_text(
            json.dumps(
                [topic.model_dump(mode="json") for topic in state["topics"]],
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        summary = {
            "run_id": state["run_id"],
            "distance_threshold": state["distance_threshold"],
            "included_feedback_types": sorted(NEED_FEEDBACK_TYPES),
            **state["metrics"].model_dump(mode="json"),
        }
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return {
            "output_paths": {
                "evidence_index": str(evidence_index_path),
                "topics": str(topics_path),
                "summary": str(summary_path),
            }
        }

    graph = StateGraph(Stage2State)
    graph.add_node("load_evidence", load_evidence)
    graph.add_node("embed_evidence", embed_evidence)
    graph.add_node("cluster_evidence", cluster_evidence)
    graph.add_node("build_topics", build_topics)
    graph.add_node("evaluate_topics", evaluate_topics)
    graph.add_node("save_topics", save_topics)
    graph.add_edge(START, "load_evidence")
    graph.add_edge("load_evidence", "embed_evidence")
    graph.add_edge("embed_evidence", "cluster_evidence")
    graph.add_edge("cluster_evidence", "build_topics")
    graph.add_edge("build_topics", "evaluate_topics")
    graph.add_edge("evaluate_topics", "save_topics")
    graph.add_edge("save_topics", END)
    return graph.compile()
