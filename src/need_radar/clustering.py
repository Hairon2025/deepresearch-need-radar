from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from need_radar.schemas import EvidenceCard, EvidenceRecord, ExtractionResult, RawFeedback


def cluster_vectors(
    vectors: Sequence[Sequence[float]], distance_threshold: float = 0.35
) -> list[int]:
    """Cluster precomputed embedding vectors without fixing the number of topics."""
    if not vectors:
        return []
    if len(vectors) == 1:
        return [0]

    model = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=distance_threshold,
    )
    return model.fit_predict(vectors).tolist()


def build_evidence_records(
    feedback: Sequence[RawFeedback],
    extractions: Sequence[ExtractionResult],
    include_feedback_types: set[str] | None = None,
) -> list[EvidenceRecord]:
    feedback_by_id = {item.id: item for item in feedback}
    records: list[EvidenceRecord] = []
    for result in extractions:
        source = feedback_by_id.get(result.feedback_id)
        if source is None:
            continue
        for index, card in enumerate(result.evidence_cards, start=1):
            if include_feedback_types and card.feedback_type not in include_feedback_types:
                continue
            records.append(
                EvidenceRecord(
                    evidence_id=f"{result.feedback_id}:ev:{index:03d}",
                    feedback_id=result.feedback_id,
                    platform=source.platform,
                    model_name=source.model_name,
                    published_at=source.published_at,
                    source_url=source.source_url,
                    card=card,
                    embedding_text=build_embedding_text(card),
                )
            )
    return records


def build_embedding_text(card: EvidenceCard) -> str:
    fields = [
        f"aspect: {card.aspect}",
        f"scenario: {card.writing_scenario}" if card.writing_scenario else "",
        f"pain point: {card.pain_point}" if card.pain_point else "",
        f"user need: {card.user_need}" if card.user_need else "",
        f"workaround: {card.workaround}" if card.workaround else "",
        f"evidence: {card.evidence_quote}",
    ]
    return "\n".join(field for field in fields if field)


def representative_indices(
    member_indices: Sequence[int],
    vectors: Sequence[Sequence[float]],
    limit: int = 3,
) -> list[int]:
    if len(member_indices) <= limit:
        return list(member_indices)
    matrix = np.asarray([vectors[index] for index in member_indices], dtype=float)
    centroid = matrix.mean(axis=0)
    centroid_norm = np.linalg.norm(centroid)
    row_norms = np.linalg.norm(matrix, axis=1)
    similarities = matrix @ centroid / np.maximum(row_norms * centroid_norm, 1e-12)
    ranked_local_indices = np.argsort(-similarities)[:limit]
    return [member_indices[int(local_index)] for local_index in ranked_local_indices]
