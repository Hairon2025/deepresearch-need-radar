from __future__ import annotations

from collections.abc import Sequence

from need_radar.schemas import ExtractionResult, RawFeedback, RunMetrics


def evaluate_run(
    feedback: Sequence[RawFeedback],
    raw_extractions: Sequence[ExtractionResult],
    valid_extractions: Sequence[ExtractionResult],
    failed_count: int,
) -> RunMetrics:
    input_count = len(feedback)
    feedback_by_id = {item.id: item for item in feedback}
    quotes = [
        (result.feedback_id, card.evidence_quote)
        for result in valid_extractions
        for card in result.evidence_cards
    ]
    grounded_quotes = sum(
        1
        for feedback_id, quote in quotes
        if feedback_id in feedback_by_id and quote in feedback_by_id[feedback_id].content
    )

    return RunMetrics(
        input_count=input_count,
        structured_output_count=len(raw_extractions),
        completed_count=len(valid_extractions),
        failed_count=failed_count,
        evidence_count=sum(len(item.evidence_cards) for item in valid_extractions),
        schema_valid_rate=_safe_ratio(len(raw_extractions), input_count),
        quote_grounding_rate=_safe_ratio(grounded_quotes, len(quotes), empty_value=1.0),
        task_completion_rate=_safe_ratio(len(valid_extractions), input_count),
    )


def _safe_ratio(numerator: int, denominator: int, empty_value: float = 0.0) -> float:
    return numerator / denominator if denominator else empty_value
