from __future__ import annotations

from need_radar.schemas.content import RawFeedback
from need_radar.schemas.evidence import EvidenceCard, ExtractionResult


def validate_extraction(feedback: RawFeedback, result: ExtractionResult) -> list[str]:
    issues: list[str] = []
    if result.feedback_id != feedback.id:
        issues.append("feedback_id does not match the source item")
    if result.is_relevant != bool(result.evidence_cards):
        issues.append("is_relevant and evidence_cards are inconsistent")

    seen: set[tuple[str, str, str]] = set()
    for card in result.evidence_cards:
        if card.evidence_quote not in feedback.content:
            issues.append("evidence_quote is not an exact substring of the source content")
        key = (card.aspect.strip().lower(), card.feedback_type, card.evidence_quote.strip())
        if key in seen:
            issues.append("duplicate evidence card")
        seen.add(key)
        if not _has_meaningful_content(card):
            issues.append("evidence card contains no meaningful product feedback")
    return issues


def _has_meaningful_content(card: EvidenceCard) -> bool:
    if card.feedback_type in {"praise", "comparison", "overall_evaluation"}:
        return True
    return any((card.pain_point, card.user_need, card.workaround))
