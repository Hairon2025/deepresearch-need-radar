from __future__ import annotations

from need_radar.schemas import EvidenceCard, ExtractionResult, RawFeedback


def validate_extraction(feedback: RawFeedback, result: ExtractionResult) -> list[str]:
    issues: list[str] = []
    if result.feedback_id != feedback.id:
        issues.append(f"feedback_id mismatch: expected {feedback.id!r}, got {result.feedback_id!r}")

    if result.is_relevant and not result.evidence_cards:
        issues.append("is_relevant=true requires at least one evidence card")
    if not result.is_relevant and result.evidence_cards:
        issues.append("is_relevant=false requires an empty evidence_cards list")

    seen: set[tuple[str, str, str]] = set()
    for index, card in enumerate(result.evidence_cards):
        prefix = f"evidence_cards[{index}]"
        if card.evidence_quote not in feedback.content:
            issues.append(f"{prefix}.evidence_quote is not an exact substring of content")
        if not _has_meaningful_content(card):
            issues.append(
                f"{prefix} contains no supported evaluation, pain point, need, or workaround"
            )

        key = (card.aspect.strip().lower(), card.feedback_type, card.evidence_quote.strip())
        if key in seen:
            issues.append(f"{prefix} duplicates an earlier evidence card")
        seen.add(key)
    return issues


def deduplicate_extraction(result: ExtractionResult) -> ExtractionResult:
    seen: set[tuple[str, str, str]] = set()
    cards: list[EvidenceCard] = []
    for card in result.evidence_cards:
        key = (card.aspect.strip().lower(), card.feedback_type, card.evidence_quote.strip())
        if key not in seen:
            seen.add(key)
            cards.append(card)
    return result.model_copy(update={"evidence_cards": cards})


def _has_meaningful_content(card: EvidenceCard) -> bool:
    if card.feedback_type in {"praise", "comparison", "overall_evaluation"}:
        return True
    return any((card.pain_point, card.user_need, card.workaround))
