from datetime import UTC, datetime

from need_radar.schemas import EvidenceCard, ExtractionResult, RawFeedback
from need_radar.validators import validate_extraction


def make_feedback() -> RawFeedback:
    return RawFeedback(
        id="sample-1",
        platform="reddit",
        content_type="comment",
        model_name="ExampleModel",
        published_at=datetime(2026, 8, 1, tzinfo=UTC),
        content="The dialogue sounds generic, but editing is useful.",
        source_url="https://example.com/sample-1",
    )


def make_result(quote: str) -> ExtractionResult:
    return ExtractionResult(
        feedback_id="sample-1",
        is_relevant=True,
        relevance_reason="Creative-writing feedback",
        evidence_cards=[
            EvidenceCard(
                aspect="dialogue_quality",
                feedback_type="pain_point",
                pain_point="Dialogue is generic.",
                sentiment="negative",
                pain_intensity=3,
                evidence_quote=quote,
                confidence=0.9,
            )
        ],
    )


def test_exact_quote_passes() -> None:
    assert validate_extraction(make_feedback(), make_result("The dialogue sounds generic")) == []


def test_invented_quote_fails() -> None:
    issues = validate_extraction(make_feedback(), make_result("The dialogue is always terrible"))
    assert any("exact substring" in issue for issue in issues)


def test_irrelevant_result_must_not_contain_cards() -> None:
    result = make_result("The dialogue sounds generic")
    result = result.model_copy(update={"is_relevant": False})
    issues = validate_extraction(make_feedback(), result)
    assert any("empty evidence_cards" in issue for issue in issues)
