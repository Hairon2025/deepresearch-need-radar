import pytest
from pydantic import ValidationError

from need_radar.schemas import EvidenceCard


def test_evidence_rejects_invalid_confidence() -> None:
    with pytest.raises(ValidationError):
        EvidenceCard(
            aspect="dialogue_quality",
            feedback_type="pain_point",
            sentiment="negative",
            pain_intensity=4,
            evidence_quote="The dialogue sounds generic.",
            confidence=1.5,
        )


def test_evidence_rejects_invalid_pain_intensity() -> None:
    with pytest.raises(ValidationError):
        EvidenceCard(
            aspect="dialogue_quality",
            feedback_type="pain_point",
            sentiment="negative",
            pain_intensity=6,
            evidence_quote="The dialogue sounds generic.",
            confidence=0.9,
        )
