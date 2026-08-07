from __future__ import annotations

import csv
from pathlib import Path

from need_radar.schemas.content import Platform, RawFeedback


def read_feedback_fixture(path: Path, platform: Platform, limit: int) -> list[RawFeedback]:
    """Read only the selected platform, simulating a platform-specific collector."""
    records: list[RawFeedback] = []
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            normalized = {key: (value if value != "" else None) for key, value in row.items()}
            if normalized.get("platform") != platform:
                continue
            if normalized.get("engagement") is not None:
                normalized["engagement"] = int(normalized["engagement"])
            records.append(RawFeedback.model_validate(normalized))
            if len(records) >= limit:
                break
    return records
