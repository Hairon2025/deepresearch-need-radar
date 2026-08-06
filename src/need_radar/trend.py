from __future__ import annotations


def classify_trend(current_count: int, previous_count: int, platform_count: int) -> str:
    """Conservative starter rules for small-sample trend labels."""
    if current_count < 2:
        return "insufficient"
    if platform_count < 2 and current_count < 4:
        return "noise"
    if previous_count == 0:
        return "new"
    if current_count >= max(3, previous_count * 2):
        return "rising"
    return "active"
