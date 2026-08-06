from need_radar.trend import classify_trend


def test_small_single_platform_sample_is_noise() -> None:
    assert classify_trend(current_count=3, previous_count=1, platform_count=1) == "noise"


def test_cross_platform_growth_is_rising() -> None:
    assert classify_trend(current_count=6, previous_count=2, platform_count=2) == "rising"
