from datetime import datetime, timezone, timedelta

from bar_models import Bar
from strategies.signals.setup01_volume_confirmation import (
    Setup01VolumeConfirmation,
    Setup01VolumeConfirmationConfig,
)


def _bar(index: int, volume: int) -> Bar:
    base_time = datetime(2026, 3, 14, 14, 30, tzinfo=timezone.utc)
    price = 100.0 + (index * 0.1)
    return Bar(
        symbol="ES",
        open=price,
        high=price + 0.5,
        low=price - 0.5,
        close=price + 0.2,
        volume=volume,
        close_time=base_time + timedelta(minutes=index),
    )


def test_setup01_volume_confirmation_marks_bounce_valid():
    checker = Setup01VolumeConfirmation(
        Setup01VolumeConfirmationConfig(
            symbol="ES",
            volume_lookback=5,
            pullback_bars=3,
            min_baseline_ratio=1.0,
            min_pullback_ratio=1.2,
        )
    )

    for index, volume in enumerate([100, 105, 110, 95, 100, 150]):
        result = checker.update(_bar(index, volume))

    assert result.is_valid is True
    assert result.reason == "volume_confirmed"
    assert result.baseline_ratio >= 1.0
    assert result.pullback_ratio >= 1.2


def test_setup01_volume_confirmation_fails_closed_with_insufficient_history():
    checker = Setup01VolumeConfirmation(
        Setup01VolumeConfirmationConfig(symbol="ES", volume_lookback=5, pullback_bars=3)
    )

    for index, volume in enumerate([100, 110, 120]):
        result = checker.update(_bar(index, volume))

    assert result.is_valid is False
    assert result.reason == "insufficient_history"


def test_setup01_volume_confirmation_rejects_weak_baseline_volume():
    checker = Setup01VolumeConfirmation(
        Setup01VolumeConfirmationConfig(
            symbol="ES",
            volume_lookback=5,
            pullback_bars=3,
            min_baseline_ratio=1.05,
            min_pullback_ratio=1.0,
        )
    )

    for index, volume in enumerate([100, 105, 110, 95, 100, 99]):
        result = checker.update(_bar(index, volume))

    assert result.is_valid is False
    assert result.reason == "below_baseline_volume_threshold"


def test_setup01_volume_confirmation_rejects_weak_bounce_vs_pullback():
    checker = Setup01VolumeConfirmation(
        Setup01VolumeConfirmationConfig(
            symbol="ES",
            volume_lookback=5,
            pullback_bars=3,
            min_baseline_ratio=0.9,
            min_pullback_ratio=1.25,
        )
    )

    for index, volume in enumerate([100, 102, 104, 105, 106, 110]):
        result = checker.update(_bar(index, volume))

    assert result.is_valid is False
    assert result.reason == "below_pullback_participation_threshold"


def test_setup01_volume_confirmation_rejects_invalid_volume_history():
    checker = Setup01VolumeConfirmation(
        Setup01VolumeConfirmationConfig(symbol="ES", volume_lookback=5, pullback_bars=3)
    )

    for index, volume in enumerate([100, 105, 0, 95, 100, 150]):
        result = checker.update(_bar(index, volume))

    assert result.is_valid is False
    assert result.reason == "invalid_baseline_volume_history"
