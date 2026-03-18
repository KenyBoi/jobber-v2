from pathlib import Path
import sys

import pytest


project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from tools.stream_indicator_positions import normalize_snapshot


def _make_bars(count: int = 35) -> list[list[float]]:
    bars: list[list[float]] = []
    base_ts = 1_700_000_000_000
    for index in range(count):
        bars.append(
            [
                base_ts + (index * 60_000),
                100.0 + index,
                101.0 + index,
                99.0 + index,
                100.5 + index,
                1_000.0 + index,
            ]
        )
    return bars


def test_normalize_snapshot_requires_indicator_payload() -> None:
    with pytest.raises(ValueError, match="missing required indicator payload"):
        normalize_snapshot(
            {
                "symbol": "MNQ",
                "timestamp": "2026-03-10T12:00:00Z",
                "market_features": {"atr_norm": 0.01},
            }
        )


def test_normalize_snapshot_fails_closed_when_indicator_setup_missing_bars() -> None:
    with pytest.raises(ValueError, match="missing required bar_history"):
        normalize_snapshot(
            {
                "symbol": "MNQ",
                "timestamp": "2026-03-10T12:00:00Z",
                "indicator_positions": {"ema_cross": "LONG"},
            },
            compute_indicator_features=True,
        )


def test_normalize_snapshot_fails_closed_when_indicator_setup_has_short_bars() -> None:
    with pytest.raises(ValueError, match="requires at least 35 OHLCV bars; got 5"):
        normalize_snapshot(
            {
                "symbol": "MNQ",
                "timestamp": "2026-03-10T12:00:00Z",
                "indicator_positions": {"ema_cross": "LONG"},
                "bar_history": _make_bars(5),
            },
            compute_indicator_features=True,
        )


def test_normalize_snapshot_fails_closed_when_volume_input_missing() -> None:
    bars = _make_bars(35)
    bars[7][5] = None

    with pytest.raises(ValueError, match="missing required volume input"):
        normalize_snapshot(
            {
                "symbol": "MNQ",
                "timestamp": "2026-03-10T12:00:00Z",
                "indicator_positions": {"ema_cross": "LONG"},
                "bar_history": bars,
            },
            compute_indicator_features=True,
        )


def test_normalize_snapshot_computes_indicator_features_when_contract_satisfied() -> None:
    record = normalize_snapshot(
        {
            "symbol": "MNQ",
            "timestamp": "2026-03-10T12:00:00Z",
            "indicator_positions": {"ema_cross": "LONG"},
            "bar_history": _make_bars(40),
        },
        compute_indicator_features=True,
    )

    assert record["indicator_positions"] == {"ema_cross": "LONG"}
    assert "rsi_at_entry" in record["derived_signals"]
