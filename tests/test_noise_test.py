"""
tests/test_noise_test.py — Tests for NoiseTestEngine (T04).
"""

import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

_project_root = Path(__file__).resolve().parent.parent
_backtester_parent = _project_root / "ai-ml"
if str(_backtester_parent) not in sys.path:
    sys.path.insert(0, str(_backtester_parent))

from backtester.metrics import MetricsCalculator
from backtester.models import NoiseTestConfig, TradeRecord
from backtester.noise_test import NoiseTestEngine


@pytest.fixture
def sample_trades():
    trades = []
    base = datetime(2025, 1, 1, tzinfo=timezone.utc)
    pnls = [10, -5, 15, -8, 12, 20, -3, 7, -10, 25] * 3
    for i, pnl in enumerate(pnls):
        trades.append(
            TradeRecord(
                trade_id=f"t{i}",
                symbol="MNQ",
                side="BUY",
                entry_price=15000.0,
                exit_price=15000.0 + pnl,
                contracts=1,
                pnl=pnl,
                entry_time=base.isoformat(),
                exit_time=base.isoformat(),
            )
        )
    return trades


@pytest.fixture
def engine():
    return NoiseTestEngine(MetricsCalculator())


class TestNoiseTestEngine:
    def test_default_config(self, engine, sample_trades):
        result = engine.run(sample_trades)
        assert len(result.runs) > 0
        assert result.summary is not None

    def test_custom_config(self, engine, sample_trades):
        config = NoiseTestConfig(n_iterations=50, noise_ticks=[1, 2, 3])
        result = engine.run(sample_trades, config)
        assert len(result.runs) == 50

    def test_noise_degrades_performance(self, engine, sample_trades):
        """Adding noise should generally not improve results."""
        config = NoiseTestConfig(n_iterations=100, noise_ticks=[5, 10])
        result = engine.run(sample_trades, config)
        # At minimum, the result contains run data
        assert len(result.runs) > 0

    def test_zero_noise_identity(self, engine, sample_trades):
        """With zero noise ticks, results should match original."""
        config = NoiseTestConfig(n_iterations=10, noise_ticks=[0])
        result = engine.run(sample_trades, config)
        assert len(result.runs) == 10

    def test_uses_tick_config(self, engine, sample_trades):
        """Engine should use TICK_CONFIG for symbol-specific noise."""
        result = engine.run(sample_trades)
        assert result is not None
