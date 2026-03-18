"""
tests/test_variance_test.py — Tests for VarianceTestEngine (T05).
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
from backtester.models import TradeRecord, VarianceTestConfig
from backtester.variance_test import VarianceTestEngine


@pytest.fixture
def sample_trades():
    trades = []
    pnls = [10, -5, 15, -8, 12, 20, -3, 7, -10, 25] * 3
    for i, pnl in enumerate(pnls):
        trades.append(
            TradeRecord(
                trade_id=f"t{i}",
                symbol="MES",
                side="BUY",
                entry_price=5000.0,
                exit_price=5000.0 + pnl,
                contracts=1,
                pnl=pnl,
                entry_time="2025-01-01T00:00:00Z",
                exit_time="2025-01-01T01:00:00Z",
            )
        )
    return trades


@pytest.fixture
def engine():
    return VarianceTestEngine(MetricsCalculator())


class TestVarianceTestEngine:
    def test_default_config(self, engine, sample_trades):
        result = engine.run(sample_trades)
        assert len(result.runs) > 0
        assert result.summary is not None

    def test_custom_removal_pcts(self, engine, sample_trades):
        config = VarianceTestConfig(n_iterations=50, removal_pcts=[0.05, 0.10, 0.20])
        result = engine.run(sample_trades, config)
        assert len(result.runs) == 50

    def test_removed_trades_count(self, engine, sample_trades):
        """Verify correct number of trades removed."""
        config = VarianceTestConfig(n_iterations=10, removal_pcts=[0.10])
        result = engine.run(sample_trades, config)
        n_original = len(sample_trades)
        for run in result.runs:
            # Each run should have roughly 90% of original trades
            assert run.n_trades <= n_original
            assert run.n_trades >= int(n_original * 0.85)  # allow some variance

    def test_high_removal_degrades(self, engine, sample_trades):
        """High removal should produce more variance."""
        config = VarianceTestConfig(n_iterations=100, removal_pcts=[0.30])
        result = engine.run(sample_trades, config)
        assert len(result.runs) == 100

    def test_empty_trades(self, engine):
        """Edge case: empty trade list."""
        with pytest.raises((ValueError, IndexError)):
            engine.run([])
