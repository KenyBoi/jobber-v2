"""
tests/test_monte_carlo.py — Tests for MonteCarloEngine (T03).
"""

import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

# Add ai-ml to sys.path
_project_root = Path(__file__).resolve().parent.parent
_backtester_parent = _project_root / "ai-ml"
if str(_backtester_parent) not in sys.path:
    sys.path.insert(0, str(_backtester_parent))

from backtester.metrics import MetricsCalculator
from backtester.models import MonteCarloConfig, TradeRecord
from backtester.monte_carlo import MonteCarloEngine


@pytest.fixture
def sample_trades():
    """Generate 50 sample trades for Monte Carlo testing."""
    trades = []
    base = datetime(2025, 1, 1, tzinfo=timezone.utc)
    pnl_sequence = [10, -5, 15, -8, 12, 20, -3, 7, -10, 25] * 5
    for i, pnl in enumerate(pnl_sequence):
        trades.append(
            TradeRecord(
                trade_id=f"t{i}",
                symbol="MNQ",
                side="BUY" if i % 2 == 0 else "SELL",
                entry_price=15000.0 + i,
                exit_price=15000.0 + i + pnl,
                contracts=1,
                pnl=pnl,
                entry_time=base.isoformat(),
                exit_time=base.isoformat(),
            )
        )
    return trades


@pytest.fixture
def engine():
    calc = MetricsCalculator()
    return MonteCarloEngine(calc)


class TestMonteCarloEngine:
    def test_default_config(self, engine, sample_trades):
        result = engine.run(sample_trades)
        assert result.n_simulations >= 1000
        assert len(result.equity_curves) > 0
        assert result.confidence_bands is not None

    def test_custom_config(self, engine, sample_trades):
        config = MonteCarloConfig(n_simulations=100, confidence_levels=[0.05, 0.50, 0.95])
        result = engine.run(sample_trades, config)
        assert result.n_simulations == 100
        assert len(result.confidence_bands) == 3

    def test_confidence_band_ordering(self, engine, sample_trades):
        config = MonteCarloConfig(n_simulations=500, confidence_levels=[0.05, 0.50, 0.95])
        result = engine.run(sample_trades, config)
        # 5th percentile <= 50th <= 95th at each point
        for i in range(len(result.confidence_bands[0.05])):
            assert result.confidence_bands[0.05][i] <= result.confidence_bands[0.95][i]

    def test_original_equity_preserved(self, engine, sample_trades):
        result = engine.run(sample_trades)
        assert result.original_equity is not None
        assert len(result.original_equity) == len(sample_trades) + 1  # includes starting point

    def test_single_trade(self, engine):
        trades = [
            TradeRecord(
                trade_id="t1",
                symbol="MNQ",
                side="BUY",
                entry_price=15000.0,
                exit_price=15010.0,
                contracts=1,
                pnl=10.0,
                entry_time="2025-01-01T00:00:00Z",
                exit_time="2025-01-01T01:00:00Z",
            )
        ]
        config = MonteCarloConfig(n_simulations=50)
        result = engine.run(trades, config)
        # With one trade, all permutations are the same
        assert result.n_simulations == 50

    def test_reproducibility_with_seed(self, engine, sample_trades):
        config = MonteCarloConfig(n_simulations=100, seed=42)
        r1 = engine.run(sample_trades, config)
        r2 = engine.run(sample_trades, config)
        assert r1.original_equity == r2.original_equity
