"""
tests/test_portfolio_analysis.py — Tests for PortfolioAnalyzer (T19).
"""

import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pytest

_project_root = Path(__file__).resolve().parent.parent
_backtester_parent = _project_root / "ai-ml"
if str(_backtester_parent) not in sys.path:
    sys.path.insert(0, str(_backtester_parent))

from backtester.models import TradeRecord
from backtester.portfolio_analysis import PortfolioAnalyzer


def _make_trades(symbol: str, pnls: list, start_day: int = 0):
    """Helper to build trade records."""
    base = datetime(2025, 1, 1, tzinfo=timezone.utc)
    trades = []
    for i, pnl in enumerate(pnls):
        dt = base + timedelta(days=start_day + i)
        trades.append(
            TradeRecord(
                trade_id=f"{symbol}-{i}",
                symbol=symbol,
                side="BUY",
                entry_price=15000.0,
                exit_price=15000.0 + pnl,
                contracts=1,
                pnl=pnl,
                entry_time=dt.isoformat(),
                exit_time=(dt + timedelta(hours=1)).isoformat(),
            )
        )
    return trades


@pytest.fixture
def two_strategy_trades():
    return {
        "strat_a": _make_trades("MNQ", [10, -5, 15, -8, 12, 20, -3, 7] * 3),
        "strat_b": _make_trades("MES", [-5, 10, -3, 15, -2, 8, 20, -10] * 3),
    }


@pytest.fixture
def analyzer():
    return PortfolioAnalyzer()


class TestPortfolioAnalyzer:
    def test_efficient_frontier(self, analyzer, two_strategy_trades):
        result = analyzer.efficient_frontier(two_strategy_trades, n_portfolios=200)
        assert result is not None
        assert len(result.points) > 0

    def test_optimize_sharpe(self, analyzer, two_strategy_trades):
        weights = analyzer.optimize_sharpe(two_strategy_trades)
        assert isinstance(weights, dict)
        assert len(weights) == 2
        total = sum(weights.values())
        assert abs(total - 1.0) < 0.01

    def test_correlation_matrix(self, analyzer, two_strategy_trades):
        result = analyzer.correlation_matrix(two_strategy_trades)
        assert result is not None
        assert len(result.strategies) == 2

    def test_diversification_score(self, analyzer, two_strategy_trades):
        weights = {"strat_a": 0.5, "strat_b": 0.5}
        score = analyzer.diversification_score(two_strategy_trades, weights)
        assert isinstance(score, float)
        assert score >= 0.0

    def test_risk_of_ruin(self, analyzer, two_strategy_trades):
        trades = two_strategy_trades["strat_a"]
        prob = analyzer.risk_of_ruin(trades, ruin_threshold=0.50, n_simulations=200)
        assert 0.0 <= prob <= 1.0

    def test_full_analysis(self, analyzer, two_strategy_trades):
        result = analyzer.full_analysis(two_strategy_trades, n_frontier_portfolios=100)
        assert result is not None
