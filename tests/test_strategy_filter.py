"""
tests/test_strategy_filter.py — Tests for StrategyFilterEngine (T15).
"""

import sys
from pathlib import Path

import pytest

_project_root = Path(__file__).resolve().parent.parent
_backtester_parent = _project_root / "ai-ml"
if str(_backtester_parent) not in sys.path:
    sys.path.insert(0, str(_backtester_parent))

from backtester.models import FilterCondition, PerformanceMetrics
from backtester.strategy_filter import StrategyFilterEngine


@pytest.fixture
def engine():
    return StrategyFilterEngine()


@pytest.fixture
def sample_strategies():
    """Three strategies with different quality levels."""
    return {
        "strong_strat": PerformanceMetrics(
            total_trades=200,
            winning_trades=130,
            losing_trades=70,
            win_rate_pct=65.0,
            avg_win=25.0,
            avg_loss=-15.0,
            profit_factor=2.38,
            sharpe_ratio=1.8,
            max_drawdown_value=-5000.0,
            max_drawdown_pct=5.0,
            net_pnl=2250.0,
            gross_profit=3250.0,
            gross_loss=-1050.0,
            avg_trade_pnl=11.25,
            max_consecutive_wins=8,
            max_consecutive_losses=3,
        ),
        "weak_strat": PerformanceMetrics(
            total_trades=50,
            winning_trades=23,
            losing_trades=27,
            win_rate_pct=46.0,
            avg_win=12.0,
            avg_loss=-11.0,
            profit_factor=0.93,
            sharpe_ratio=0.2,
            max_drawdown_value=-8000.0,
            max_drawdown_pct=15.0,
            net_pnl=-21.0,
            gross_profit=276.0,
            gross_loss=-297.0,
            avg_trade_pnl=-0.42,
            max_consecutive_wins=3,
            max_consecutive_losses=6,
        ),
        "mediocre_strat": PerformanceMetrics(
            total_trades=100,
            winning_trades=55,
            losing_trades=45,
            win_rate_pct=55.0,
            avg_win=18.0,
            avg_loss=-16.0,
            profit_factor=1.37,
            sharpe_ratio=0.8,
            max_drawdown_value=-6000.0,
            max_drawdown_pct=10.0,
            net_pnl=270.0,
            gross_profit=990.0,
            gross_loss=-720.0,
            avg_trade_pnl=2.70,
            max_consecutive_wins=5,
            max_consecutive_losses=4,
        ),
    }


class TestStrategyFilterEngine:
    def test_presets_exist(self, engine):
        assert "minimum_viable" in engine.presets
        assert "robust" in engine.presets
        assert "production_ready" in engine.presets

    def test_minimum_viable_filter(self, engine, sample_strategies):
        result = engine.filter(sample_strategies, preset_name="minimum_viable")
        assert result is not None
        # Strong strat should pass, weak probably not
        passed_names = [e.strategy_name for e in result.results if e.passed]
        assert "strong_strat" in passed_names

    def test_production_ready_strict(self, engine, sample_strategies):
        result = engine.filter(sample_strategies, preset_name="production_ready")
        passed_names = [e.strategy_name for e in result.results if e.passed]
        # Only strong should pass production-ready
        assert "weak_strat" not in passed_names

    def test_custom_conditions(self, engine, sample_strategies):
        conditions = [
            FilterCondition(metric="sharpe_ratio", operator=">=", value=1.0),
            FilterCondition(metric="total_trades", operator=">=", value=100),
        ]
        result = engine.filter(sample_strategies, conditions=conditions)
        passed_names = [e.strategy_name for e in result.results if e.passed]
        assert "strong_strat" in passed_names
        assert "weak_strat" not in passed_names

    def test_empty_strategies(self, engine):
        result = engine.filter({}, preset_name="minimum_viable")
        assert len(result.results) == 0
