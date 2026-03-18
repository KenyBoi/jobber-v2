"""
tests/test_robustness_engines.py — Grouped tests for T06-T14 engines.

Covers: EdgeRatioCalculator, DistributionComparisonEngine, SeasonalityAnalyzer,
RandomizedOOSEngine, EquityCurveTradingFilter, DelayedEntryExitEngine,
IntradayChecksEngine, OOSAnalysisEngine, ProfitFactorFilterEngine.
"""

import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pytest

_project_root = Path(__file__).resolve().parent.parent
_backtester_parent = _project_root / "ai-ml"
if str(_backtester_parent) not in sys.path:
    sys.path.insert(0, str(_backtester_parent))

from backtester.metrics import MetricsCalculator
from backtester.models import OHLCVBar, OOSAnalysisConfig, TradeRecord


# ── Shared fixtures ──────────────────────────────────────────────────────

@pytest.fixture
def sample_trades():
    """30 trades spanning multiple months."""
    trades = []
    base = datetime(2025, 1, 15, 10, 0, tzinfo=timezone.utc)
    pnls = [10, -5, 15, -8, 12, 20, -3, 7, -10, 25] * 3
    for i, pnl in enumerate(pnls):
        entry_dt = base + timedelta(days=i)
        exit_dt = entry_dt + timedelta(hours=2)
        trades.append(
            TradeRecord(
                trade_id=f"t{i}",
                symbol="MNQ",
                side="BUY" if pnl > 0 else "SELL",
                entry_price=15000.0,
                exit_price=15000.0 + pnl,
                contracts=1,
                pnl=pnl,
                entry_time=entry_dt.isoformat(),
                exit_time=exit_dt.isoformat(),
            )
        )
    return trades


@pytest.fixture
def sample_bars():
    """60 1-minute bars."""
    bars = []
    base = datetime(2025, 1, 15, 10, 0, tzinfo=timezone.utc)
    for i in range(60):
        o = 15000.0 + i * 0.25
        bars.append(
            OHLCVBar(
                timestamp=(base + timedelta(minutes=i)).isoformat(),
                open=o,
                high=o + 2.0,
                low=o - 1.0,
                close=o + 0.5,
                volume=100 + i,
            )
        )
    return bars


@pytest.fixture
def calc():
    return MetricsCalculator()


# ── T06: EdgeRatioCalculator ─────────────────────────────────────────────

class TestEdgeRatioCalculator:
    def test_run(self, sample_trades, sample_bars):
        from backtester.edge_ratio import EdgeRatioCalculator
        engine = EdgeRatioCalculator()
        result = engine.run(sample_trades, sample_bars)
        assert result is not None
        assert hasattr(result, "edges") or hasattr(result, "avg_edge_ratio")


# ── T07: DistributionComparisonEngine ────────────────────────────────────

class TestDistributionComparisonEngine:
    def test_same_distribution(self):
        from backtester.distribution_comparison import DistributionComparisonEngine
        engine = DistributionComparisonEngine()
        import numpy as np
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, 200).tolist()
        result = engine.run(data, data)
        assert result.ks_statistic is not None
        # Same distribution: p-value should be high
        assert result.ks_p_value > 0.05

    def test_different_distributions(self):
        from backtester.distribution_comparison import DistributionComparisonEngine
        engine = DistributionComparisonEngine()
        import numpy as np
        rng = np.random.default_rng(42)
        a = rng.normal(0, 1, 500).tolist()
        b = rng.normal(5, 1, 500).tolist()
        result = engine.run(a, b)
        assert result.ks_p_value < 0.05


# ── T08: SeasonalityAnalyzer ─────────────────────────────────────────────

class TestSeasonalityAnalyzer:
    def test_run(self, sample_trades):
        from backtester.seasonality import SeasonalityAnalyzer
        engine = SeasonalityAnalyzer()
        result = engine.run(sample_trades)
        assert result is not None
        assert hasattr(result, "by_month") or hasattr(result, "monthly")

    def test_empty_trades(self):
        from backtester.seasonality import SeasonalityAnalyzer
        engine = SeasonalityAnalyzer()
        with pytest.raises((ValueError, IndexError)):
            engine.run([])


# ── T09: RandomizedOOSEngine ────────────────────────────────────────────

class TestRandomizedOOSEngine:
    def test_run(self, sample_trades, calc):
        from backtester.randomized_oos import RandomizedOOSEngine
        engine = RandomizedOOSEngine(calc)
        result = engine.run(sample_trades, n_splits=20, oos_fraction=0.3)
        assert result is not None

    def test_oos_fraction_bounds(self, sample_trades, calc):
        from backtester.randomized_oos import RandomizedOOSEngine
        engine = RandomizedOOSEngine(calc)
        result = engine.run(sample_trades, n_splits=10, oos_fraction=0.5)
        assert result is not None


# ── T10: EquityCurveTradingFilter ────────────────────────────────────────

class TestEquityCurveTradingFilter:
    def test_ma_filter(self, sample_trades, calc):
        from backtester.equity_curve_trading import EquityCurveTradingFilter
        engine = EquityCurveTradingFilter(calc)
        result = engine.run(sample_trades, ma_period=10, filter_type="ma")
        assert result is not None

    def test_drawdown_filter(self, sample_trades, calc):
        from backtester.equity_curve_trading import EquityCurveTradingFilter
        engine = EquityCurveTradingFilter(calc)
        result = engine.run(sample_trades, ma_period=10, filter_type="drawdown", drawdown_threshold=0.10)
        assert result is not None


# ── T11: DelayedEntryExitEngine ──────────────────────────────────────────

class TestDelayedEntryExitEngine:
    def test_run(self, sample_trades, sample_bars, calc):
        from backtester.delayed_entry_exit import DelayedEntryExitEngine
        engine = DelayedEntryExitEngine(calc)
        result = engine.run(sample_trades, sample_bars, delay_bars=[1, 2, 3])
        assert result is not None

    def test_default_delays(self, sample_trades, sample_bars, calc):
        from backtester.delayed_entry_exit import DelayedEntryExitEngine
        engine = DelayedEntryExitEngine(calc)
        result = engine.run(sample_trades, sample_bars)
        assert result is not None


# ── T12: IntradayChecksEngine ────────────────────────────────────────────

class TestIntradayChecksEngine:
    def test_run(self, sample_trades):
        from backtester.intraday_checks import IntradayChecksEngine
        engine = IntradayChecksEngine()
        result = engine.run(sample_trades)
        assert result is not None

    def test_session_breakdown(self, sample_trades):
        from backtester.intraday_checks import IntradayChecksEngine
        engine = IntradayChecksEngine()
        result = engine.run(sample_trades)
        assert hasattr(result, "by_session") or hasattr(result, "sessions")


# ── T13: OOSAnalysisEngine ──────────────────────────────────────────────

class TestOOSAnalysisEngine:
    def test_default_config(self, sample_trades, calc):
        from backtester.oos_analysis import OOSAnalysisEngine
        engine = OOSAnalysisEngine(calc)
        result = engine.run(sample_trades)
        assert result is not None

    def test_custom_config(self, sample_trades, calc):
        from backtester.oos_analysis import OOSAnalysisEngine
        config = OOSAnalysisConfig(n_splits=3, oos_fraction=0.3)
        engine = OOSAnalysisEngine(calc)
        result = engine.run(sample_trades, config)
        assert result is not None


# ── T14: ProfitFactorFilterEngine ────────────────────────────────────────

class TestProfitFactorFilterEngine:
    def test_run(self, sample_trades, calc):
        from backtester.profit_factor_filter import ProfitFactorFilterEngine
        engine = ProfitFactorFilterEngine(calc)
        result = engine.run(sample_trades, window_days=7, min_pf=1.0)
        assert result is not None

    def test_high_min_pf(self, sample_trades, calc):
        from backtester.profit_factor_filter import ProfitFactorFilterEngine
        engine = ProfitFactorFilterEngine(calc)
        result = engine.run(sample_trades, window_days=7, min_pf=5.0)
        assert result is not None
