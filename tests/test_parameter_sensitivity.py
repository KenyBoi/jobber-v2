"""
tests/test_parameter_sensitivity.py — Tests for ParameterSensitivityAnalyzer (T21).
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
from backtester.parameter_sensitivity import ParameterSensitivityAnalyzer


def _make_trades(n=30):
    base = datetime(2025, 1, 1, tzinfo=timezone.utc)
    pnls = [10, -5, 15, -8, 12, 20, -3, 7, -10, 25] * 3
    return [
        TradeRecord(
            trade_id=f"t{i}",
            symbol="MNQ",
            side="BUY",
            entry_price=15000.0,
            exit_price=15000.0 + pnl,
            contracts=1,
            pnl=pnl,
            entry_time=(base + timedelta(days=i)).isoformat(),
            exit_time=(base + timedelta(days=i, hours=1)).isoformat(),
        )
        for i, pnl in enumerate(pnls[:n])
    ]


@pytest.fixture
def analyzer():
    return ParameterSensitivityAnalyzer()


@pytest.fixture
def trades():
    return _make_trades()


class TestParameterSensitivityAnalyzer:
    def test_tornado_plot(self, analyzer, trades):
        result = analyzer.tornado_plot(
            trades,
            param_names=["stop_loss", "take_profit"],
            base_values={"stop_loss": 10.0, "take_profit": 20.0},
            variation_pct=0.20,
            metric="sharpe_ratio",
        )
        assert result is not None

    def test_robustness_stability_score(self, analyzer, trades):
        score = analyzer.robustness_stability_score(
            trades,
            param_names=["stop_loss", "take_profit"],
            base_values={"stop_loss": 10.0, "take_profit": 20.0},
            variation_pct=0.20,
            n_samples=20,
            seed=42,
        )
        assert score is not None
        assert hasattr(score, "score") or hasattr(score, "stability_score")

    def test_parameter_surface_3d(self, analyzer, trades):
        result = analyzer.parameter_surface_3d(
            trades,
            param_x_name="stop_loss",
            param_x_values=[5.0, 10.0, 15.0],
            param_y_name="take_profit",
            param_y_values=[15.0, 20.0, 25.0],
            metric="sharpe_ratio",
        )
        assert result is not None

    def test_contour_2d(self, analyzer, trades):
        result = analyzer.contour_2d(
            trades,
            param_x_name="stop_loss",
            param_x_values=[5.0, 10.0, 15.0],
            param_y_name="take_profit",
            param_y_values=[15.0, 20.0, 25.0],
            metric="sharpe_ratio",
        )
        assert result is not None
