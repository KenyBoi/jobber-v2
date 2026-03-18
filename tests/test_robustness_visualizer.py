"""
tests/test_robustness_visualizer.py — Chart generation tests for T22-T34.

Validates that visualization functions return a Plotly Figure without errors.
"""

import sys
from pathlib import Path

import pytest

_project_root = Path(__file__).resolve().parent.parent
_backtester_parent = _project_root / "ai-ml"
if str(_backtester_parent) not in sys.path:
    sys.path.insert(0, str(_backtester_parent))

pytest.importorskip("plotly")

import plotly.graph_objects as go

from backtester.models import TradeRecord


# ── Fixtures ─────────────────────────────────────────────────────────

@pytest.fixture
def equity_curves():
    """Three equity curves for overlay tests."""
    base = [0]
    pnls = [10, -5, 15, -8, 12, 20, -3, 7, -10, 25]
    for p in pnls:
        base.append(base[-1] + p)
    return {"original": base, "sim_1": base[::-1], "sim_2": [v * 0.8 for v in base]}


@pytest.fixture
def confidence_bands():
    """Confidence band data."""
    n = 11
    return {
        0.05: list(range(0, n)),
        0.50: [v * 3 for v in range(0, n)],
        0.95: [v * 5 for v in range(0, n)],
    }


@pytest.fixture
def pnl_values():
    return [10, -5, 15, -8, 12, 20, -3, 7, -10, 25, 5, -2, 18, -6, 14]


@pytest.fixture
def heatmap_data():
    return [[1.2, 0.8, 1.5], [0.9, 1.1, 0.7], [1.3, 1.0, 0.6]]


@pytest.fixture
def mae_mfe_data():
    return {
        "mae": [2, 5, 3, 8, 1, 6, 4, 7, 3, 2],
        "mfe": [10, 3, 12, 2, 15, 5, 8, 4, 11, 14],
        "pnl": [10, -5, 15, -8, 12, -3, 7, -10, 20, 25],
    }


@pytest.fixture
def radar_values():
    return {
        "Monte Carlo": 85.0,
        "Noise Test": 72.0,
        "Variance": 90.0,
        "OOS": 65.0,
        "Edge Ratio": 78.0,
    }


@pytest.fixture
def correlation_matrix():
    return {
        "strategies": ["strat_a", "strat_b", "strat_c"],
        "matrix": [[1.0, 0.3, -0.1], [0.3, 1.0, 0.5], [-0.1, 0.5, 1.0]],
    }


@pytest.fixture
def tornado_bars():
    return [
        {"param": "stop_loss", "low": -0.15, "high": 0.12},
        {"param": "take_profit", "low": -0.08, "high": 0.20},
        {"param": "lookback", "low": -0.05, "high": 0.03},
    ]


@pytest.fixture
def health_timeline():
    return [
        {"date": "2025-01-01", "score": 0.85},
        {"date": "2025-01-15", "score": 0.78},
        {"date": "2025-02-01", "score": 0.72},
        {"date": "2025-02-15", "score": 0.60},
        {"date": "2025-03-01", "score": 0.55},
    ]


# ── D.1-D.5: viz_robustness.py ──────────────────────────────────────

class TestVizRobustness:
    def test_multi_line_equity_overlay(self, equity_curves):
        from backtester.viz_robustness import multi_line_equity_overlay
        fig = multi_line_equity_overlay(equity_curves)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0

    def test_confidence_band_chart(self, confidence_bands):
        from backtester.viz_robustness import confidence_band_chart
        original = list(range(11))
        fig = confidence_band_chart(original, confidence_bands)
        assert isinstance(fig, go.Figure)

    def test_distribution_histogram(self, pnl_values):
        from backtester.viz_robustness import distribution_histogram
        fig = distribution_histogram(pnl_values, title="PnL Distribution")
        assert isinstance(fig, go.Figure)

    def test_heatmap_chart(self, heatmap_data):
        from backtester.viz_robustness import heatmap_chart
        fig = heatmap_chart(
            heatmap_data,
            x_labels=["a", "b", "c"],
            y_labels=["x", "y", "z"],
        )
        assert isinstance(fig, go.Figure)

    def test_scatter_mae_mfe(self, mae_mfe_data):
        from backtester.viz_robustness import scatter_mae_mfe
        fig = scatter_mae_mfe(
            mae_mfe_data["mae"],
            mae_mfe_data["mfe"],
            mae_mfe_data["pnl"],
        )
        assert isinstance(fig, go.Figure)


# ── D.6-D.10: viz_analysis.py ───────────────────────────────────────

class TestVizAnalysis:
    def test_radar_chart(self, radar_values):
        from backtester.viz_analysis import radar_chart
        fig = radar_chart(radar_values, strategy_name="test")
        assert isinstance(fig, go.Figure)

    def test_waterfall_bar_chart(self):
        from backtester.viz_analysis import waterfall_bar_chart
        data = {"MC": 85, "Noise": 72, "Variance": 90, "OOS": 65, "Overall": 78}
        fig = waterfall_bar_chart(data)
        assert isinstance(fig, go.Figure)

    def test_metrics_table(self):
        from backtester.viz_analysis import metrics_table
        rows = [
            {"Metric": "Sharpe", "IS": "1.8", "OOS": "1.2", "Delta": "-0.6"},
            {"Metric": "PF", "IS": "2.3", "OOS": "1.5", "Delta": "-0.8"},
        ]
        fig = metrics_table(rows)
        assert isinstance(fig, go.Figure)


# ── D.11-D.14: viz_advanced.py ──────────────────────────────────────

class TestVizAdvanced:
    def test_efficient_frontier_chart(self):
        from backtester.viz_advanced import efficient_frontier_chart
        points = [
            {"risk": 0.05, "return_val": 0.08},
            {"risk": 0.10, "return_val": 0.15},
            {"risk": 0.15, "return_val": 0.20},
            {"risk": 0.20, "return_val": 0.22},
        ]
        fig = efficient_frontier_chart(points)
        assert isinstance(fig, go.Figure)

    def test_correlation_heatmap_chart(self, correlation_matrix):
        from backtester.viz_advanced import correlation_heatmap_chart
        fig = correlation_heatmap_chart(
            correlation_matrix["matrix"],
            correlation_matrix["strategies"],
        )
        assert isinstance(fig, go.Figure)

    def test_sensitivity_tornado_chart(self, tornado_bars):
        from backtester.viz_advanced import sensitivity_tornado_chart
        fig = sensitivity_tornado_chart(tornado_bars)
        assert isinstance(fig, go.Figure)

    def test_health_score_timeline_chart(self, health_timeline):
        from backtester.viz_advanced import health_score_timeline_chart
        fig = health_score_timeline_chart(health_timeline)
        assert isinstance(fig, go.Figure)
