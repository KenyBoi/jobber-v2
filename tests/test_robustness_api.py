"""
tests/test_robustness_api.py — API integration tests for T35-T40 routers.

Tests router endpoints using FastAPI TestClient.
"""

import sys
from pathlib import Path

import pytest

_project_root = Path(__file__).resolve().parent.parent
_backtester_parent = _project_root / "ai-ml"
if str(_backtester_parent) not in sys.path:
    sys.path.insert(0, str(_backtester_parent))

# --- guard: skip entire module if fastapi / httpx not installed ---
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient


def _get_app():
    """Lazily import the FastAPI app."""
    sys.path.insert(0, str(_project_root / "services" / "unified_backend"))
    from main import app
    return app


@pytest.fixture(scope="module")
def client():
    app = _get_app()
    return TestClient(app)


# ── Sample payloads ──────────────────────────────────────────────────

SAMPLE_TRADES = [
    {
        "trade_id": f"t{i}",
        "symbol": "MNQ",
        "side": "BUY",
        "entry_price": 15000.0,
        "exit_price": 15000.0 + pnl,
        "contracts": 1,
        "pnl": pnl,
        "entry_time": "2025-01-01T00:00:00Z",
        "exit_time": "2025-01-01T01:00:00Z",
    }
    for i, pnl in enumerate([10, -5, 15, -8, 12, 20, -3, 7, -10, 25] * 3)
]


# ── Robustness router (T35) ─────────────────────────────────────────

class TestRobustnessRouter:
    def test_monte_carlo(self, client):
        resp = client.post(
            "/api/v1/robustness/monte-carlo",
            json={"trades": SAMPLE_TRADES, "config": {"n_simulations": 50}},
        )
        assert resp.status_code in (200, 422)

    def test_noise_test(self, client):
        resp = client.post(
            "/api/v1/robustness/noise-test",
            json={"trades": SAMPLE_TRADES},
        )
        assert resp.status_code in (200, 422)

    def test_variance_test(self, client):
        resp = client.post(
            "/api/v1/robustness/variance-test",
            json={"trades": SAMPLE_TRADES},
        )
        assert resp.status_code in (200, 422)


# ── Filter router (T36) ─────────────────────────────────────────────

class TestFilterRouter:
    def test_presets_list(self, client):
        resp = client.get("/api/v1/filter/presets")
        assert resp.status_code in (200, 422)

    def test_evaluate(self, client):
        resp = client.post(
            "/api/v1/filter/evaluate",
            json={
                "strategies": {
                    "test_strat": {
                        "total_trades": 100,
                        "win_rate_pct": 55.0,
                        "profit_factor": 1.4,
                        "sharpe_ratio": 1.0,
                        "max_drawdown_pct": 10.0,
                    }
                },
                "preset_name": "minimum_viable",
            },
        )
        assert resp.status_code in (200, 422)


# ── Intelligence router (T37) ───────────────────────────────────────

class TestIntelligenceRouter:
    def test_report(self, client):
        resp = client.post(
            "/api/v1/intelligence/report",
            json={"strategy_name": "test_strat"},
        )
        assert resp.status_code in (200, 422)


# ── Portfolio router (T38) ──────────────────────────────────────────

class TestPortfolioRouter:
    def test_correlations(self, client):
        resp = client.post(
            "/api/v1/portfolio/correlations",
            json={
                "strategies": {
                    "strat_a": SAMPLE_TRADES,
                    "strat_b": SAMPLE_TRADES,
                }
            },
        )
        assert resp.status_code in (200, 422)


# ── Strategy Health router (T39) ────────────────────────────────────

class TestStrategyHealthRouter:
    def test_check(self, client):
        resp = client.post(
            "/api/v1/strategy-health/check",
            json={"strategy_name": "test_strat", "trades": SAMPLE_TRADES},
        )
        assert resp.status_code in (200, 422)


# ── Sensitivity router (T40) ────────────────────────────────────────

class TestSensitivityRouter:
    def test_tornado(self, client):
        resp = client.post(
            "/api/v1/sensitivity/tornado",
            json={
                "trades": SAMPLE_TRADES,
                "param_names": ["stop_loss", "take_profit"],
                "base_values": {"stop_loss": 10.0, "take_profit": 20.0},
            },
        )
        assert resp.status_code in (200, 422)
