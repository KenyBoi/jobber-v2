"""
tests/test_strategy_analysis_router.py -- Integration tests for the
strategy_analysis FastAPI router.

Tests exercise all seven endpoints plus the two backward-compat 301 redirects
using FastAPI TestClient with fully mocked BacktesterService, StrategyAdapter,
and PlotlyVisualizer.  No real engine calls are made.

Test classes:
  1. TestBacktestEndpoint  -- POST /api/v1/backtest
  2. TestOptimizeEndpoint  -- POST /api/v1/optimize
  3. TestChartsEndpoint    -- GET  /api/v1/charts/{chart_id}
  4. TestStatusEndpoint    -- GET  /api/v1/backtest/{job_id}/status
  5. TestErrorResponses    -- Cross-cutting: error payload schema validation

Requirements covered: 7.1-7.9, 12.1, 12.3, NFR-3.1, NFR-4.2
"""

from __future__ import annotations

import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, PropertyMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai-ml.backtester.data_providers import OHLCVDataUnavailableError
from ai-ml.backtester.models import (
    BacktestMode,
    BacktestResult,
    ErrorResponse,
    JobStatus,
    OptimizationMethod,
    OptimizationRequest,
    OptimizationResult,
    OptimizationTarget,
    ParameterRange,
    PerformanceMetrics,
    StrategyInfo,
    SupportedSymbol,
)
from ai-ml.backtester.strategy_adapter import StrategyLoadError, StrategyNotFoundError

# Import strategy_analysis directly from its file path to avoid triggering
# the routers/__init__.py package init, which also imports health.py and
# matlab.py -- those have dependencies that may not be available in the
# test environment.
import importlib.util
import sys

_SA_PATH = str(
    Path(__file__).resolve().parent.parent
    / "services"
    / "unified_backend"
    / "routers"
    / "strategy_analysis.py"
)
_spec = importlib.util.spec_from_file_location(
    "services.unified_backend.routers.strategy_analysis",
    _SA_PATH,
)
strategy_analysis = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = strategy_analysis
_spec.loader.exec_module(strategy_analysis)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _reset_router_dependencies():
    """Reset module-level dependencies before and after each test.

    Ensures test isolation -- no state leaks between tests via the
    module-global _service, _adapter, _visualizer references.
    """
    # Save originals
    orig_service = strategy_analysis._service
    orig_adapter = strategy_analysis._adapter
    orig_visualizer = strategy_analysis._visualizer

    yield

    # Restore originals after test
    strategy_analysis._service = orig_service
    strategy_analysis._adapter = orig_adapter
    strategy_analysis._visualizer = orig_visualizer


@pytest.fixture()
def mock_service() -> MagicMock:
    """Create a MagicMock BacktesterService."""
    return MagicMock()


@pytest.fixture()
def mock_adapter() -> MagicMock:
    """Create a MagicMock StrategyAdapter."""
    return MagicMock()


@pytest.fixture()
def mock_visualizer() -> MagicMock:
    """Create a MagicMock PlotlyVisualizer."""
    return MagicMock()


@pytest.fixture()
def client(
    mock_service: MagicMock,
    mock_adapter: MagicMock,
    mock_visualizer: MagicMock,
) -> TestClient:
    """Build a FastAPI app with the strategy_analysis router and mocked deps.

    Configures the router module-level dependencies via configure(),
    then creates and returns a TestClient.
    """
    app = FastAPI()
    app.include_router(strategy_analysis.router, prefix="/api/v1")
    strategy_analysis.configure(mock_service, mock_adapter, mock_visualizer)
    return TestClient(app)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Regex pattern used to detect leaked internal file paths in error messages.
# Matches common Windows (C:\...) and Unix (/home/..., /opt/...) paths.
_INTERNAL_PATH_RE = re.compile(
    r"(?:[A-Za-z]:\\|/(?:home|opt|usr|tmp|var|etc|Users|mnt))[^\s:\"']*"
)

# Keywords that should never appear in user-facing error messages.
_SECRET_KEYWORDS = (
    "api_key", "api_secret", "token", "password", "credential",
    "secret", "auth", "bearer",
)


def _make_job_status(
    job_id: str = "abc123",
    status: str = "queued",
    progress_pct: float = 0.0,
    result: Any = None,
    error_message: str | None = None,
) -> JobStatus:
    """Build a JobStatus with sensible defaults."""
    now = datetime.now(timezone.utc)
    return JobStatus(
        job_id=job_id,
        status=status,
        progress_pct=progress_pct,
        result=result,
        error_message=error_message,
        created_at=now,
        started_at=now if status != "queued" else None,
        completed_at=now if status in ("completed", "failed") else None,
    )


def _valid_backtest_payload() -> dict[str, Any]:
    """Return a valid JSON payload for POST /api/v1/backtest."""
    return {
        "strategy_name": "TestStrategy",
        "symbol": "MES",
        "start_date": str(date.today().replace(day=1)),
        "end_date": str(date.today()),
        "mode": "replay",
    }


def _valid_optimization_payload() -> dict[str, Any]:
    """Return a valid JSON payload for POST /api/v1/optimize."""
    return {
        "strategy_name": "TestStrategy",
        "symbol": "MES",
        "start_date": str(date.today().replace(day=1)),
        "end_date": str(date.today()),
        "mode": "simulation",
        "method": "bayesian",
        "parameter_ranges": [
            {
                "name": "tp_ticks",
                "min_val": 4.0,
                "max_val": 12.0,
                "step": 2.0,
                "param_type": "int",
            },
        ],
        "optimization_target": "sharpe",
        "max_trials": 50,
    }


def _assert_error_response_schema(detail: dict[str, Any]) -> None:
    """Verify that an error response body conforms to the ErrorResponse schema.

    Checks:
    - Required fields: error_type (str), error_message (str)
    - Optional fields: strategy_name, symbol, request_params
    - No internal paths or secrets in error_message
    """
    assert "error_type" in detail, "Missing 'error_type' in error response"
    assert "error_message" in detail, "Missing 'error_message' in error response"
    assert isinstance(detail["error_type"], str)
    assert isinstance(detail["error_message"], str)

    # Verify no internal paths leaked
    msg = detail["error_message"]
    assert not _INTERNAL_PATH_RE.search(msg), (
        f"Internal file path leaked in error_message: {msg}"
    )

    # Verify no secrets leaked
    lower_msg = msg.lower()
    for keyword in _SECRET_KEYWORDS:
        assert keyword not in lower_msg, (
            f"Secret keyword '{keyword}' found in error_message: {msg}"
        )


# ===========================================================================
# TestBacktestEndpoint
# ===========================================================================


class TestBacktestEndpoint:
    """Tests for POST /api/v1/backtest."""

    def test_valid_replay_request_returns_200(
        self,
        client: TestClient,
        mock_service: MagicMock,
    ) -> None:
        """POST valid BacktestRequest returns 200 with job_id and status."""
        job_id = "job-replay-001"
        mock_service.submit_backtest.return_value = job_id
        mock_service.get_job_status.return_value = _make_job_status(
            job_id=job_id, status="queued",
        )

        response = client.post("/api/v1/backtest", json=_valid_backtest_payload())

        assert response.status_code == 200
        data = response.json()
        assert data["job_id"] == job_id
        assert data["status"] == "queued"
        mock_service.submit_backtest.assert_called_once()

    def test_invalid_symbol_returns_422(
        self,
        client: TestClient,
    ) -> None:
        """POST with invalid symbol returns 422 (Pydantic validation error).

        Pydantic rejects the request before it reaches the endpoint handler,
        so FastAPI returns 422 Unprocessable Entity.
        """
        payload = _valid_backtest_payload()
        payload["symbol"] = "INVALID_SYMBOL"

        response = client.post("/api/v1/backtest", json=payload)

        # Pydantic validation triggers 422 from FastAPI
        assert response.status_code == 422

    def test_unknown_strategy_returns_404(
        self,
        client: TestClient,
        mock_service: MagicMock,
    ) -> None:
        """Service raising StrategyNotFoundError maps to HTTP 404."""
        mock_service.submit_backtest.side_effect = StrategyNotFoundError(
            "Strategy 'NonExistent' not found in the strategy registry."
        )

        response = client.post("/api/v1/backtest", json=_valid_backtest_payload())

        assert response.status_code == 404
        detail = response.json()["detail"]
        _assert_error_response_schema(detail)
        assert detail["error_type"] == "StrategyNotFoundError"

    def test_date_range_too_large_returns_422(
        self,
        client: TestClient,
    ) -> None:
        """start_date > 5 years ago is rejected by Pydantic validator (422).

        The BacktestRequest.max_lookback validator raises ValueError at the
        Pydantic level, which FastAPI converts to HTTP 422.
        """
        payload = _valid_backtest_payload()
        # 6 years ago exceeds the 5-year max lookback
        payload["start_date"] = str(date(2018, 1, 1))
        payload["end_date"] = str(date.today())

        response = client.post("/api/v1/backtest", json=payload)

        assert response.status_code == 422

    def test_matlab_redirect_returns_301(
        self,
        client: TestClient,
    ) -> None:
        """POST to /api/v1/matlab/backtest returns 301 redirect.

        The deprecated MATLAB endpoint sends a permanent redirect to the
        new /api/v1/backtest path.
        """
        response = client.post(
            "/api/v1/matlab/backtest",
            json={},
            follow_redirects=False,
        )

        assert response.status_code == 301
        assert "/api/v1/backtest" in response.headers.get("location", "")

    def test_ohlcv_data_unavailable_returns_404(
        self,
        client: TestClient,
        mock_service: MagicMock,
    ) -> None:
        """Service raising OHLCVDataUnavailableError maps to HTTP 404."""
        mock_service.submit_backtest.side_effect = OHLCVDataUnavailableError(
            "No OHLCV data available for MES between 2026-01-01 and 2026-01-31."
        )

        response = client.post("/api/v1/backtest", json=_valid_backtest_payload())

        assert response.status_code == 404
        detail = response.json()["detail"]
        _assert_error_response_schema(detail)
        assert detail["error_type"] == "OHLCVDataUnavailableError"

    def test_strategy_load_error_returns_500(
        self,
        client: TestClient,
        mock_service: MagicMock,
    ) -> None:
        """Service raising StrategyLoadError maps to HTTP 500."""
        mock_service.submit_backtest.side_effect = StrategyLoadError(
            "Strategy module failed to load."
        )

        response = client.post("/api/v1/backtest", json=_valid_backtest_payload())

        assert response.status_code == 500
        detail = response.json()["detail"]
        _assert_error_response_schema(detail)
        assert detail["error_type"] == "StrategyLoadError"

    def test_queue_full_returns_503(
        self,
        client: TestClient,
        mock_service: MagicMock,
    ) -> None:
        """ValueError with 'queue is full' message maps to HTTP 503."""
        mock_service.submit_backtest.side_effect = ValueError(
            "Job queue is full (10 pending jobs). Please wait."
        )

        response = client.post("/api/v1/backtest", json=_valid_backtest_payload())

        assert response.status_code == 503


# ===========================================================================
# TestOptimizeEndpoint
# ===========================================================================


class TestOptimizeEndpoint:
    """Tests for POST /api/v1/optimize."""

    def test_grid_over_limit_returns_422(
        self,
        client: TestClient,
    ) -> None:
        """Grid search with >10,000 combinations returns 422.

        The OptimizationRequest.validate_grid_size model_validator rejects
        excessive grid sizes at the Pydantic level (FastAPI returns 422).
        """
        payload = {
            "strategy_name": "TestStrategy",
            "symbol": "MES",
            "start_date": str(date.today().replace(day=1)),
            "end_date": str(date.today()),
            "mode": "simulation",
            "method": "grid",
            "parameter_ranges": [
                # 101 * 101 = 10201 > 10000
                {"name": "tp_ticks", "min_val": 1.0, "max_val": 101.0, "step": 1.0, "param_type": "int"},
                {"name": "sl_ticks", "min_val": 1.0, "max_val": 101.0, "step": 1.0, "param_type": "int"},
            ],
            "optimization_target": "sharpe",
        }

        response = client.post("/api/v1/optimize", json=payload)

        assert response.status_code == 422

    def test_valid_bayesian_request_returns_200(
        self,
        client: TestClient,
        mock_service: MagicMock,
    ) -> None:
        """POST valid Bayesian OptimizationRequest returns 200 with job_id."""
        job_id = "job-opt-001"
        mock_service.submit_optimization.return_value = job_id
        mock_service.get_job_status.return_value = _make_job_status(
            job_id=job_id, status="queued",
        )

        response = client.post("/api/v1/optimize", json=_valid_optimization_payload())

        assert response.status_code == 200
        data = response.json()
        assert data["job_id"] == job_id
        assert data["status"] == "queued"
        mock_service.submit_optimization.assert_called_once()

    def test_unknown_strategy_returns_404(
        self,
        client: TestClient,
        mock_service: MagicMock,
    ) -> None:
        """Service raising StrategyNotFoundError maps to HTTP 404 for optimize."""
        mock_service.submit_optimization.side_effect = StrategyNotFoundError(
            "Strategy 'NonExistent' not found."
        )

        response = client.post("/api/v1/optimize", json=_valid_optimization_payload())

        assert response.status_code == 404
        detail = response.json()["detail"]
        _assert_error_response_schema(detail)
        assert detail["error_type"] == "StrategyNotFoundError"

    def test_matlab_optimize_redirect_returns_301(
        self,
        client: TestClient,
    ) -> None:
        """POST to /api/v1/matlab/optimize returns 301 redirect."""
        response = client.post(
            "/api/v1/matlab/optimize",
            json={},
            follow_redirects=False,
        )

        assert response.status_code == 301
        assert "/api/v1/optimize" in response.headers.get("location", "")


# ===========================================================================
# TestChartsEndpoint
# ===========================================================================


class TestChartsEndpoint:
    """Tests for GET /api/v1/charts/{chart_id}."""

    def test_get_chart_json_accept_header(
        self,
        client: TestClient,
        mock_visualizer: MagicMock,
    ) -> None:
        """Accept: application/json returns JSON chart file."""
        chart_id = "chart-abc-123"

        # Mock: PNG does not exist, JSON does exist
        mock_png_path = MagicMock()
        mock_png_path.exists.return_value = False

        mock_json_path = MagicMock()
        mock_json_path.exists.return_value = True
        mock_json_path.__str__ = lambda self: "/tmp/charts/chart-abc-123.json"

        def _get_chart_path(cid: str, format: str = "json") -> MagicMock:
            if format == "png":
                return mock_png_path
            return mock_json_path

        mock_visualizer.get_chart_path.side_effect = _get_chart_path

        # Patch FileResponse to avoid actual file reads -- verify the
        # endpoint selects the JSON path when Accept is application/json.
        with patch.object(
            strategy_analysis, "FileResponse"
        ) as mock_file_response:
            mock_file_response.return_value = MagicMock(
                status_code=200,
                headers={"content-type": "application/json"},
                body=b'{"data": []}',
            )
            response = client.get(
                f"/api/v1/charts/{chart_id}",
                headers={"accept": "application/json"},
            )

        # FileResponse should have been called with the JSON path
        mock_file_response.assert_called_once()
        call_kwargs = mock_file_response.call_args
        assert call_kwargs.kwargs.get("media_type") == "application/json"

    def test_get_chart_png_accept_header(
        self,
        client: TestClient,
        mock_visualizer: MagicMock,
    ) -> None:
        """Accept: image/png returns PNG chart file when available."""
        chart_id = "chart-png-456"

        # Mock: PNG exists
        mock_png_path = MagicMock()
        mock_png_path.exists.return_value = True
        mock_png_path.__str__ = lambda self: "/tmp/charts/chart-png-456.png"

        mock_json_path = MagicMock()
        mock_json_path.exists.return_value = True

        def _get_chart_path(cid: str, format: str = "json") -> MagicMock:
            if format == "png":
                return mock_png_path
            return mock_json_path

        mock_visualizer.get_chart_path.side_effect = _get_chart_path

        with patch.object(
            strategy_analysis, "FileResponse"
        ) as mock_file_response:
            mock_file_response.return_value = MagicMock(
                status_code=200,
                headers={"content-type": "image/png"},
                body=b"\x89PNG",
            )
            response = client.get(
                f"/api/v1/charts/{chart_id}",
                headers={"accept": "image/png"},
            )

        mock_file_response.assert_called_once()
        call_kwargs = mock_file_response.call_args
        assert call_kwargs.kwargs.get("media_type") == "image/png"

    def test_unknown_chart_id_returns_404(
        self,
        client: TestClient,
        mock_visualizer: MagicMock,
    ) -> None:
        """Non-existent chart_id returns 404."""
        chart_id = "550e8400-e29b-41d4-a716-446655440000"

        # Mock: neither PNG nor JSON exists
        mock_png_path = MagicMock()
        mock_png_path.exists.return_value = False

        mock_json_path = MagicMock()
        mock_json_path.exists.return_value = False

        def _get_chart_path(cid: str, format: str = "json") -> MagicMock:
            if format == "png":
                return mock_png_path
            return mock_json_path

        mock_visualizer.get_chart_path.side_effect = _get_chart_path

        response = client.get(f"/api/v1/charts/{chart_id}")

        assert response.status_code == 404
        detail = response.json()["detail"]
        _assert_error_response_schema(detail)
        assert detail["error_type"] == "NotFoundError"

    def test_invalid_uuid_format_returns_400(
        self,
        client: TestClient,
        mock_visualizer: MagicMock,
    ) -> None:
        """Invalid UUID format for chart_id returns 400."""
        invalid_chart_id = "not-a-valid-uuid"

        response = client.get(f"/api/v1/charts/{invalid_chart_id}")

        assert response.status_code == 400
        detail = response.json()["detail"]
        _assert_error_response_schema(detail)
        assert detail["error_type"] == "ValueError"
        assert "UUID" in detail["error_message"] or "uuid" in detail["error_message"].lower()

    def test_malformed_uuid_format_returns_400(
        self,
        client: TestClient,
        mock_visualizer: MagicMock,
    ) -> None:
        """Malformed UUID format returns 400 without consulting visualizer."""
        malformed_uuid = "550e8400-e29b-41d4-a716"  # Incomplete UUID

        response = client.get(f"/api/v1/charts/{malformed_uuid}")

        assert response.status_code == 400
        detail = response.json()["detail"]
        _assert_error_response_schema(detail)
        assert detail["error_type"] == "ValueError"
        # Visualizer should not be called for invalid UUID
        mock_visualizer.get_chart_path.assert_not_called()


# ===========================================================================
# TestStatusEndpoint
# ===========================================================================


class TestStatusEndpoint:
    """Tests for GET /api/v1/backtest/{job_id}/status and optimize status."""

    def test_job_polling_returns_progress(
        self,
        client: TestClient,
        mock_service: MagicMock,
    ) -> None:
        """Mock get_job_status returning running status with progress."""
        job_id = "job-running-001"
        mock_service.get_job_status.return_value = _make_job_status(
            job_id=job_id,
            status="running",
            progress_pct=45.5,
        )

        response = client.get(f"/api/v1/backtest/{job_id}/status")

        assert response.status_code == 200
        data = response.json()
        assert data["job_id"] == job_id
        assert data["status"] == "running"
        assert data["progress_pct"] == pytest.approx(45.5)

    def test_unknown_job_returns_404(
        self,
        client: TestClient,
        mock_service: MagicMock,
    ) -> None:
        """Mock raising KeyError for unknown job_id returns 404."""
        job_id = "nonexistent-job"
        mock_service.get_job_status.side_effect = KeyError(
            f"Unknown job_id: {job_id}"
        )

        response = client.get(f"/api/v1/backtest/{job_id}/status")

        assert response.status_code == 404
        detail = response.json()["detail"]
        _assert_error_response_schema(detail)
        assert detail["error_type"] == "KeyError"

    def test_optimize_status_polling(
        self,
        client: TestClient,
        mock_service: MagicMock,
    ) -> None:
        """GET /api/v1/optimize/{job_id}/status returns optimization progress."""
        job_id = "job-opt-status-001"
        mock_service.get_job_status.return_value = _make_job_status(
            job_id=job_id,
            status="running",
            progress_pct=72.0,
        )

        response = client.get(f"/api/v1/optimize/{job_id}/status")

        assert response.status_code == 200
        data = response.json()
        assert data["job_id"] == job_id
        assert data["status"] == "running"
        assert data["progress_pct"] == pytest.approx(72.0)

    def test_optimize_unknown_job_returns_404(
        self,
        client: TestClient,
        mock_service: MagicMock,
    ) -> None:
        """Unknown optimization job_id returns 404."""
        job_id = "nonexistent-opt-job"
        mock_service.get_job_status.side_effect = KeyError(
            f"Unknown job_id: {job_id}"
        )

        response = client.get(f"/api/v1/optimize/{job_id}/status")

        assert response.status_code == 404

    def test_completed_job_returns_result(
        self,
        client: TestClient,
        mock_service: MagicMock,
    ) -> None:
        """Completed job status includes the full result payload."""
        job_id = "job-completed-001"
        mock_service.get_job_status.return_value = _make_job_status(
            job_id=job_id,
            status="completed",
            progress_pct=100.0,
        )

        response = client.get(f"/api/v1/backtest/{job_id}/status")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "completed"
        assert data["progress_pct"] == pytest.approx(100.0)

    def test_failed_job_returns_error_message(
        self,
        client: TestClient,
        mock_service: MagicMock,
    ) -> None:
        """Failed job status includes sanitized error_message."""
        job_id = "job-failed-001"
        mock_service.get_job_status.return_value = _make_job_status(
            job_id=job_id,
            status="failed",
            error_message="Data fetch failed after 3 retries.",
        )

        response = client.get(f"/api/v1/backtest/{job_id}/status")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "failed"
        assert data["error_message"] == "Data fetch failed after 3 retries."


# ===========================================================================
# TestStrategiesEndpoint
# ===========================================================================


class TestStrategiesEndpoint:
    """Tests for GET /api/v1/strategies."""

    def test_list_strategies_returns_200(
        self,
        client: TestClient,
        mock_adapter: MagicMock,
    ) -> None:
        """GET /api/v1/strategies returns list of StrategyInfo objects."""
        mock_adapter.list_strategies.return_value = [
            StrategyInfo(
                name="tick_vwap_reclaim_es_89t",
                class_name="TickVWAPReclaimES89T",
                module_path="strategies.tick_vwap_reclaim_es_89t",
                status="active",
                trade_domain="futures",
                category="VWAP",
            ),
            StrategyInfo(
                name="tick_momentum_proof_es_89t",
                class_name="TickMomentumProofES89T",
                module_path="strategies.tick_momentum_proof_es_89t",
                status="active",
                trade_domain="futures",
                category="Momentum",
            ),
        ]

        response = client.get("/api/v1/strategies")

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2
        assert data[0]["name"] == "tick_vwap_reclaim_es_89t"
        assert data[1]["name"] == "tick_momentum_proof_es_89t"

    def test_registry_load_error_returns_500(
        self,
        client: TestClient,
        mock_adapter: MagicMock,
    ) -> None:
        """StrategyLoadError from adapter maps to HTTP 500."""
        mock_adapter.list_strategies.side_effect = StrategyLoadError(
            "Strategy registry file not found."
        )

        response = client.get("/api/v1/strategies")

        assert response.status_code == 500
        detail = response.json()["detail"]
        _assert_error_response_schema(detail)


# ===========================================================================
# TestErrorResponses
# ===========================================================================


class TestErrorResponses:
    """Cross-cutting: verify ErrorResponse schema on all error paths.

    Every error response must conform to the ErrorResponse Pydantic model
    and must not leak internal file paths or secrets.
    """

    def test_strategy_not_found_error_schema(
        self,
        client: TestClient,
        mock_service: MagicMock,
    ) -> None:
        """StrategyNotFoundError returns conformant ErrorResponse."""
        mock_service.submit_backtest.side_effect = StrategyNotFoundError(
            "Strategy 'FakeStrategy' not found."
        )

        response = client.post("/api/v1/backtest", json=_valid_backtest_payload())

        assert response.status_code == 404
        detail = response.json()["detail"]
        _assert_error_response_schema(detail)
        assert detail["error_type"] == "StrategyNotFoundError"
        # strategy_name should be present in the error context
        assert detail.get("strategy_name") == "TestStrategy"

    def test_value_error_schema(
        self,
        client: TestClient,
        mock_service: MagicMock,
    ) -> None:
        """ValueError returns conformant ErrorResponse with no path leaks."""
        mock_service.submit_backtest.side_effect = ValueError(
            "Invalid parameter: C:\\Users\\secret\\path\\config.json has bad data"
        )

        response = client.post("/api/v1/backtest", json=_valid_backtest_payload())

        assert response.status_code == 400
        detail = response.json()["detail"]
        _assert_error_response_schema(detail)
        assert detail["error_type"] == "ValueError"
        # The sanitizer should have replaced the path
        assert "C:\\Users\\secret" not in detail["error_message"]

    def test_ohlcv_error_schema(
        self,
        client: TestClient,
        mock_service: MagicMock,
    ) -> None:
        """OHLCVDataUnavailableError returns conformant ErrorResponse."""
        mock_service.submit_backtest.side_effect = OHLCVDataUnavailableError(
            "No data for MES"
        )

        response = client.post("/api/v1/backtest", json=_valid_backtest_payload())

        assert response.status_code == 404
        detail = response.json()["detail"]
        _assert_error_response_schema(detail)
        assert detail["error_type"] == "OHLCVDataUnavailableError"

    def test_strategy_load_error_schema(
        self,
        client: TestClient,
        mock_service: MagicMock,
    ) -> None:
        """StrategyLoadError returns conformant ErrorResponse."""
        mock_service.submit_backtest.side_effect = StrategyLoadError(
            "Failed to import strategy module."
        )

        response = client.post("/api/v1/backtest", json=_valid_backtest_payload())

        assert response.status_code == 500
        detail = response.json()["detail"]
        _assert_error_response_schema(detail)
        assert detail["error_type"] == "StrategyLoadError"

    def test_key_error_for_unknown_job_schema(
        self,
        client: TestClient,
        mock_service: MagicMock,
    ) -> None:
        """KeyError for unknown job_id returns conformant ErrorResponse."""
        mock_service.get_job_status.side_effect = KeyError("Unknown job_id: xyz")

        response = client.get("/api/v1/backtest/xyz/status")

        assert response.status_code == 404
        detail = response.json()["detail"]
        _assert_error_response_schema(detail)
        assert detail["error_type"] == "KeyError"

    def test_chart_not_found_error_schema(
        self,
        client: TestClient,
        mock_visualizer: MagicMock,
    ) -> None:
        """Unknown chart_id returns conformant ErrorResponse."""
        mock_png_path = MagicMock()
        mock_png_path.exists.return_value = False
        mock_json_path = MagicMock()
        mock_json_path.exists.return_value = False

        mock_visualizer.get_chart_path.side_effect = lambda cid, format="json": (
            mock_png_path if format == "png" else mock_json_path
        )

        response = client.get("/api/v1/charts/nonexistent")

        assert response.status_code == 404
        detail = response.json()["detail"]
        _assert_error_response_schema(detail)

    def test_error_message_sanitizes_secrets(
        self,
        client: TestClient,
        mock_service: MagicMock,
    ) -> None:
        """Error messages containing secret keywords are fully replaced."""
        mock_service.submit_backtest.side_effect = ValueError(
            "Failed to authenticate: api_key=sk-12345 is invalid"
        )

        response = client.post("/api/v1/backtest", json=_valid_backtest_payload())

        detail = response.json()["detail"]
        msg = detail["error_message"]
        # The sanitizer should have replaced the entire message
        assert "api_key" not in msg.lower()
        assert "sk-12345" not in msg

    def test_error_message_truncates_long_messages(
        self,
        client: TestClient,
        mock_service: MagicMock,
    ) -> None:
        """Error messages longer than 500 chars are truncated."""
        long_msg = "x" * 600
        mock_service.submit_backtest.side_effect = ValueError(long_msg)

        response = client.post("/api/v1/backtest", json=_valid_backtest_payload())

        detail = response.json()["detail"]
        assert len(detail["error_message"]) <= 500


# ===========================================================================
# TestReportsEndpoint
# ===========================================================================


class TestReportsEndpoint:
    """Tests for GET /api/v1/reports/{report_id}."""

    def test_unknown_report_returns_404(
        self,
        client: TestClient,
        mock_visualizer: MagicMock,
    ) -> None:
        """Non-existent report_id returns 404."""
        report_id = "nonexistent-report"
        mock_report_path = MagicMock()
        mock_report_path.exists.return_value = False
        mock_visualizer.get_report_path.return_value = mock_report_path

        response = client.get(f"/api/v1/reports/{report_id}")

        assert response.status_code == 404
        detail = response.json()["detail"]
        _assert_error_response_schema(detail)

    def test_existing_report_serves_html(
        self,
        client: TestClient,
        mock_visualizer: MagicMock,
    ) -> None:
        """Existing report_id returns HTML via FileResponse."""
        report_id = "report-html-001"
        mock_report_path = MagicMock()
        mock_report_path.exists.return_value = True
        mock_report_path.__str__ = lambda self: "/tmp/reports/report-html-001.html"
        mock_visualizer.get_report_path.return_value = mock_report_path

        with patch.object(
            strategy_analysis, "FileResponse"
        ) as mock_file_response:
            mock_file_response.return_value = MagicMock(
                status_code=200,
                headers={"content-type": "text/html"},
                body=b"<html></html>",
            )
            response = client.get(f"/api/v1/reports/{report_id}")

        mock_file_response.assert_called_once()
        call_kwargs = mock_file_response.call_args
        assert call_kwargs.kwargs.get("media_type") == "text/html"


# ===========================================================================
# TestServiceNotConfigured
# ===========================================================================


class TestServiceNotConfigured:
    """Tests for when router dependencies are not configured (503 guard)."""

    def test_unconfigured_service_returns_503(self) -> None:
        """POST /backtest when service is None returns 503."""
        app = FastAPI()
        app.include_router(strategy_analysis.router, prefix="/api/v1")

        # Explicitly set all deps to None to simulate unconfigured state
        strategy_analysis._service = None
        strategy_analysis._adapter = None
        strategy_analysis._visualizer = None

        test_client = TestClient(app)
        response = test_client.post(
            "/api/v1/backtest", json=_valid_backtest_payload(),
        )

        assert response.status_code == 503

    def test_unconfigured_adapter_returns_503(self) -> None:
        """GET /strategies when adapter is None returns 503."""
        app = FastAPI()
        app.include_router(strategy_analysis.router, prefix="/api/v1")

        strategy_analysis._service = MagicMock()
        strategy_analysis._adapter = None
        strategy_analysis._visualizer = MagicMock()

        test_client = TestClient(app)
        response = test_client.get("/api/v1/strategies")

        assert response.status_code == 503

    def test_unconfigured_visualizer_returns_503(self) -> None:
        """GET /charts/xxx when visualizer is None returns 503."""
        app = FastAPI()
        app.include_router(strategy_analysis.router, prefix="/api/v1")

        strategy_analysis._service = MagicMock()
        strategy_analysis._adapter = MagicMock()
        strategy_analysis._visualizer = None

        test_client = TestClient(app)
        response = test_client.get("/api/v1/charts/some-id")

        assert response.status_code == 503
