"""
tests/test_backtester_optimizer.py -- Unit tests for backtester/optimizer.py.

Tests cover:
  1. GridOptimizer: exhaustive grid coverage, >10,000 rejection, ranking by
     sharpe, ranking by net_pnl
  2. BayesianOptimizer: respects max_trials, best parameters within bounds

All tests use a mock BacktestEngine returning predetermined PerformanceMetrics
for fast, deterministic execution without real data dependencies.

Requirements covered: 3.1-3.7, 4.1-4.7, NFR-4.3
"""

from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from ai-ml.backtester.models import (
    BacktestMode,
    BacktestRequest,
    BacktestResult,
    OptimizationMethod,
    OptimizationRequest,
    OptimizationTarget,
    ParameterRange,
    PerformanceMetrics,
    SupportedSymbol,
)
from ai-ml.backtester.optimizer import BayesianOptimizer, GridOptimizer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_optimization_request(
    method: OptimizationMethod = OptimizationMethod.GRID,
    parameter_ranges: list[ParameterRange] | None = None,
    optimization_target: OptimizationTarget = OptimizationTarget.SHARPE,
    max_trials: int = 100,
) -> OptimizationRequest:
    """Create an OptimizationRequest with sensible defaults.

    Uses simple strategy names without forbidden characters ('.', '/', '\\').
    """
    if parameter_ranges is None:
        parameter_ranges = [
            ParameterRange(name="tp_ticks", min_val=4, max_val=8, step=4, param_type="int"),
            ParameterRange(name="sl_ticks", min_val=4, max_val=8, step=4, param_type="int"),
        ]

    return OptimizationRequest(
        strategy_name="test_strategy",
        symbol=SupportedSymbol.MES,
        start_date=date(2026, 1, 1),
        end_date=date(2026, 1, 31),
        method=method,
        parameter_ranges=parameter_ranges,
        optimization_target=optimization_target,
        max_trials=max_trials,
    )


def _make_backtest_result(
    sharpe_ratio: float = 0.0,
    total_net_pnl: float = 0.0,
    profit_factor: float = 0.0,
) -> BacktestResult:
    """Create a BacktestResult with specified metric values.

    Constructs a minimal valid BacktestRequest to satisfy BacktestResult's
    required `request` field.
    """
    request = BacktestRequest(
        strategy_name="test_strategy",
        symbol=SupportedSymbol.MES,
        start_date=date(2026, 1, 1),
        end_date=date(2026, 1, 31),
        mode=BacktestMode.SIMULATION,
    )
    metrics = PerformanceMetrics(
        sharpe_ratio=sharpe_ratio,
        total_net_pnl=total_net_pnl,
        profit_factor=profit_factor,
    )
    return BacktestResult(
        request=request,
        metrics=metrics,
        trades=[],
        equity_curve=[],
    )


def _make_mock_engine(results: list[BacktestResult] | None = None) -> MagicMock:
    """Create a mock BacktestEngine that returns predetermined results.

    Parameters
    ----------
    results : list[BacktestResult], optional
        If provided, engine.run() will return results in order (side_effect).
        If None, returns a single zero-metric result for every call.
    """
    engine = MagicMock()

    if results is not None:
        engine.run.side_effect = results
    else:
        default_result = _make_backtest_result()
        engine.run.return_value = default_result

    return engine


# ===========================================================================
# TestGridOptimizer
# ===========================================================================


class TestGridOptimizer:
    """Tests for GridOptimizer grid search behavior."""

    def test_exhaustive_coverage(self) -> None:
        """2x2 parameter grid produces exactly 4 engine.run() calls.

        Grid: tp_ticks in {4, 8}, sl_ticks in {4, 8} => 4 combinations.
        """
        request = _make_optimization_request(
            method=OptimizationMethod.GRID,
            parameter_ranges=[
                ParameterRange(name="tp_ticks", min_val=4, max_val=8, step=4, param_type="int"),
                ParameterRange(name="sl_ticks", min_val=4, max_val=8, step=4, param_type="int"),
            ],
        )

        engine = _make_mock_engine()
        optimizer = GridOptimizer()
        result = optimizer.run(request, engine)

        # Exactly 4 calls: (4,4), (4,8), (8,4), (8,8)
        assert engine.run.call_count == 4
        assert len(result.trials) == 4

    def test_rejects_over_10000_combinations(self) -> None:
        """OptimizationRequest with >10,000 combinations raises ValueError.

        This is enforced at the Pydantic model_validator level, so no engine
        call is needed -- the model itself rejects the request.
        """
        # Create parameter ranges that produce >10,000 combinations.
        # Range 1: min=1, max=200, step=1 => 200 values
        # Range 2: min=1, max=200, step=1 => 200 values
        # Total: 200 * 200 = 40,000 > 10,000
        with pytest.raises(ValidationError) as exc_info:
            OptimizationRequest(
                strategy_name="test_strategy",
                symbol=SupportedSymbol.MES,
                start_date=date(2026, 1, 1),
                end_date=date(2026, 1, 31),
                method=OptimizationMethod.GRID,
                parameter_ranges=[
                    ParameterRange(name="tp_ticks", min_val=1, max_val=200, step=1, param_type="int"),
                    ParameterRange(name="sl_ticks", min_val=1, max_val=200, step=1, param_type="int"),
                ],
            )

        # Verify the error message mentions the combination limit
        error_text = str(exc_info.value)
        assert "10,000" in error_text or "10000" in error_text

    def test_ranks_by_sharpe(self) -> None:
        """Results are sorted descending by Sharpe when optimization_target=sharpe.

        Creates a 2x2 grid (4 trials) with known, distinct Sharpe ratios and
        verifies the trials list is sorted descending by objective_value.
        """
        # Prepare 4 results with distinct Sharpe values (returned in grid order)
        results = [
            _make_backtest_result(sharpe_ratio=1.0),   # combo (4, 4)
            _make_backtest_result(sharpe_ratio=3.0),   # combo (4, 8)
            _make_backtest_result(sharpe_ratio=0.5),   # combo (8, 4)
            _make_backtest_result(sharpe_ratio=2.5),   # combo (8, 8)
        ]
        engine = _make_mock_engine(results)

        request = _make_optimization_request(
            optimization_target=OptimizationTarget.SHARPE,
        )

        optimizer = GridOptimizer()
        opt_result = optimizer.run(request, engine)

        # Verify sorted descending by objective_value (Sharpe)
        objective_values = [t.objective_value for t in opt_result.trials]
        assert objective_values == sorted(objective_values, reverse=True)

        # Best should be the highest Sharpe
        assert opt_result.best_objective_value == pytest.approx(3.0)
        assert objective_values == pytest.approx([3.0, 2.5, 1.0, 0.5])

    def test_ranks_by_net_pnl(self) -> None:
        """Results are sorted descending by net_pnl when optimization_target=net_pnl.

        Creates a 2x2 grid (4 trials) with known, distinct net_pnl values and
        verifies the trials list is sorted descending by objective_value.
        """
        # Prepare 4 results with distinct net_pnl values
        results = [
            _make_backtest_result(total_net_pnl=50.0),    # combo (4, 4)
            _make_backtest_result(total_net_pnl=200.0),   # combo (4, 8)
            _make_backtest_result(total_net_pnl=-30.0),   # combo (8, 4)
            _make_backtest_result(total_net_pnl=150.0),   # combo (8, 8)
        ]
        engine = _make_mock_engine(results)

        request = _make_optimization_request(
            optimization_target=OptimizationTarget.NET_PNL,
        )

        optimizer = GridOptimizer()
        opt_result = optimizer.run(request, engine)

        # Verify sorted descending by objective_value (net_pnl)
        objective_values = [t.objective_value for t in opt_result.trials]
        assert objective_values == sorted(objective_values, reverse=True)

        # Best should be the highest net_pnl
        assert opt_result.best_objective_value == pytest.approx(200.0)
        assert objective_values == pytest.approx([200.0, 150.0, 50.0, -30.0])


# ===========================================================================
# TestBayesianOptimizer
# ===========================================================================


class TestBayesianOptimizer:
    """Tests for BayesianOptimizer using Optuna TPE sampler."""

    def test_respects_max_trials(self) -> None:
        """study.optimize is called with exactly max_trials.

        Patches optuna.create_study to capture the n_trials argument passed
        to study.optimize().
        """
        max_trials = 15

        request = _make_optimization_request(
            method=OptimizationMethod.BAYESIAN,
            parameter_ranges=[
                ParameterRange(name="tp_ticks", min_val=4, max_val=20, step=1, param_type="int"),
                ParameterRange(name="sl_ticks", min_val=4, max_val=20, step=1, param_type="int"),
            ],
            max_trials=max_trials,
        )

        # Create a mock engine that returns a default result for every call
        engine = _make_mock_engine()

        optimizer = BayesianOptimizer()
        result = optimizer.run(request, engine)

        # The engine should have been called exactly max_trials times
        assert engine.run.call_count == max_trials

        # The result should contain exactly max_trials trial results
        assert len(result.trials) == max_trials

    def test_best_params_within_range(self) -> None:
        """Best parameters fall within the bounds of each ParameterRange.

        Runs a small Bayesian optimization and verifies every parameter
        in the best_params dict is within [min_val, max_val].
        """
        parameter_ranges = [
            ParameterRange(name="tp_ticks", min_val=4, max_val=20, step=1, param_type="int"),
            ParameterRange(name="sl_ticks", min_val=6, max_val=16, step=2, param_type="int"),
        ]

        request = _make_optimization_request(
            method=OptimizationMethod.BAYESIAN,
            parameter_ranges=parameter_ranges,
            max_trials=10,
        )

        # Create engine that returns varying Sharpe based on parameters.
        # Higher tp_ticks and lower sl_ticks should give higher Sharpe
        # to make the test deterministic about finding optima within bounds.
        def engine_run_side_effect(bt_request: BacktestRequest) -> BacktestResult:
            # Use tp_ticks to vary the Sharpe ratio so the optimizer
            # has a gradient to follow
            tp = bt_request.tp_ticks or 10
            sharpe = float(tp) * 0.1
            return _make_backtest_result(sharpe_ratio=sharpe)

        engine = MagicMock()
        engine.run.side_effect = engine_run_side_effect

        optimizer = BayesianOptimizer()
        result = optimizer.run(request, engine)

        # Verify best_params exist and are within declared bounds
        assert "tp_ticks" in result.best_params
        assert "sl_ticks" in result.best_params

        for pr in parameter_ranges:
            value = result.best_params[pr.name]
            assert value >= pr.min_val, (
                f"Parameter '{pr.name}' value {value} is below min_val {pr.min_val}"
            )
            assert value <= pr.max_val, (
                f"Parameter '{pr.name}' value {value} is above max_val {pr.max_val}"
            )
