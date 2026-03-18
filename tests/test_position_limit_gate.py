#!/usr/bin/env python3
"""
Unit Test Suite for PositionLimitGate

Tests interface conformance and enforcement logic:
- Gate interface: evaluate(strategy_name, position_ledger, ...) -> RunnerGateResult
- Return dict: "allowed" (bool) and "reason" (str) keys
- Position limit enforcement: per-strategy, per-symbol, portfolio-wide
- Edge cases: zero positions, max positions, boundary conditions

Key Invariants:
- Gate must return RunnerGateResult with .allowed (bool) and .reason (str)
- Per-strategy limit checks if strategy has >= max_contracts_per_strategy
- Per-symbol limit checks if symbol has >= max_contracts_per_symbol across all strategies
- Portfolio-wide limit checks if total contracts >= max_total_open_contracts
- Must handle missing ledger gracefully (None positions return OK)
"""

import pytest
import time
from unittest.mock import Mock, MagicMock
from dataclasses import dataclass

from runner_gates import PositionLimitGate, RunnerGateResult


# ============================================================================
# FIXTURES
# ============================================================================


@dataclass
class MockPosition:
    """Mock position for testing"""
    symbol: str
    contracts: int
    side: str = "BUY"
    entry_price: float = 100.0
    root_symbol: str = None

    def __post_init__(self):
        if self.root_symbol is None:
            self.root_symbol = self.symbol[:3]


@pytest.fixture
def mock_position_ledger():
    """Create a mock position ledger for testing"""
    ledger = Mock()
    ledger.get_active_positions = Mock(return_value=[])
    return ledger


@pytest.fixture
def position_limit_gate():
    """Create a fresh PositionLimitGate instance"""
    return PositionLimitGate()


# ============================================================================
# TEST 1: Gate Interface Conformance
# ============================================================================


def test_gate_interface_returns_runner_gate_result(position_limit_gate, mock_position_ledger):
    """Gate returns RunnerGateResult with 'allowed' and 'reason' keys"""
    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=10,
        symbol="MES",
        max_contracts_per_symbol=10,
    )

    # Check result type
    assert isinstance(result, RunnerGateResult)

    # Check required fields
    assert hasattr(result, "allowed")
    assert hasattr(result, "reason")

    # Check field types
    assert isinstance(result.allowed, bool)
    assert isinstance(result.reason, str)


def test_gate_interface_allowed_is_boolean(position_limit_gate, mock_position_ledger):
    """The 'allowed' field must be strictly boolean"""
    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=10,
        symbol="MES",
        max_contracts_per_symbol=10,
    )

    # Must be exactly True or False, not truthy/falsy
    assert result.allowed is True or result.allowed is False


def test_gate_interface_reason_is_string(position_limit_gate, mock_position_ledger):
    """The 'reason' field must be a non-empty string"""
    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=10,
        symbol="MES",
        max_contracts_per_symbol=10,
    )

    # Must be a string
    assert isinstance(result.reason, str)
    # Must not be empty
    assert len(result.reason) > 0


def test_gate_returns_frozen_result(position_limit_gate, mock_position_ledger):
    """RunnerGateResult is frozen (immutable) dataclass"""
    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=10,
        symbol="MES",
        max_contracts_per_symbol=10,
    )

    # Try to mutate - should raise FrozenInstanceError
    from dataclasses import FrozenInstanceError
    with pytest.raises(FrozenInstanceError):
        result.allowed = False


# ============================================================================
# TEST 2: No Positions (Edge Case)
# ============================================================================


def test_zero_positions_allow_entry(position_limit_gate, mock_position_ledger):
    """With zero positions, entry should be allowed"""
    mock_position_ledger.get_active_positions.return_value = []

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=10,
        symbol="MES",
        max_contracts_per_symbol=10,
    )

    assert result.allowed is True
    assert "OK" in result.reason


def test_zero_positions_reason_contains_ok(position_limit_gate, mock_position_ledger):
    """Allowed result should contain 'OK' in reason"""
    mock_position_ledger.get_active_positions.return_value = []

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=10,
        symbol="MES",
        max_contracts_per_symbol=10,
    )

    assert "OK" in result.reason


# ============================================================================
# TEST 3: Per-Strategy Limit Enforcement
# ============================================================================


def test_per_strategy_limit_denies_at_threshold(position_limit_gate, mock_position_ledger):
    """Per-strategy limit denies entry when strategy has >= max_contracts"""
    # Strategy already has 10 contracts
    mock_position_ledger.get_active_positions.return_value = [
        MockPosition(symbol="MES", contracts=10, side="BUY"),
    ]
    mock_position_ledger.get_active_positions.side_effect = lambda strategy_name=None: (
        [MockPosition(symbol="MES", contracts=10, side="BUY")]
        if strategy_name == "test_strategy"
        else [MockPosition(symbol="MES", contracts=10, side="BUY")]
    )

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=10,
        symbol="MES",
        max_contracts_per_symbol=10,
    )

    assert result.allowed is False
    assert "per-strategy limit" in result.reason.lower()


def test_per_strategy_limit_allows_below_threshold(position_limit_gate, mock_position_ledger):
    """Per-strategy limit allows entry when strategy has < max_contracts"""
    # Strategy has 5 contracts (below limit of 10)
    mock_position_ledger.get_active_positions.return_value = []
    mock_position_ledger.get_active_positions.side_effect = lambda strategy_name=None: (
        [MockPosition(symbol="MES", contracts=5, side="BUY")]
        if strategy_name == "test_strategy"
        else []
    )

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=10,
        symbol="MES",
        max_contracts_per_symbol=10,
    )

    assert result.allowed is True


def test_per_strategy_limit_at_boundary(position_limit_gate, mock_position_ledger):
    """Per-strategy boundary: exactly at limit = DENY"""
    # Strategy has exactly 10 contracts (at limit)
    mock_position_ledger.get_active_positions.side_effect = lambda strategy_name=None: (
        [MockPosition(symbol="MES", contracts=10, side="BUY")]
        if strategy_name == "test_strategy"
        else []
    )

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=10,
        symbol="MES",
        max_contracts_per_symbol=10,
    )

    assert result.allowed is False


def test_per_strategy_below_boundary(position_limit_gate, mock_position_ledger):
    """Per-strategy boundary: one below limit = ALLOW"""
    # Strategy has 9 contracts (one below limit of 10)
    mock_position_ledger.get_active_positions.side_effect = lambda strategy_name=None: (
        [MockPosition(symbol="MES", contracts=9, side="BUY")]
        if strategy_name == "test_strategy"
        else []
    )

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=10,
        symbol="MES",
        max_contracts_per_symbol=10,
    )

    assert result.allowed is True


def test_per_strategy_reason_contains_count(position_limit_gate, mock_position_ledger):
    """Denial reason should contain current/max contract counts"""
    mock_position_ledger.get_active_positions.side_effect = lambda strategy_name=None: (
        [MockPosition(symbol="MES", contracts=10, side="BUY")]
        if strategy_name == "test_strategy"
        else []
    )

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=10,
        symbol="MES",
        max_contracts_per_symbol=10,
    )

    assert "10/10" in result.reason


# ============================================================================
# TEST 4: Per-Symbol Limit Enforcement
# ============================================================================


def test_per_symbol_limit_denies_at_threshold(position_limit_gate, mock_position_ledger):
    """Per-symbol limit denies when symbol has >= max_contracts across all strategies"""
    # MES already has 10 contracts (from different strategies)
    all_positions = [
        MockPosition(symbol="MES", contracts=5, side="BUY"),
        MockPosition(symbol="MES", contracts=5, side="BUY"),
    ]

    def side_effect_fn(strategy_name=None):
        if strategy_name == "test_strategy":
            return []  # This strategy has no positions
        return all_positions

    mock_position_ledger.get_active_positions.side_effect = side_effect_fn

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=10,
        symbol="MES",
        max_contracts_per_symbol=10,
    )

    assert result.allowed is False
    assert "per-symbol limit" in result.reason.lower()


def test_per_symbol_limit_allows_below_threshold(position_limit_gate, mock_position_ledger):
    """Per-symbol limit allows when symbol has < max_contracts"""
    # MES has 5 contracts total (below limit of 10)
    all_positions = [
        MockPosition(symbol="MES", contracts=5, side="BUY"),
    ]

    def side_effect_fn(strategy_name=None):
        if strategy_name == "test_strategy":
            return []
        return all_positions

    mock_position_ledger.get_active_positions.side_effect = side_effect_fn

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=10,
        symbol="MES",
        max_contracts_per_symbol=10,
    )

    assert result.allowed is True


def test_per_symbol_limit_boundary(position_limit_gate, mock_position_ledger):
    """Per-symbol boundary: exactly at limit = DENY"""
    # MES has exactly 10 contracts (at limit)
    all_positions = [
        MockPosition(symbol="MES", contracts=10, side="BUY"),
    ]

    def side_effect_fn(strategy_name=None):
        if strategy_name == "test_strategy":
            return []
        return all_positions

    mock_position_ledger.get_active_positions.side_effect = side_effect_fn

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=10,
        symbol="MES",
        max_contracts_per_symbol=10,
    )

    assert result.allowed is False


def test_per_symbol_limit_ignores_other_symbols(position_limit_gate, mock_position_ledger):
    """Per-symbol limit should ignore positions in other symbols"""
    # MES has 0 contracts, but NQ has 10
    all_positions = [
        MockPosition(symbol="NQ", contracts=10, side="BUY"),
    ]

    def side_effect_fn(strategy_name=None):
        if strategy_name == "test_strategy":
            return []
        return all_positions

    mock_position_ledger.get_active_positions.side_effect = side_effect_fn

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=10,
        symbol="MES",
        max_contracts_per_symbol=10,
    )

    assert result.allowed is True


# ============================================================================
# TEST 5: Portfolio-Wide Limit Enforcement
# ============================================================================


def test_portfolio_wide_limit_denies_at_threshold(position_limit_gate, mock_position_ledger):
    """Portfolio-wide limit denies when total >= max_total_open_contracts"""
    # Total portfolio has 10 contracts
    all_positions = [
        MockPosition(symbol="MES", contracts=5, side="BUY"),
        MockPosition(symbol="NQ", contracts=5, side="BUY"),
    ]

    mock_position_ledger.get_active_positions.return_value = all_positions

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=20,
        symbol="MES",
        max_contracts_per_symbol=20,
        max_total_open_contracts=10,
    )

    assert result.allowed is False
    assert "portfolio" in result.reason.lower() or "total" in result.reason.lower()


def test_portfolio_wide_limit_allows_below_threshold(position_limit_gate, mock_position_ledger):
    """Portfolio-wide limit allows when total < max_total_open_contracts"""
    # Total portfolio has 5 contracts (below limit of 10)
    all_positions = [
        MockPosition(symbol="MES", contracts=5, side="BUY"),
    ]

    mock_position_ledger.get_active_positions.return_value = all_positions

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=20,
        symbol="MES",
        max_contracts_per_symbol=20,
        max_total_open_contracts=10,
    )

    assert result.allowed is True


def test_portfolio_wide_limit_zero_disables(position_limit_gate, mock_position_ledger):
    """Portfolio-wide limit = 0 disables check"""
    # Total portfolio has 100 contracts
    all_positions = [
        MockPosition(symbol="MES", contracts=50, side="BUY"),
        MockPosition(symbol="NQ", contracts=50, side="BUY"),
    ]

    mock_position_ledger.get_active_positions.return_value = all_positions

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=20,
        symbol="MES",
        max_contracts_per_symbol=20,
        max_total_open_contracts=0,  # Disabled
    )

    # Should allow because portfolio limit is disabled
    assert result.allowed is True


def test_portfolio_wide_limit_boundary(position_limit_gate, mock_position_ledger):
    """Portfolio-wide boundary: exactly at limit = DENY"""
    all_positions = [
        MockPosition(symbol="MES", contracts=10, side="BUY"),
    ]

    mock_position_ledger.get_active_positions.return_value = all_positions

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=20,
        symbol="MES",
        max_contracts_per_symbol=20,
        max_total_open_contracts=10,
    )

    assert result.allowed is False


# ============================================================================
# TEST 6: Multiple Check Cascade
# ============================================================================


def test_per_strategy_check_short_circuits(position_limit_gate, mock_position_ledger):
    """Per-strategy check blocks before per-symbol check runs"""
    # Strategy has 10 contracts (limit hit)
    # MES also has 10 total (symbol limit hit)
    # Portfolio has 10 total (portfolio limit hit)

    mock_position_ledger.get_active_positions.side_effect = lambda strategy_name=None: (
        [MockPosition(symbol="MES", contracts=10, side="BUY")]
        if strategy_name == "test_strategy"
        else [MockPosition(symbol="MES", contracts=10, side="BUY")]
    )

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=10,
        symbol="MES",
        max_contracts_per_symbol=10,
        max_total_open_contracts=10,
    )

    # Should deny based on per-strategy check
    assert result.allowed is False
    assert "per-strategy" in result.reason.lower()


def test_per_symbol_check_before_portfolio(position_limit_gate, mock_position_ledger):
    """Per-symbol check blocks before portfolio check"""
    # Strategy: 5 contracts (OK)
    # Symbol: 10 contracts (LIMIT)
    # Portfolio: 10 contracts (would also fail)

    def side_effect_fn(strategy_name=None):
        if strategy_name == "test_strategy":
            return [MockPosition(symbol="MES", contracts=5, side="BUY")]
        return [MockPosition(symbol="MES", contracts=10, side="BUY")]

    mock_position_ledger.get_active_positions.side_effect = side_effect_fn

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=20,
        symbol="MES",
        max_contracts_per_symbol=10,
        max_total_open_contracts=10,
    )

    # Should deny based on per-symbol check
    assert result.allowed is False
    assert "per-symbol" in result.reason.lower()


# ============================================================================
# TEST 7: Root Symbol Matching
# ============================================================================


def test_root_symbol_matching_mes_vs_mesh(position_limit_gate, mock_position_ledger):
    """MES and MESH positions should be counted together (same root)"""
    # MESH has 5 contracts, trying to add MES
    all_positions = [
        MockPosition(symbol="MESH", contracts=5, side="BUY", root_symbol="MES"),
    ]

    def side_effect_fn(strategy_name=None):
        if strategy_name == "test_strategy":
            return []
        return all_positions

    mock_position_ledger.get_active_positions.side_effect = side_effect_fn

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=20,
        symbol="MES",
        max_contracts_per_symbol=10,
    )

    # Should count MESH toward MES limit
    assert result.allowed is True  # 5 + 1 = 6, still under 10


# ============================================================================
# TEST 8: Multiple Strategies Same Symbol
# ============================================================================


def test_multiple_strategies_same_symbol(position_limit_gate, mock_position_ledger):
    """Multiple strategies can trade same symbol (within per-symbol limit)"""
    # Strategy A has 3 contracts in MES
    # Strategy B has 3 contracts in MES
    # This test checks strategy C can add if total < limit

    all_positions = [
        MockPosition(symbol="MES", contracts=3, side="BUY"),
        MockPosition(symbol="MES", contracts=3, side="BUY"),
    ]

    def side_effect_fn(strategy_name=None):
        if strategy_name == "test_strategy":
            return []
        return all_positions

    mock_position_ledger.get_active_positions.side_effect = side_effect_fn

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=20,
        symbol="MES",
        max_contracts_per_symbol=10,
    )

    # 3 + 3 = 6, still under 10, should allow
    assert result.allowed is True


def test_multiple_strategies_hit_symbol_limit(position_limit_gate, mock_position_ledger):
    """Multiple strategies can collectively hit per-symbol limit"""
    # Strategy A has 5 contracts in MES
    # Strategy B has 5 contracts in MES
    # This test checks strategy C cannot add

    all_positions = [
        MockPosition(symbol="MES", contracts=5, side="BUY"),
        MockPosition(symbol="MES", contracts=5, side="BUY"),
    ]

    def side_effect_fn(strategy_name=None):
        if strategy_name == "test_strategy":
            return []
        return all_positions

    mock_position_ledger.get_active_positions.side_effect = side_effect_fn

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=20,
        symbol="MES",
        max_contracts_per_symbol=10,
    )

    # 5 + 5 = 10, at limit, should deny
    assert result.allowed is False


# ============================================================================
# TEST 9: Missing Symbol Parameter
# ============================================================================


def test_missing_symbol_allows_entry(position_limit_gate, mock_position_ledger):
    """When symbol is None, per-symbol check is skipped"""
    # Strategy has 5 contracts
    mock_position_ledger.get_active_positions.side_effect = lambda strategy_name=None: (
        [MockPosition(symbol="MES", contracts=5, side="BUY")]
        if strategy_name == "test_strategy"
        else []
    )

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=10,
        symbol=None,  # No symbol specified
        max_contracts_per_symbol=10,
    )

    # Should allow because symbol check is skipped
    assert result.allowed is True


# ============================================================================
# TEST 10: Reason Message Quality
# ============================================================================


def test_denial_reason_is_descriptive(position_limit_gate, mock_position_ledger):
    """Denial reasons should be clear and actionable"""
    mock_position_ledger.get_active_positions.side_effect = lambda strategy_name=None: (
        [MockPosition(symbol="MES", contracts=10, side="BUY")]
        if strategy_name == "test_strategy"
        else []
    )

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=10,
        symbol="MES",
        max_contracts_per_symbol=10,
    )

    assert result.allowed is False
    # Reason should explain which limit was hit
    assert "limit" in result.reason.lower()
    # Reason should mention the strategy or counts
    assert "test_strategy" in result.reason or "10" in result.reason


def test_allow_reason_is_descriptive(position_limit_gate, mock_position_ledger):
    """Allow reasons should also be descriptive"""
    mock_position_ledger.get_active_positions.return_value = []

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=10,
        symbol="MES",
        max_contracts_per_symbol=10,
    )

    assert result.allowed is True
    assert len(result.reason) > 0


# ============================================================================
# TEST 11: Large Position Counts
# ============================================================================


def test_large_contract_counts(position_limit_gate, mock_position_ledger):
    """Gate should handle large contract counts (e.g., 1000+)"""
    # Portfolio has 1000 contracts
    all_positions = [
        MockPosition(symbol="MES", contracts=1000, side="BUY"),
    ]

    def side_effect_fn(strategy_name=None):
        if strategy_name == "test_strategy":
            return []
        return all_positions

    mock_position_ledger.get_active_positions.side_effect = side_effect_fn

    result = position_limit_gate.evaluate(
        strategy_name="test_strategy",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=10,
        symbol="MES",
        max_contracts_per_symbol=10,
    )

    assert result.allowed is False
    assert "1000" in result.reason


# ============================================================================
# TEST 12: Edge Case - Empty Strategy Name
# ============================================================================


def test_empty_strategy_name(position_limit_gate, mock_position_ledger):
    """Gate should handle empty strategy names"""
    mock_position_ledger.get_active_positions.return_value = []

    result = position_limit_gate.evaluate(
        strategy_name="",
        position_ledger=mock_position_ledger,
        max_contracts_per_strategy=10,
        symbol="MES",
        max_contracts_per_symbol=10,
    )

    # Should still work (no exception)
    assert isinstance(result, RunnerGateResult)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
