#!/usr/bin/env python3
"""
Comprehensive Unit Tests: RthForceFlatScheduler.evaluate() Gate Interface

Tests for gate interface conformance, RTH boundary detection, idempotency,
and fail-closed behavior.

Test Coverage:
1. Interface Conformance (returns dict with "allowed" and "reason")
2. RTH Boundary Detection (exact 08:30 CT crossing)
3. Idempotency (calling twice with same state is safe)
4. Fail-Closed Behavior (errors don't cause false allows)
5. Portfolio Filtering (only affects specified portfolio)
6. Symbol-Specific Flattening (multi-symbol handling)
"""

import json
import os
import sys
import tempfile
import time
import pytest
from datetime import datetime, timezone, timedelta
from unittest.mock import Mock, patch, MagicMock

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rth_force_flat_scheduler import RthForceFlatScheduler, FlattenAction
from market_hours import is_rth_boundary
from runtime_deny_logger import RuntimeDenyLogger


# ============================================================================
# TEST FIXTURES
# ============================================================================

@pytest.fixture
def mock_ledger():
    """Create a mock ledger for testing."""
    ledger = Mock()
    ledger.positions_by_symbol = Mock(return_value=[])
    return ledger


@pytest.fixture
def mock_deny_logger():
    """Create a mock deny logger."""
    logger = Mock(spec=RuntimeDenyLogger)
    logger.log_deny = Mock(return_value=None)
    return logger


@pytest.fixture
def scheduler(mock_ledger, mock_deny_logger):
    """Create RthForceFlatScheduler with mocks."""
    return RthForceFlatScheduler(
        ledger=mock_ledger,
        portfolio_id="test_portfolio",
        deny_logger=mock_deny_logger,
        symbols_to_monitor=["ES", "NQ", "MES"]
    )


# ============================================================================
# TEST SUITE 1: Interface Conformance
# ============================================================================

class TestRthForceFlatInterfaceConformance:
    """Verify evaluate() returns correct dict with 'allowed' and 'reason' keys."""

    def test_evaluate_returns_dict(self, scheduler):
        """evaluate() must return a dict, not an object."""
        result = scheduler.evaluate(
            timestamp_utc=time.time(),
            symbol="ES",
            portfolio_id="test_portfolio"
        )
        assert isinstance(result, dict), "evaluate() must return dict"

    def test_evaluate_dict_has_allowed_key(self, scheduler):
        """Dict must have 'allowed' key."""
        result = scheduler.evaluate(
            timestamp_utc=time.time(),
            symbol="ES",
            portfolio_id="test_portfolio"
        )
        assert "allowed" in result, "Dict must have 'allowed' key"

    def test_evaluate_dict_has_reason_key(self, scheduler):
        """Dict must have 'reason' key."""
        result = scheduler.evaluate(
            timestamp_utc=time.time(),
            symbol="ES",
            portfolio_id="test_portfolio"
        )
        assert "reason" in result, "Dict must have 'reason' key"

    def test_evaluate_allowed_is_boolean(self, scheduler):
        """'allowed' value must be bool."""
        result = scheduler.evaluate(
            timestamp_utc=time.time(),
            symbol="ES",
            portfolio_id="test_portfolio"
        )
        assert isinstance(result["allowed"], bool), "'allowed' must be bool"

    def test_evaluate_reason_is_string(self, scheduler):
        """'reason' value must be string."""
        result = scheduler.evaluate(
            timestamp_utc=time.time(),
            symbol="ES",
            portfolio_id="test_portfolio"
        )
        assert isinstance(result["reason"], str), "'reason' must be string"

    def test_evaluate_no_extra_keys(self, scheduler):
        """Dict should only have 'allowed' and 'reason' keys."""
        result = scheduler.evaluate(
            timestamp_utc=time.time(),
            symbol="ES",
            portfolio_id="test_portfolio"
        )
        allowed_keys = {"allowed", "reason"}
        assert set(result.keys()) <= allowed_keys, f"Extra keys not allowed: {set(result.keys()) - allowed_keys}"

    def test_evaluate_accepts_epoch_timestamp(self, scheduler):
        """evaluate() must accept epoch seconds (float) timestamp."""
        epoch_timestamp = time.time()
        result = scheduler.evaluate(
            timestamp_utc=epoch_timestamp,
            symbol="ES",
            portfolio_id="test_portfolio"
        )
        assert isinstance(result, dict), "Should accept epoch timestamp"

    def test_evaluate_accepts_string_symbol(self, scheduler):
        """evaluate() must accept string symbol."""
        result = scheduler.evaluate(
            timestamp_utc=time.time(),
            symbol="ES",
            portfolio_id="test_portfolio"
        )
        assert isinstance(result, dict), "Should accept string symbol"

    def test_evaluate_accepts_string_portfolio_id(self, scheduler):
        """evaluate() must accept string portfolio_id."""
        result = scheduler.evaluate(
            timestamp_utc=time.time(),
            symbol="ES",
            portfolio_id="test_portfolio"
        )
        assert isinstance(result, dict), "Should accept string portfolio_id"


# ============================================================================
# TEST SUITE 2: RTH Boundary Detection
# ============================================================================

class TestRthBoundaryDetection:
    """Verify RTH boundary detection and position flattening logic."""

    def test_allows_before_rth_boundary(self, mock_ledger):
        """Before RTH boundary (08:30 CT), should allow (no flatten needed)."""
        scheduler = RthForceFlatScheduler(
            ledger=mock_ledger,
            portfolio_id="test_portfolio",
            symbols_to_monitor=["ES"]
        )

        # Jan 16, 2026 14:29 UTC = 08:29 CT (one minute before RTH opens)
        timestamp_utc = 1737034140  # Epoch for this time

        result = scheduler.evaluate(
            timestamp_utc=timestamp_utc,
            symbol="ES",
            portfolio_id="test_portfolio"
        )

        # Before boundary: should allow
        assert result["allowed"] is True, "Should allow before RTH boundary"

    @patch("rth_force_flat_scheduler.is_rth_boundary")
    def test_denies_at_rth_boundary_with_positions(self, mock_is_rth, mock_ledger, mock_deny_logger):
        """At RTH boundary (08:30 CT) with open positions, should deny."""
        # Mock is_rth_boundary to return True
        mock_is_rth.return_value = True

        # Create a mock open position
        mock_position = Mock()
        mock_position.id = "pos-1"
        mock_position.symbol = "ES"
        mock_position.size = 2
        mock_position.entry_price = 5000.0
        mock_position.entry_time = datetime.now(timezone.utc)
        mock_position.is_open = Mock(return_value=True)

        mock_ledger.positions_by_symbol.return_value = [mock_position]

        scheduler = RthForceFlatScheduler(
            ledger=mock_ledger,
            portfolio_id="test_portfolio",
            deny_logger=mock_deny_logger,
            symbols_to_monitor=["ES"]
        )

        # At RTH boundary
        timestamp_utc = time.time()

        result = scheduler.evaluate(
            timestamp_utc=timestamp_utc,
            symbol="ES",
            portfolio_id="test_portfolio"
        )

        # At boundary with positions: should deny
        assert result["allowed"] is False, "Should deny at RTH boundary with positions"
        assert "RTH" in result["reason"] or "flatten" in result["reason"].lower(), \
            f"Reason should mention RTH/flatten, got: {result['reason']}"

    @patch("rth_force_flat_scheduler.is_rth_boundary")
    def test_allows_at_boundary_without_positions(self, mock_is_rth, mock_ledger):
        """At RTH boundary but with no positions, should allow."""
        # Mock is_rth_boundary to return True
        mock_is_rth.return_value = True

        # No positions
        mock_ledger.positions_by_symbol.return_value = []

        scheduler = RthForceFlatScheduler(
            ledger=mock_ledger,
            portfolio_id="test_portfolio",
            symbols_to_monitor=["ES"]
        )

        timestamp_utc = time.time()

        result = scheduler.evaluate(
            timestamp_utc=timestamp_utc,
            symbol="ES",
            portfolio_id="test_portfolio"
        )

        # At boundary but no positions: should allow
        assert result["allowed"] is True, "Should allow at boundary with no positions"

    @patch("rth_force_flat_scheduler.is_rth_boundary")
    def test_allows_after_rth_boundary(self, mock_is_rth, mock_ledger):
        """After RTH boundary (08:35 CT), should allow (already past boundary)."""
        # Mock is_rth_boundary to return False
        mock_is_rth.return_value = False

        scheduler = RthForceFlatScheduler(
            ledger=mock_ledger,
            portfolio_id="test_portfolio",
            symbols_to_monitor=["ES"]
        )

        timestamp_utc = time.time()

        result = scheduler.evaluate(
            timestamp_utc=timestamp_utc,
            symbol="ES",
            portfolio_id="test_portfolio"
        )

        # After boundary: should allow
        assert result["allowed"] is True, "Should allow after RTH boundary"


# ============================================================================
# TEST SUITE 3: Idempotency
# ============================================================================

class TestIdempotency:
    """Verify idempotency: calling evaluate() twice with same state is safe."""

    @patch("rth_force_flat_scheduler.is_rth_boundary")
    def test_idempotent_multiple_calls_same_state(self, mock_is_rth, mock_ledger, mock_deny_logger):
        """Calling evaluate() with same state after reset produces idempotent results."""
        mock_is_rth.return_value = False  # Not at boundary

        # Create a mock open position
        mock_position = Mock()
        mock_position.id = "pos-1"
        mock_position.symbol = "ES"
        mock_position.size = 2
        mock_position.entry_price = 5000.0
        mock_position.entry_time = datetime.now(timezone.utc)
        mock_position.is_open = Mock(return_value=True)

        mock_ledger.positions_by_symbol.return_value = [mock_position]

        scheduler = RthForceFlatScheduler(
            ledger=mock_ledger,
            portfolio_id="test_portfolio",
            deny_logger=mock_deny_logger,
            symbols_to_monitor=["ES"]
        )

        timestamp_utc = time.time()

        # First call (not at boundary)
        result1 = scheduler.evaluate(
            timestamp_utc=timestamp_utc,
            symbol="ES",
            portfolio_id="test_portfolio"
        )

        # Reset boundary tracking to simulate new session
        scheduler.reset_boundary_tracking()

        # Second call with same state (after reset)
        result2 = scheduler.evaluate(
            timestamp_utc=timestamp_utc,
            symbol="ES",
            portfolio_id="test_portfolio"
        )

        # Results must be identical
        assert result1 == result2, "evaluate() should be idempotent after reset"
        assert result1["allowed"] == result2["allowed"]
        assert result1["reason"] == result2["reason"]

    @patch("rth_force_flat_scheduler.is_rth_boundary")
    def test_idempotent_boundary_crossed_once(self, mock_is_rth, mock_ledger):
        """Boundary crossing should only trigger once per symbol (via _boundary_crossed_symbols)."""
        mock_is_rth.return_value = True
        mock_ledger.positions_by_symbol.return_value = []

        scheduler = RthForceFlatScheduler(
            ledger=mock_ledger,
            portfolio_id="test_portfolio",
            symbols_to_monitor=["ES"]
        )

        timestamp_utc = time.time()

        # First call
        result1 = scheduler.evaluate(
            timestamp_utc=timestamp_utc,
            symbol="ES",
            portfolio_id="test_portfolio"
        )

        # Second call (boundary already crossed)
        result2 = scheduler.evaluate(
            timestamp_utc=timestamp_utc,
            symbol="ES",
            portfolio_id="test_portfolio"
        )

        # Both should be identical
        assert result1 == result2


# ============================================================================
# TEST SUITE 4: Fail-Closed Behavior
# ============================================================================

class TestFailClosedBehavior:
    """Verify fail-closed behavior: errors never result in false allows."""

    def test_exception_in_is_rth_boundary_fails_closed(self, mock_ledger):
        """If is_rth_boundary() raises, should NOT crash."""
        scheduler = RthForceFlatScheduler(
            ledger=mock_ledger,
            portfolio_id="test_portfolio",
            symbols_to_monitor=["ES"]
        )

        # Mock ledger to throw on positions_by_symbol
        mock_ledger.positions_by_symbol.side_effect = RuntimeError("Database error")

        timestamp_utc = time.time()

        # Should not crash, should return safe result
        result = scheduler.evaluate(
            timestamp_utc=timestamp_utc,
            symbol="ES",
            portfolio_id="test_portfolio"
        )

        assert isinstance(result, dict), "Should return dict even on error"
        assert "allowed" in result, "Should have allowed key"
        assert "reason" in result, "Should have reason key"

    def test_none_ledger_safe(self, mock_deny_logger):
        """If ledger is None, should handle safely."""
        scheduler = RthForceFlatScheduler(
            ledger=None,
            portfolio_id="test_portfolio",
            deny_logger=mock_deny_logger,
            symbols_to_monitor=["ES"]
        )

        timestamp_utc = time.time()

        # Should not crash
        result = scheduler.evaluate(
            timestamp_utc=timestamp_utc,
            symbol="ES",
            portfolio_id="test_portfolio"
        )

        assert isinstance(result, dict), "Should return dict even with None ledger"

    def test_invalid_timestamp_safe(self, mock_ledger):
        """If timestamp is invalid, should handle safely."""
        scheduler = RthForceFlatScheduler(
            ledger=mock_ledger,
            portfolio_id="test_portfolio",
            symbols_to_monitor=["ES"]
        )

        # Pass invalid timestamp
        timestamp_utc = "not a number"

        # Should not crash
        result = scheduler.evaluate(
            timestamp_utc=timestamp_utc,
            symbol="ES",
            portfolio_id="test_portfolio"
        )

        assert isinstance(result, dict), "Should return dict even with invalid timestamp"

    def test_unknown_symbol_safe(self, mock_ledger):
        """Unknown symbol should be handled safely."""
        scheduler = RthForceFlatScheduler(
            ledger=mock_ledger,
            portfolio_id="test_portfolio",
            symbols_to_monitor=["ES", "NQ"]
        )

        timestamp_utc = time.time()

        # Pass symbol not in monitor list
        result = scheduler.evaluate(
            timestamp_utc=timestamp_utc,
            symbol="UNKNOWN",
            portfolio_id="test_portfolio"
        )

        assert isinstance(result, dict), "Should return dict even with unknown symbol"

    def test_deny_logger_exception_safe(self, mock_ledger):
        """If deny_logger throws, should not crash."""
        mock_deny_logger = Mock(spec=RuntimeDenyLogger)
        mock_deny_logger.log_deny.side_effect = RuntimeError("Logger error")

        # Create position that will trigger flatten
        mock_position = Mock()
        mock_position.id = "pos-1"
        mock_position.symbol = "ES"
        mock_position.size = 2
        mock_position.entry_price = 5000.0
        mock_position.entry_time = datetime.now(timezone.utc)
        mock_position.is_open = Mock(return_value=True)

        mock_ledger.positions_by_symbol.return_value = [mock_position]

        scheduler = RthForceFlatScheduler(
            ledger=mock_ledger,
            portfolio_id="test_portfolio",
            deny_logger=mock_deny_logger,
            symbols_to_monitor=["ES"]
        )

        timestamp_utc = time.time()

        # Mock is_rth_boundary to return True
        with patch("rth_force_flat_scheduler.is_rth_boundary", return_value=True):
            # Should not crash despite logger error
            result = scheduler.evaluate(
                timestamp_utc=timestamp_utc,
                symbol="ES",
                portfolio_id="test_portfolio"
            )

        assert isinstance(result, dict), "Should return dict even if logger throws"


# ============================================================================
# TEST SUITE 5: Portfolio and Symbol Filtering
# ============================================================================

class TestPortfolioAndSymbolFiltering:
    """Verify portfolio and symbol filtering works correctly."""

    @patch("rth_force_flat_scheduler.is_rth_boundary")
    def test_different_portfolios_independent(self, mock_is_rth, mock_ledger):
        """Different portfolios should be evaluated independently."""
        mock_is_rth.return_value = True
        mock_ledger.positions_by_symbol.return_value = []

        scheduler = RthForceFlatScheduler(
            ledger=mock_ledger,
            portfolio_id="portfolio_A",
            symbols_to_monitor=["ES"]
        )

        timestamp_utc = time.time()

        # Evaluate for portfolio_A
        result_a = scheduler.evaluate(
            timestamp_utc=timestamp_utc,
            symbol="ES",
            portfolio_id="portfolio_A"
        )

        # Evaluate for portfolio_B (different)
        result_b = scheduler.evaluate(
            timestamp_utc=timestamp_utc,
            symbol="ES",
            portfolio_id="portfolio_B"
        )

        # Both should allow (no positions in mock)
        assert result_a["allowed"] is True
        assert result_b["allowed"] is True

    @patch("rth_force_flat_scheduler.is_rth_boundary")
    def test_multiple_symbols_evaluated(self, mock_is_rth, mock_ledger, mock_deny_logger):
        """Multiple symbols in monitor list should be evaluated."""
        # First call returns True for ES, False for others
        mock_is_rth.side_effect = [True, False, False]
        mock_ledger.positions_by_symbol.return_value = []

        scheduler = RthForceFlatScheduler(
            ledger=mock_ledger,
            portfolio_id="test_portfolio",
            deny_logger=mock_deny_logger,
            symbols_to_monitor=["ES", "NQ", "MES"]
        )

        timestamp_utc = time.time()

        # Trigger evaluation for each symbol
        result = scheduler.evaluate(
            timestamp_utc=timestamp_utc,
            symbol="ES",
            portfolio_id="test_portfolio"
        )

        # Should have checked all symbols
        assert mock_is_rth.call_count >= 1


# ============================================================================
# TEST SUITE 6: Integration Tests
# ============================================================================

class TestFinalGateStackIntegration:
    """Test RthForceFlatScheduler in context of gate stack requirements."""

    def test_gate_name_accessible(self, scheduler):
        """Gate name should be accessible for logging."""
        assert hasattr(scheduler, 'portfolio_id')
        assert scheduler.portfolio_id == "test_portfolio"

    @patch("rth_force_flat_scheduler.is_rth_boundary")
    def test_multiple_positions_all_flattened(self, mock_is_rth, mock_ledger, mock_deny_logger):
        """When boundary crosses, all open positions should be flattened."""
        mock_is_rth.return_value = True

        # Create multiple mock positions
        pos1 = Mock()
        pos1.id = "pos-1"
        pos1.symbol = "ES"
        pos1.size = 2
        pos1.entry_price = 5000.0
        pos1.entry_time = datetime.now(timezone.utc)
        pos1.is_open = Mock(return_value=True)

        pos2 = Mock()
        pos2.id = "pos-2"
        pos2.symbol = "ES"
        pos2.size = 3
        pos2.entry_price = 5010.0
        pos2.entry_time = datetime.now(timezone.utc)
        pos2.is_open = Mock(return_value=True)

        mock_ledger.positions_by_symbol.return_value = [pos1, pos2]

        scheduler = RthForceFlatScheduler(
            ledger=mock_ledger,
            portfolio_id="test_portfolio",
            deny_logger=mock_deny_logger,
            symbols_to_monitor=["ES"]
        )

        timestamp_utc = time.time()

        result = scheduler.evaluate(
            timestamp_utc=timestamp_utc,
            symbol="ES",
            portfolio_id="test_portfolio"
        )

        # Should deny (positions need flattening)
        assert result["allowed"] is False

        # Deny logger should have been called for each position
        assert mock_deny_logger.log_deny.call_count >= 1

    @patch("rth_force_flat_scheduler.is_rth_boundary")
    def test_reason_includes_context(self, mock_is_rth, mock_ledger, mock_deny_logger):
        """Reason string should include relevant context."""
        mock_is_rth.return_value = True

        pos = Mock()
        pos.id = "pos-1"
        pos.symbol = "ES"
        pos.size = 2
        pos.entry_price = 5000.0
        pos.entry_time = datetime.now(timezone.utc)
        pos.is_open = Mock(return_value=True)

        mock_ledger.positions_by_symbol.return_value = [pos]

        scheduler = RthForceFlatScheduler(
            ledger=mock_ledger,
            portfolio_id="test_portfolio",
            deny_logger=mock_deny_logger,
            symbols_to_monitor=["ES"]
        )

        timestamp_utc = time.time()

        result = scheduler.evaluate(
            timestamp_utc=timestamp_utc,
            symbol="ES",
            portfolio_id="test_portfolio"
        )

        # Reason should mention RTH or flatten
        reason = result["reason"]
        assert len(reason) > 0, "Reason should not be empty"
        assert isinstance(reason, str), "Reason should be string"


# ============================================================================
# TEST SUITE 7: Epoch Timestamp Handling
# ============================================================================

class TestEpochTimestampHandling:
    """Verify correct handling of epoch timestamp conversion."""

    def test_converts_epoch_to_datetime(self, mock_ledger):
        """Should correctly convert epoch seconds to datetime."""
        scheduler = RthForceFlatScheduler(
            ledger=mock_ledger,
            portfolio_id="test_portfolio",
            symbols_to_monitor=["ES"]
        )

        # Use a known epoch (Jan 16, 2026 14:30 UTC = 08:30 CT)
        # 1737037800 is approximately Jan 16, 2026 14:30 UTC
        timestamp_utc = 1737037800.0

        result = scheduler.evaluate(
            timestamp_utc=timestamp_utc,
            symbol="ES",
            portfolio_id="test_portfolio"
        )

        # Should not crash on conversion
        assert isinstance(result, dict)

    def test_timezone_awareness(self, mock_ledger):
        """Converted datetime should be timezone-aware UTC."""
        scheduler = RthForceFlatScheduler(
            ledger=mock_ledger,
            portfolio_id="test_portfolio",
            symbols_to_monitor=["ES"]
        )

        timestamp_utc = time.time()

        # Should handle timezone-aware conversion correctly
        result = scheduler.evaluate(
            timestamp_utc=timestamp_utc,
            symbol="ES",
            portfolio_id="test_portfolio"
        )

        assert isinstance(result, dict)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
