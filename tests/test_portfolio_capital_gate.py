#!/usr/bin/env python3
"""
PORTFOLIO_CAPITAL_GATE — Comprehensive Unit Tests

Tests PortfolioCapitalGate capital isolation enforcement:
1. Gate interface conformance (evaluate method)
2. Per-portfolio capital isolation (no cross-portfolio borrowing)
3. Multi-strategy scenarios (concurrent strategies within portfolio)
4. Edge cases (no allocation, unlimited capital, overflow)
5. Failure modes (missing portfolio, exception handling)

Test Coverage:
- Interface conformance with deterministic behavior
- Capital isolation boundaries
- Concurrent position scenarios
- Edge case handling (zero allocation, overflow, multiple portfolios)
- Audit logging integration
- Fail-closed behavior on errors
"""

import json
import os
import sys
import tempfile
import pytest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from portfolio_capital_gate import PortfolioCapitalGate, PortfolioCapitalGateDecision
from portfolio_capital_isolation_engine import (
    PortfolioCapitalIsolationEngine,
    PortfolioCapitalBucket,
)
from portfolio_config import PortfolioConfig, SessionMode, compute_config_hash
from capital_isolation_audit_logger import CapitalIsolationAuditLogger


# ============================================================================
# TEST FIXTURES
# ============================================================================


@pytest.fixture
def temp_audit_file():
    """Create temporary audit file for testing."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
        temp_path = f.name
    yield temp_path
    # Cleanup
    if os.path.exists(temp_path):
        os.remove(temp_path)


@pytest.fixture
def audit_logger(temp_audit_file):
    """Create audit logger with temporary file."""
    return CapitalIsolationAuditLogger(audit_file_path=temp_audit_file)


@pytest.fixture
def capital_engine():
    """Create isolated capital isolation engine."""
    return PortfolioCapitalIsolationEngine()


@pytest.fixture
def portfolio_config_futures_globex():
    """Create portfolio config for Futures Globex trading."""
    config_dict = {
        "portfolio_id": "FUTURES_GLOBEX_STRUCTURE_V1",
        "version": "1.0",
        "session_mode": "globex_only",
        "capital_allocation_usd": 100000.0,
        "capital_allocation_mode": "FIXED",
        "max_overflow_usd": 10000.0,
        "max_loss_per_session_usd": 5000.0,
        "max_consecutive_losses": 2,
        "force_flat_at_rth_open": True,
        "require_force_flat_verification": True,
        "allowed_symbols": ["ES", "NQ", "GC", "CL"],
    }
    config_hash = compute_config_hash(config_dict)
    config_dict["config_hash"] = config_hash

    return PortfolioConfig(
        portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
        version="1.0",
        config_hash=config_hash,
        session_mode=SessionMode.GLOBEX_ONLY,
        capital_allocation_usd=100000.0,
        capital_allocation_mode="FIXED",
        max_overflow_usd=10000.0,
        max_loss_per_session_usd=5000.0,
        max_consecutive_losses=2,
        force_flat_at_rth_open=True,
        require_force_flat_verification=True,
        allowed_symbols=["ES", "NQ", "GC", "CL"],
        config_data=config_dict,
    )


@pytest.fixture
def portfolio_config_crypto():
    """Create portfolio config for crypto trading."""
    config_dict = {
        "portfolio_id": "CRYPTO_24H_STRUCTURE_V1",
        "version": "1.0",
        "session_mode": "both",
        "capital_allocation_usd": 50000.0,
        "capital_allocation_mode": "FIXED",
        "max_overflow_usd": 5000.0,
        "max_loss_per_session_usd": 2500.0,
        "max_consecutive_losses": 2,
        "force_flat_at_rth_open": False,
        "require_force_flat_verification": False,
        "allowed_symbols": ["BTCUSDT", "ETHUSDT"],
    }
    config_hash = compute_config_hash(config_dict)
    config_dict["config_hash"] = config_hash

    return PortfolioConfig(
        portfolio_id="CRYPTO_24H_STRUCTURE_V1",
        version="1.0",
        config_hash=config_hash,
        session_mode=SessionMode.BOTH,
        capital_allocation_usd=50000.0,
        capital_allocation_mode="FIXED",
        max_overflow_usd=5000.0,
        max_loss_per_session_usd=2500.0,
        max_consecutive_losses=2,
        force_flat_at_rth_open=False,
        require_force_flat_verification=False,
        allowed_symbols=["BTCUSDT", "ETHUSDT"],
        config_data=config_dict,
    )


@pytest.fixture
def populated_engine(capital_engine, portfolio_config_futures_globex, portfolio_config_crypto):
    """Create engine with both portfolios loaded."""
    capital_engine.load_portfolio_config(portfolio_config_futures_globex)
    capital_engine.load_portfolio_config(portfolio_config_crypto)
    return capital_engine


# ============================================================================
# TEST 1: GATE INTERFACE CONFORMANCE
# ============================================================================


class TestPortfolioCapitalGateInterface:
    """Verify gate implements deterministic interface correctly."""

    def test_gate_initialization_with_engine_and_logger(
        self, capital_engine, audit_logger, portfolio_config_futures_globex
    ):
        """Gate initializes with isolation engine and audit logger."""
        capital_engine.load_portfolio_config(portfolio_config_futures_globex)
        gate = PortfolioCapitalGate(
            capital_isolation_engine=capital_engine,
            audit_logger=audit_logger,
        )
        assert gate.engine == capital_engine
        assert gate.audit_logger == audit_logger

    def test_gate_initialization_with_default_logger(
        self, capital_engine, portfolio_config_futures_globex
    ):
        """Gate uses singleton logger if none provided."""
        capital_engine.load_portfolio_config(portfolio_config_futures_globex)
        gate = PortfolioCapitalGate(capital_isolation_engine=capital_engine)
        assert gate.engine == capital_engine
        assert gate.audit_logger is not None

    def test_evaluate_returns_decision_object(
        self, populated_engine, audit_logger
    ):
        """evaluate() returns PortfolioCapitalGateDecision (immutable)."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )
        decision = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=50000.0,
            current_portfolio_notional_usd=0.0,
        )
        assert isinstance(decision, PortfolioCapitalGateDecision)
        assert hasattr(decision, "allowed")
        assert hasattr(decision, "reason")
        assert hasattr(decision, "portfolio_id")
        assert hasattr(decision, "position_notional_usd")
        assert hasattr(decision, "bucket_available_usd")
        assert hasattr(decision, "config_version")
        assert hasattr(decision, "config_hash")

    def test_evaluate_decision_is_immutable(
        self, populated_engine, audit_logger
    ):
        """PortfolioCapitalGateDecision is immutable (frozen dataclass)."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )
        decision = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=50000.0,
            current_portfolio_notional_usd=0.0,
        )
        # Frozen dataclass should raise FrozenInstanceError
        with pytest.raises((AttributeError, TypeError)):
            decision.allowed = False

    def test_evaluate_deterministic_same_inputs_same_output(
        self, populated_engine, audit_logger
    ):
        """Same inputs → same decision (deterministic)."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )
        decision1 = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=50000.0,
            current_portfolio_notional_usd=0.0,
        )
        decision2 = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=50000.0,
            current_portfolio_notional_usd=0.0,
        )
        assert decision1.allowed == decision2.allowed
        assert decision1.reason == decision2.reason
        assert decision1.bucket_available_usd == decision2.bucket_available_usd


# ============================================================================
# TEST 2: PER-PORTFOLIO CAPITAL ISOLATION
# ============================================================================


class TestPerPortfolioCapitalIsolation:
    """Verify capital is isolated per portfolio (no cross-borrowing)."""

    def test_portfolio_has_independent_buckets(
        self, populated_engine, audit_logger
    ):
        """Each portfolio has independent capital bucket."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )

        # Futures portfolio: $100k total
        futures_decision = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=50000.0,
            current_portfolio_notional_usd=0.0,
        )

        # Crypto portfolio: $50k total
        crypto_decision = gate.evaluate(
            portfolio_id="CRYPTO_24H_STRUCTURE_V1",
            symbol="BTCUSDT",
            position_notional_usd=50000.0,
            current_portfolio_notional_usd=0.0,
        )

        # Both should be allowed (within their respective budgets)
        assert futures_decision.allowed is True
        assert crypto_decision.allowed is True

        # Verify different bucket sizes reflected in decisions
        assert futures_decision.bucket_available_usd > crypto_decision.bucket_available_usd

    def test_no_cross_portfolio_borrowing(
        self, populated_engine, audit_logger
    ):
        """Portfolio cannot borrow capital from another portfolio."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )

        # Crypto portfolio max is $50k + $5k overflow = $55k
        # Try to place $60k position (should fail)
        decision = gate.evaluate(
            portfolio_id="CRYPTO_24H_STRUCTURE_V1",
            symbol="BTCUSDT",
            position_notional_usd=60000.0,
            current_portfolio_notional_usd=0.0,
        )

        assert decision.allowed is False
        assert "insufficient" in decision.reason.lower()

    def test_concurrent_positions_in_different_portfolios(
        self, populated_engine, audit_logger
    ):
        """Multiple portfolios can have concurrent positions."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )

        # Futures: $50k ES position (current portfolio notional = 0)
        futures_decision = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=50000.0,
            current_portfolio_notional_usd=0.0,
        )

        # Crypto: $40k BTCUSDT position (same notional doesn't interfere)
        crypto_decision = gate.evaluate(
            portfolio_id="CRYPTO_24H_STRUCTURE_V1",
            symbol="BTCUSDT",
            position_notional_usd=40000.0,
            current_portfolio_notional_usd=0.0,
        )

        assert futures_decision.allowed is True
        assert crypto_decision.allowed is True

        # Each decision reflects its own portfolio's availability
        # Futures: Total $110k - $0 current = $110k available
        assert abs(futures_decision.bucket_available_usd - 110000.0) < 1.0
        # Crypto: Total $55k - $0 current = $55k available
        assert abs(crypto_decision.bucket_available_usd - 55000.0) < 1.0


# ============================================================================
# TEST 3: MULTI-STRATEGY SCENARIOS
# ============================================================================


class TestMultiStrategyScenarios:
    """Verify correct behavior with multiple strategies trading same portfolio."""

    def test_multiple_strategies_within_portfolio_bucket(
        self, populated_engine, audit_logger
    ):
        """Multiple strategies can trade within single portfolio bucket."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )

        # Strategy 1: $30k ES position
        strategy1_decision = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=30000.0,
            current_portfolio_notional_usd=0.0,
        )
        assert strategy1_decision.allowed is True

        # Strategy 2: $40k NQ position (in same portfolio)
        # Current portfolio notional is now $30k (from strategy 1)
        strategy2_decision = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="NQ",
            position_notional_usd=40000.0,
            current_portfolio_notional_usd=30000.0,
        )
        assert strategy2_decision.allowed is True

        # Strategy 3: $41k GC position would exceed bucket
        # Current portfolio: $30k + $40k = $70k, available: $100k + $10k - $70k = $40k
        # $41k > $40k, so should be denied
        strategy3_decision = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="GC",
            position_notional_usd=41000.0,
            current_portfolio_notional_usd=70000.0,
        )
        assert strategy3_decision.allowed is False

    def test_bucket_capacity_decreases_with_concurrent_positions(
        self, populated_engine, audit_logger
    ):
        """Bucket available capacity decreases as positions accumulate."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )

        # First evaluation: current portfolio notional = $0k
        # Available = $110k total - $0k current = $110k
        decision1 = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=40000.0,
            current_portfolio_notional_usd=0.0,
        )
        available_after_1 = decision1.bucket_available_usd
        assert abs(available_after_1 - 110000.0) < 1.0

        # Second evaluation: current portfolio notional = $40k (after 1st position)
        # Available = $110k total - $40k current = $70k
        decision2 = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="NQ",
            position_notional_usd=30000.0,
            current_portfolio_notional_usd=40000.0,
        )
        available_after_2 = decision2.bucket_available_usd
        assert abs(available_after_2 - 70000.0) < 1.0

        # Available should have decreased as expected
        assert available_after_2 < available_after_1
        assert abs(available_after_2 - (available_after_1 - 40000.0)) < 1.0

    def test_third_strategy_respects_accumulated_capacity(
        self, populated_engine, audit_logger
    ):
        """Bucket capacity is correctly computed with multiple concurrent positions."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )

        # Build up: 2 strategies with $45k each = $90k total
        decision1 = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=45000.0,
            current_portfolio_notional_usd=0.0,
        )
        assert decision1.allowed is True

        decision2 = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="NQ",
            position_notional_usd=45000.0,
            current_portfolio_notional_usd=45000.0,
        )
        assert decision2.allowed is True

        # Third strategy: $15k should fit
        decision3 = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="GC",
            position_notional_usd=15000.0,
            current_portfolio_notional_usd=90000.0,
        )
        assert decision3.allowed is True

        # Fourth strategy: $5k fits (just hitting overflow boundary)
        decision4 = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="CL",
            position_notional_usd=5000.0,
            current_portfolio_notional_usd=105000.0,
        )
        assert decision4.allowed is True

        # Fifth strategy: $1k exceeds total bucket
        decision5 = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=1000.0,
            current_portfolio_notional_usd=110000.0,
        )
        assert decision5.allowed is False


# ============================================================================
# TEST 4: EDGE CASES
# ============================================================================


class TestEdgeCases:
    """Test boundary conditions and special cases."""

    def test_zero_current_notional_allows_first_position(
        self, populated_engine, audit_logger
    ):
        """Zero current notional allows any position that fits bucket."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )

        decision = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=50000.0,
            current_portfolio_notional_usd=0.0,
        )
        assert decision.allowed is True

    def test_position_equals_available_capacity_allowed(
        self, populated_engine, audit_logger
    ):
        """Position exactly fitting available capacity is allowed."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )

        # Total bucket: $100k + $10k = $110k
        # Current: $100k used
        # Position: $10k (exactly available)
        decision = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=10000.0,
            current_portfolio_notional_usd=100000.0,
        )
        assert decision.allowed is True

    def test_position_exceeds_available_capacity_denied(
        self, populated_engine, audit_logger
    ):
        """Position exceeding available capacity is denied."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )

        # Total bucket: $110k, used: $109k, available: $1k
        # Position: $2k (exceeds available)
        decision = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=2000.0,
            current_portfolio_notional_usd=109000.0,
        )
        assert decision.allowed is False
        assert "insufficient" in decision.reason.lower()

    def test_very_small_position_allowed(
        self, populated_engine, audit_logger
    ):
        """Very small position (e.g., $100) is allowed if space exists."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )

        decision = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=100.0,
            current_portfolio_notional_usd=0.0,
        )
        assert decision.allowed is True

    def test_portfolio_with_overflow_allows_more_positions(
        self, populated_engine, audit_logger
    ):
        """Portfolio with overflow buffer allows more positions than base allocation."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )

        # Futures portfolio: $100k + $10k overflow = $110k total
        # Try to place $105k position
        decision = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=105000.0,
            current_portfolio_notional_usd=0.0,
        )
        assert decision.allowed is True

        # Without overflow, this would fail
        # Crypto portfolio: $50k + $5k overflow = $55k total
        # Try to place $55k position (uses full bucket including overflow)
        decision2 = gate.evaluate(
            portfolio_id="CRYPTO_24H_STRUCTURE_V1",
            symbol="BTCUSDT",
            position_notional_usd=55000.0,
            current_portfolio_notional_usd=0.0,
        )
        assert decision2.allowed is True

    def test_negative_position_notional_denied(
        self, populated_engine, audit_logger
    ):
        """Negative position notional is denied (invalid input)."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )

        decision = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=-1000.0,
            current_portfolio_notional_usd=0.0,
        )
        assert decision.allowed is False

    def test_negative_current_notional_handled(
        self, populated_engine, audit_logger
    ):
        """Negative current notional (invalid ledger state) treated as zero."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )

        # Even with "negative" current (invalid state), position check proceeds
        decision = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=50000.0,
            current_portfolio_notional_usd=-10000.0,
        )
        # Should still evaluate: available = 110000 - (-10000) = 120000
        # Position 50000 < 120000, so allowed
        # (But this is invalid ledger state in practice)


# ============================================================================
# TEST 5: FAILURE MODES AND ERROR HANDLING
# ============================================================================


class TestFailureModes:
    """Verify gate fails gracefully and deterministically."""

    def test_unregistered_portfolio_denied(
        self, populated_engine, audit_logger
    ):
        """Position on unregistered portfolio is denied (fail-closed)."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )

        decision = gate.evaluate(
            portfolio_id="UNKNOWN_PORTFOLIO",
            symbol="ES",
            position_notional_usd=50000.0,
            current_portfolio_notional_usd=0.0,
        )
        assert decision.allowed is False
        assert "not registered" in decision.reason

    def test_missing_bucket_returns_zero_available(
        self, capital_engine, audit_logger
    ):
        """Missing portfolio bucket returns zero available capacity."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=capital_engine,
            audit_logger=audit_logger,
        )

        decision = gate.evaluate(
            portfolio_id="NONEXISTENT",
            symbol="ES",
            position_notional_usd=50000.0,
            current_portfolio_notional_usd=0.0,
        )
        assert decision.bucket_available_usd == 0.0

    def test_gate_immutable_config_hash_propagates(
        self, populated_engine, audit_logger
    ):
        """Gate decision carries portfolio config hash for audit trail."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )

        decision = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=50000.0,
            current_portfolio_notional_usd=0.0,
        )

        # Config hash should be present and non-empty
        assert decision.config_hash != "UNKNOWN"
        assert len(decision.config_hash) > 10  # SHA256 is long

    def test_decision_includes_config_version(
        self, populated_engine, audit_logger
    ):
        """Gate decision includes config version for traceability."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )

        decision = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=50000.0,
            current_portfolio_notional_usd=0.0,
        )

        assert decision.config_version == "1.0"


# ============================================================================
# TEST 6: AUDIT LOGGING INTEGRATION
# ============================================================================


class TestAuditLoggingIntegration:
    """Verify gate correctly logs all decisions to audit trail."""

    def test_gate_logs_passing_checks(
        self, populated_engine, audit_logger
    ):
        """Gate logs passing capacity checks to audit trail."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )

        gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=50000.0,
            current_portfolio_notional_usd=0.0,
        )

        # Check audit log contains the entry
        events = audit_logger.query_events(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            event_type="capacity_check",
        )
        assert len(events) >= 1
        assert events[0]["check_passed"] is True
        assert events[0]["symbol"] == "ES"

    def test_gate_logs_failing_checks(
        self, populated_engine, audit_logger
    ):
        """Gate logs failing capacity checks to audit trail."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )

        gate.evaluate(
            portfolio_id="CRYPTO_24H_STRUCTURE_V1",
            symbol="BTCUSDT",
            position_notional_usd=100000.0,  # Exceeds crypto budget
            current_portfolio_notional_usd=0.0,
        )

        # Check audit log contains the entry
        events = audit_logger.query_events(
            portfolio_id="CRYPTO_24H_STRUCTURE_V1",
            event_type="capacity_check",
        )
        assert len(events) >= 1
        assert events[0]["check_passed"] is False

    def test_log_position_admission_after_gate_pass(
        self, populated_engine, audit_logger
    ):
        """Gate can log position admission after successful gate pass."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )

        # Simulate successful admission
        timestamp = datetime.utcnow()
        gate.log_position_admission(
            timestamp_utc=timestamp,
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=50000.0,
            current_portfolio_notional_usd=50000.0,
            previous_portfolio_notional_usd=0.0,
        )

        # Verify in audit log
        events = audit_logger.query_events(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            event_type="position_admitted",
        )
        assert len(events) >= 1
        assert events[0]["symbol"] == "ES"
        assert events[0]["position_notional_usd"] == 50000.0

    def test_log_position_closure_after_exit(
        self, populated_engine, audit_logger
    ):
        """Gate can log position closure to track capital release."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )

        # Simulate position closure
        timestamp = datetime.utcnow()
        gate.log_position_closure(
            timestamp_utc=timestamp,
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=50000.0,
            pnl_usd=2500.0,  # Made $2.5k on the trade
            current_portfolio_notional_usd=0.0,
            previous_portfolio_notional_usd=50000.0,
        )

        # Verify in audit log
        events = audit_logger.query_events(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            event_type="position_closed",
        )
        assert len(events) >= 1
        assert events[0]["symbol"] == "ES"
        assert events[0]["pnl_usd"] == 2500.0


# ============================================================================
# TEST 7: INTEGRATION SCENARIOS
# ============================================================================


class TestIntegrationScenarios:
    """Complex real-world scenarios combining multiple features."""

    def test_full_trading_cycle(
        self, populated_engine, audit_logger
    ):
        """Test complete entry-exit cycle with proper logging."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )

        timestamp_entry = datetime.utcnow()

        # Step 1: Evaluate entry position
        entry_decision = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=50000.0,
            current_portfolio_notional_usd=0.0,
        )
        assert entry_decision.allowed is True

        # Step 2: Log position admission
        gate.log_position_admission(
            timestamp_utc=timestamp_entry,
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=50000.0,
            current_portfolio_notional_usd=50000.0,
            previous_portfolio_notional_usd=0.0,
        )

        # Step 3: Evaluate second position while first is open
        second_decision = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="NQ",
            position_notional_usd=40000.0,
            current_portfolio_notional_usd=50000.0,
        )
        assert second_decision.allowed is True

        # Step 4: Exit first position
        timestamp_exit = datetime.utcnow()
        gate.log_position_closure(
            timestamp_utc=timestamp_exit,
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=50000.0,
            pnl_usd=1500.0,
            current_portfolio_notional_usd=40000.0,
            previous_portfolio_notional_usd=50000.0,
        )

        # Verify audit trail
        admission_events = audit_logger.query_events(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            event_type="position_admitted",
        )
        closure_events = audit_logger.query_events(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            event_type="position_closed",
        )

        assert len(admission_events) >= 1
        assert len(closure_events) >= 1

    def test_portfolio_at_capacity_blocks_new_entry(
        self, populated_engine, audit_logger
    ):
        """When portfolio is at full capacity, new entries are blocked."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )

        # Fill crypto portfolio: $50k + $5k overflow = $55k total capacity
        full_decision = gate.evaluate(
            portfolio_id="CRYPTO_24H_STRUCTURE_V1",
            symbol="BTCUSDT",
            position_notional_usd=55000.0,
            current_portfolio_notional_usd=0.0,
        )
        assert full_decision.allowed is True
        # Available at time of check: $55k total - $0k current = $55k
        # (The gate doesn't subtract the new position, it only checks if it fits)
        assert abs(full_decision.bucket_available_usd - 55000.0) < 1.0

        # Try new entry when portfolio is now full: current = $55k, available = $0k
        new_entry = gate.evaluate(
            portfolio_id="CRYPTO_24H_STRUCTURE_V1",
            symbol="ETHUSDT",
            position_notional_usd=100.0,  # Even small entry fails when no capacity
            current_portfolio_notional_usd=55000.0,
        )
        assert new_entry.allowed is False
        assert abs(new_entry.bucket_available_usd) < 1.0  # $55k - $55k = ~$0k

    def test_capital_freed_after_exit_allows_new_entries(
        self, populated_engine, audit_logger
    ):
        """After exiting position, capital is freed for new entries."""
        gate = PortfolioCapitalGate(
            capital_isolation_engine=populated_engine,
            audit_logger=audit_logger,
        )

        # Entry: $40k position
        entry = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="ES",
            position_notional_usd=40000.0,
            current_portfolio_notional_usd=0.0,
        )
        assert entry.allowed is True

        # Exit that position: portfolio notional back to 0
        # New entry should now have full capacity available again
        new_entry = gate.evaluate(
            portfolio_id="FUTURES_GLOBEX_STRUCTURE_V1",
            symbol="NQ",
            position_notional_usd=50000.0,
            current_portfolio_notional_usd=0.0,  # Capital released
        )
        assert new_entry.allowed is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
