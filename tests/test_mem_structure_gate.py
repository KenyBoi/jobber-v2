#!/usr/bin/env python3
"""
MemStructureGate Unit Tests

Comprehensive test suite for MEM structure duplicate prevention gate.

Tests cover:
1. Gate interface conformance (evaluate, record_structure_traded methods)
2. Duplicate MEM signal prevention (ALLOW → DENY transitions)
3. Memory structure validation (registry behavior, session isolation)
4. Edge cases (empty structures, concurrent sessions, audit logging)
5. Denial logging integration (RuntimeDenyLogger)
6. Deterministic behavior (same structures → same decisions)

Design principles:
- All tests use real MemStructureGate, MemStructureRegistry, RuntimeDenyLogger
- No mocks of core logic (fail-fast on integration issues)
- Session-scoped fixtures for isolation
- Immutable audit trail validation
- Binary decision verification (allowed: True/False only)
"""

import json
import pytest
import sys
import tempfile
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Any, Optional
from unittest.mock import Mock, MagicMock, patch

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from mem_structure_gate import MemStructureGate, MemStructureGateDecision
from mem_structure_registry import MemStructureRegistry, MemStructureRecord
from runtime_deny_logger import RuntimeDenyLogger
from denial_reason import DenialReason


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def temp_audit_dir():
    """Create temporary directory for audit files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def mem_registry(temp_audit_dir):
    """Create fresh MemStructureRegistry for test."""
    audit_path = temp_audit_dir / "mem_structures.jsonl"
    return MemStructureRegistry(audit_file_path=str(audit_path))


@pytest.fixture
def deny_logger(temp_audit_dir):
    """Create fresh RuntimeDenyLogger for test."""
    ledger_path = temp_audit_dir / "denials.jsonl"
    return RuntimeDenyLogger(ledger_path=ledger_path)


@pytest.fixture
def mem_gate(mem_registry, deny_logger):
    """Create MemStructureGate with test fixtures."""
    return MemStructureGate(registry=mem_registry, deny_logger=deny_logger)


@pytest.fixture
def portfolio_id():
    """Test portfolio identifier."""
    return "test_portfolio"


@pytest.fixture
def session_id():
    """Test session identifier."""
    return "session_2026-02-18_140000"


@pytest.fixture
def symbol():
    """Test trading symbol."""
    return "ES"


@pytest.fixture
def mem_structure_id():
    """Test MEM structure identifier."""
    return "HH_CONFIRMED_20260218_140000"


# ============================================================================
# Unit Tests: Gate Interface Conformance
# ============================================================================


class TestGateInterfaceConformance:
    """Verify MemStructureGate implements required interface."""

    def test_evaluate_method_exists(self, mem_gate):
        """Gate has evaluate method."""
        assert hasattr(mem_gate, "evaluate")
        assert callable(mem_gate.evaluate)

    def test_evaluate_returns_decision(
        self, mem_gate, portfolio_id, session_id, symbol, mem_structure_id
    ):
        """evaluate() returns MemStructureGateDecision object."""
        decision = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )
        assert isinstance(decision, MemStructureGateDecision)

    def test_decision_has_required_fields(
        self, mem_gate, portfolio_id, session_id, symbol, mem_structure_id
    ):
        """Decision object has all required fields."""
        decision = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )
        assert hasattr(decision, "allowed")
        assert hasattr(decision, "reason")
        assert hasattr(decision, "portfolio_id")
        assert hasattr(decision, "symbol")
        assert hasattr(decision, "mem_structure_id")
        assert hasattr(decision, "session_id")
        assert hasattr(decision, "prior_trade_id")

    def test_decision_is_frozen(
        self, mem_gate, portfolio_id, session_id, symbol, mem_structure_id
    ):
        """Decision object is immutable (frozen dataclass)."""
        decision = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )
        with pytest.raises(AttributeError):
            decision.allowed = False  # Should not be able to modify

    def test_record_structure_traded_method_exists(self, mem_gate):
        """Gate has record_structure_traded method."""
        assert hasattr(mem_gate, "record_structure_traded")
        assert callable(mem_gate.record_structure_traded)

    def test_record_structure_traded_accepts_parameters(
        self, mem_gate, portfolio_id, session_id, symbol, mem_structure_id
    ):
        """record_structure_traded accepts required parameters."""
        # Should not raise
        mem_gate.record_structure_traded(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
            trade_id="TEST_TRADE_001",
        )


# ============================================================================
# Unit Tests: Duplicate Prevention Logic
# ============================================================================


class TestDuplicatePrevention:
    """Test core duplicate prevention logic."""

    def test_first_structure_allowed(
        self, mem_gate, portfolio_id, session_id, symbol, mem_structure_id
    ):
        """First trade on structure is ALLOWED."""
        decision = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )
        assert decision.allowed is True
        assert "cleared for trading" in decision.reason

    def test_second_structure_denied_after_record(
        self, mem_gate, portfolio_id, session_id, symbol, mem_structure_id
    ):
        """Second trade on same structure is DENIED after record."""
        # Record first trade
        mem_gate.record_structure_traded(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
            trade_id="FIRST_TRADE_001",
        )

        # Second evaluation should DENY
        decision = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )
        assert decision.allowed is False
        assert "already traded" in decision.reason

    def test_different_structure_allowed_after_deny(
        self, mem_gate, portfolio_id, session_id, symbol
    ):
        """Different structure is ALLOWED even if first structure traded."""
        mem_structure_id_1 = "STRUCT_001"
        mem_structure_id_2 = "STRUCT_002"

        # Record first structure
        mem_gate.record_structure_traded(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id_1,
            session_id=session_id,
            trade_id="FIRST_TRADE",
        )

        # Deny decision for first structure
        decision1 = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id_1,
            session_id=session_id,
        )
        assert decision1.allowed is False

        # Allow decision for second structure
        decision2 = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id_2,
            session_id=session_id,
        )
        assert decision2.allowed is True

    def test_different_symbol_allowed_after_deny(
        self, mem_gate, portfolio_id, session_id, mem_structure_id
    ):
        """Same structure on different symbol is ALLOWED."""
        symbol_1 = "ES"
        symbol_2 = "NQ"

        # Record first symbol
        mem_gate.record_structure_traded(
            portfolio_id=portfolio_id,
            symbol=symbol_1,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
            trade_id="FIRST_TRADE",
        )

        # Deny for first symbol
        decision1 = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol_1,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )
        assert decision1.allowed is False

        # Allow for different symbol
        decision2 = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol_2,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )
        assert decision2.allowed is True

    def test_different_portfolio_allowed_after_deny(
        self, mem_gate, session_id, symbol, mem_structure_id
    ):
        """Same structure in different portfolio is ALLOWED."""
        portfolio_1 = "portfolio_a"
        portfolio_2 = "portfolio_b"

        # Record first portfolio
        mem_gate.record_structure_traded(
            portfolio_id=portfolio_1,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
            trade_id="FIRST_TRADE",
        )

        # Deny for first portfolio
        decision1 = mem_gate.evaluate(
            portfolio_id=portfolio_1,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )
        assert decision1.allowed is False

        # Allow for different portfolio
        decision2 = mem_gate.evaluate(
            portfolio_id=portfolio_2,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )
        assert decision2.allowed is True

    def test_different_session_allowed_after_deny(
        self, mem_gate, portfolio_id, symbol, mem_structure_id
    ):
        """Same structure in different session is ALLOWED."""
        session_1 = "session_2026-02-18_140000"
        session_2 = "session_2026-02-19_140000"

        # Record first session
        mem_gate.record_structure_traded(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_1,
            trade_id="FIRST_TRADE",
        )

        # Deny for first session
        decision1 = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_1,
        )
        assert decision1.allowed is False

        # Allow for different session
        decision2 = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_2,
        )
        assert decision2.allowed is True


# ============================================================================
# Unit Tests: Registry Integration
# ============================================================================


class TestRegistryIntegration:
    """Test integration with MemStructureRegistry."""

    def test_registry_records_structure(
        self, mem_gate, mem_registry, portfolio_id, session_id, symbol, mem_structure_id
    ):
        """Registry records traded structure after record_structure_traded."""
        mem_gate.record_structure_traded(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
            trade_id="TEST_TRADE_001",
        )

        # Verify registry knows about it
        traded = mem_registry.has_been_traded(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )
        assert traded is True

    def test_registry_audit_file_created(
        self, mem_gate, mem_registry, portfolio_id, session_id, symbol, mem_structure_id
    ):
        """Registry creates audit file after record_structure_traded."""
        # Use the registry's audit path (already created by fixture)
        audit_path = mem_registry.audit_file_path

        mem_gate.record_structure_traded(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
            trade_id="TEST_TRADE_001",
        )

        # Audit file should have entry
        assert audit_path.exists()
        with open(audit_path, "r") as f:
            lines = f.readlines()
            assert len(lines) > 0

            # Parse last entry
            entry = json.loads(lines[-1])
            assert entry["portfolio_id"] == portfolio_id
            assert entry["symbol"] == symbol
            assert entry["mem_structure_id"] == mem_structure_id
            assert entry["session_id"] == session_id
            assert entry["trade_id"] == "TEST_TRADE_001"

    def test_registry_session_isolation(
        self, mem_gate, mem_registry, portfolio_id, symbol, mem_structure_id
    ):
        """Registry isolates structures by session."""
        session_1 = "session_1"
        session_2 = "session_2"

        # Record in session 1
        mem_gate.record_structure_traded(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_1,
            trade_id="TRADE_1",
        )

        # Verify: structure traded in session 1
        assert mem_registry.has_been_traded(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_1,
        )

        # Verify: structure NOT traded in session 2
        assert not mem_registry.has_been_traded(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_2,
        )


# ============================================================================
# Unit Tests: Denial Logging
# ============================================================================


class TestDenialLogging:
    """Test integration with RuntimeDenyLogger."""

    def test_denial_logged_when_duplicate(
        self, mem_gate, deny_logger, portfolio_id, session_id, symbol, mem_structure_id
    ):
        """Denial is logged to RuntimeDenyLogger when duplicate detected."""
        # Record first trade
        mem_gate.record_structure_traded(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
            trade_id="FIRST_TRADE",
        )

        # Attempt second trade (should deny and log)
        decision = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )

        # Verify denial logged
        assert decision.allowed is False
        denials = deny_logger.query_denials(
            reason_code="DUPLICATE_SIGNAL_SAME_MEM"
        )
        assert len(denials) >= 1

    def test_denial_includes_correct_metadata(
        self, mem_gate, deny_logger, portfolio_id, session_id, symbol, mem_structure_id
    ):
        """Denial log entry includes correct metadata."""
        mem_gate.record_structure_traded(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
            trade_id="ORIGINAL_TRADE",
        )

        decision = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )

        # Verify denial entry
        denials = deny_logger.query_denials(
            gate_name="MemStructureGate",
            reason_code="DUPLICATE_SIGNAL_SAME_MEM",
        )
        assert len(denials) >= 1

        denial = denials[0]
        assert denial["gate_name"] == "MemStructureGate"
        assert denial["reason_code"] == "DUPLICATE_SIGNAL_SAME_MEM"
        assert denial["portfolio_id"] == portfolio_id
        assert denial["symbol"] == symbol
        assert "metadata" in denial
        assert denial["metadata"]["mem_structure_id"] == mem_structure_id

    def test_denial_includes_prior_trade_reference(
        self, mem_gate, deny_logger, portfolio_id, session_id, symbol, mem_structure_id
    ):
        """Denial log includes reference to prior trade ID."""
        prior_trade_id = "PRIOR_TRADE_123"

        mem_gate.record_structure_traded(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
            trade_id=prior_trade_id,
        )

        decision = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )

        # Verify prior_trade_id in metadata
        denials = deny_logger.query_denials(
            reason_code="DUPLICATE_SIGNAL_SAME_MEM"
        )
        assert len(denials) >= 1

        denial = denials[0]
        assert denial["metadata"]["prior_trade_id"] == prior_trade_id

    def test_allow_not_logged(
        self, mem_gate, deny_logger, portfolio_id, session_id, symbol, mem_structure_id
    ):
        """Allow decision does NOT create a denial entry."""
        decision = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )

        assert decision.allowed is True

        # No denial should be logged
        denials = deny_logger.query_denials(
            gate_name="MemStructureGate"
        )
        assert len(denials) == 0


# ============================================================================
# Unit Tests: Edge Cases
# ============================================================================


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_empty_structure_id(self, mem_gate, portfolio_id, session_id, symbol):
        """Gate handles empty structure ID."""
        decision = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id="",  # Empty
            session_id=session_id,
        )
        assert decision.allowed is True

    def test_very_long_structure_id(self, mem_gate, portfolio_id, session_id, symbol):
        """Gate handles very long structure ID."""
        long_id = "X" * 1000
        decision = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=long_id,
            session_id=session_id,
        )
        assert decision.allowed is True

    def test_special_characters_in_structure_id(
        self, mem_gate, portfolio_id, session_id, symbol
    ):
        """Gate handles special characters in structure ID."""
        special_id = "STRUCT_$#@!_2026-02-18"
        decision = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=special_id,
            session_id=session_id,
        )
        assert decision.allowed is True

    def test_unicode_in_structure_id(self, mem_gate, portfolio_id, session_id, symbol):
        """Gate handles unicode characters in structure ID."""
        unicode_id = "STRUCT_日本語_2026"
        decision = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=unicode_id,
            session_id=session_id,
        )
        assert decision.allowed is True

    def test_multiple_structures_same_session(
        self, mem_gate, portfolio_id, session_id, symbol
    ):
        """Gate tracks multiple structures in same session."""
        structures = [f"STRUCT_{i:04d}" for i in range(5)]

        for struct_id in structures:
            decision = mem_gate.evaluate(
                portfolio_id=portfolio_id,
                symbol=symbol,
                mem_structure_id=struct_id,
                session_id=session_id,
            )
            assert decision.allowed is True

            mem_gate.record_structure_traded(
                portfolio_id=portfolio_id,
                symbol=symbol,
                mem_structure_id=struct_id,
                session_id=session_id,
                trade_id=f"TRADE_{struct_id}",
            )

        # All should now deny
        for struct_id in structures:
            decision = mem_gate.evaluate(
                portfolio_id=portfolio_id,
                symbol=symbol,
                mem_structure_id=struct_id,
                session_id=session_id,
            )
            assert decision.allowed is False

    def test_rapid_sequential_evaluations(
        self, mem_gate, portfolio_id, session_id, symbol, mem_structure_id
    ):
        """Gate handles rapid sequential evaluations."""
        for _ in range(100):
            decision = mem_gate.evaluate(
                portfolio_id=portfolio_id,
                symbol=symbol,
                mem_structure_id=mem_structure_id,
                session_id=session_id,
            )
            assert decision.allowed is True

    def test_decision_reason_string_not_empty(
        self, mem_gate, portfolio_id, session_id, symbol, mem_structure_id
    ):
        """Decision reason is always non-empty."""
        decision = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )
        assert decision.reason is not None
        assert len(decision.reason) > 0

    def test_prior_trade_id_none_when_allowed(
        self, mem_gate, portfolio_id, session_id, symbol, mem_structure_id
    ):
        """prior_trade_id is None when decision is allowed."""
        decision = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )
        assert decision.allowed is True
        assert decision.prior_trade_id is None

    def test_prior_trade_id_not_none_when_denied(
        self, mem_gate, portfolio_id, session_id, symbol, mem_structure_id
    ):
        """prior_trade_id is not None when decision is denied."""
        trade_id = "RECORDED_TRADE_001"
        mem_gate.record_structure_traded(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
            trade_id=trade_id,
        )

        decision = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )
        assert decision.allowed is False
        assert decision.prior_trade_id == trade_id


# ============================================================================
# Unit Tests: Deterministic Behavior
# ============================================================================


class TestDeterministicBehavior:
    """Test deterministic (same input → same output) behavior."""

    def test_same_structure_same_decision(
        self, mem_gate, portfolio_id, session_id, symbol, mem_structure_id
    ):
        """Same structure evaluated twice gives same decision."""
        decision1 = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )

        decision2 = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )

        assert decision1.allowed == decision2.allowed
        assert decision1.reason == decision2.reason
        assert decision1.prior_trade_id == decision2.prior_trade_id

    def test_same_denied_structure_same_decision(
        self, mem_gate, portfolio_id, session_id, symbol, mem_structure_id
    ):
        """Same denied structure evaluated twice gives same decision."""
        mem_gate.record_structure_traded(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
            trade_id="TRADE_001",
        )

        decision1 = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )

        decision2 = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )

        assert decision1.allowed == decision2.allowed
        assert decision1.allowed is False
        assert decision1.reason == decision2.reason

    def test_multiple_gates_same_registry_consistent(
        self, mem_registry, deny_logger, portfolio_id, session_id, symbol, mem_structure_id
    ):
        """Multiple gates sharing same registry are consistent."""
        gate1 = MemStructureGate(registry=mem_registry, deny_logger=deny_logger)
        gate2 = MemStructureGate(registry=mem_registry, deny_logger=deny_logger)

        # Record through gate1
        gate1.record_structure_traded(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
            trade_id="TRADE_001",
        )

        # Evaluate through gate2 should deny
        decision = gate2.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )
        assert decision.allowed is False


# ============================================================================
# Unit Tests: Decision Field Validation
# ============================================================================


class TestDecisionFieldValidation:
    """Test decision field values are correct."""

    def test_decision_fields_match_input(
        self, mem_gate, portfolio_id, session_id, symbol, mem_structure_id
    ):
        """Decision fields match input parameters."""
        decision = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )

        assert decision.portfolio_id == portfolio_id
        assert decision.symbol == symbol
        assert decision.mem_structure_id == mem_structure_id
        assert decision.session_id == session_id

    def test_decision_allowed_is_boolean(
        self, mem_gate, portfolio_id, session_id, symbol, mem_structure_id
    ):
        """Decision.allowed is always boolean (True/False, never None)."""
        decision = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )
        assert isinstance(decision.allowed, bool)
        assert decision.allowed in (True, False)

    def test_decision_reason_is_string(
        self, mem_gate, portfolio_id, session_id, symbol, mem_structure_id
    ):
        """Decision.reason is always a string."""
        decision = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )
        assert isinstance(decision.reason, str)


# ============================================================================
# Integration Tests
# ============================================================================


class TestIntegration:
    """Integration tests with full gate stack."""

    def test_gate_deny_logger_record_lookup(
        self, mem_gate, deny_logger, portfolio_id, session_id, symbol, mem_structure_id
    ):
        """End-to-end: gate denial → logger entry → query result."""
        # Record first trade
        mem_gate.record_structure_traded(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
            trade_id="TRADE_001",
        )

        # Make denial decision
        decision = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )

        # Query logger for denial
        denials = deny_logger.query_denials(
            gate_name="MemStructureGate",
            reason_code="DUPLICATE_SIGNAL_SAME_MEM",
            symbol=symbol,
        )

        assert len(denials) >= 1
        assert denials[0]["gate_name"] == "MemStructureGate"
        assert denials[0]["reason_code"] == "DUPLICATE_SIGNAL_SAME_MEM"

    def test_workflow_allow_record_deny(
        self,
        mem_gate,
        portfolio_id,
        session_id,
        symbol,
        mem_structure_id,
    ):
        """Workflow: ALLOW → record → DENY."""
        # Step 1: ALLOW
        decision1 = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )
        assert decision1.allowed is True

        # Step 2: Record
        mem_gate.record_structure_traded(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
            trade_id="WORKFLOW_TRADE",
        )

        # Step 3: DENY
        decision2 = mem_gate.evaluate(
            portfolio_id=portfolio_id,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )
        assert decision2.allowed is False

    def test_cross_portfolio_isolation(self, mem_gate, session_id, symbol, mem_structure_id):
        """Different portfolios maintain separate structure tracking."""
        portfolio_a = "portfolio_a"
        portfolio_b = "portfolio_b"

        # Portfolio A: ALLOW, RECORD, DENY
        decision_a1 = mem_gate.evaluate(
            portfolio_id=portfolio_a,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )
        assert decision_a1.allowed is True

        mem_gate.record_structure_traded(
            portfolio_id=portfolio_a,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
            trade_id="TRADE_A",
        )

        decision_a2 = mem_gate.evaluate(
            portfolio_id=portfolio_a,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )
        assert decision_a2.allowed is False

        # Portfolio B: ALLOW (separate scope)
        decision_b1 = mem_gate.evaluate(
            portfolio_id=portfolio_b,
            symbol=symbol,
            mem_structure_id=mem_structure_id,
            session_id=session_id,
        )
        assert decision_b1.allowed is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
