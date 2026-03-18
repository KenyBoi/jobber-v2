#!/usr/bin/env python3
"""
Regression Tests: PositionLimitGate Fail-Closed Behavior

Tests that verify the gate DENIES (not silently allows) when:
1. position_ledger is None
2. position_ledger.get_active_positions() raises an exception
3. FuturesPositionLedger.reload_positions() fails (preserves in-memory state)
4. Ledger file disappears (preserves in-memory state)

Root cause analysis (2026-02-16):
  The PositionLimitGate allowed 1000+ contracts because:
  - reload_positions() cleared in-memory positions on failure (self.positions = {})
  - _load_positions() failed silently after the clear
  - get_active_positions() returned [] (empty) to the gate
  - Gate saw 0 contracts and ALLOWED unlimited entries

These tests ensure the fix holds: fail-closed, never fail-open.
"""

import json
import os
import sys
import tempfile
import time
import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from runner_gates import PositionLimitGate, RunnerGateResult


# ============================================================================
# PositionLimitGate: Fail-Closed Guards
# ============================================================================

class TestPositionLimitGateFailClosed:
    """Verify PositionLimitGate DENIES when it cannot verify position counts."""

    def setup_method(self):
        self.gate = PositionLimitGate()

    def test_none_ledger_denies(self):
        """Gate MUST deny when position_ledger is None (fail-closed)."""
        result = self.gate.evaluate(
            strategy_name="test_strategy[MES]",
            position_ledger=None,
            max_contracts_per_strategy=1,
            symbol="MES",
            max_contracts_per_symbol=10,
        )
        assert result.allowed is False
        assert "None" in result.reason or "fail-closed" in result.reason

    def test_get_active_positions_raises_denies(self):
        """Gate MUST deny when get_active_positions() throws (fail-closed)."""
        mock_ledger = Mock()
        mock_ledger.get_active_positions.side_effect = RuntimeError("database locked")

        result = self.gate.evaluate(
            strategy_name="test_strategy[MES]",
            position_ledger=mock_ledger,
            max_contracts_per_strategy=1,
            symbol="MES",
            max_contracts_per_symbol=10,
        )
        assert result.allowed is False
        assert "fail-closed" in result.reason.lower() or "failed" in result.reason.lower()

    def test_get_active_positions_raises_attribute_error_denies(self):
        """Gate MUST deny when ledger has no get_active_positions method."""
        mock_ledger = Mock(spec=[])  # Empty spec = no methods

        result = self.gate.evaluate(
            strategy_name="test_strategy[MES]",
            position_ledger=mock_ledger,
            max_contracts_per_strategy=1,
            symbol="MES",
            max_contracts_per_symbol=10,
        )
        assert result.allowed is False

    def test_normal_operation_allows(self):
        """Gate allows entry when ledger shows 0 positions for this strategy."""
        mock_ledger = Mock()
        mock_ledger.get_active_positions.return_value = []

        result = self.gate.evaluate(
            strategy_name="test_strategy[MES]",
            position_ledger=mock_ledger,
            max_contracts_per_strategy=1,
            symbol="MES",
            max_contracts_per_symbol=10,
        )
        assert result.allowed is True

    def test_per_strategy_limit_denies(self):
        """Gate denies when strategy already has max contracts."""
        mock_position = Mock()
        mock_position.contracts = 1
        mock_position.symbol = "MES"

        mock_ledger = Mock()
        # First call: per-strategy check returns 1 position
        # Second call: per-symbol check returns 1 position
        mock_ledger.get_active_positions.side_effect = [
            [mock_position],  # strategy check
            [mock_position],  # symbol check (would not reach due to short-circuit)
        ]

        result = self.gate.evaluate(
            strategy_name="test_strategy[MES]",
            position_ledger=mock_ledger,
            max_contracts_per_strategy=1,
            symbol="MES",
            max_contracts_per_symbol=10,
        )
        assert result.allowed is False
        assert "per-strategy limit" in result.reason

    def test_per_symbol_limit_denies(self):
        """Gate denies when symbol has too many contracts across all strategies."""
        mock_position_a = Mock()
        mock_position_a.contracts = 5
        mock_position_a.symbol = "MES"

        mock_position_b = Mock()
        mock_position_b.contracts = 5
        mock_position_b.symbol = "MES"

        mock_ledger = Mock()
        mock_ledger.get_active_positions.side_effect = [
            [],  # strategy check: this strategy has 0
            [mock_position_a, mock_position_b],  # symbol check: 10 contracts total
        ]

        result = self.gate.evaluate(
            strategy_name="test_strategy[MES]",
            position_ledger=mock_ledger,
            max_contracts_per_strategy=1,
            symbol="MES",
            max_contracts_per_symbol=10,
        )
        assert result.allowed is False
        assert "per-symbol limit" in result.reason


# ============================================================================
# FuturesPositionLedger: Fail-Closed Reload
# ============================================================================

class TestFuturesPositionLedgerFailClosed:
    """Verify ledger preserves in-memory state when reload fails."""

    def setup_method(self):
        # Create a temp dir for test ledger files
        self.temp_dir = tempfile.mkdtemp()
        self.ledger_path = os.path.join(self.temp_dir, "test_positions.jsonl")

    def teardown_method(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _write_position_record(self, position_id, symbol, state, strategy_name, contracts=1):
        """Write a position record to the test ledger file."""
        record = {
            "position_id": position_id,
            "symbol": symbol,
            "side": "BUY",
            "contracts": contracts,
            "entry_price": 5000.0,
            "entry_timestamp_utc": time.time(),
            "state": state,
            "session_type": "GLOBEX",
            "strategy_name": strategy_name,
        }
        with open(self.ledger_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    @patch("market_hours.get_session_type", return_value="GLOBEX")
    def test_reload_preserves_state_when_file_disappears(self, mock_session):
        """If ledger file disappears, in-memory positions MUST be preserved."""
        from futures_position_ledger import FuturesPositionLedger

        # Write an OPEN position
        self._write_position_record("pos-1", "MES", "OPEN", "test_strat[MES]")

        # Initialize ledger — loads the position
        ledger = FuturesPositionLedger(ledger_path=self.ledger_path)
        active = ledger.get_active_positions()
        assert len(active) == 1, "Should have 1 active position after init"

        # DELETE the file
        os.unlink(self.ledger_path)
        assert not os.path.exists(self.ledger_path)

        # Reload — file is missing
        ledger.reload_positions()

        # CRITICAL: In-memory state MUST be preserved (fail-closed)
        active_after = ledger.get_active_positions()
        assert len(active_after) == 1, (
            f"FAIL-OPEN BUG: File disappeared but in-memory positions were cleared! "
            f"Expected 1 active position, got {len(active_after)}. "
            f"This would allow unlimited entries through the gate."
        )

    @patch("market_hours.get_session_type", return_value="GLOBEX")
    def test_reload_preserves_state_on_io_error(self, mock_session):
        """If reload encounters an IO error, in-memory positions MUST be preserved."""
        from futures_position_ledger import FuturesPositionLedger

        # Write an OPEN position
        self._write_position_record("pos-1", "MES", "OPEN", "test_strat[MES]")

        # Initialize ledger
        ledger = FuturesPositionLedger(ledger_path=self.ledger_path)
        active = ledger.get_active_positions()
        assert len(active) == 1

        # Force a reload with a corrupt file (trigger exception in incremental sync)
        # Write corrupt data to force a full reload attempt
        with open(self.ledger_path, "a") as f:
            f.write("THIS IS NOT VALID JSON AND WILL CAUSE ISSUES\n")

        # The incremental sync should handle this gracefully
        ledger.reload_positions()

        # In-memory state MUST still show the position
        active_after = ledger.get_active_positions()
        assert len(active_after) >= 1, (
            f"FAIL-OPEN BUG: IO error during reload cleared positions! "
            f"Expected >= 1 active position, got {len(active_after)}."
        )

    @patch("market_hours.get_session_type", return_value="GLOBEX")
    def test_load_positions_safe_returns_dict_on_success(self, mock_session):
        """_load_positions_safe returns a dict on success, not None."""
        from futures_position_ledger import FuturesPositionLedger

        self._write_position_record("pos-1", "MES", "OPEN", "test_strat[MES]")

        ledger = FuturesPositionLedger(ledger_path=self.ledger_path)
        result = ledger._load_positions_safe()

        assert result is not None
        assert "MES" in result
        assert len(result["MES"]) == 1

    @patch("market_hours.get_session_type", return_value="GLOBEX")
    def test_load_positions_safe_returns_none_on_missing_file(self, mock_session):
        """_load_positions_safe returns None when file is missing."""
        from futures_position_ledger import FuturesPositionLedger

        # Create ledger with empty file, then delete
        with open(self.ledger_path, "w") as f:
            pass
        ledger = FuturesPositionLedger(ledger_path=self.ledger_path)
        os.unlink(self.ledger_path)

        result = ledger._load_positions_safe()
        assert result is None


# ============================================================================
# Integration: Full Gate Stack with Fail-Closed Ledger
# ============================================================================

class TestGateStackIntegrationFailClosed:
    """End-to-end test: gate stack DENIES when ledger is broken."""

    def test_position_limit_gate_with_broken_ledger_in_stack(self):
        """Full gate stack evaluation DENIES when ledger raises."""
        from final_gate_stack import FinalGateStack, GateDecision

        mock_ledger = Mock()
        mock_ledger.get_active_positions.side_effect = RuntimeError("file corrupted")

        stack = FinalGateStack(
            position_limit_gate=PositionLimitGate(),
        )

        decision = stack.evaluate_admission(
            strategy_name="test_strat[MES]",
            position_ledger=mock_ledger,
            max_contracts_per_strategy=1,
            max_contracts_per_symbol=10,
            symbol="MES",
            enable_exit_engine=True,
        )

        # The gate should either DENY or ERROR — never ALLOW
        assert decision.status != GateDecision.ALLOW, (
            f"FAIL-OPEN BUG: Gate stack returned ALLOW despite broken ledger! "
            f"Status: {decision.status}, Blocking gate: {decision.blocking_gate}"
        )

    def test_position_limit_gate_with_none_ledger_in_stack(self):
        """Full gate stack evaluation DENIES when ledger is None."""
        from final_gate_stack import FinalGateStack, GateDecision

        stack = FinalGateStack(
            position_limit_gate=PositionLimitGate(),
        )

        decision = stack.evaluate_admission(
            strategy_name="test_strat[MES]",
            position_ledger=None,
            max_contracts_per_strategy=1,
            max_contracts_per_symbol=10,
            symbol="MES",
            enable_exit_engine=True,
        )

        # Should DENY because position_ledger is None
        assert decision.status != GateDecision.ALLOW, (
            f"FAIL-OPEN BUG: Gate stack returned ALLOW with None ledger! "
            f"Status: {decision.status}"
        )
