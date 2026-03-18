#!/usr/bin/env python3
"""
Risk Integrity Crash Simulation Tests

Scenarios:
  - Exit engine halted mid-position
  - Verify protection policy would have prevented unprotected entries
  - Verify metrics collector reports correct state

Uses temp ledger dir + mock broker API (no real API calls in CI).
"""

import json
import sys
import time
import tempfile
import pytest
from pathlib import Path

sys.path.insert(0, '/opt/algotrendy')

from broker_capabilities import BrokerCapabilities
from protective_exit import ProtectiveExitManager
from exit_retry_manager import ExitRetryManager
from reconciliation_actions import ReconciliationRepairer
from risk_integrity_metrics import RiskIntegrityCollector
from futures_position_ledger import FuturesPositionLedger, Position


class TestCrashScenarioBrokerRequired:
    """
    Scenario: exit engine halted mid-position, BROKER_REQUIRED mode.
    If broker doesn't support stops, entry should have been denied.
    """

    def test_entry_denied_without_broker_support(self):
        """With BROKER_REQUIRED + no support, entry never happens."""
        bc = BrokerCapabilities(
            protection_mode="BROKER_REQUIRED",
            broker_protection_supported=False,
            unsafe_allow_local_exits=False,
        )
        allowed, reason = ProtectiveExitManager.check_entry_permission(bc)
        assert allowed is False
        assert "DENY" in reason

    def test_entry_allowed_with_broker_support(self):
        """With BROKER_REQUIRED + support, entry is allowed."""
        bc = BrokerCapabilities(
            protection_mode="BROKER_REQUIRED",
            broker_protection_supported=True,
        )
        allowed, _ = ProtectiveExitManager.check_entry_permission(bc)
        assert allowed is True


class TestCrashScenarioLocalAllowed:
    """
    Scenario: LOCAL_ALLOWED mode, position open, exit engine stops.
    Position should be flagged as unprotected in metrics.
    """

    def test_unprotected_position_detected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "positions.jsonl"
            ledger = FuturesPositionLedger(ledger_path=str(ledger_path))

            # Open position with no protection metadata
            ledger.open_position(
                symbol="MES", side="BUY", contracts=1.0,
                entry_price=5000.0, entry_timestamp_utc=time.time(),
            )

            bc = BrokerCapabilities(protection_mode="LOCAL_ALLOWED")
            metrics = RiskIntegrityCollector.collect(ledger=ledger, capabilities=bc)

            assert metrics["positions_open_count"] == 1
            assert metrics["positions_unprotected_count"] == 1
            assert metrics["positions_protected_count"] == 0

    def test_protected_position_counted(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "positions.jsonl"
            ledger = FuturesPositionLedger(ledger_path=str(ledger_path))

            # Open position
            pos = ledger.open_position(
                symbol="MES", side="BUY", contracts=1.0,
                entry_price=5000.0, entry_timestamp_utc=time.time(),
            )

            # Simulate protection placement
            from protective_exit import ProtectionResult
            result = ProtectionResult(
                stop_order_id="TS-123",
                target_order_id="TS-124",
                status="PLACED",
            )
            ProtectiveExitManager.update_position_protection(
                ledger, pos.position_id, result
            )

            metrics = RiskIntegrityCollector.collect(ledger=ledger)
            assert metrics["positions_protected_count"] == 1
            assert metrics["positions_unprotected_count"] == 0


class TestCrashRecoveryRetryState:
    """Test that retry state survives simulated crash."""

    def test_retry_state_survives_restart(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "retry_state.json"

            # Simulate: exit fails, retry scheduled
            rm1 = ExitRetryManager(
                max_attempts=10, max_seconds=300,
                state_path=str(state_path),
            )
            rm1.record_failure("pos-crash", "MES", "SELL", 1.0, "SL")
            assert rm1.get_active_count() == 1

            # Simulate crash: create new manager from same file
            rm2 = ExitRetryManager(
                max_attempts=10, max_seconds=300,
                state_path=str(state_path),
            )
            assert "pos-crash" in rm2._retries
            assert rm2._retries["pos-crash"].attempt_count == 1
            assert rm2._retries["pos-crash"].symbol == "MES"


class TestMetricsCollectorIntegration:
    """Test metrics collector with all components."""

    def test_full_metrics_collection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "positions.jsonl"
            state_path = Path(tmpdir) / "retry_state.json"
            events_path = Path(tmpdir) / "events.jsonl"

            ledger = FuturesPositionLedger(ledger_path=str(ledger_path))
            rm = ExitRetryManager(
                max_attempts=10, max_seconds=300,
                state_path=str(state_path),
            )
            repairer = ReconciliationRepairer(events_path=str(events_path))
            bc = BrokerCapabilities(
                protection_mode="BROKER_REQUIRED",
                broker_protection_supported=False,
            )

            # Create some state
            ledger.open_position(
                symbol="MES", side="BUY", contracts=1.0,
                entry_price=5000.0, entry_timestamp_utc=time.time(),
            )
            rm.record_failure("pos-1", "MES", "SELL", 1.0, "SL")

            metrics = RiskIntegrityCollector.collect(
                ledger=ledger,
                retry_manager=rm,
                repairer=repairer,
                capabilities=bc,
            )

            assert metrics["positions_open_count"] == 1
            assert metrics["positions_unprotected_count"] == 1
            assert metrics["exit_retry_active_count"] == 1
            assert metrics["exit_retry_total_count"] == 1
            assert metrics["protection_mode"] == "BROKER_REQUIRED"
            assert metrics["broker_protection_supported"] is False

    def test_empty_system_metrics(self):
        """All components present but no state -> safe defaults."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "positions.jsonl"
            state_path = Path(tmpdir) / "retry_state.json"
            events_path = Path(tmpdir) / "events.jsonl"

            ledger = FuturesPositionLedger(ledger_path=str(ledger_path))
            rm = ExitRetryManager(state_path=str(state_path))
            repairer = ReconciliationRepairer(events_path=str(events_path))
            bc = BrokerCapabilities()

            metrics = RiskIntegrityCollector.collect(
                ledger=ledger, retry_manager=rm,
                repairer=repairer, capabilities=bc,
            )

            assert metrics["positions_open_count"] == 0
            assert metrics["positions_unprotected_count"] == 0
            assert metrics["exit_retry_active_count"] == 0
            assert metrics["reconciliation_repairs_count"] == 0

    def test_no_components_returns_defaults(self):
        """No components provided -> safe defaults."""
        metrics = RiskIntegrityCollector.collect()
        assert metrics["positions_open_count"] == 0
        assert metrics["protection_mode"] == "UNKNOWN"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
