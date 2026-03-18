#!/usr/bin/env python3
"""
Tests for ReconciliationRepairer — LEDGER-ONLY corrective reconciliation.

Covers:
  - Case 1: broker > ledger -> LOG ONLY (no position created, no broker orders)
  - Case 2: ledger > broker -> force_close_by_reconciliation (ledger-only)
  - Circuit breaker: max repairs per cycle
  - Startup cooldown: no repairs for first 120s
  - Repair events logged to JSONL
"""

import json
import sys
import time
import tempfile
import pytest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reconciliation_actions import (
    ReconciliationRepairer,
    RepairAction,
    MAX_REPAIRS_PER_CYCLE,
    STARTUP_COOLDOWN_SECONDS,
)
from futures_position_ledger import FuturesPositionLedger


class TestBrokerHasLedgerDoesnt:
    """Case 1: Broker has positions ledger doesn't know about.

    CRITICAL: Must NEVER create ledger entries or trigger broker orders.
    """

    def test_logs_only_no_position_created(self):
        """Untracked broker positions are logged but never added to ledger."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "positions.jsonl"
            events_path = Path(tmpdir) / "events.jsonl"
            ledger = FuturesPositionLedger(ledger_path=str(ledger_path))
            repairer = ReconciliationRepairer(events_path=str(events_path))
            # Bypass cooldown
            repairer._init_time = time.time() - STARTUP_COOLDOWN_SECONDS - 1

            result = repairer.repair_broker_has_ledger_doesnt("MES", 5, ledger)

            assert result.success is True
            assert result.action == RepairAction.BROKER_UNTRACKED_LOGGED
            # CRITICAL: No position must be created in ledger
            assert len(ledger.get_open_positions(symbol="MES")) == 0
            assert len(ledger.get_active_positions(symbol="MES")) == 0

    def test_event_logged_with_no_action(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            events_path = Path(tmpdir) / "events.jsonl"
            ledger_path = Path(tmpdir) / "positions.jsonl"
            ledger = FuturesPositionLedger(ledger_path=str(ledger_path))
            repairer = ReconciliationRepairer(events_path=str(events_path))
            repairer._init_time = time.time() - STARTUP_COOLDOWN_SECONDS - 1

            repairer.repair_broker_has_ledger_doesnt("MES", 3, ledger)

            with open(events_path, 'r') as f:
                event = json.loads(f.readline())
            assert event['action'] == "BROKER_UNTRACKED_LOGGED"
            assert "NO ACTION TAKEN" in event['detail']

    def test_skipped_during_cooldown(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            events_path = Path(tmpdir) / "events.jsonl"
            ledger_path = Path(tmpdir) / "positions.jsonl"
            ledger = FuturesPositionLedger(ledger_path=str(ledger_path))
            repairer = ReconciliationRepairer(events_path=str(events_path))
            # Don't bypass cooldown — freshly initialized

            result = repairer.repair_broker_has_ledger_doesnt("MES", 5, ledger)

            assert "COOLDOWN" in result.detail
            assert len(ledger.get_open_positions(symbol="MES")) == 0


class TestLedgerHasBrokerDoesnt:
    """Case 2: Ledger says OPEN but broker has nothing.

    Must force-close in ledger WITHOUT going through EXIT_PENDING.
    """

    def test_force_closes_phantom_position(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "positions.jsonl"
            events_path = Path(tmpdir) / "events.jsonl"
            ledger = FuturesPositionLedger(ledger_path=str(ledger_path))
            repairer = ReconciliationRepairer(events_path=str(events_path))
            repairer._init_time = time.time() - STARTUP_COOLDOWN_SECONDS - 1

            # Create an open position (simulating stale ledger)
            pos = ledger.open_position(
                symbol="MNQ", side="SELL", contracts=1.0,
                entry_price=18000.0, entry_timestamp_utc=time.time(),
            )
            assert len(ledger.get_open_positions("MNQ")) == 1

            result = repairer.repair_ledger_has_broker_doesnt("MNQ", 1, ledger)

            assert result.success is True
            assert result.action == RepairAction.LEDGER_CLOSE_PHANTOM
            # Position should be CLOSED, not EXIT_PENDING
            assert len(ledger.get_open_positions("MNQ")) == 0
            assert len(ledger.get_active_positions("MNQ")) == 0

    def test_no_positions_to_close(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "positions.jsonl"
            events_path = Path(tmpdir) / "events.jsonl"
            ledger = FuturesPositionLedger(ledger_path=str(ledger_path))
            repairer = ReconciliationRepairer(events_path=str(events_path))
            repairer._init_time = time.time() - STARTUP_COOLDOWN_SECONDS - 1

            result = repairer.repair_ledger_has_broker_doesnt("MES", 1, ledger)
            assert result.action == RepairAction.LEDGER_CLOSE_PHANTOM
            assert result.success is False  # Nothing to close

    def test_skipped_during_cooldown(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "positions.jsonl"
            events_path = Path(tmpdir) / "events.jsonl"
            ledger = FuturesPositionLedger(ledger_path=str(ledger_path))
            repairer = ReconciliationRepairer(events_path=str(events_path))

            pos = ledger.open_position(
                symbol="MNQ", side="SELL", contracts=1.0,
                entry_price=18000.0, entry_timestamp_utc=time.time(),
            )

            result = repairer.repair_ledger_has_broker_doesnt("MNQ", 1, ledger)

            assert "COOLDOWN" in result.detail
            # Position should still be open — not repaired during cooldown
            assert len(ledger.get_open_positions("MNQ")) == 1


class TestCircuitBreaker:
    """Max repairs per cycle prevents runaway reconciliation."""

    def test_trips_after_max_repairs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "positions.jsonl"
            events_path = Path(tmpdir) / "events.jsonl"
            ledger = FuturesPositionLedger(ledger_path=str(ledger_path))
            repairer = ReconciliationRepairer(events_path=str(events_path))
            repairer._init_time = time.time() - STARTUP_COOLDOWN_SECONDS - 1

            # Create more positions than the circuit breaker allows
            for i in range(MAX_REPAIRS_PER_CYCLE + 5):
                ledger.open_position(
                    symbol="MES", side="BUY", contracts=1.0,
                    entry_price=5000.0, entry_timestamp_utc=time.time(),
                )

            result = repairer.repair_ledger_has_broker_doesnt(
                "MES", MAX_REPAIRS_PER_CYCLE + 5, ledger
            )

            # Should have closed at most MAX_REPAIRS_PER_CYCLE
            remaining_open = len(ledger.get_open_positions("MES"))
            assert remaining_open >= 5  # At least 5 not closed

    def test_reset_cycle_count(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            events_path = Path(tmpdir) / "events.jsonl"
            repairer = ReconciliationRepairer(events_path=str(events_path))
            repairer._cycle_repair_count = MAX_REPAIRS_PER_CYCLE

            assert repairer.is_circuit_breaker_tripped() is True
            repairer.reset_cycle_count()
            assert repairer.is_circuit_breaker_tripped() is False


class TestRepairEvents:
    """Test repair event logging."""

    def test_repair_count_increments(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            events_path = Path(tmpdir) / "events.jsonl"
            ledger_path = Path(tmpdir) / "positions.jsonl"
            ledger = FuturesPositionLedger(ledger_path=str(ledger_path))
            repairer = ReconciliationRepairer(events_path=str(events_path))
            repairer._init_time = time.time() - STARTUP_COOLDOWN_SECONDS - 1

            assert repairer.get_repair_count() == 0
            repairer.repair_broker_has_ledger_doesnt("MES", 1, ledger)
            assert repairer.get_repair_count() == 1

    def test_event_has_required_fields(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            events_path = Path(tmpdir) / "events.jsonl"
            ledger_path = Path(tmpdir) / "positions.jsonl"
            ledger = FuturesPositionLedger(ledger_path=str(ledger_path))
            repairer = ReconciliationRepairer(events_path=str(events_path))
            repairer._init_time = time.time() - STARTUP_COOLDOWN_SECONDS - 1

            repairer.repair_broker_has_ledger_doesnt("MES", 1, ledger)

            with open(events_path, 'r') as f:
                event = json.loads(f.readline())

            assert 'repair_id' in event
            assert 'timestamp_utc' in event
            assert 'action' in event
            assert 'symbol' in event
            assert 'success' in event
            assert 'detail' in event


class TestDeathSpiralPrevention:
    """Regression tests ensuring the death spiral can never recur."""

    def test_no_positions_created_for_broker_mismatch(self):
        """The old code created positions with entry_price=0.0 which
        triggered the exit engine. This must NEVER happen again."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "positions.jsonl"
            events_path = Path(tmpdir) / "events.jsonl"
            ledger = FuturesPositionLedger(ledger_path=str(ledger_path))
            repairer = ReconciliationRepairer(events_path=str(events_path))
            repairer._init_time = time.time() - STARTUP_COOLDOWN_SECONDS - 1

            # Simulate: broker has 500 contracts, ledger has 0
            result = repairer.repair_broker_has_ledger_doesnt("MCL", 500, ledger)

            # CRITICAL: Ledger must remain empty
            all_positions = ledger.get_active_positions()
            assert len(all_positions) == 0, (
                f"DEATH SPIRAL BUG: {len(all_positions)} phantom positions "
                f"created in ledger for untracked broker position"
            )

    def test_force_close_never_creates_exit_pending(self):
        """Force-close must skip EXIT_PENDING to prevent exit engine pickup."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "positions.jsonl"
            events_path = Path(tmpdir) / "events.jsonl"
            ledger = FuturesPositionLedger(ledger_path=str(ledger_path))
            repairer = ReconciliationRepairer(events_path=str(events_path))
            repairer._init_time = time.time() - STARTUP_COOLDOWN_SECONDS - 1

            # Create 100 phantom positions
            for _ in range(100):
                ledger.open_position(
                    symbol="M2K", side="BUY", contracts=1.0,
                    entry_price=2600.0, entry_timestamp_utc=time.time(),
                )

            # Repair them
            repairer.repair_ledger_has_broker_doesnt("M2K", 100, ledger)

            # No position should be in EXIT_PENDING state
            active = ledger.get_active_positions(symbol="M2K")
            exit_pending = [p for p in active if p.state == 'EXIT_PENDING']
            assert len(exit_pending) == 0, (
                f"DEATH SPIRAL BUG: {len(exit_pending)} positions in "
                f"EXIT_PENDING — exit engine would submit broker orders"
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
