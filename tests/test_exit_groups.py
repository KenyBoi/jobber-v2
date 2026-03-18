#!/usr/bin/env python3
"""
Tests for OCO-Ready Exit Groups

Covers:
  - Exit group fields on Position (backward-safe)
  - ExitOrderItem carries exit_group_id and exit_role
  - Cancel semantics: stop fill cancels TP, TP fill cancels stop
  - Legacy positions (no exit_group_id) behave unchanged
  - ProtectionResult carries exit group metadata
  - Queue cancellation logic
"""

import sys
import time
import json
import tempfile
import threading
import pytest
from pathlib import Path
from dataclasses import dataclass
from unittest.mock import MagicMock

sys.path.insert(0, '/opt/algotrendy')

from exit_engine_loop import ExitOrderItem, ExitOrderQueue
from protective_exit import ProtectiveExitManager, ProtectionResult
from broker_capabilities import BrokerCapabilities
from futures_order_models import FuturesOrderResult, ExecutionStatus


# ── Position schema: exit group fields ──────────────────────────────────

class TestPositionExitGroupFields:

    def test_new_fields_default_none(self):
        """New exit_group fields default to None on Position."""
        from futures_position_ledger import FuturesPositionLedger
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "test.jsonl"
            ledger = FuturesPositionLedger(ledger_path=str(ledger_path))
            pos = ledger.open_position(
                symbol="MES", side="BUY", contracts=1.0,
                entry_price=5000.0, entry_timestamp_utc=time.time(),
                strategy_name="TestStrategy",
            )
            assert pos.exit_group_id is None
            assert pos.exit_group_type is None

    def test_exit_group_fields_persist_roundtrip(self):
        """Exit group fields survive write + reload from JSONL."""
        from futures_position_ledger import FuturesPositionLedger, Position
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "test.jsonl"
            ledger = FuturesPositionLedger(ledger_path=str(ledger_path))
            pos = ledger.open_position(
                symbol="MES", side="BUY", contracts=1.0,
                entry_price=5000.0, entry_timestamp_utc=time.time(),
                strategy_name="TestStrategy",
            )
            # Simulate protection update with exit group
            result = ProtectionResult(
                stop_order_id="STOP-1",
                target_order_id="TARGET-1",
                status="PLACED",
                exit_group_id="group-abc-123",
                exit_group_type="SOFT",
            )
            ProtectiveExitManager.update_position_protection(
                ledger, pos.position_id, result
            )

            # Reload from disk
            ledger2 = FuturesPositionLedger(ledger_path=str(ledger_path))
            reloaded = ledger2.get_position(pos.position_id)
            assert reloaded.exit_group_id == "group-abc-123"
            assert reloaded.exit_group_type == "SOFT"

    def test_legacy_record_loads_with_none_groups(self):
        """Old JSONL records without exit_group fields load as None."""
        from futures_position_ledger import FuturesPositionLedger
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "test.jsonl"
            # Write a legacy record (no exit_group fields)
            legacy = {
                "position_id": "legacy-001",
                "symbol": "MES",
                "side": "BUY",
                "contracts": 1.0,
                "entry_price": 5000.0,
                "entry_timestamp_utc": time.time(),
                "state": "OPEN",
                "session_type": "RTH",
            }
            with open(ledger_path, 'w') as f:
                f.write(json.dumps(legacy) + '\n')

            ledger = FuturesPositionLedger(ledger_path=str(ledger_path))
            pos = ledger.get_position("legacy-001")
            assert pos is not None
            assert pos.exit_group_id is None
            assert pos.exit_group_type is None


# ── ExitOrderItem exit group tagging ────────────────────────────────────

class TestExitOrderItemTagging:

    def test_exit_order_item_with_group(self):
        """ExitOrderItem carries exit_group_id and exit_role."""
        item = ExitOrderItem(
            position_id="pos-1",
            symbol="MES",
            side="SELL",
            contracts=1.0,
            exit_price=5001.0,
            exit_reason="SL",
            queued_at=time.time(),
            exit_group_id="grp-1",
            exit_role="STOP",
        )
        assert item.exit_group_id == "grp-1"
        assert item.exit_role == "STOP"

    def test_exit_order_item_defaults_none(self):
        """Legacy ExitOrderItem has None group fields."""
        item = ExitOrderItem(
            position_id="pos-1",
            symbol="MES",
            side="SELL",
            contracts=1.0,
            exit_price=5001.0,
            exit_reason="SL",
            queued_at=time.time(),
        )
        assert item.exit_group_id is None
        assert item.exit_role is None


# ── Queue cancellation semantics ────────────────────────────────────────

class TestQueueCancellation:

    def test_cancel_group_marks_cancelled(self):
        """cancel_group() marks a group ID as cancelled."""
        q = ExitOrderQueue()
        q.cancel_group("grp-1")
        assert q.is_group_cancelled("grp-1")
        assert not q.is_group_cancelled("grp-2")

    def test_none_group_never_cancelled(self):
        """None exit_group_id is never considered cancelled."""
        q = ExitOrderQueue()
        assert not q.is_group_cancelled(None)

    def test_cancelled_item_skipped_in_thread(self):
        """Items from cancelled groups are skipped by the consumer."""
        q = ExitOrderQueue()

        # Queue two items from the same group
        stop_item = ExitOrderItem(
            position_id="pos-1", symbol="MES", side="SELL",
            contracts=1.0, exit_price=4999.0, exit_reason="SL",
            queued_at=time.time(), exit_group_id="grp-1", exit_role="STOP",
        )
        target_item = ExitOrderItem(
            position_id="pos-1", symbol="MES", side="SELL",
            contracts=1.0, exit_price=5001.0, exit_reason="TP",
            queued_at=time.time(), exit_group_id="grp-1", exit_role="TARGET",
        )
        q.put(stop_item)
        q.put(target_item)

        # Cancel the group (simulating stop fill)
        q.cancel_group("grp-1")

        # Both items should be flagged as cancelled
        item1 = q.get(timeout=0.1)
        assert item1 is not None
        assert q.is_group_cancelled(item1.exit_group_id)

        item2 = q.get(timeout=0.1)
        assert item2 is not None
        assert q.is_group_cancelled(item2.exit_group_id)

    def test_uncancelled_group_passes_through(self):
        """Items from non-cancelled groups are NOT flagged."""
        q = ExitOrderQueue()

        item = ExitOrderItem(
            position_id="pos-1", symbol="MES", side="SELL",
            contracts=1.0, exit_price=5001.0, exit_reason="TP",
            queued_at=time.time(), exit_group_id="grp-active", exit_role="TARGET",
        )
        q.put(item)
        retrieved = q.get(timeout=0.1)
        assert not q.is_group_cancelled(retrieved.exit_group_id)

    def test_legacy_item_no_group_not_cancelled(self):
        """Legacy items (exit_group_id=None) are never cancelled."""
        q = ExitOrderQueue()
        q.cancel_group("grp-1")

        item = ExitOrderItem(
            position_id="pos-1", symbol="MES", side="SELL",
            contracts=1.0, exit_price=5001.0, exit_reason="SL",
            queued_at=time.time(),
        )
        q.put(item)
        retrieved = q.get(timeout=0.1)
        assert not q.is_group_cancelled(retrieved.exit_group_id)


# ── ProtectionResult exit group metadata ────────────────────────────────

class TestProtectionResultGroups:

    def test_placed_result_has_exit_group(self):
        """PLACED ProtectionResult includes exit_group_id and exit_group_type."""
        bc = BrokerCapabilities(broker_protection_supported=True)

        @dataclass
        class FakePos:
            position_id: str = "pos-1"
            symbol: str = "MES"
            side: str = "BUY"
            contracts: float = 1.0

        def mock_submit(order_req):
            return FuturesOrderResult(
                status=ExecutionStatus.FILLED,
                order_id=f"TS-{order_req.order_type}",
                normalized_symbol=order_req.normalized_symbol,
                trading_symbol=order_req.symbol,
                side=order_req.side,
                contracts=order_req.contracts,
                filled_contracts=order_req.contracts,
                average_fill_price=None,
                failure_reason=None,
                failure_detail=None,
                submitted_at=time.time(),
                completed_at=time.time(),
                gate_decision_reason=None,
            )

        result = ProtectiveExitManager.place_protection(
            position=FakePos(), entry_price=5000.0, symbol="MES", side="BUY",
            capabilities=bc, submit_order_fn=mock_submit,
            tp_ticks=2, sl_ticks=4,
        )
        assert result.status == "PLACED"
        assert result.exit_group_id is not None
        assert len(result.exit_group_id) == 36  # UUID format
        assert result.exit_group_type == "SOFT"

    def test_failed_result_no_exit_group(self):
        """FAILED ProtectionResult has no exit_group_id."""
        bc = BrokerCapabilities(broker_protection_supported=True)

        @dataclass
        class FakePos:
            position_id: str = "pos-1"
            symbol: str = "MES"
            side: str = "BUY"
            contracts: float = 1.0

        def mock_submit_fail(order_req):
            return FuturesOrderResult(
                status=ExecutionStatus.REJECTED,
                order_id=None,
                normalized_symbol=order_req.normalized_symbol,
                trading_symbol=order_req.symbol,
                side=order_req.side,
                contracts=order_req.contracts,
                filled_contracts=0,
                average_fill_price=None,
                failure_reason=None,
                failure_detail="Rejected",
                submitted_at=time.time(),
                completed_at=time.time(),
                gate_decision_reason=None,
            )

        result = ProtectiveExitManager.place_protection(
            position=FakePos(), entry_price=5000.0, symbol="MES", side="BUY",
            capabilities=bc, submit_order_fn=mock_submit_fail,
        )
        assert result.status == "FAILED"
        assert result.exit_group_id is None

    def test_unsupported_result_no_exit_group(self):
        """UNSUPPORTED ProtectionResult has no exit_group_id."""
        bc = BrokerCapabilities(
            protection_mode="BROKER_REQUIRED",
            broker_protection_supported=False,
        )

        @dataclass
        class FakePos:
            position_id: str = "pos-1"

        result = ProtectiveExitManager.place_protection(
            position=FakePos(), entry_price=5000.0, symbol="MES", side="BUY",
            capabilities=bc,
        )
        assert result.status == "UNSUPPORTED"
        assert result.exit_group_id is None

    def test_local_only_result_no_exit_group(self):
        """LOCAL_ONLY ProtectionResult has no exit_group_id."""
        bc = BrokerCapabilities(
            protection_mode="LOCAL_ALLOWED",
            broker_protection_supported=False,
        )

        @dataclass
        class FakePos:
            position_id: str = "pos-1"

        result = ProtectiveExitManager.place_protection(
            position=FakePos(), entry_price=5000.0, symbol="MES", side="BUY",
            capabilities=bc,
        )
        assert result.status == "LOCAL_ONLY"
        assert result.exit_group_id is None


# ── Integration: stop sanity + exit group ───────────────────────────────

class TestStopSanityExitGroupIntegration:

    def test_sanity_failure_no_exit_group(self):
        """Stop sanity rejection → no exit_group_id generated."""
        bc = BrokerCapabilities(broker_protection_supported=True)

        @dataclass
        class FakePos:
            position_id: str = "pos-1"
            contracts: float = 1.0

        # min_ticks=10 means min_distance = 10*0.25 = 2.50
        # sl_ticks=4 → stop distance = 4*0.25 = 1.0 < 2.50 → TOO_CLOSE
        import tempfile, json
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            cfg = {
                "stop_sanity": {
                    "enabled": True,
                    "min_stop_distance_ticks": 10,
                    "max_stop_distance_ticks": 100,
                },
            }
            json.dump(cfg, f)
            config_path = f.name

        def mock_submit(order_req):
            # Should never be called
            raise AssertionError("submit_order_fn should not be called after sanity failure")

        result = ProtectiveExitManager.place_protection(
            position=FakePos(), entry_price=5000.0, symbol="MES", side="BUY",
            capabilities=bc, submit_order_fn=mock_submit,
            tp_ticks=2, sl_ticks=4, config_path=config_path,
        )
        assert result.status == "FAILED"
        assert "Stop sanity" in result.detail
        assert result.exit_group_id is None


# ── Thread safety ───────────────────────────────────────────────────────

class TestQueueThreadSafety:

    def test_concurrent_cancel_and_check(self):
        """cancel_group and is_group_cancelled are thread-safe."""
        q = ExitOrderQueue()
        errors = []

        def writer():
            for i in range(100):
                q.cancel_group(f"grp-{i}")

        def reader():
            for i in range(100):
                try:
                    q.is_group_cancelled(f"grp-{i}")
                except Exception as e:
                    errors.append(e)

        t1 = threading.Thread(target=writer)
        t2 = threading.Thread(target=reader)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert len(errors) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
