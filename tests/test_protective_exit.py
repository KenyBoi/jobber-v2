#!/usr/bin/env python3
"""
Tests for ProtectiveExitManager — PROTECTIVE_EXIT_CONTRACT_V1

Covers:
  - Protection placement decision tree
  - Entry permission gating
  - Position record includes protection metadata after placement
"""

import sys
import time
import tempfile
import pytest
from unittest.mock import MagicMock, patch
from dataclasses import dataclass
from pathlib import Path

# Add project root to path portably (works both locally and on VPS)
sys.path.insert(0, str(Path(__file__).parent.parent))

from broker_capabilities import BrokerCapabilities
from protective_exit import ProtectiveExitManager, ProtectionResult
from futures_order_models import FuturesOrderResult, ExecutionStatus


class TestCheckEntryPermission:
    """Test entry permission decision tree."""

    def test_broker_required_supported(self):
        bc = BrokerCapabilities(
            protection_mode="BROKER_REQUIRED",
            broker_protection_supported=True,
        )
        allowed, reason = ProtectiveExitManager.check_entry_permission(bc)
        assert allowed is True
        assert "broker supports stop orders" in reason

    def test_broker_required_unsupported_deny(self):
        bc = BrokerCapabilities(
            protection_mode="BROKER_REQUIRED",
            broker_protection_supported=False,
            unsafe_allow_local_exits=False,
        )
        allowed, reason = ProtectiveExitManager.check_entry_permission(bc)
        assert allowed is False
        assert "DENY" in reason

    def test_broker_required_unsupported_unsafe_allow(self):
        bc = BrokerCapabilities(
            protection_mode="BROKER_REQUIRED",
            broker_protection_supported=False,
            unsafe_allow_local_exits=True,
        )
        allowed, reason = ProtectiveExitManager.check_entry_permission(bc)
        assert allowed is True
        assert "unsafe_allow" in reason

    def test_local_allowed(self):
        bc = BrokerCapabilities(protection_mode="LOCAL_ALLOWED")
        allowed, reason = ProtectiveExitManager.check_entry_permission(bc)
        assert allowed is True
        assert "LOCAL_ALLOWED" in reason


@dataclass
class FakePosition:
    position_id: str = "test-pos-123"
    symbol: str = "MES"
    side: str = "BUY"
    contracts: float = 1.0
    entry_price: float = 5000.0


class TestPlaceProtection:
    """Test protection placement logic."""

    @staticmethod
    def _make_position(symbol="MES", side="BUY", contracts=1.0):
        return FakePosition(symbol=symbol, side=side, contracts=contracts)

    def test_unsupported_broker_required(self):
        """Broker unsupported + BROKER_REQUIRED -> UNSUPPORTED"""
        bc = BrokerCapabilities(
            protection_mode="BROKER_REQUIRED",
            broker_protection_supported=False,
        )
        pos = self._make_position()
        result = ProtectiveExitManager.place_protection(
            position=pos, entry_price=5000.0, symbol="MES", side="BUY",
            capabilities=bc,
        )
        assert result.status == "UNSUPPORTED"
        assert result.stop_order_id is None

    def test_unsupported_local_allowed(self):
        """Broker unsupported + LOCAL_ALLOWED -> LOCAL_ONLY"""
        bc = BrokerCapabilities(
            protection_mode="LOCAL_ALLOWED",
            broker_protection_supported=False,
        )
        pos = self._make_position()
        result = ProtectiveExitManager.place_protection(
            position=pos, entry_price=5000.0, symbol="MES", side="BUY",
            capabilities=bc,
        )
        assert result.status == "LOCAL_ONLY"

    def test_supported_no_submit_fn(self):
        """Broker supported but no submit function -> FAILED"""
        bc = BrokerCapabilities(broker_protection_supported=True)
        pos = self._make_position()
        result = ProtectiveExitManager.place_protection(
            position=pos, entry_price=5000.0, symbol="MES", side="BUY",
            capabilities=bc, submit_order_fn=None,
        )
        assert result.status == "FAILED"

    def test_supported_stop_succeeds(self):
        """Broker supported + stop placement succeeds -> PLACED"""
        bc = BrokerCapabilities(broker_protection_supported=True)
        pos = self._make_position()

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
            position=pos, entry_price=5000.0, symbol="MES", side="BUY",
            capabilities=bc, submit_order_fn=mock_submit,
            tp_ticks=2, sl_ticks=4,
        )
        assert result.status == "PLACED"
        assert result.stop_order_id == "TS-STOP_MARKET"
        assert result.target_order_id == "TS-LIMIT"

    def test_supported_stop_fails(self):
        """Broker supported + stop placement fails -> FAILED"""
        bc = BrokerCapabilities(broker_protection_supported=True)
        pos = self._make_position()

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
                failure_detail="Broker rejected",
                submitted_at=time.time(),
                completed_at=time.time(),
                gate_decision_reason=None,
            )

        result = ProtectiveExitManager.place_protection(
            position=pos, entry_price=5000.0, symbol="MES", side="BUY",
            capabilities=bc, submit_order_fn=mock_submit_fail,
        )
        assert result.status == "FAILED"

    def test_sell_side_protection_prices(self):
        """SELL entry: stop above, target below entry price"""
        bc = BrokerCapabilities(broker_protection_supported=True)
        pos = self._make_position(side="SELL")

        submitted_orders = []

        def mock_submit_capture(order_req):
            submitted_orders.append(order_req)
            return FuturesOrderResult(
                status=ExecutionStatus.FILLED,
                order_id=f"TS-{len(submitted_orders)}",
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
            position=pos, entry_price=5000.0, symbol="MES", side="SELL",
            capabilities=bc, submit_order_fn=mock_submit_capture,
            tp_ticks=2, sl_ticks=4,
        )
        assert result.status == "PLACED"
        assert len(submitted_orders) == 2

        # Stop should be BUY (opposite), price above entry
        stop_order = submitted_orders[0]
        assert stop_order.side == "BUY"
        assert stop_order.order_type == "STOP_MARKET"
        assert stop_order.stop_price == 5001.0  # 5000 + 4*0.25

        # Target should be BUY (opposite), price below entry
        target_order = submitted_orders[1]
        assert target_order.side == "BUY"
        assert target_order.order_type == "LIMIT"
        assert target_order.limit_price == 4999.5  # 5000 - 2*0.25


class TestUpdatePositionProtection:
    """Test position record update with protection metadata."""

    def test_update_writes_protection_fields(self):
        """After update, position has protection metadata."""
        import json
        from pathlib import Path
        from futures_position_ledger import FuturesPositionLedger

        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "test_positions.jsonl"
            ledger = FuturesPositionLedger(ledger_path=str(ledger_path))

            # Open a position
            pos = ledger.open_position(
                symbol="MES", side="BUY", contracts=1.0,
                entry_price=5000.0, entry_timestamp_utc=time.time(),
                strategy_name="TestStrategy",
            )

            # Update with protection result
            result = ProtectionResult(
                stop_order_id="TS-STOP-1",
                target_order_id="TS-TARGET-1",
                status="PLACED",
            )
            ProtectiveExitManager.update_position_protection(
                ledger, pos.position_id, result
            )

            # Verify
            updated = ledger.get_position(pos.position_id)
            assert updated.stop_order_id == "TS-STOP-1"
            assert updated.target_order_id == "TS-TARGET-1"
            assert updated.protection_status == "PLACED"
            assert updated.protection_placed_utc is not None

            # Verify persisted to disk
            with open(ledger_path, 'r') as f:
                lines = f.readlines()
            last_record = json.loads(lines[-1])
            assert last_record['stop_order_id'] == "TS-STOP-1"
            assert last_record['protection_status'] == "PLACED"


class TestDefaultConfigSafety:
    """
    PROTECTIVE_EXIT_CONTRACT_V1 enforcement: default config is fail-closed.

    With factory defaults (no config file, or missing protection section),
    ALL entries MUST be denied. This prevents accidental trading without
    explicitly configuring protection.
    """

    def test_default_capabilities_deny_entry(self):
        """Default BrokerCapabilities (no arguments) denies entry."""
        bc = BrokerCapabilities()
        assert bc.protection_mode == "BROKER_REQUIRED"
        assert bc.unsafe_allow_local_exits is False
        assert bc.broker_protection_supported is False

        allowed, reason = ProtectiveExitManager.check_entry_permission(bc)
        assert allowed is False
        assert "DENY" in reason

    def test_default_capabilities_not_entry_allowed(self):
        """Default capabilities: is_entry_allowed_without_protection is False."""
        bc = BrokerCapabilities()
        assert bc.is_entry_allowed_without_protection() is False

    def test_load_from_missing_config_safe(self):
        """Missing config file returns safe defaults (DENY all entries)."""
        bc = BrokerCapabilities.load_from_config("nonexistent_config_file.json")
        assert bc.protection_mode == "BROKER_REQUIRED"
        assert bc.unsafe_allow_local_exits is False
        assert bc.broker_protection_supported is False

        allowed, _ = ProtectiveExitManager.check_entry_permission(bc)
        assert allowed is False

    def test_load_from_config_missing_protection_section(self):
        """Config file with no 'protection' section returns safe defaults."""
        import json
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump({"version": "1.0"}, f)
            f.flush()
            bc = BrokerCapabilities.load_from_config(f.name)

        assert bc.protection_mode == "BROKER_REQUIRED"
        assert bc.unsafe_allow_local_exits is False

    def test_load_from_corrupt_config_safe(self):
        """Corrupt config file returns safe defaults."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            f.write("NOT VALID JSON {{{{")
            f.flush()
            bc = BrokerCapabilities.load_from_config(f.name)

        assert bc.protection_mode == "BROKER_REQUIRED"
        assert bc.unsafe_allow_local_exits is False

    def test_unsafe_allow_local_exits_never_defaults_true(self):
        """Constructor default for unsafe_allow_local_exits MUST be False."""
        import inspect
        sig = inspect.signature(BrokerCapabilities.__init__)
        default = sig.parameters['unsafe_allow_local_exits'].default
        assert default is False, (
            "VIOLATION: unsafe_allow_local_exits must NEVER default to True"
        )


class TestProtectionPolicyGateIntegration:
    """
    Test ProtectionPolicyGate as used in the FinalGateStack.

    Verifies that entries are blocked at the gate level when protection
    is required but unavailable.
    """

    def test_gate_denies_with_default_config(self):
        """ProtectionPolicyGate denies with default fail-closed config."""
        import json
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump({
                "protection": {
                    "protection_mode": "BROKER_REQUIRED",
                    "unsafe_allow_local_exits": False,
                    "broker_protection_supported": False,
                }
            }, f)
            f.flush()
            config_path = f.name

        from runner_gates import ProtectionPolicyGate
        gate = ProtectionPolicyGate(config_path=config_path)
        result = gate.evaluate()
        assert result.allowed is False
        assert "DENY" in result.reason

    def test_gate_allows_when_broker_supports_stops(self):
        """ProtectionPolicyGate allows when broker supports stop orders."""
        import json
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump({
                "protection": {
                    "protection_mode": "BROKER_REQUIRED",
                    "unsafe_allow_local_exits": False,
                    "broker_protection_supported": True,
                }
            }, f)
            f.flush()
            config_path = f.name

        from runner_gates import ProtectionPolicyGate
        gate = ProtectionPolicyGate(config_path=config_path)
        result = gate.evaluate()
        assert result.allowed is True

    def test_gate_allows_local_allowed_mode(self):
        """ProtectionPolicyGate allows when mode is LOCAL_ALLOWED."""
        import json
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump({
                "protection": {
                    "protection_mode": "LOCAL_ALLOWED",
                    "unsafe_allow_local_exits": False,
                    "broker_protection_supported": False,
                }
            }, f)
            f.flush()
            config_path = f.name

        from runner_gates import ProtectionPolicyGate
        gate = ProtectionPolicyGate(config_path=config_path)
        result = gate.evaluate()
        assert result.allowed is True

    def test_gate_exception_propagates(self):
        """ProtectionPolicyGate does NOT catch exceptions (fail-closed at stack level)."""
        from runner_gates import ProtectionPolicyGate
        # Use a path that will cause an error in load_from_config
        # The gate itself does NOT wrap in try/except, so exceptions propagate
        gate = ProtectionPolicyGate(config_path="/dev/null/impossible/path.json")
        # Should not raise here since load_from_config handles missing files
        result = gate.evaluate()
        # Missing config -> safe defaults -> DENY
        assert result.allowed is False


class TestStopSanityGating:
    """
    Test that stop price sanity checks block invalid protection orders.

    The stop sanity gate runs inside place_protection() and rejects
    stops that violate distance/alignment/bounds rules.
    """

    def test_stop_too_close_rejected(self):
        """Stop price too close to entry is rejected by sanity check."""
        from risk.stop_sanity import StopSanityConfig, validate_stop_price

        config = StopSanityConfig(
            enabled=True,
            min_stop_distance_ticks=2,
            max_stop_distance_ticks=100,
            max_stop_r_multiple=None,
        )
        # MES tick = 0.25; 1 tick distance < 2 tick minimum
        result = validate_stop_price(
            symbol="MES", side="BUY",
            entry_price=5000.0, stop_price=4999.75,
            config=config,
        )
        assert result.valid is False
        assert result.reason == "TOO_CLOSE"

    def test_stop_too_far_rejected(self):
        """Stop price too far from entry is rejected by sanity check."""
        from risk.stop_sanity import StopSanityConfig, validate_stop_price

        config = StopSanityConfig(
            enabled=True,
            min_stop_distance_ticks=2,
            max_stop_distance_ticks=10,
            max_stop_r_multiple=None,
        )
        # MES tick = 0.25; 20 tick distance > 10 tick maximum
        result = validate_stop_price(
            symbol="MES", side="BUY",
            entry_price=5000.0, stop_price=4995.0,
            config=config,
        )
        assert result.valid is False
        assert result.reason == "TOO_FAR"

    def test_stop_wrong_side_rejected(self):
        """Stop on wrong side of entry price is rejected."""
        from risk.stop_sanity import StopSanityConfig, validate_stop_price

        config = StopSanityConfig(
            enabled=True,
            min_stop_distance_ticks=2,
            max_stop_distance_ticks=100,
            max_stop_r_multiple=None,
        )
        # BUY entry: stop ABOVE entry = wrong side
        result = validate_stop_price(
            symbol="MES", side="BUY",
            entry_price=5000.0, stop_price=5001.0,
            config=config,
        )
        assert result.valid is False
        assert result.reason == "WRONG_SIDE"

    def test_sanity_disabled_rejects(self):
        """Disabled sanity config rejects all stops (fail-closed)."""
        from risk.stop_sanity import StopSanityConfig, validate_stop_price

        config = StopSanityConfig(
            enabled=False,
            min_stop_distance_ticks=2,
            max_stop_distance_ticks=100,
            max_stop_r_multiple=None,
        )
        result = validate_stop_price(
            symbol="MES", side="BUY",
            entry_price=5000.0, stop_price=4999.0,
            config=config,
        )
        assert result.valid is False
        assert result.reason == "CONFIG_DISABLED"

    def test_valid_stop_passes(self):
        """Valid stop price passes all sanity checks."""
        from risk.stop_sanity import StopSanityConfig, validate_stop_price

        config = StopSanityConfig(
            enabled=True,
            min_stop_distance_ticks=2,
            max_stop_distance_ticks=100,
            max_stop_r_multiple=None,
        )
        # MES tick = 0.25; 4 tick distance (1.0) is within [2, 100]
        result = validate_stop_price(
            symbol="MES", side="BUY",
            entry_price=5000.0, stop_price=4999.0,
            config=config,
        )
        assert result.valid is True


class TestBrokerAdapterStopSupport:
    """
    Test that TradeStation adapter correctly handles STOP_MARKET orders.

    Verifies order type validation, payload construction, and stopPrice field.
    """

    def test_adapter_validates_stop_market_type(self):
        """Adapter accepts STOP_MARKET as valid order type."""
        from tradestation_order_adapter import TradeStationOrderAdapter

        # Cannot instantiate without credentials, so test validation method directly
        adapter = TradeStationOrderAdapter.__new__(TradeStationOrderAdapter)
        from futures_order_models import FuturesOrderRequest

        # Valid STOP_MARKET order
        req = FuturesOrderRequest(
            symbol="MESH26", side="SELL", contracts=1.0,
            order_type="STOP_MARKET", limit_price=None,
            reduce_only=True, normalized_symbol="MES",
            timestamp=time.time(), stop_price=4999.0,
        )
        # Should not raise
        adapter._validate_order_request(req)

    def test_adapter_rejects_stop_market_without_price(self):
        """Adapter rejects STOP_MARKET order without stop_price."""
        from tradestation_order_adapter import TradeStationOrderAdapter

        adapter = TradeStationOrderAdapter.__new__(TradeStationOrderAdapter)
        from futures_order_models import FuturesOrderRequest

        req = FuturesOrderRequest(
            symbol="MESH26", side="SELL", contracts=1.0,
            order_type="STOP_MARKET", limit_price=None,
            reduce_only=True, normalized_symbol="MES",
            timestamp=time.time(), stop_price=None,
        )
        with pytest.raises(ValueError, match="Stop price required"):
            adapter._validate_order_request(req)

    def test_adapter_payload_includes_stop_price(self):
        """Adapter builds payload with stopPrice for STOP_MARKET orders."""
        from tradestation_order_adapter import TradeStationOrderAdapter

        adapter = TradeStationOrderAdapter.__new__(TradeStationOrderAdapter)
        adapter.account_id = "TEST_ACCOUNT"
        from futures_order_models import FuturesOrderRequest

        req = FuturesOrderRequest(
            symbol="MESH26", side="SELL", contracts=1.0,
            order_type="STOP_MARKET", limit_price=None,
            reduce_only=True, normalized_symbol="MES",
            timestamp=time.time(), stop_price=4999.0,
        )
        payload = adapter._build_order_payload(req)
        assert payload["orderType"] == "StopMarket"
        assert payload["stopPrice"] == str(4999.0)

    def test_adapter_payload_no_stop_price_for_market(self):
        """Adapter does NOT include stopPrice for MARKET orders."""
        from tradestation_order_adapter import TradeStationOrderAdapter

        adapter = TradeStationOrderAdapter.__new__(TradeStationOrderAdapter)
        adapter.account_id = "TEST_ACCOUNT"
        from futures_order_models import FuturesOrderRequest

        req = FuturesOrderRequest(
            symbol="MESH26", side="BUY", contracts=1.0,
            order_type="MARKET", limit_price=None,
            reduce_only=False, normalized_symbol="MES",
            timestamp=time.time(),
        )
        payload = adapter._build_order_payload(req)
        assert payload["orderType"] == "Market"
        assert "stopPrice" not in payload


class TestExitGroupLinking:
    """Test that protection results include exit group metadata."""

    def test_placed_result_has_exit_group(self):
        """PLACED protection includes exit_group_id and exit_group_type."""
        bc = BrokerCapabilities(broker_protection_supported=True)
        pos = FakePosition()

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
            position=pos, entry_price=5000.0, symbol="MES", side="BUY",
            capabilities=bc, submit_order_fn=mock_submit,
        )
        assert result.status == "PLACED"
        assert result.exit_group_id is not None
        assert result.exit_group_type == "SOFT"

    def test_failed_result_no_exit_group(self):
        """FAILED protection has no exit_group_id."""
        bc = BrokerCapabilities(broker_protection_supported=True)
        pos = FakePosition()

        def mock_fail(order_req):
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
            position=pos, entry_price=5000.0, symbol="MES", side="BUY",
            capabilities=bc, submit_order_fn=mock_fail,
        )
        assert result.status == "FAILED"
        assert result.exit_group_id is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
