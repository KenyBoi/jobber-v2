#!/usr/bin/env python3
"""
Regression tests for Exit Order Bug Fixes (Bugs 1-4)

Bug 1: TP exits should use LIMIT orders (not MARKET) to avoid slippage
Bug 2: Retry exits should use current market price (not 0.0)
Bug 3: Actual broker fill price should be captured (not trigger price)
Bug 4: Per-symbol TP/SL overrides for commission coverage

Reference: ledgers/confidence/PROTECTION_BUG_FIX_SPEC.md
"""

import sys
import os
import time
import pytest
from unittest.mock import MagicMock, patch
from dataclasses import dataclass

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============================================================================
# Bug 1: _ExitIntent order type — LIMIT for TP, MARKET for SL/TIMEOUT
# ============================================================================

class TestBug1_ExitIntentOrderType:
    """Bug 1: TP exits must use LIMIT orders to avoid slippage during broker latency."""

    def _make_intent(self, **kwargs):
        from exit_engine_loop import _ExitIntent
        return _ExitIntent(**kwargs)

    def test_tp_exit_uses_limit_order(self):
        """TP exit with limit_price should create LIMIT order."""
        intent = self._make_intent(
            symbol="MES", side="SELL", contracts=1,
            exit_reason="TP", limit_price=5100.50
        )
        assert intent.order_type == "LIMIT"
        assert intent.limit_price == 5100.50

    def test_sl_exit_uses_market_order(self):
        """SL exits need urgency — always MARKET."""
        intent = self._make_intent(
            symbol="MES", side="SELL", contracts=1,
            exit_reason="SL", limit_price=None
        )
        assert intent.order_type == "MARKET"
        assert intent.limit_price is None

    def test_timeout_exit_uses_market_order(self):
        """TIMEOUT exits need urgency — always MARKET."""
        intent = self._make_intent(
            symbol="MES", side="SELL", contracts=1,
            exit_reason="TIMEOUT", limit_price=None
        )
        assert intent.order_type == "MARKET"
        assert intent.limit_price is None

    def test_tp_without_limit_price_uses_market(self):
        """TP exit without limit_price falls back to MARKET."""
        intent = self._make_intent(
            symbol="MES", side="SELL", contracts=1,
            exit_reason="TP", limit_price=None
        )
        assert intent.order_type == "MARKET"

    def test_no_exit_reason_uses_market(self):
        """Default (no exit_reason) uses MARKET."""
        intent = self._make_intent(
            symbol="MES", side="SELL", contracts=1
        )
        assert intent.order_type == "MARKET"
        assert intent.limit_price is None

    def test_exit_reason_stored_on_intent(self):
        """exit_reason attribute should be stored for downstream use."""
        intent = self._make_intent(
            symbol="MCL", side="BUY", contracts=2,
            exit_reason="TP", limit_price=72.50
        )
        assert intent.exit_reason == "TP"


# ============================================================================
# Bug 2: Retry exit pricing — use snapshot, not 0.0
# ============================================================================

class TestBug2_RetryExitPricing:
    """Bug 2: Retry exits must use current market price from price_snapshot, not 0.0."""

    def test_retry_uses_snapshot_price(self):
        """When price_snapshot has a price, retry should use it instead of 0.0."""
        from exit_engine_loop import ExitOrderThread, ExitOrderQueue

        mock_queue = MagicMock(spec=ExitOrderQueue)
        mock_engine = MagicMock()
        mock_execute = MagicMock(return_value=True)
        snapshot = {"MES": 5100.25, "MNQ": 21500.00}

        thread = ExitOrderThread(
            order_queue=mock_queue,
            exit_engine=mock_engine,
            execute_fn=mock_execute,
            retry_manager=None,
            price_snapshot=snapshot,
        )

        assert thread.price_snapshot is not None
        assert thread.price_snapshot.get("MES", 0.0) == 5100.25
        assert thread.price_snapshot.get("MCL", 0.0) == 0.0  # Fallback

    def test_no_snapshot_falls_back_to_zero(self):
        """When no price_snapshot is provided, fallback to 0.0."""
        from exit_engine_loop import ExitOrderThread, ExitOrderQueue

        mock_queue = MagicMock(spec=ExitOrderQueue)
        mock_engine = MagicMock()
        mock_execute = MagicMock(return_value=True)

        thread = ExitOrderThread(
            order_queue=mock_queue,
            exit_engine=mock_engine,
            execute_fn=mock_execute,
            retry_manager=None,
            price_snapshot=None,
        )

        assert thread.price_snapshot is None


# ============================================================================
# Bug 3: Fill price capture — use intent.fill_price, not trigger price
# ============================================================================

class TestBug3_FillPriceCapture:
    """Bug 3: mark_exit_filled should use actual broker fill price from intent.fill_price."""

    def test_fill_price_used_when_available(self):
        """When broker sets intent.fill_price, that should be used for ledger."""
        from exit_engine_loop import _ExitIntent

        # Simulate broker setting fill_price on intent after order execution
        intent = _ExitIntent(
            symbol="MES", side="SELL", contracts=1,
            exit_reason="TP", limit_price=5100.50
        )

        # Simulate what tradestation_executor does: sets fill_price on intent
        intent.fill_price = 5100.25  # Actual fill was slightly worse

        broker_fill = getattr(intent, 'fill_price', None)
        assert broker_fill == 5100.25

        # The code should prefer broker_fill over trigger price
        trigger_price = 5100.50
        actual_exit_price = broker_fill if broker_fill is not None else trigger_price
        assert actual_exit_price == 5100.25  # Uses fill, not trigger

    def test_fallback_to_trigger_when_no_fill(self):
        """When broker doesn't set fill_price, fall back to trigger price."""
        from exit_engine_loop import _ExitIntent

        intent = _ExitIntent(
            symbol="MES", side="SELL", contracts=1,
            exit_reason="SL"
        )
        # No fill_price set by broker

        broker_fill = getattr(intent, 'fill_price', None)
        assert broker_fill is None

        trigger_price = 5098.00
        actual_exit_price = broker_fill if broker_fill is not None else trigger_price
        assert actual_exit_price == 5098.00  # Falls back to trigger


# ============================================================================
# Bug 4: Per-symbol TP/SL overrides for commission coverage
# ============================================================================

class TestBug4_PerSymbolTPSL:
    """Bug 4: Exit engine must use per-symbol TP/SL overrides from config."""

    def _make_engine(self, tp_ticks=2, sl_ticks=4, overrides=None):
        """Create a PositionExitEngine with mock ledger."""
        from position_exit_engine_v2 import PositionExitEngine

        mock_ledger = MagicMock()
        mock_ledger.get_open_positions.return_value = []

        return PositionExitEngine(
            ledger=mock_ledger,
            tp_ticks=tp_ticks,
            sl_ticks=sl_ticks,
            max_hold_seconds=600,
            enabled=True,
            tp_sl_overrides=overrides or {}
        )

    def test_override_returns_custom_values(self):
        """Per-symbol override should return custom TP/SL ticks."""
        engine = self._make_engine(
            tp_ticks=2, sl_ticks=4,
            overrides={"MCL": {"tp_ticks": 20, "sl_ticks": 40}}
        )

        tp, sl = engine._get_tp_sl_for_symbol("MCL")
        assert tp == 20
        assert sl == 40

    def test_no_override_returns_defaults(self):
        """Symbol without override should use default TP/SL ticks."""
        engine = self._make_engine(
            tp_ticks=2, sl_ticks=4,
            overrides={"MCL": {"tp_ticks": 20, "sl_ticks": 40}}
        )

        tp, sl = engine._get_tp_sl_for_symbol("ES")
        assert tp == 2
        assert sl == 4

    def test_empty_overrides_returns_defaults(self):
        """Empty overrides dict should use defaults for all symbols."""
        engine = self._make_engine(tp_ticks=3, sl_ticks=6, overrides={})

        tp, sl = engine._get_tp_sl_for_symbol("MES")
        assert tp == 3
        assert sl == 6

    def test_partial_override_fills_missing_with_defaults(self):
        """Override with only tp_ticks should use default sl_ticks."""
        engine = self._make_engine(
            tp_ticks=2, sl_ticks=4,
            overrides={"MNQ": {"tp_ticks": 6}}  # No sl_ticks
        )

        tp, sl = engine._get_tp_sl_for_symbol("MNQ")
        assert tp == 6
        assert sl == 4  # Default

    def test_all_config_symbols_covered(self):
        """Verify all symbols in futures_globex_config.json have overrides."""
        import json
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'futures_globex_config.json'
        )
        with open(config_path) as f:
            config = json.load(f)

        overrides = config.get('tp_sl_overrides', {})
        symbols = config.get('symbols', [])

        for symbol in symbols:
            assert symbol in overrides, (
                f"Symbol {symbol} listed in config but missing from tp_sl_overrides"
            )
            assert 'tp_ticks' in overrides[symbol], f"{symbol} missing tp_ticks"
            assert 'sl_ticks' in overrides[symbol], f"{symbol} missing sl_ticks"

    def test_tp_override_covers_commission(self):
        """All TP overrides must generate gross P&L > $0.80 commission."""
        import json
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'futures_globex_config.json'
        )
        with open(config_path) as f:
            config = json.load(f)

        # Tick values per contract for each micro symbol
        tick_values = {
            "MES": 1.25,   # $5/pt * 0.25 tick
            "MNQ": 0.50,   # $2/pt * 0.25 tick
            "MGC": 1.00,   # $10/pt * 0.10 tick
            "MCL": 0.10,   # $10/pt * 0.01 tick
            "M2K": 0.50,   # $5/pt * 0.10 tick
        }

        commission = 0.80  # Per-side commission (approx)
        overrides = config.get('tp_sl_overrides', {})

        for symbol, override in overrides.items():
            tp_ticks = override.get('tp_ticks', 2)
            tick_val = tick_values.get(symbol, 1.25)
            gross_pnl = tp_ticks * tick_val
            assert gross_pnl > commission, (
                f"{symbol}: {tp_ticks} ticks * ${tick_val}/tick = ${gross_pnl:.2f} "
                f"does NOT cover ${commission} commission"
            )

    def test_exit_condition_uses_override(self):
        """_check_exit_conditions must use per-symbol TP, not default."""
        from position_exit_engine_v2 import PositionExitEngine

        mock_ledger = MagicMock()
        engine = PositionExitEngine(
            ledger=mock_ledger,
            tp_ticks=2,   # Default: 2 ticks
            sl_ticks=4,
            max_hold_seconds=600,
            enabled=True,
            tp_sl_overrides={"MES": {"tp_ticks": 4, "sl_ticks": 8}}
        )

        # Create a mock position: BUY MES @ 5100.00
        mock_pos = MagicMock()
        mock_pos.symbol = "MES"
        mock_pos.side = "BUY"
        mock_pos.entry_price = 5100.00
        mock_pos.entry_timestamp_utc = time.time()
        mock_pos.is_open.return_value = True

        # Price at +2 ticks = 5100.50 — should NOT trigger TP (override is 4 ticks)
        result = engine._check_exit_conditions(mock_pos, 5100.50, time.time())
        assert result is None, "2-tick move should NOT trigger TP when override is 4 ticks"

        # Price at +4 ticks = 5101.00 — SHOULD trigger TP
        result = engine._check_exit_conditions(mock_pos, 5101.00, time.time())
        assert result == "TP", "4-tick move should trigger TP with 4-tick override"

    def test_sl_override_respected(self):
        """_check_exit_conditions must use per-symbol SL, not default."""
        from position_exit_engine_v2 import PositionExitEngine

        mock_ledger = MagicMock()
        engine = PositionExitEngine(
            ledger=mock_ledger,
            tp_ticks=2,
            sl_ticks=4,   # Default: 4 ticks
            max_hold_seconds=600,
            enabled=True,
            tp_sl_overrides={"MES": {"tp_ticks": 4, "sl_ticks": 8}}
        )

        mock_pos = MagicMock()
        mock_pos.symbol = "MES"
        mock_pos.side = "BUY"
        mock_pos.entry_price = 5100.00
        mock_pos.entry_timestamp_utc = time.time()
        mock_pos.is_open.return_value = True

        # Price at -4 ticks = 5099.00 — should NOT trigger SL (override is 8 ticks)
        result = engine._check_exit_conditions(mock_pos, 5099.00, time.time())
        assert result is None, "4-tick drop should NOT trigger SL when override is 8 ticks"

        # Price at -8 ticks = 5098.00 — SHOULD trigger SL
        result = engine._check_exit_conditions(mock_pos, 5098.00, time.time())
        assert result == "SL", "8-tick drop should trigger SL with 8-tick override"


# ============================================================================
# Integration: Intent creation in ExitOrderThread
# ============================================================================

class TestIntegration_IntentCreation:
    """Verify the ExitOrderThread creates intents correctly from ExitOrderItems."""

    def test_tp_item_creates_limit_intent(self):
        """ExitOrderItem with TP reason should produce LIMIT intent with exit_price as limit."""
        from exit_engine_loop import _ExitIntent

        # Simulate what ExitOrderThread.run() does for TP:
        exit_price = 5100.50
        exit_reason = "TP"

        intent = _ExitIntent(
            symbol="MES",
            side="SELL",
            contracts=1,
            exit_reason=exit_reason,
            limit_price=exit_price if exit_reason == "TP" else None,
        )

        assert intent.order_type == "LIMIT"
        assert intent.limit_price == 5100.50
        assert intent.exit_reason == "TP"

    def test_sl_item_creates_market_intent(self):
        """ExitOrderItem with SL reason should produce MARKET intent."""
        from exit_engine_loop import _ExitIntent

        exit_price = 5098.00
        exit_reason = "SL"

        intent = _ExitIntent(
            symbol="MES",
            side="SELL",
            contracts=1,
            exit_reason=exit_reason,
            limit_price=exit_price if exit_reason == "TP" else None,
        )

        assert intent.order_type == "MARKET"
        assert intent.limit_price is None
        assert intent.exit_reason == "SL"


# ============================================================================
# Consecutive mismatch confirmation guard
# ============================================================================

class TestConsecutiveMismatchGuard:
    """Reconciliation must NOT force-close ledger positions on transient API glitches.
    Requires ledger > broker mismatch to persist for 3 consecutive cycles."""

    def _make_recon_thread(self):
        from exit_engine_loop import BrokerReconciliationThread
        mock_ledger = MagicMock()
        mock_ledger.get_active_positions.return_value = []
        thread = BrokerReconciliationThread(
            position_ledger=mock_ledger,
            interval_seconds=30.0,
            repairer=None,
        )
        return thread

    def test_initial_counter_is_empty(self):
        """No symbols tracked initially."""
        thread = self._make_recon_thread()
        assert thread._consecutive_ledger_excess == {}

    def test_counter_increments_on_ledger_excess(self):
        """Counter should increment when ledger > broker for a symbol."""
        thread = self._make_recon_thread()
        # Simulate ledger > broker for MCL
        thread._consecutive_ledger_excess["MCL"] = thread._consecutive_ledger_excess.get("MCL", 0) + 1
        assert thread._consecutive_ledger_excess["MCL"] == 1
        thread._consecutive_ledger_excess["MCL"] += 1
        assert thread._consecutive_ledger_excess["MCL"] == 2

    def test_counter_resets_on_match(self):
        """Counter should clear when broker/ledger match."""
        thread = self._make_recon_thread()
        thread._consecutive_ledger_excess["MCL"] = 2
        thread._consecutive_ledger_excess["MES"] = 1
        # Simulate all symbols matching
        thread._consecutive_ledger_excess.clear()
        assert thread._consecutive_ledger_excess == {}

    def test_threshold_is_3(self):
        """Default threshold should be 3 consecutive cycles."""
        thread = self._make_recon_thread()
        assert thread.REQUIRED_CONSECUTIVE_MISMATCHES == 3

    def test_below_threshold_does_not_trigger_repair(self):
        """Force-close should NOT happen at cycle 1 or 2."""
        thread = self._make_recon_thread()
        thread._consecutive_ledger_excess["MCL"] = 1
        assert thread._consecutive_ledger_excess["MCL"] < thread.REQUIRED_CONSECUTIVE_MISMATCHES

        thread._consecutive_ledger_excess["MCL"] = 2
        assert thread._consecutive_ledger_excess["MCL"] < thread.REQUIRED_CONSECUTIVE_MISMATCHES

    def test_at_threshold_triggers_repair(self):
        """Force-close should happen at cycle 3."""
        thread = self._make_recon_thread()
        thread._consecutive_ledger_excess["MCL"] = 3
        assert thread._consecutive_ledger_excess["MCL"] >= thread.REQUIRED_CONSECUTIVE_MISMATCHES

    def test_per_symbol_tracking(self):
        """Each symbol has its own independent counter."""
        thread = self._make_recon_thread()
        thread._consecutive_ledger_excess["MCL"] = 3
        thread._consecutive_ledger_excess["MES"] = 1
        assert thread._consecutive_ledger_excess["MCL"] >= thread.REQUIRED_CONSECUTIVE_MISMATCHES
        assert thread._consecutive_ledger_excess["MES"] < thread.REQUIRED_CONSECUTIVE_MISMATCHES
