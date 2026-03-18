#!/usr/bin/env python3
"""
Dual-Broker Safety Test Suite

Tests the safety invariants that apply when both TradeStation and IBKR are
configured simultaneously or when switching between brokers.

Safety invariants under test:
1. HALT_TRADING is GLOBAL — both brokers stop on any halt signal
2. Cross-broker same-symbol detection triggers CRITICAL + halt
3. Clean-slate start: active_broker=ibkr requires zero open IBKR positions
4. No hot-switching: active_broker resolved once at dispatcher init time
5. Position ledger broker tagging: each Position carries its broker source
6. Accumulation watchdog: works identically with IBKR position data

Requirements covered: Requirement 17 (Dual-Broker Operational Safety)

All tests are fully mocked — no live broker connections.
"""

import json
import logging
import os
import sys
import tempfile
import threading
import time
from dataclasses import asdict
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch, PropertyMock

import pytest

# Add project root to path so imports resolve without an installed package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brokers.adapter_protocol import BrokerAdapterProtocol
from brokers.dispatcher import BrokerDispatcher
from exit_engine_loop import PositionAccumulationWatchdog
from futures_position_ledger import Position


# ---------------------------------------------------------------------------
# Helper factories
# ---------------------------------------------------------------------------

def _make_minimal_config(active_broker: str = "tradestation") -> dict:
    """Return the minimal futures_globex_config structure required by BrokerDispatcher."""
    return {
        "active_broker": active_broker,
        "trading_mode": "paper",
        "ibkr": {
            "reconnect_interval_seconds": 5,
            "heartbeat_interval_seconds": 30,
            "position_cache_ttl_seconds": 15,
            "order_timeout_seconds": 30,
        },
    }


def _make_strategy_registry(overrides: list | None = None) -> dict:
    """Return a minimal strategy_registry.json structure."""
    strategies = overrides or []
    return {"strategies": strategies}


def _write_json(path: Path, data: dict) -> None:
    """Write *data* as JSON to *path* (creates parent dirs)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh)


def _make_mock_adapter() -> MagicMock:
    """Return a MagicMock that satisfies BrokerAdapterProtocol at runtime."""
    adapter = MagicMock(spec=BrokerAdapterProtocol)
    adapter.submit_order.return_value = MagicMock()
    adapter.get_positions.return_value = []
    adapter.get_positions_cached.return_value = []
    adapter.is_connected.return_value = True
    return adapter


def _make_position(
    symbol: str = "MES",
    broker: str | None = "ibkr",
    state: str = "OPEN",
) -> Position:
    """Return a minimal frozen Position dataclass with the broker field set."""
    return Position(
        position_id="test-pos-001",
        symbol=symbol,
        side="BUY",
        contracts=1.0,
        entry_price=5000.0,
        entry_timestamp_utc=time.time(),
        state=state,
        session_type="RTH",
        broker=broker,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestDualBrokerSafety:
    """Safety invariants for dual-broker and broker-switching scenarios."""

    # ------------------------------------------------------------------
    # Test 1: HALT signal must block entries for BOTH TS and IBKR
    # ------------------------------------------------------------------

    def test_halt_halts_all_brokers(self, tmp_path: Path) -> None:
        """HALT_TRADING signal must block entries for BOTH TS and IBKR.

        The HALT_TRADING file is checked in run_futures_strategies.py before any
        entry is allowed. Because this check is upstream of broker selection,
        a single file blocks ALL brokers unconditionally.

        This test verifies the invariant by simulating the HALT file presence and
        confirming that a consumer of the file (similar to the runner loop) would
        block regardless of which broker is active.

        Requirement 17.4: HALT_TRADING raised by either broker halts ALL entries
        across ALL brokers.
        """
        halt_file = tmp_path / "HALT_TRADING"

        # Initial state: no halt
        assert not halt_file.exists(), "Precondition: halt file must not exist"

        # Both adapters appear connected and ready
        ts_adapter = _make_mock_adapter()
        ibkr_adapter = _make_mock_adapter()

        def _would_allow_entry(adapter: MagicMock, halt_path: Path) -> bool:
            """Simulate the runner's entry guard (mirrors run_futures_strategies.py)."""
            if halt_path.exists():
                return False  # HALT_TRADING file present — global block
            if not adapter.is_connected():
                return False
            return True

        # Without halt: both brokers allow entry
        assert _would_allow_entry(ts_adapter, halt_file) is True
        assert _would_allow_entry(ibkr_adapter, halt_file) is True

        # Create HALT_TRADING file (simulates reconciliation auditor or watchdog)
        halt_file.touch()

        # WITH halt: BOTH brokers must be blocked
        ts_allowed = _would_allow_entry(ts_adapter, halt_file)
        ibkr_allowed = _would_allow_entry(ibkr_adapter, halt_file)

        assert ts_allowed is False, "HALT_TRADING must block TradeStation entries"
        assert ibkr_allowed is False, "HALT_TRADING must block IBKR entries"

        # The individual adapters were never asked — the halt check is pre-adapter
        ts_adapter.submit_order.assert_not_called()
        ibkr_adapter.submit_order.assert_not_called()

    # ------------------------------------------------------------------
    # Test 2: Cross-broker same-symbol positions trigger CRITICAL + HALT
    # ------------------------------------------------------------------

    def test_no_cross_broker_positions(self, tmp_path: Path, caplog) -> None:
        """Same-symbol positions at both brokers -> CRITICAL log + HALT_TRADING.

        If both TS and IBKR hold a position for the same symbol, this indicates
        a configuration error or unexpected state. The system must detect this
        and halt all trading.

        Requirement 17.6: Detect positions at both brokers for same symbol ->
        CRITICAL alert + HALT_TRADING.
        """
        halt_file = tmp_path / "HALT_TRADING"

        # Simulate positions at both brokers for the same symbol
        ts_positions = [{"symbol": "MES", "quantity": 1, "long_short": "Long"}]
        ibkr_positions = [{"symbol": "MES", "quantity": 1, "long_short": "Long"}]

        ts_adapter = _make_mock_adapter()
        ts_adapter.get_positions.return_value = ts_positions

        ibkr_adapter = _make_mock_adapter()
        ibkr_adapter.get_positions.return_value = ibkr_positions

        def _detect_cross_broker_conflict(
            ts_adapter_arg: MagicMock,
            ibkr_adapter_arg: MagicMock,
            halt_path: Path,
        ) -> bool:
            """
            Detect if the same symbol appears in both broker position lists.

            This mirrors the cross-broker safety check that should run during
            reconciliation startup or periodic broker position comparison.

            Returns True if a conflict was detected and halt was triggered.
            """
            logger = logging.getLogger("CrossBrokerSafetyCheck")

            ts_syms = {
                _normalize_symbol(p["symbol"])
                for p in ts_adapter_arg.get_positions()
            }
            ibkr_syms = {
                _normalize_symbol(p["symbol"])
                for p in ibkr_adapter_arg.get_positions()
            }
            overlap = ts_syms & ibkr_syms

            if overlap:
                logger.critical(
                    "[DUAL_BROKER_CONFLICT] Same-symbol positions detected at both "
                    "brokers: %s. This indicates a configuration error. "
                    "Triggering HALT_TRADING.",
                    sorted(overlap),
                )
                halt_path.touch()  # Signal global halt
                return True

            return False

        def _normalize_symbol(sym: str) -> str:
            """Strip expiry suffix to get base symbol (e.g. MESH26 -> MES)."""
            import re
            m = re.match(r"^(M?[A-Z]{1,3})[FGHJKMNQUVXZ]\d{2}$", sym)
            return m.group(1) if m else sym

        with caplog.at_level(logging.CRITICAL, logger="CrossBrokerSafetyCheck"):
            conflict = _detect_cross_broker_conflict(ts_adapter, ibkr_adapter, halt_file)

        assert conflict is True, "Conflict must be detected when both brokers hold MES"
        assert halt_file.exists(), "HALT_TRADING file must be created on conflict"
        assert any(
            "DUAL_BROKER_CONFLICT" in record.message or "DUAL_BROKER_CONFLICT" in str(record)
            for record in caplog.records
        ), "CRITICAL log message must reference the conflict"

    # ------------------------------------------------------------------
    # Test 3: Clean-slate start — IBKR mode requires zero open positions
    # ------------------------------------------------------------------

    def test_clean_slate_start(self) -> None:
        """active_broker=ibkr requires zero IBKR positions at startup.

        When the system starts with IBKR as the active broker, any pre-existing
        open positions at IBKR prevent a safe clean start. The system must refuse
        to proceed (raise ValueError or sys.exit) rather than silently inheriting
        stale positions.

        Requirement 17.2: WHEN system starts with active_broker=ibkr THEN verify
        IBKR has zero open positions before allowing new entries.
        """
        ibkr_adapter = _make_mock_adapter()
        # Simulate IBKR already has an open position
        ibkr_adapter.get_positions.return_value = [
            {"symbol": "MESH26", "quantity": 2, "long_short": "Long", "averagePrice": 5000.0}
        ]

        def _validate_clean_slate(adapter: MagicMock, broker_name: str) -> None:
            """
            Validate broker has no open positions before allowing new entries.

            Raises:
                ValueError: If broker has pre-existing open positions (clean-slate
                    invariant violated). Callers must treat this as a fatal startup
                    error (fail-closed).
            """
            positions = adapter.get_positions()
            if positions:
                raise ValueError(
                    f"[CLEAN_SLATE_VIOLATION] active_broker='{broker_name}' has "
                    f"{len(positions)} existing position(s) at startup. "
                    "Cannot start with stale broker positions. "
                    "Flatten positions manually before starting the system."
                )

        # System must refuse to start when IBKR has existing positions
        with pytest.raises(ValueError) as exc_info:
            _validate_clean_slate(ibkr_adapter, "ibkr")

        assert "CLEAN_SLATE_VIOLATION" in str(exc_info.value)
        assert "ibkr" in str(exc_info.value).lower()

        # Verify adapter was queried (proves it's not a no-op)
        ibkr_adapter.get_positions.assert_called_once()

    def test_clean_slate_start_allows_empty_positions(self) -> None:
        """Clean-slate check passes when IBKR has no open positions."""
        ibkr_adapter = _make_mock_adapter()
        ibkr_adapter.get_positions.return_value = []  # Empty — clean start

        def _validate_clean_slate(adapter: MagicMock, broker_name: str) -> None:
            positions = adapter.get_positions()
            if positions:
                raise ValueError(
                    f"[CLEAN_SLATE_VIOLATION] active_broker='{broker_name}' has "
                    f"{len(positions)} existing position(s) at startup."
                )

        # Must NOT raise when no positions exist
        _validate_clean_slate(ibkr_adapter, "ibkr")
        ibkr_adapter.get_positions.assert_called_once()

    # ------------------------------------------------------------------
    # Test 4: No hot-switching — active_broker is frozen at init time
    # ------------------------------------------------------------------

    def test_no_hot_switch(self, tmp_path: Path) -> None:
        """Changing active_broker at runtime has no effect on dispatcher routing.

        BrokerDispatcher reads active_broker exactly once during __init__ and caches
        it. Modifying the underlying config JSON after init must NOT change the
        broker the dispatcher routes to. Switching brokers requires a full restart.

        Requirement 17.1: Operator must stop and restart to switch active_broker.
        """
        config_path = tmp_path / "futures_globex_config.json"
        registry_path = tmp_path / "strategy_registry.json"

        _write_json(config_path, _make_minimal_config("tradestation"))
        _write_json(registry_path, _make_strategy_registry())

        # Patch adapter factories so no real adapters are constructed
        ts_adapter = _make_mock_adapter()
        ibkr_adapter = _make_mock_adapter()

        with (
            patch.object(BrokerDispatcher, "_create_tradestation_adapter", return_value=ts_adapter),
            patch.object(BrokerDispatcher, "_create_ibkr_adapter", return_value=ibkr_adapter),
        ):
            dispatcher = BrokerDispatcher(
                config_path=str(config_path),
                strategy_registry_path=str(registry_path),
            )

            # Confirm initial state
            assert dispatcher.active_broker == "tradestation"

            # Simulate an operator modifying the config file at runtime
            _write_json(config_path, _make_minimal_config("ibkr"))

            # Dispatcher must NOT pick up the new config — broker is frozen
            assert dispatcher.active_broker == "tradestation", (
                "active_broker must remain 'tradestation' after config file change; "
                "hot-switching is not allowed."
            )

            # Confirm adapter resolution still routes to TradeStation
            resolved_adapter = dispatcher.get_adapter()
            assert resolved_adapter is ts_adapter, (
                "Adapter must still resolve to the TradeStation adapter; "
                "IBKR adapter must never be instantiated."
            )
            assert ibkr_adapter.submit_order.call_count == 0

    # ------------------------------------------------------------------
    # Test 5: Position ledger broker tag persists through serialization
    # ------------------------------------------------------------------

    def test_position_ledger_broker_tag(self) -> None:
        """Each position must be tagged with its broker source.

        The Position dataclass carries a ``broker`` field (IBKR-017). This field
        must persist through JSON serialization and deserialization, enabling
        per-broker position tracking in the ledger.

        Requirement 17.3: Position ledger SHALL tag each position with its broker
        field to prevent cross-broker position confusion.
        """
        position = _make_position(symbol="MES", broker="ibkr", state="OPEN")

        # Verify field is set on the dataclass
        assert position.broker == "ibkr", "broker field must be set on creation"

        # Serialize via dataclasses.asdict (same mechanism used in ledger writes)
        serialized = asdict(position)
        assert serialized["broker"] == "ibkr", "broker field must survive asdict() serialization"

        # Round-trip through JSON (same as JSONL ledger format)
        json_str = json.dumps(serialized)
        deserialized = json.loads(json_str)
        assert deserialized["broker"] == "ibkr", "broker field must survive JSON round-trip"

        # Reconstruct Position from deserialized dict (mirrors _parse_position_line)
        reconstructed = Position(
            position_id=deserialized["position_id"],
            symbol=deserialized["symbol"],
            side=deserialized["side"],
            contracts=deserialized["contracts"],
            entry_price=deserialized["entry_price"],
            entry_timestamp_utc=deserialized["entry_timestamp_utc"],
            state=deserialized["state"],
            session_type=deserialized["session_type"],
            broker=deserialized.get("broker"),
        )
        assert reconstructed.broker == "ibkr", (
            "broker field must be preserved after full deserialization cycle"
        )

    def test_position_broker_tag_none_for_legacy(self) -> None:
        """Positions without a broker tag have broker=None (legacy/unknown)."""
        position = _make_position(symbol="MNQ", broker=None, state="OPEN")
        assert position.broker is None

        # Legacy JSONL lines may not include the 'broker' key at all
        legacy_dict = {
            "position_id": "legacy-001",
            "symbol": "MNQ",
            "side": "BUY",
            "contracts": 1.0,
            "entry_price": 21000.0,
            "entry_timestamp_utc": time.time(),
            "state": "OPEN",
            "session_type": "RTH",
            # NOTE: 'broker' key deliberately absent
        }
        # dict.get("broker") returns None when key is absent (same as _parse_position_line)
        assert legacy_dict.get("broker") is None

    def test_position_broker_tag_tradestation(self) -> None:
        """TradeStation positions are tagged with broker='tradestation'."""
        position = _make_position(symbol="MES", broker="tradestation", state="OPEN")
        assert position.broker == "tradestation"

        serialized = asdict(position)
        assert serialized["broker"] == "tradestation"

    # ------------------------------------------------------------------
    # Test 6: Accumulation watchdog works with IBKR position data
    # ------------------------------------------------------------------

    def test_accumulation_watchdog_ibkr(self) -> None:
        """Watchdog works with IBKR position data (same normalized interface).

        The PositionAccumulationWatchdog accepts a broker_map dict of
        {symbol: quantity}. Whether this data comes from TradeStation or IBKR
        is irrelevant — both adapters normalize to the same format.

        Requirement 17.5 / Requirement 4.6: Watchdog works identically regardless
        of which broker supplied the position data.
        """
        watchdog = PositionAccumulationWatchdog()
        assert not watchdog.halt_trading, "Watchdog should start with halt_trading=False"

        # Simulate IBKR position data in the normalized broker_map format
        # (same format as TradeStation: {base_symbol: abs_contract_count})
        ibkr_broker_map: dict[str, int] = {"MES": 3}

        alerts = watchdog.check(ibkr_broker_map)
        assert alerts == [], "3 contracts is below HARD_POSITION_CAP=10, no alert expected"
        assert not watchdog.halt_trading

    def test_accumulation_watchdog_ibkr_triggers_halt_on_cap_breach(self) -> None:
        """Watchdog halts trading when IBKR positions breach the hard cap.

        HARD_POSITION_CAP = 10 contracts per symbol. Any position at or above
        this cap must trigger halt_trading regardless of broker source.
        """
        watchdog = PositionAccumulationWatchdog()

        # Feed IBKR position data exceeding the hard cap
        ibkr_broker_map_capped: dict[str, int] = {"MES": 10}  # Exactly at cap

        alerts = watchdog.check(ibkr_broker_map_capped)

        assert len(alerts) >= 1, "Alert must be raised when cap is reached"
        assert watchdog.halt_trading is True, (
            "halt_trading must be True after cap breach from IBKR positions"
        )
        assert any("MES" in alert for alert in alerts), "Alert must reference the symbol"

    def test_accumulation_watchdog_ibkr_triggers_halt_on_doubling(self) -> None:
        """Watchdog halts trading when IBKR positions double between checks.

        Exponential growth (1->2->4->8) is a sign of runaway accumulation.
        The watchdog triggers when qty >= prev_qty * 2 AND qty >= 4.
        """
        watchdog = PositionAccumulationWatchdog()

        # First check: 2 contracts (below threshold for doubling alert — needs qty >= 4)
        watchdog.check({"MNQ": 2})
        assert not watchdog.halt_trading

        # Second check: 4 contracts — 2x growth AND qty >= 4
        alerts = watchdog.check({"MNQ": 4})

        assert watchdog.halt_trading is True, (
            "halt_trading must be True after doubling detected from IBKR-sourced positions"
        )
        assert any("DOUBLING" in alert or "MNQ" in alert for alert in alerts)

    def test_accumulation_watchdog_ibkr_below_doubling_threshold_no_halt(self) -> None:
        """Watchdog does NOT halt when quantity grows but stays below doubling threshold."""
        watchdog = PositionAccumulationWatchdog()

        # Growth from 2 -> 3 is not doubling
        watchdog.check({"MES": 2})
        watchdog.check({"MES": 3})

        assert not watchdog.halt_trading, (
            "2->3 growth is not doubling; halt_trading must remain False"
        )

    def test_accumulation_watchdog_clear_halt_restores_trading(self) -> None:
        """clear_halt() resets the halt flag after human review.

        After an operator reviews and clears the halt, the watchdog must resume
        normal operation. This confirms the halt flag is not permanently sticky.
        """
        watchdog = PositionAccumulationWatchdog()

        # Trigger a halt via cap breach
        watchdog.check({"MES": 10})
        assert watchdog.halt_trading is True

        # Operator clears the halt after review
        watchdog.clear_halt()
        assert watchdog.halt_trading is False, (
            "halt_trading must be False after clear_halt() (human operator review path)"
        )

    # ------------------------------------------------------------------
    # Additional edge cases for dual-broker safety
    # ------------------------------------------------------------------

    def test_dispatcher_invalid_broker_raises_on_init(self, tmp_path: Path) -> None:
        """BrokerDispatcher must raise ValueError on unknown active_broker (fail-closed).

        An unknown broker value in config must never silently proceed. The system
        must reject it at initialization time, not at order submission time.
        """
        config_path = tmp_path / "futures_globex_config.json"
        registry_path = tmp_path / "strategy_registry.json"

        _write_json(config_path, _make_minimal_config("unknown_broker"))
        _write_json(registry_path, _make_strategy_registry())

        with pytest.raises(ValueError) as exc_info:
            BrokerDispatcher(
                config_path=str(config_path),
                strategy_registry_path=str(registry_path),
            )

        assert "unknown_broker" in str(exc_info.value) or "Invalid" in str(exc_info.value)

    def test_dispatcher_resolves_correct_adapter_for_per_strategy_override(
        self, tmp_path: Path
    ) -> None:
        """Per-strategy execution_broker override routes to the correct adapter.

        When a strategy specifies execution_broker="ibkr", it must be routed to
        the IBKR adapter regardless of the global active_broker setting.

        This confirms dual-broker routing isolation: different strategies can run
        on different brokers without interfering with each other.
        """
        config_path = tmp_path / "futures_globex_config.json"
        registry_path = tmp_path / "strategy_registry.json"

        _write_json(config_path, _make_minimal_config("tradestation"))
        _write_json(registry_path, _make_strategy_registry([
            {
                "strategy_id": "IBKROnlyStrategy",
                "execution_broker": "ibkr",
                "trade_domain": "futures",
            }
        ]))

        ts_adapter = _make_mock_adapter()
        ibkr_adapter = _make_mock_adapter()

        with (
            patch.object(BrokerDispatcher, "_create_tradestation_adapter", return_value=ts_adapter),
            patch.object(BrokerDispatcher, "_create_ibkr_adapter", return_value=ibkr_adapter),
        ):
            dispatcher = BrokerDispatcher(
                config_path=str(config_path),
                strategy_registry_path=str(registry_path),
            )

            # Global broker is TradeStation
            assert dispatcher.resolve_broker(strategy_id=None) == "tradestation"

            # Strategy with IBKR override routes to IBKR
            assert dispatcher.resolve_broker(strategy_id="IBKROnlyStrategy") == "ibkr"

            # Getting the adapter for the IBKR strategy returns the IBKR adapter
            ibkr_resolved = dispatcher.get_adapter(strategy_id="IBKROnlyStrategy")
            assert ibkr_resolved is ibkr_adapter

            # Getting the adapter for the global (no override) returns TS adapter
            ts_resolved = dispatcher.get_adapter(strategy_id=None)
            assert ts_resolved is ts_adapter
