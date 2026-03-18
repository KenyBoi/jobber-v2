from __future__ import annotations

from pathlib import Path
import json

from execution_session import (
    RuntimeExecutionAssembly,
    RuntimeExecutionAssemblyConfig,
    SessionMarket,
    SessionMode,
    create_session,
)
from session_scoped_ledger import SessionScopedLedger
from strategy_runtime_context import ClockInterface, DataAccessInterface


class _Clock(ClockInterface):
    def now_utc(self):
        from datetime import datetime, timezone

        return datetime.now(timezone.utc)

    def is_backtesting(self) -> bool:
        return False


class _DataAccess(DataAccessInterface):
    def get_ohlcv(self, symbol: str, timeframe: str, limit: int = 100) -> list:
        return [[1, 100.0, 101.0, 99.0, 100.5, 10.0]]

    def get_ticker(self, symbol: str) -> dict:
        return {"bid": 100.0, "ask": 101.0, "last": 100.5}

    def get_balance(self, asset: str) -> float:
        return 1000.0


class _Strategy:
    def __init__(self, context, config):
        self.context = context
        self.config = config
        self.runs = 0

    def run(self):
        self.runs += 1


def _write_runtime_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "runtime_config.json"
    config_path.write_text(
        json.dumps(
            {
                "version": "1.0.0",
                "strategy_id": "crypto_first_signal",
                "description": "Runtime seam test config",
                "trade_domain": "CRYPTO",
                "broker": "bybit",
                "leverage_profile": {"leverage": 1.0, "mode": "FIXED"},
                "symbols": ["BTCUSDT"],
            }
        )
    )
    return config_path


def test_session_lifecycle_syncs_ledger_flags(tmp_path: Path) -> None:
    session = create_session(
        symbol="MES",
        market=SessionMarket.FUTURES,
        mode=SessionMode.DRY,
        strategy_name="runtime-seam-test",
        session_root_base=str(tmp_path),
    )
    ledger = SessionScopedLedger(session.session_id, session.ledger_path)

    assert session.initialize()
    assert session.bind_datafeed(object())
    assert session.bind_ledger(ledger)
    assert session.bind_runner(object())

    assert ledger._session_active is False
    assert ledger._session_draining is False

    assert session.activate()
    assert ledger._session_active is True
    assert ledger._session_draining is False

    assert session.drain()
    assert ledger._session_active is True
    assert ledger._session_draining is True

    assert session.close()
    assert ledger._session_active is False
    assert ledger._session_draining is False


def test_runtime_execution_assembly_runs_and_closes(tmp_path: Path) -> None:
    config_path = _write_runtime_config(tmp_path)
    assembly = RuntimeExecutionAssembly(
        RuntimeExecutionAssemblyConfig(
            symbol="MES",
            strategy_name="runtime-seam-test",
            strategy_cls=_Strategy,
            config_path=str(config_path),
            clock=_Clock(),
            data_access=_DataAccess(),
            market=SessionMarket.FUTURES,
            mode=SessionMode.DRY,
            session_root_base=str(tmp_path),
            heartbeat_check_interval=1,
            ledger_check_interval=1,
            broker_check_interval=1,
        )
    )

    assert assembly.initialize()
    assert assembly.activate()

    assembly.run_once()

    assert assembly.runner.runtime_adapter.strategy.runs == 1
    assert assembly.session.is_active() is True
    assert assembly.shutdown() is True
    assert assembly.session.get_state().status.value == "CLOSED"
