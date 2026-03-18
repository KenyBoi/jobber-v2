from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from futures_order_models import ExecutionStatus, FuturesOrderRequest, FuturesOrderResult


class MockNinjaTraderAdapter:
    def __init__(self, config: dict | None = None) -> None:
        self.config = config or {}
        self.submitted_orders: list[FuturesOrderRequest] = []

    def submit_order(self, order_request: FuturesOrderRequest) -> FuturesOrderResult:
        self.submitted_orders.append(order_request)
        return FuturesOrderResult(
            status=ExecutionStatus.ACCEPTED,
            order_id="NT-200",
            normalized_symbol=order_request.normalized_symbol,
            trading_symbol="MES 03-26",
            side=order_request.side,
            contracts=order_request.contracts,
            filled_contracts=0.0,
            average_fill_price=None,
            failure_reason=None,
            failure_detail=None,
            submitted_at=order_request.timestamp,
            completed_at=order_request.timestamp,
            gate_decision_reason=None,
        )

    def get_positions(self) -> list[dict]:
        return []

    def get_positions_cached(self) -> list[dict]:
        return []

    def invalidate_position_cache(self) -> None:
        return None

    def cancel_order(self, order_id: str) -> bool:
        return True

    def is_connected(self) -> bool:
        return True


def _write_json(path: Path, payload: dict) -> str:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def _build_request() -> FuturesOrderRequest:
    return FuturesOrderRequest(
        symbol="MESH26",
        side="BUY",
        contracts=1.0,
        order_type="MARKET",
        limit_price=None,
        reduce_only=False,
        normalized_symbol="MES",
        timestamp=1_731_000_000.0,
        stop_price=None,
    )


def test_dispatcher_accepts_ninjatrader_as_active_broker(tmp_path: Path) -> None:
    from brokers.dispatcher import BrokerDispatcher

    config_path = _write_json(
        tmp_path / "futures_globex_config.json",
        {
            "active_broker": "ninjatrader",
            "trading_mode": "paper",
            "ninjatrader": {"account": "Sim101", "mode": "paper"},
        },
    )
    registry_path = _write_json(tmp_path / "strategy_registry.json", {"strategies": []})

    dispatcher = BrokerDispatcher(config_path=config_path, strategy_registry_path=registry_path)

    assert dispatcher.active_broker == "ninjatrader"
    assert dispatcher.resolve_broker(None) == "ninjatrader"


def test_dispatcher_routes_strategy_override_to_ninjatrader(tmp_path: Path) -> None:
    from brokers.dispatcher import BrokerDispatcher

    config_path = _write_json(
        tmp_path / "futures_globex_config.json",
        {"active_broker": "tradestation", "trading_mode": "paper"},
    )
    registry_path = _write_json(
        tmp_path / "strategy_registry.json",
        {
            "strategies": [
                {"strategy_id": "nt-only", "execution_broker": "ninjatrader"}
            ]
        },
    )

    dispatcher = BrokerDispatcher(config_path=config_path, strategy_registry_path=registry_path)

    assert dispatcher.resolve_broker("nt-only") == "ninjatrader"


def test_dispatcher_lazy_creates_ninjatrader_adapter_and_submits_order(tmp_path: Path) -> None:
    from brokers.dispatcher import BrokerDispatcher

    config_path = _write_json(
        tmp_path / "futures_globex_config.json",
        {
            "active_broker": "ninjatrader",
            "trading_mode": "paper",
            "ninjatrader": {"account": "Sim101", "mode": "paper"},
        },
    )
    registry_path = _write_json(tmp_path / "strategy_registry.json", {"strategies": []})
    dispatcher = BrokerDispatcher(config_path=config_path, strategy_registry_path=registry_path)

    mock_adapter = MockNinjaTraderAdapter(config=dispatcher._ninjatrader_config)
    with patch.object(
        dispatcher,
        "_create_ninjatrader_adapter",
        return_value=mock_adapter,
    ) as mock_create:
        result = dispatcher.submit_order(_build_request())

    assert result.status == ExecutionStatus.ACCEPTED
    assert mock_adapter.submitted_orders[0].normalized_symbol == "MES"
    mock_create.assert_called_once_with()
