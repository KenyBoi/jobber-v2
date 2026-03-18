from __future__ import annotations

import ast
from pathlib import Path


def _load_runtime_route_helpers():
    source_path = Path(__file__).resolve().parents[1] / "run_futures_strategies.py"
    source = source_path.read_text(encoding="utf-8", errors="surrogateescape")
    module = ast.parse(source, filename=str(source_path))
    helper_names = {
        "_configured_active_broker",
        "_should_fail_closed_on_dispatcher_init_error",
    }
    helper_nodes = [
        node for node in module.body if isinstance(node, ast.FunctionDef) and node.name in helper_names
    ]
    helper_module = ast.Module(body=helper_nodes, type_ignores=[])
    namespace: dict[str, object] = {}
    exec(compile(helper_module, str(source_path), "exec"), namespace, namespace)
    return (
        namespace["_configured_active_broker"],
        namespace["_should_fail_closed_on_dispatcher_init_error"],
    )


_configured_active_broker, _should_fail_closed_on_dispatcher_init_error = _load_runtime_route_helpers()


def test_configured_active_broker_normalizes_explicit_ninjatrader_selection() -> None:
    assert _configured_active_broker({"active_broker": "  NinjaTrader  "}) == "ninjatrader"


def test_configured_active_broker_defaults_fail_closed_to_tradestation() -> None:
    assert _configured_active_broker({}) == "tradestation"
    assert _configured_active_broker({"active_broker": None}) == "tradestation"


def test_dispatcher_init_errors_fail_closed_for_ninjatrader_and_ibkr_only() -> None:
    assert _should_fail_closed_on_dispatcher_init_error({"active_broker": "ninjatrader"}) is True
    assert _should_fail_closed_on_dispatcher_init_error({"active_broker": "ibkr"}) is True
    assert _should_fail_closed_on_dispatcher_init_error({"active_broker": "tradestation"}) is False
