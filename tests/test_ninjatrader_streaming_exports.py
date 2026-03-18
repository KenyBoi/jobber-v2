from __future__ import annotations

from services.data_streaming import NinjaTraderStreamAdapter


def test_streaming_package_exports_ninjatrader_adapter() -> None:
    adapter = NinjaTraderStreamAdapter(symbols=["MES"])
    assert adapter.name == "ninjatrader"
