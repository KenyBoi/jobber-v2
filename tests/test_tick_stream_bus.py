from __future__ import annotations

from unittest.mock import MagicMock

from tick_stream_bus import TickStreamBus


def test_get_pending_count_accepts_integer_response() -> None:
    bus = TickStreamBus.__new__(TickStreamBus)
    bus.client = MagicMock()
    bus.client.xpending.return_value = 0
    bus.logger = MagicMock()

    assert bus.get_pending_count("BTCUSDT", "cg:test") == 0


def test_get_pending_count_accepts_dict_response() -> None:
    bus = TickStreamBus.__new__(TickStreamBus)
    bus.client = MagicMock()
    bus.client.xpending.return_value = {"pending": 7}
    bus.logger = MagicMock()

    assert bus.get_pending_count("BTCUSDT", "cg:test") == 7
