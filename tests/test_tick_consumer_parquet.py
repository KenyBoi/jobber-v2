from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

sys.modules.setdefault(
    "fcntl",
    types.SimpleNamespace(flock=lambda *_args, **_kwargs: None, LOCK_EX=1, LOCK_NB=2),
)

import tick_consumer_parquet as consumer_module


class _FakeWriter:
    def __init__(self) -> None:
        self.appended = []

    def append(self, tick) -> None:
        self.appended.append(tick)

    def stats(self) -> dict[str, int]:
        return {"ticks_written": len(self.appended), "dropped_duplicates": 0}


class _FakeBus:
    def __init__(self, redis_url=None) -> None:
        self.client = None
        self.read_messages = MagicMock(return_value=[])
        self.ack_message = MagicMock(return_value=True)

    def create_consumer_group(self, **_kwargs) -> bool:
        return True

    def get_pending_count(self, *_args, **_kwargs) -> int:
        return 0


def test_consumer_process_batch_uses_append(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(consumer_module, "TickStreamBus", _FakeBus)
    redis_client = MagicMock()
    consumer = consumer_module.TickParquetConsumer(
        redis_client=redis_client,
        symbols=["BTCUSDT"],
        output_root=tmp_path,
        batch_size=10,
        block_ms=1,
    )
    fake_writer = _FakeWriter()
    consumer.writers["BTCUSDT"] = fake_writer

    consumer.bus.read_messages = MagicMock(
        return_value=[
            (
                "ticks:BTCUSDT",
                b"1-0",
                {
                    b"symbol": b"BTCUSDT",
                    b"price": b"62000.5",
                    b"size": b"1",
                    b"timestamp_utc": b"2026-03-13T21:14:12+00:00",
                    b"source": b"bybit",
                    b"ingestion_ts_local": b"123",
                },
            )
        ]
    )
    consumer.bus.ack_message = MagicMock(return_value=True)

    import asyncio

    asyncio.run(consumer._consume_batch("BTCUSDT"))

    assert len(fake_writer.appended) == 1
    consumer.bus.ack_message.assert_called_once()
