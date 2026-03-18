from __future__ import annotations

import sys
import types
from pathlib import Path

sys.modules.setdefault(
    "fcntl",
    types.SimpleNamespace(flock=lambda *_args, **_kwargs: None, LOCK_EX=1, LOCK_NB=2),
)

import tick_ingestor as ingestor


def test_parquet_writer_quarantines_corrupt_daily_file(monkeypatch, tmp_path: Path) -> None:
    write_calls: list[bool] = []

    def fake_write(filename: str, df, append: bool, compression: str, file_scheme: str, write_index: bool) -> None:
        write_calls.append(append)
        path = Path(filename)
        if append:
            raise TypeError("corrupt parquet")
        path.write_text("recreated", encoding="utf-8")

    monkeypatch.setitem(sys.modules, "fastparquet", types.SimpleNamespace(write=fake_write))
    monkeypatch.setattr(ingestor, "_compression", lambda: "GZIP")

    writer = ingestor.ParquetTickWriter(output_root=tmp_path, symbol="BTCUSDT")
    writer.current_date = "2026-03-13"
    writer.current_path = writer.symbol_dir / "2026-03-13.parquet"
    writer.current_path.write_text("broken", encoding="utf-8")

    tick = ingestor.TickRecord(
        symbol="BTCUSDT",
        price=62000.5,
        size=1,
        ts_exchange="2026-03-13T21:14:12+00:00",
        ts_local=123,
        source="bybit",
    )

    writer.append(tick)

    assert write_calls == [True, False]
    assert writer.current_path.exists()
    quarantined = list(writer.symbol_dir.glob("2026-03-13.parquet.corrupt-*"))
    assert quarantined
