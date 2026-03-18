import json
import sys
from pathlib import Path


project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from futures_position_ledger import FuturesPositionLedger
from ledgers.confidence.enhanced_features import EnhancedFeatureExtractor


def _make_bars(count: int) -> list[list[float]]:
    bars: list[list[float]] = []
    base_ts = 1_700_000_000_000
    for index in range(count):
        bars.append(
            [
                base_ts + (index * 60_000),
                100.0 + index,
                101.0 + index,
                99.0 + index,
                100.5 + index,
                1_000.0 + index,
            ]
        )
    return bars


class DummyDataAccess:
    def __init__(self, bars: list[list[float]]):
        self.bars = bars
        self.calls: list[tuple[str, str, int]] = []

    def get_ohlcv(self, symbol: str, timeframe: str, limit: int = 100) -> list[list[float]]:
        self.calls.append((symbol, timeframe, limit))
        return self.bars


def test_enhanced_features_uses_authoritative_entry_snapshot_without_backfill():
    bars = _make_bars(32)
    data_access = DummyDataAccess(_make_bars(32))
    extractor = EnhancedFeatureExtractor(
        data_access=data_access,
        allow_backfill_ohlcv=False,
    )

    trade = {
        "symbol": "MES",
        "entry_timestamp_utc": 1_700_000_000,
        "bar_history": bars,
        "entry_snapshot_status": "captured",
    }

    result = extractor._get_ohlcv_at_entry("MES", trade["entry_timestamp_utc"], trade=trade)

    assert result == bars
    assert data_access.calls == []


def test_enhanced_features_refuses_unanchored_backfill_by_default():
    data_access = DummyDataAccess(_make_bars(32))
    extractor = EnhancedFeatureExtractor(
        data_access=data_access,
        allow_backfill_ohlcv=False,
    )

    trade = {
        "symbol": "MES",
        "entry_timestamp_utc": 1_700_000_000,
        "bar_history": [],
        "entry_snapshot_status": "missing",
    }

    result = extractor._get_ohlcv_at_entry("MES", trade["entry_timestamp_utc"], trade=trade)

    assert result is None
    assert data_access.calls == []


def test_enhanced_features_preserves_backward_compat_for_old_ledgers_with_bar_history():
    bars = _make_bars(32)
    data_access = DummyDataAccess(_make_bars(32))
    extractor = EnhancedFeatureExtractor(
        data_access=data_access,
        allow_backfill_ohlcv=False,
    )

    trade = {
        "symbol": "MES",
        "entry_timestamp_utc": 1_700_000_000,
        "bar_history": bars,
    }

    result = extractor._get_ohlcv_at_entry("MES", trade["entry_timestamp_utc"], trade=trade)

    assert result == bars
    assert data_access.calls == []


def test_enhanced_features_allows_backfill_only_when_explicitly_enabled():
    fallback_bars = _make_bars(32)
    data_access = DummyDataAccess(fallback_bars)
    extractor = EnhancedFeatureExtractor(
        data_access=data_access,
        allow_backfill_ohlcv=True,
    )

    trade = {
        "symbol": "MES",
        "entry_timestamp_utc": 1_700_000_000,
        "bar_history": [],
        "entry_snapshot_status": "missing",
    }

    result = extractor._get_ohlcv_at_entry("MES", trade["entry_timestamp_utc"], trade=trade)

    assert result == fallback_bars
    assert data_access.calls == [("ES", "1m", extractor.OHLCV_BARS_NEEDED)]


def test_position_ledger_persists_entry_snapshot_status(tmp_path):
    ledger_path = tmp_path / "futures_positions.jsonl"
    ledger = FuturesPositionLedger(ledger_path=str(ledger_path))
    bars = _make_bars(24)

    opened = ledger.open_position(
        symbol="MES",
        side="BUY",
        contracts=1,
        entry_price=5_000.0,
        entry_timestamp_utc=1_700_000_000,
        strategy_name="snapshot-test",
        bar_history=bars,
        entry_snapshot_status="captured",
    )

    records = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert records[-1]["entry_snapshot_status"] == "captured"

    reloaded = FuturesPositionLedger(ledger_path=str(ledger_path))
    loaded = reloaded.get_position(opened.position_id)

    assert loaded is not None
    assert loaded.entry_snapshot_status == "captured"
    assert loaded.bar_history == bars
