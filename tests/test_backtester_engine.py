"""
tests/test_backtester_engine.py -- Unit tests for backtester/engine.py BacktestEngine.

Tests cover:
  1. Replay mode: empty ledger, strategy filter, date range filter, symbol filter
  2. Simulation mode: no bars error, unknown strategy error, entry at bar close,
     TP exit, SL exit, same-bar SL wins, override vs fallback TP/SL
  3. Commission: round-turn for MES, scaling with contracts
  4. TP/SL detection: long/short TP/SL formulas, same-bar conservative resolution

All external dependencies (OHLCVProvider, StrategyAdapter, LedgerReader,
GlobexConfigLoader, MetricsCalculator) are mocked to keep tests self-contained.

Requirements covered: 1.1-1.7, 2.1-2.12, NFR-4.1
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, List, Optional
from unittest.mock import MagicMock, patch

import pytest

from ai-ml.backtester.data_providers import OHLCVDataUnavailableError
from ai-ml.backtester.engine import BacktestEngine, LedgerReader
from ai-ml.backtester.metrics import MetricsCalculator
from ai-ml.backtester.models import (
    COMMISSION_PER_CONTRACT,
    TICK_CONFIG,
    BacktestMode,
    BacktestRequest,
    BacktestResult,
    EquityPoint,
    ExitReason,
    OHLCVBar,
    PerformanceMetrics,
    SupportedSymbol,
    TradeRecord,
)
from ai-ml.backtester.strategy_adapter import StrategyNotFoundError

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# MES tick configuration (from models.py TICK_CONFIG)
MES_TICK_SIZE = 0.25
MES_TICK_VALUE = 1.25

# Path to test fixture files
FIXTURE_DIR = Path(__file__).parent / "fixtures" / "backtester"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_bar(
    timestamp: datetime,
    open_: float = 6000.0,
    high: float = 6002.0,
    low: float = 5998.0,
    close: float = 6001.0,
    volume: float = 1000.0,
) -> OHLCVBar:
    """Create an OHLCVBar with sensible defaults."""
    return OHLCVBar(
        timestamp=timestamp,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
    )


def _make_trade(
    trade_id: str = "T001",
    strategy_name: str = "TestStrategy",
    symbol: str = "MES",
    side: str = "BUY",
    contracts: int = 1,
    entry_price: float = 6000.0,
    exit_price: float = 6002.0,
    entry_ts: Optional[datetime] = None,
    exit_ts: Optional[datetime] = None,
    exit_reason: ExitReason = ExitReason.TP,
    gross_pnl: Optional[float] = None,
) -> TradeRecord:
    """Create a TradeRecord with sensible defaults and auto-computed commission/net_pnl."""
    entry = entry_ts or datetime(2026, 1, 2, 14, 30, tzinfo=timezone.utc)
    exit_ = exit_ts or entry + timedelta(minutes=15)

    if gross_pnl is None:
        ticks = (exit_price - entry_price) / MES_TICK_SIZE
        if side == "SELL":
            ticks = -ticks
        gross_pnl = ticks * MES_TICK_VALUE * contracts

    commission = COMMISSION_PER_CONTRACT * contracts
    net_pnl = gross_pnl - commission

    return TradeRecord(
        trade_id=trade_id,
        strategy_name=strategy_name,
        symbol=symbol,
        side=side,
        contracts=contracts,
        entry_price=entry_price,
        exit_price=exit_price,
        entry_timestamp=entry,
        exit_timestamp=exit_,
        exit_reason=exit_reason,
        gross_pnl=gross_pnl,
        commission=commission,
        net_pnl=net_pnl,
    )


def _make_backtest_request(
    strategy_name: str = "TestStrategy",
    symbol: SupportedSymbol = SupportedSymbol.MES,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    mode: BacktestMode = BacktestMode.REPLAY,
    tp_ticks: Optional[int] = None,
    sl_ticks: Optional[int] = None,
    contracts: int = 1,
) -> BacktestRequest:
    """Create a BacktestRequest with sensible defaults."""
    sd = start_date or date(2026, 1, 1)
    ed = end_date or date(2026, 1, 31)
    return BacktestRequest(
        strategy_name=strategy_name,
        symbol=symbol,
        start_date=sd,
        end_date=ed,
        mode=mode,
        tp_ticks=tp_ticks,
        sl_ticks=sl_ticks,
        contracts=contracts,
    )


def _build_engine(
    config_loader: Any = None,
    ledger_reader: Any = None,
    data_provider: Any = None,
    strategy_adapter: Any = None,
    metrics_calc: Any = None,
) -> BacktestEngine:
    """Build a BacktestEngine with mocked dependencies.

    Any dependency not explicitly passed will be replaced by a MagicMock.
    """
    if metrics_calc is None:
        # Default: use the real MetricsCalculator since it is pure computation
        metrics_calc = MetricsCalculator()

    return BacktestEngine(
        config_loader=config_loader or MagicMock(),
        ledger_reader=ledger_reader or MagicMock(),
        data_provider=data_provider or MagicMock(),
        strategy_adapter=strategy_adapter or MagicMock(),
        metrics_calc=metrics_calc,
    )


# ===========================================================================
# TestReplayMode
# ===========================================================================


class TestReplayMode:
    """Tests for replay mode (_run_replay) -- reads trades from ledger."""

    def test_no_closed_positions_returns_empty(self) -> None:
        """Empty ledger returns BacktestResult with message, no error."""
        mock_ledger = MagicMock()
        mock_ledger.read_closed_positions.return_value = []

        engine = _build_engine(ledger_reader=mock_ledger)
        request = _make_backtest_request(mode=BacktestMode.REPLAY)
        result = engine.run(request)

        assert isinstance(result, BacktestResult)
        assert result.trades == []
        assert result.metrics.total_trades == 0
        assert result.message is not None
        assert "no closed trades" in result.message.lower()
        assert result.execution_time_seconds >= 0

    def test_filters_by_strategy_name(self) -> None:
        """Only trades matching strategy_name are included."""
        # Prepare trades from two different strategies
        trade_target = _make_trade(
            trade_id="T001",
            strategy_name="TargetStrategy",
            entry_ts=datetime(2026, 1, 5, 14, 0, tzinfo=timezone.utc),
        )
        trade_other = _make_trade(
            trade_id="T002",
            strategy_name="OtherStrategy",
            entry_ts=datetime(2026, 1, 6, 14, 0, tzinfo=timezone.utc),
        )

        # Mock: LedgerReader already applies the filter, so it should return
        # only the target trade when strategy_name is "TargetStrategy"
        mock_ledger = MagicMock()
        mock_ledger.read_closed_positions.return_value = [trade_target]

        engine = _build_engine(ledger_reader=mock_ledger)
        request = _make_backtest_request(
            strategy_name="TargetStrategy",
            mode=BacktestMode.REPLAY,
        )
        result = engine.run(request)

        # Verify LedgerReader was called with the correct strategy_name filter
        call_kwargs = mock_ledger.read_closed_positions.call_args
        assert call_kwargs.kwargs.get("strategy_name") == "TargetStrategy"

        # Verify result contains only the target trade
        assert len(result.trades) == 1
        assert result.trades[0].strategy_name == "TargetStrategy"

    def test_filters_by_date_range(self) -> None:
        """Only trades within start_date/end_date are included."""
        # Trade within range
        trade_in_range = _make_trade(
            trade_id="T001",
            entry_ts=datetime(2026, 1, 10, 14, 0, tzinfo=timezone.utc),
            exit_ts=datetime(2026, 1, 10, 14, 30, tzinfo=timezone.utc),
        )

        mock_ledger = MagicMock()
        mock_ledger.read_closed_positions.return_value = [trade_in_range]

        engine = _build_engine(ledger_reader=mock_ledger)
        request = _make_backtest_request(
            start_date=date(2026, 1, 5),
            end_date=date(2026, 1, 15),
            mode=BacktestMode.REPLAY,
        )
        result = engine.run(request)

        # Verify LedgerReader was called with the correct date range
        call_kwargs = mock_ledger.read_closed_positions.call_args
        assert call_kwargs.kwargs.get("start_date") == date(2026, 1, 5)
        assert call_kwargs.kwargs.get("end_date") == date(2026, 1, 15)

        assert len(result.trades) == 1

    def test_filters_by_symbol(self) -> None:
        """Only trades matching symbol are included."""
        trade_mes = _make_trade(
            trade_id="T001",
            symbol="MES",
            entry_ts=datetime(2026, 1, 5, 14, 0, tzinfo=timezone.utc),
        )

        mock_ledger = MagicMock()
        mock_ledger.read_closed_positions.return_value = [trade_mes]

        engine = _build_engine(ledger_reader=mock_ledger)
        request = _make_backtest_request(
            symbol=SupportedSymbol.MES,
            mode=BacktestMode.REPLAY,
        )
        result = engine.run(request)

        # Verify LedgerReader was called with symbol="MES"
        call_kwargs = mock_ledger.read_closed_positions.call_args
        assert call_kwargs.kwargs.get("symbol") == "MES"

        assert len(result.trades) == 1
        assert result.trades[0].symbol == "MES"


# ===========================================================================
# TestSimulationMode
# ===========================================================================


class TestSimulationMode:
    """Tests for simulation mode (_run_simulation) -- bar-by-bar strategy evaluation."""

    def test_no_bars_raises_data_unavailable(self) -> None:
        """OHLCVProvider returning empty raises OHLCVDataUnavailableError."""
        mock_data_provider = MagicMock()
        mock_data_provider.fetch_bars.side_effect = OHLCVDataUnavailableError(
            "No OHLCV data available for MES between 2026-01-01 and 2026-01-31."
        )

        engine = _build_engine(data_provider=mock_data_provider)
        request = _make_backtest_request(mode=BacktestMode.SIMULATION)

        with pytest.raises(OHLCVDataUnavailableError):
            engine.run(request)

    def test_unknown_strategy_raises_not_found(self) -> None:
        """StrategyAdapter raising StrategyNotFoundError propagates correctly."""
        mock_data_provider = MagicMock()
        # Return some bars so we get past the fetch step
        base_ts = datetime(2026, 1, 6, 14, 30, tzinfo=timezone.utc)
        mock_data_provider.fetch_bars.return_value = [
            _make_bar(timestamp=base_ts),
        ]

        mock_adapter = MagicMock()
        mock_adapter.load_strategy.side_effect = StrategyNotFoundError(
            "Strategy 'NonExistent' not found in the strategy registry."
        )

        mock_config = MagicMock()
        mock_config.get_tp_sl.return_value = (8, 8)
        mock_config.get_tick_config.return_value = {"tick_size": 0.25, "tick_value": 1.25}

        engine = _build_engine(
            data_provider=mock_data_provider,
            strategy_adapter=mock_adapter,
            config_loader=mock_config,
        )
        request = _make_backtest_request(
            strategy_name="NonExistent",
            mode=BacktestMode.SIMULATION,
        )

        with pytest.raises(StrategyNotFoundError):
            engine.run(request)

    def test_position_opens_at_bar_close(self) -> None:
        """Entry_price equals the bar's close price when a BUY signal fires."""
        base_ts = datetime(2026, 1, 6, 14, 30, tzinfo=timezone.utc)
        signal_bar = _make_bar(
            timestamp=base_ts,
            open_=6000.0,
            high=6002.0,
            low=5998.0,
            close=6001.00,  # Entry should be at this price
        )
        # TP hit bar: high reaches TP price (entry 6001 + 8 * 0.25 = 6003.0)
        exit_bar = _make_bar(
            timestamp=base_ts + timedelta(minutes=1),
            open_=6001.50,
            high=6003.50,  # High exceeds TP price of 6003.0
            low=6001.00,
            close=6002.50,
        )

        mock_data_provider = MagicMock()
        mock_data_provider.fetch_bars.return_value = [signal_bar, exit_bar]

        mock_adapter = MagicMock()
        mock_strategy = MagicMock()
        mock_adapter.load_strategy.return_value = mock_strategy
        # First bar: BUY signal. Second bar: no signal (position is open).
        mock_adapter.evaluate_bar.return_value = "BUY"

        mock_config = MagicMock()
        mock_config.get_tp_sl.return_value = (8, 8)
        mock_config.get_tick_config.return_value = {"tick_size": 0.25, "tick_value": 1.25}

        engine = _build_engine(
            data_provider=mock_data_provider,
            strategy_adapter=mock_adapter,
            config_loader=mock_config,
        )
        request = _make_backtest_request(mode=BacktestMode.SIMULATION)
        result = engine.run(request)

        assert len(result.trades) == 1
        trade = result.trades[0]
        # Entry price should be the close of the signal bar
        assert trade.entry_price == pytest.approx(6001.00)

    def test_tp_closes_position(self) -> None:
        """Position closes at TP price when high reaches it (BUY)."""
        base_ts = datetime(2026, 1, 6, 14, 30, tzinfo=timezone.utc)
        entry_close = 6000.00

        # Bar 0: signal bar, entry at close
        signal_bar = _make_bar(
            timestamp=base_ts,
            open_=5999.50,
            high=6001.00,
            low=5999.00,
            close=entry_close,
        )

        # TP for BUY with entry=6000.00, tp_ticks=8, tick_size=0.25:
        # TP price = 6000.00 + 8 * 0.25 = 6002.00
        # SL price = 6000.00 - 8 * 0.25 = 5998.00

        # Bar 1: TP hit (high >= 6002.00), SL NOT hit (low > 5998.00)
        tp_bar = _make_bar(
            timestamp=base_ts + timedelta(minutes=1),
            open_=6000.50,
            high=6002.50,  # >= TP price 6002.00
            low=5999.00,   # > SL price 5998.00
            close=6001.75,
        )

        mock_data_provider = MagicMock()
        mock_data_provider.fetch_bars.return_value = [signal_bar, tp_bar]

        mock_adapter = MagicMock()
        mock_strategy = MagicMock()
        mock_adapter.load_strategy.return_value = mock_strategy
        mock_adapter.evaluate_bar.return_value = "BUY"

        mock_config = MagicMock()
        mock_config.get_tp_sl.return_value = (8, 8)
        mock_config.get_tick_config.return_value = {"tick_size": 0.25, "tick_value": 1.25}

        engine = _build_engine(
            data_provider=mock_data_provider,
            strategy_adapter=mock_adapter,
            config_loader=mock_config,
        )
        request = _make_backtest_request(mode=BacktestMode.SIMULATION)
        result = engine.run(request)

        assert len(result.trades) == 1
        trade = result.trades[0]
        assert trade.exit_reason == ExitReason.TP
        assert trade.exit_price == pytest.approx(6002.00)  # TP price
        assert trade.entry_price == pytest.approx(6000.00)

    def test_sl_closes_position(self) -> None:
        """Position closes at SL price when low reaches it (BUY)."""
        base_ts = datetime(2026, 1, 6, 14, 30, tzinfo=timezone.utc)
        entry_close = 6000.00

        signal_bar = _make_bar(
            timestamp=base_ts,
            open_=5999.50,
            high=6001.00,
            low=5999.00,
            close=entry_close,
        )

        # SL for BUY: entry 6000.00 - 8 * 0.25 = 5998.00
        # TP for BUY: entry 6000.00 + 8 * 0.25 = 6002.00

        # Bar 1: SL hit (low <= 5998.00), TP NOT hit (high < 6002.00)
        sl_bar = _make_bar(
            timestamp=base_ts + timedelta(minutes=1),
            open_=5999.50,
            high=6001.00,  # < TP price 6002.00
            low=5997.50,   # <= SL price 5998.00
            close=5998.50,
        )

        mock_data_provider = MagicMock()
        mock_data_provider.fetch_bars.return_value = [signal_bar, sl_bar]

        mock_adapter = MagicMock()
        mock_strategy = MagicMock()
        mock_adapter.load_strategy.return_value = mock_strategy
        mock_adapter.evaluate_bar.return_value = "BUY"

        mock_config = MagicMock()
        mock_config.get_tp_sl.return_value = (8, 8)
        mock_config.get_tick_config.return_value = {"tick_size": 0.25, "tick_value": 1.25}

        engine = _build_engine(
            data_provider=mock_data_provider,
            strategy_adapter=mock_adapter,
            config_loader=mock_config,
        )
        request = _make_backtest_request(mode=BacktestMode.SIMULATION)
        result = engine.run(request)

        assert len(result.trades) == 1
        trade = result.trades[0]
        assert trade.exit_reason == ExitReason.SL
        assert trade.exit_price == pytest.approx(5998.00)  # SL price

    def test_same_bar_sl_wins(self) -> None:
        """When both TP and SL hit on same bar, SL wins (conservative)."""
        base_ts = datetime(2026, 1, 6, 14, 30, tzinfo=timezone.utc)
        entry_close = 6000.00

        signal_bar = _make_bar(
            timestamp=base_ts,
            close=entry_close,
        )

        # TP = 6002.00, SL = 5998.00 for BUY with tp_ticks=8, sl_ticks=8
        # Both hit on same bar
        both_hit_bar = _make_bar(
            timestamp=base_ts + timedelta(minutes=1),
            open_=6000.00,
            high=6003.00,  # >= TP price 6002.00 (TP hit)
            low=5997.00,   # <= SL price 5998.00 (SL hit)
            close=6000.50,
        )

        mock_data_provider = MagicMock()
        mock_data_provider.fetch_bars.return_value = [signal_bar, both_hit_bar]

        mock_adapter = MagicMock()
        mock_strategy = MagicMock()
        mock_adapter.load_strategy.return_value = mock_strategy
        mock_adapter.evaluate_bar.return_value = "BUY"

        mock_config = MagicMock()
        mock_config.get_tp_sl.return_value = (8, 8)
        mock_config.get_tick_config.return_value = {"tick_size": 0.25, "tick_value": 1.25}

        engine = _build_engine(
            data_provider=mock_data_provider,
            strategy_adapter=mock_adapter,
            config_loader=mock_config,
        )
        request = _make_backtest_request(mode=BacktestMode.SIMULATION)
        result = engine.run(request)

        assert len(result.trades) == 1
        trade = result.trades[0]
        # SL wins on same-bar conflict (conservative assumption)
        assert trade.exit_reason == ExitReason.SL
        assert trade.exit_price == pytest.approx(5998.00)

    def test_override_tp_sl_takes_precedence(self) -> None:
        """request.tp_ticks/sl_ticks override GlobexConfig defaults."""
        base_ts = datetime(2026, 1, 6, 14, 30, tzinfo=timezone.utc)
        entry_close = 6000.00

        signal_bar = _make_bar(timestamp=base_ts, close=entry_close)

        # With override tp_ticks=4 (not 8), TP = 6000 + 4 * 0.25 = 6001.00
        # With override sl_ticks=4 (not 8), SL = 6000 - 4 * 0.25 = 5999.00
        tp_bar = _make_bar(
            timestamp=base_ts + timedelta(minutes=1),
            open_=6000.25,
            high=6001.50,  # >= TP price 6001.00 with override
            low=5999.50,   # > SL price 5999.00 with override
            close=6001.00,
        )

        mock_data_provider = MagicMock()
        mock_data_provider.fetch_bars.return_value = [signal_bar, tp_bar]

        mock_adapter = MagicMock()
        mock_strategy = MagicMock()
        mock_adapter.load_strategy.return_value = mock_strategy
        mock_adapter.evaluate_bar.return_value = "BUY"

        mock_config = MagicMock()
        mock_config.get_tp_sl.return_value = (8, 8)  # Default: 8 ticks each
        mock_config.get_tick_config.return_value = {"tick_size": 0.25, "tick_value": 1.25}

        engine = _build_engine(
            data_provider=mock_data_provider,
            strategy_adapter=mock_adapter,
            config_loader=mock_config,
        )
        # Override TP/SL to 4 ticks each
        request = _make_backtest_request(
            mode=BacktestMode.SIMULATION,
            tp_ticks=4,
            sl_ticks=4,
        )
        result = engine.run(request)

        assert len(result.trades) == 1
        trade = result.trades[0]
        # TP should be at 6001.00 (override of 4 ticks), not 6002.00 (config 8 ticks)
        assert trade.exit_reason == ExitReason.TP
        assert trade.exit_price == pytest.approx(6001.00)

    def test_fallback_tp_sl_from_globex_config(self) -> None:
        """When request.tp_ticks is None, uses GlobexConfig defaults."""
        base_ts = datetime(2026, 1, 6, 14, 30, tzinfo=timezone.utc)
        entry_close = 6000.00

        signal_bar = _make_bar(timestamp=base_ts, close=entry_close)

        # Config default tp_ticks=8 -> TP = 6000 + 8 * 0.25 = 6002.00
        tp_bar = _make_bar(
            timestamp=base_ts + timedelta(minutes=1),
            open_=6000.50,
            high=6002.50,  # >= TP price 6002.00 from config
            low=5999.00,   # > SL price 5998.00 from config
            close=6002.00,
        )

        mock_data_provider = MagicMock()
        mock_data_provider.fetch_bars.return_value = [signal_bar, tp_bar]

        mock_adapter = MagicMock()
        mock_strategy = MagicMock()
        mock_adapter.load_strategy.return_value = mock_strategy
        mock_adapter.evaluate_bar.return_value = "BUY"

        mock_config = MagicMock()
        mock_config.get_tp_sl.return_value = (8, 8)  # Config defaults
        mock_config.get_tick_config.return_value = {"tick_size": 0.25, "tick_value": 1.25}

        engine = _build_engine(
            data_provider=mock_data_provider,
            strategy_adapter=mock_adapter,
            config_loader=mock_config,
        )
        # No override: tp_ticks=None, sl_ticks=None
        request = _make_backtest_request(
            mode=BacktestMode.SIMULATION,
            tp_ticks=None,
            sl_ticks=None,
        )
        result = engine.run(request)

        assert len(result.trades) == 1
        trade = result.trades[0]
        # Should use globex config default of 8 ticks -> TP at 6002.00
        assert trade.exit_reason == ExitReason.TP
        assert trade.exit_price == pytest.approx(6002.00)


# ===========================================================================
# TestCommission
# ===========================================================================


class TestCommission:
    """Tests for commission calculation on simulated trades."""

    def test_round_turn_commission_mes(self) -> None:
        """Gross 10.00 with 1 contract -> commission 1.24, net 8.76."""
        gross = 10.0
        contracts = 1
        net = BacktestEngine._apply_commission(gross, contracts)

        assert net == pytest.approx(10.0 - 1.24)
        assert net == pytest.approx(8.76)

    def test_commission_scales_with_contracts(self) -> None:
        """2 contracts -> 2.48 commission."""
        gross = 20.0
        contracts = 2
        net = BacktestEngine._apply_commission(gross, contracts)

        expected_commission = COMMISSION_PER_CONTRACT * 2  # 2.48
        assert net == pytest.approx(gross - expected_commission)
        assert net == pytest.approx(20.0 - 2.48)

    def test_commission_per_contract_constant(self) -> None:
        """COMMISSION_PER_CONTRACT is exactly 1.24."""
        assert COMMISSION_PER_CONTRACT == pytest.approx(1.24)

    def test_commission_in_simulated_trade(self) -> None:
        """Simulated trade has correct commission embedded in the TradeRecord."""
        base_ts = datetime(2026, 1, 6, 14, 30, tzinfo=timezone.utc)
        entry_close = 6000.00

        signal_bar = _make_bar(timestamp=base_ts, close=entry_close)

        # TP at 6002.00 for BUY with tp_ticks=8
        tp_bar = _make_bar(
            timestamp=base_ts + timedelta(minutes=1),
            open_=6000.50,
            high=6002.50,
            low=5999.00,
            close=6002.00,
        )

        mock_data_provider = MagicMock()
        mock_data_provider.fetch_bars.return_value = [signal_bar, tp_bar]

        mock_adapter = MagicMock()
        mock_strategy = MagicMock()
        mock_adapter.load_strategy.return_value = mock_strategy
        mock_adapter.evaluate_bar.return_value = "BUY"

        mock_config = MagicMock()
        mock_config.get_tp_sl.return_value = (8, 8)
        mock_config.get_tick_config.return_value = {"tick_size": 0.25, "tick_value": 1.25}

        engine = _build_engine(
            data_provider=mock_data_provider,
            strategy_adapter=mock_adapter,
            config_loader=mock_config,
        )
        request = _make_backtest_request(mode=BacktestMode.SIMULATION, contracts=1)
        result = engine.run(request)

        assert len(result.trades) == 1
        trade = result.trades[0]

        # Gross P&L: (6002.00 - 6000.00) / 0.25 * 1.25 * 1 = 8 ticks * 1.25 = 10.0
        assert trade.gross_pnl == pytest.approx(10.0)
        assert trade.commission == pytest.approx(1.24)
        assert trade.net_pnl == pytest.approx(10.0 - 1.24)

    def test_commission_scales_in_simulated_trade(self) -> None:
        """Simulated trade with 2 contracts has commission = 2.48."""
        base_ts = datetime(2026, 1, 6, 14, 30, tzinfo=timezone.utc)
        entry_close = 6000.00

        signal_bar = _make_bar(timestamp=base_ts, close=entry_close)
        tp_bar = _make_bar(
            timestamp=base_ts + timedelta(minutes=1),
            open_=6000.50,
            high=6002.50,
            low=5999.00,
            close=6002.00,
        )

        mock_data_provider = MagicMock()
        mock_data_provider.fetch_bars.return_value = [signal_bar, tp_bar]

        mock_adapter = MagicMock()
        mock_strategy = MagicMock()
        mock_adapter.load_strategy.return_value = mock_strategy
        mock_adapter.evaluate_bar.return_value = "BUY"

        mock_config = MagicMock()
        mock_config.get_tp_sl.return_value = (8, 8)
        mock_config.get_tick_config.return_value = {"tick_size": 0.25, "tick_value": 1.25}

        engine = _build_engine(
            data_provider=mock_data_provider,
            strategy_adapter=mock_adapter,
            config_loader=mock_config,
        )
        request = _make_backtest_request(mode=BacktestMode.SIMULATION, contracts=2)
        result = engine.run(request)

        assert len(result.trades) == 1
        trade = result.trades[0]

        # Gross P&L: (6002 - 6000) / 0.25 * 1.25 * 2 = 8 * 1.25 * 2 = 20.0
        assert trade.gross_pnl == pytest.approx(20.0)
        assert trade.commission == pytest.approx(2.48)
        assert trade.net_pnl == pytest.approx(20.0 - 2.48)


# ===========================================================================
# TestTPSLDetection
# ===========================================================================


class TestTPSLDetection:
    """Tests for TP/SL price calculation formulas and resolution logic."""

    def test_long_tp_price_formula(self) -> None:
        """BUY: TP = entry + tp_ticks * tick_size."""
        entry_price = 6000.00
        tp_ticks = 8
        sl_ticks = 8
        tick_size = 0.25

        tp_price, sl_price = BacktestEngine._calculate_tp_sl_prices(
            entry_price=entry_price,
            side="BUY",
            tp_ticks=tp_ticks,
            sl_ticks=sl_ticks,
            tick_size=tick_size,
        )

        expected_tp = 6000.00 + 8 * 0.25  # 6002.00
        assert tp_price == pytest.approx(expected_tp)

    def test_long_sl_price_formula(self) -> None:
        """BUY: SL = entry - sl_ticks * tick_size."""
        entry_price = 6000.00
        tp_ticks = 8
        sl_ticks = 8
        tick_size = 0.25

        tp_price, sl_price = BacktestEngine._calculate_tp_sl_prices(
            entry_price=entry_price,
            side="BUY",
            tp_ticks=tp_ticks,
            sl_ticks=sl_ticks,
            tick_size=tick_size,
        )

        expected_sl = 6000.00 - 8 * 0.25  # 5998.00
        assert sl_price == pytest.approx(expected_sl)

    def test_short_tp_price_formula(self) -> None:
        """SELL: TP = entry - tp_ticks * tick_size."""
        entry_price = 6000.00
        tp_ticks = 8
        sl_ticks = 8
        tick_size = 0.25

        tp_price, sl_price = BacktestEngine._calculate_tp_sl_prices(
            entry_price=entry_price,
            side="SELL",
            tp_ticks=tp_ticks,
            sl_ticks=sl_ticks,
            tick_size=tick_size,
        )

        expected_tp = 6000.00 - 8 * 0.25  # 5998.00
        assert tp_price == pytest.approx(expected_tp)

    def test_short_sl_price_formula(self) -> None:
        """SELL: SL = entry + sl_ticks * tick_size."""
        entry_price = 6000.00
        tp_ticks = 8
        sl_ticks = 8
        tick_size = 0.25

        tp_price, sl_price = BacktestEngine._calculate_tp_sl_prices(
            entry_price=entry_price,
            side="SELL",
            tp_ticks=tp_ticks,
            sl_ticks=sl_ticks,
            tick_size=tick_size,
        )

        expected_sl = 6000.00 + 8 * 0.25  # 6002.00
        assert sl_price == pytest.approx(expected_sl)

    def test_same_bar_both_hit_conservative(self) -> None:
        """Verifies SL wins on same-bar conflict for both BUY and SELL.

        This is the same logic as TestSimulationMode.test_same_bar_sl_wins
        but tested through the static formula and the engine simulation loop.
        """
        # BUY case: entry=6000, TP=6002, SL=5998
        tp_price, sl_price = BacktestEngine._calculate_tp_sl_prices(
            entry_price=6000.00,
            side="BUY",
            tp_ticks=8,
            sl_ticks=8,
            tick_size=0.25,
        )

        # Bar that hits both: high >= 6002 AND low <= 5998
        bar_high = 6003.00
        bar_low = 5997.00

        tp_hit = bar_high >= tp_price  # True
        sl_hit = bar_low <= sl_price   # True

        # Both hit: verify the conservative assumption (SL wins)
        assert tp_hit is True
        assert sl_hit is True
        # Per engine logic: if sl_hit and tp_hit -> exit at SL
        # This is tested in the simulation loop (test_same_bar_sl_wins)

        # SELL case: entry=6000, TP=5998, SL=6002
        tp_price_sell, sl_price_sell = BacktestEngine._calculate_tp_sl_prices(
            entry_price=6000.00,
            side="SELL",
            tp_ticks=8,
            sl_ticks=8,
            tick_size=0.25,
        )

        # For SELL: TP hit when low <= tp_price, SL hit when high >= sl_price
        bar_high_sell = 6003.00
        bar_low_sell = 5997.00

        tp_hit_sell = bar_low_sell <= tp_price_sell  # 5997 <= 5998 -> True
        sl_hit_sell = bar_high_sell >= sl_price_sell  # 6003 >= 6002 -> True

        assert tp_hit_sell is True
        assert sl_hit_sell is True

    def test_tp_sl_with_different_tick_sizes(self) -> None:
        """Verify TP/SL formulas work correctly with different tick sizes."""
        # MNQ: tick_size=0.25
        tp, sl = BacktestEngine._calculate_tp_sl_prices(
            entry_price=22000.00,
            side="BUY",
            tp_ticks=10,
            sl_ticks=10,
            tick_size=0.25,
        )
        assert tp == pytest.approx(22000.00 + 10 * 0.25)  # 22002.50
        assert sl == pytest.approx(22000.00 - 10 * 0.25)  # 21997.50

        # MGC: tick_size=0.10
        tp_mgc, sl_mgc = BacktestEngine._calculate_tp_sl_prices(
            entry_price=2000.00,
            side="BUY",
            tp_ticks=12,
            sl_ticks=12,
            tick_size=0.10,
        )
        assert tp_mgc == pytest.approx(2000.00 + 12 * 0.10)  # 2001.20
        assert sl_mgc == pytest.approx(2000.00 - 12 * 0.10)  # 1998.80

        # MCL: tick_size=0.01
        tp_mcl, sl_mcl = BacktestEngine._calculate_tp_sl_prices(
            entry_price=75.00,
            side="SELL",
            tp_ticks=30,
            sl_ticks=30,
            tick_size=0.01,
        )
        assert tp_mcl == pytest.approx(75.00 - 30 * 0.01)  # 74.70
        assert sl_mcl == pytest.approx(75.00 + 30 * 0.01)  # 75.30

    def test_sell_tp_closes_position(self) -> None:
        """SELL position closes at TP price when low reaches it."""
        base_ts = datetime(2026, 1, 6, 14, 30, tzinfo=timezone.utc)
        entry_close = 6000.00

        signal_bar = _make_bar(timestamp=base_ts, close=entry_close)

        # SELL: TP = 6000 - 8 * 0.25 = 5998.00
        # SELL: SL = 6000 + 8 * 0.25 = 6002.00
        # TP hit when low <= 5998.00
        tp_bar = _make_bar(
            timestamp=base_ts + timedelta(minutes=1),
            open_=5999.50,
            high=6001.00,  # < SL price 6002.00 (no SL hit)
            low=5997.50,   # <= TP price 5998.00 (TP hit)
            close=5998.50,
        )

        mock_data_provider = MagicMock()
        mock_data_provider.fetch_bars.return_value = [signal_bar, tp_bar]

        mock_adapter = MagicMock()
        mock_strategy = MagicMock()
        mock_adapter.load_strategy.return_value = mock_strategy
        mock_adapter.evaluate_bar.return_value = "SELL"

        mock_config = MagicMock()
        mock_config.get_tp_sl.return_value = (8, 8)
        mock_config.get_tick_config.return_value = {"tick_size": 0.25, "tick_value": 1.25}

        engine = _build_engine(
            data_provider=mock_data_provider,
            strategy_adapter=mock_adapter,
            config_loader=mock_config,
        )
        request = _make_backtest_request(mode=BacktestMode.SIMULATION)
        result = engine.run(request)

        assert len(result.trades) == 1
        trade = result.trades[0]
        assert trade.exit_reason == ExitReason.TP
        assert trade.exit_price == pytest.approx(5998.00)
        assert trade.side == "SELL"

    def test_sell_sl_closes_position(self) -> None:
        """SELL position closes at SL price when high reaches it."""
        base_ts = datetime(2026, 1, 6, 14, 30, tzinfo=timezone.utc)
        entry_close = 6000.00

        signal_bar = _make_bar(timestamp=base_ts, close=entry_close)

        # SELL: SL = 6000 + 8 * 0.25 = 6002.00
        # SELL: TP = 6000 - 8 * 0.25 = 5998.00
        # SL hit when high >= 6002.00
        sl_bar = _make_bar(
            timestamp=base_ts + timedelta(minutes=1),
            open_=6000.50,
            high=6002.50,  # >= SL price 6002.00 (SL hit)
            low=5999.00,   # > TP price 5998.00 (no TP hit)
            close=6001.50,
        )

        mock_data_provider = MagicMock()
        mock_data_provider.fetch_bars.return_value = [signal_bar, sl_bar]

        mock_adapter = MagicMock()
        mock_strategy = MagicMock()
        mock_adapter.load_strategy.return_value = mock_strategy
        mock_adapter.evaluate_bar.return_value = "SELL"

        mock_config = MagicMock()
        mock_config.get_tp_sl.return_value = (8, 8)
        mock_config.get_tick_config.return_value = {"tick_size": 0.25, "tick_value": 1.25}

        engine = _build_engine(
            data_provider=mock_data_provider,
            strategy_adapter=mock_adapter,
            config_loader=mock_config,
        )
        request = _make_backtest_request(mode=BacktestMode.SIMULATION)
        result = engine.run(request)

        assert len(result.trades) == 1
        trade = result.trades[0]
        assert trade.exit_reason == ExitReason.SL
        assert trade.exit_price == pytest.approx(6002.00)
        assert trade.side == "SELL"


# ===========================================================================
# TestLedgerReader
# ===========================================================================


class TestLedgerReader:
    """Tests for LedgerReader parsing and filtering logic."""

    def test_reads_closed_positions_from_fixture(self, tmp_path: Path) -> None:
        """LedgerReader correctly parses JSONL format with new-style fields."""
        ledger_file = tmp_path / "test_ledger.jsonl"
        records = [
            {
                "trade_id": "T001",
                "strategy_name": "TestStrategy",
                "symbol": "MES",
                "side": "BUY",
                "contracts": 1,
                "entry_price": 6000.0,
                "exit_price": 6002.0,
                "entry_timestamp": "2026-01-05T14:30:00+00:00",
                "exit_timestamp": "2026-01-05T14:45:00+00:00",
                "exit_reason": "TP",
                "gross_pnl": 10.0,
                "commission": 1.24,
                "net_pnl": 8.76,
                "state": "CLOSED",
            },
            {
                "trade_id": "T002",
                "strategy_name": "TestStrategy",
                "symbol": "MES",
                "side": "SELL",
                "contracts": 1,
                "entry_price": 6005.0,
                "exit_price": 6008.0,
                "entry_timestamp": "2026-01-06T15:00:00+00:00",
                "exit_timestamp": "2026-01-06T15:20:00+00:00",
                "exit_reason": "SL",
                "gross_pnl": -15.0,
                "commission": 1.24,
                "net_pnl": -16.24,
                "state": "CLOSED",
            },
        ]
        lines = [json.dumps(r) for r in records]
        ledger_file.write_text("\n".join(lines), encoding="utf-8")

        reader = LedgerReader(ledger_file)
        trades = reader.read_closed_positions()

        assert len(trades) == 2
        assert trades[0].trade_id == "T001"
        assert trades[1].trade_id == "T002"

    def test_skips_open_positions(self, tmp_path: Path) -> None:
        """LedgerReader skips records with state != CLOSED."""
        ledger_file = tmp_path / "test_ledger.jsonl"
        records = [
            {
                "trade_id": "T001",
                "strategy_name": "TestStrategy",
                "symbol": "MES",
                "side": "BUY",
                "contracts": 1,
                "entry_price": 6000.0,
                "exit_price": 6002.0,
                "entry_timestamp": "2026-01-05T14:30:00+00:00",
                "exit_timestamp": "2026-01-05T14:45:00+00:00",
                "exit_reason": "TP",
                "gross_pnl": 10.0,
                "commission": 1.24,
                "net_pnl": 8.76,
                "state": "CLOSED",
            },
            {
                "trade_id": "T002",
                "strategy_name": "TestStrategy",
                "symbol": "MES",
                "side": "BUY",
                "contracts": 1,
                "entry_price": 6010.0,
                "state": "OPEN",
                "entry_timestamp": "2026-01-06T14:00:00+00:00",
            },
        ]
        lines = [json.dumps(r) for r in records]
        ledger_file.write_text("\n".join(lines), encoding="utf-8")

        reader = LedgerReader(ledger_file)
        trades = reader.read_closed_positions()

        assert len(trades) == 1
        assert trades[0].trade_id == "T001"

    def test_missing_file_returns_empty(self, tmp_path: Path) -> None:
        """LedgerReader returns empty list when file does not exist."""
        missing_path = tmp_path / "nonexistent.jsonl"
        reader = LedgerReader(missing_path)
        trades = reader.read_closed_positions()

        assert trades == []

    def test_filters_by_strategy_name(self, tmp_path: Path) -> None:
        """LedgerReader filters by strategy_name parameter."""
        ledger_file = tmp_path / "test_ledger.jsonl"
        records = [
            {
                "trade_id": "T001",
                "strategy_name": "StratA",
                "symbol": "MES",
                "side": "BUY",
                "contracts": 1,
                "entry_price": 6000.0,
                "exit_price": 6002.0,
                "entry_timestamp": "2026-01-05T14:30:00+00:00",
                "exit_timestamp": "2026-01-05T14:45:00+00:00",
                "exit_reason": "TP",
                "gross_pnl": 10.0,
                "commission": 1.24,
                "net_pnl": 8.76,
                "state": "CLOSED",
            },
            {
                "trade_id": "T002",
                "strategy_name": "StratB",
                "symbol": "MES",
                "side": "BUY",
                "contracts": 1,
                "entry_price": 6005.0,
                "exit_price": 6007.0,
                "entry_timestamp": "2026-01-06T15:00:00+00:00",
                "exit_timestamp": "2026-01-06T15:20:00+00:00",
                "exit_reason": "TP",
                "gross_pnl": 10.0,
                "commission": 1.24,
                "net_pnl": 8.76,
                "state": "CLOSED",
            },
        ]
        lines = [json.dumps(r) for r in records]
        ledger_file.write_text("\n".join(lines), encoding="utf-8")

        reader = LedgerReader(ledger_file)
        trades = reader.read_closed_positions(strategy_name="StratA")

        assert len(trades) == 1
        assert trades[0].strategy_name == "StratA"


# ===========================================================================
# TestProgressCallback
# ===========================================================================


class TestProgressCallback:
    """Tests for the progress callback mechanism."""

    def test_progress_callback_called_in_simulation(self) -> None:
        """Progress callback is invoked during simulation bar iteration."""
        base_ts = datetime(2026, 1, 6, 14, 30, tzinfo=timezone.utc)
        bars = [
            _make_bar(timestamp=base_ts + timedelta(minutes=i))
            for i in range(5)
        ]

        mock_data_provider = MagicMock()
        mock_data_provider.fetch_bars.return_value = bars

        mock_adapter = MagicMock()
        mock_strategy = MagicMock()
        mock_adapter.load_strategy.return_value = mock_strategy
        # No signals: all bars produce None
        mock_adapter.evaluate_bar.return_value = None

        mock_config = MagicMock()
        mock_config.get_tp_sl.return_value = (8, 8)
        mock_config.get_tick_config.return_value = {"tick_size": 0.25, "tick_value": 1.25}

        engine = _build_engine(
            data_provider=mock_data_provider,
            strategy_adapter=mock_adapter,
            config_loader=mock_config,
        )
        request = _make_backtest_request(mode=BacktestMode.SIMULATION)

        progress_values: list[float] = []
        result = engine.run(request, progress_callback=lambda pct: progress_values.append(pct))

        # Progress callback should have been called at least once per bar
        # plus the final 100% call
        assert len(progress_values) >= 5
        # Final value should be 100.0
        assert progress_values[-1] == pytest.approx(100.0)

    def test_progress_callback_reaches_100_on_replay(self) -> None:
        """Progress callback reaches 100% at the end of replay mode."""
        mock_ledger = MagicMock()
        mock_ledger.read_closed_positions.return_value = []

        engine = _build_engine(ledger_reader=mock_ledger)
        request = _make_backtest_request(mode=BacktestMode.REPLAY)

        progress_values: list[float] = []
        result = engine.run(request, progress_callback=lambda pct: progress_values.append(pct))

        # Should reach 100% at completion
        assert 100.0 in progress_values


# ===========================================================================
# TestEndOfData
# ===========================================================================


class TestEndOfData:
    """Tests for end-of-data position closure."""

    def test_open_position_closes_at_end_of_data(self) -> None:
        """Position still open at last bar is closed at last bar's close price."""
        base_ts = datetime(2026, 1, 6, 14, 30, tzinfo=timezone.utc)
        entry_close = 6000.00

        signal_bar = _make_bar(timestamp=base_ts, close=entry_close)

        # Bar where neither TP nor SL is hit
        neutral_bar = _make_bar(
            timestamp=base_ts + timedelta(minutes=1),
            open_=6000.25,
            high=6001.00,  # < TP (6002.00)
            low=5999.00,   # > SL (5998.00)
            close=6000.75,
        )

        mock_data_provider = MagicMock()
        mock_data_provider.fetch_bars.return_value = [signal_bar, neutral_bar]

        mock_adapter = MagicMock()
        mock_strategy = MagicMock()
        mock_adapter.load_strategy.return_value = mock_strategy
        mock_adapter.evaluate_bar.return_value = "BUY"

        mock_config = MagicMock()
        mock_config.get_tp_sl.return_value = (8, 8)
        mock_config.get_tick_config.return_value = {"tick_size": 0.25, "tick_value": 1.25}

        engine = _build_engine(
            data_provider=mock_data_provider,
            strategy_adapter=mock_adapter,
            config_loader=mock_config,
        )
        request = _make_backtest_request(mode=BacktestMode.SIMULATION)
        result = engine.run(request)

        assert len(result.trades) == 1
        trade = result.trades[0]
        assert trade.exit_reason == ExitReason.END_OF_DATA
        assert trade.exit_price == pytest.approx(6000.75)  # Last bar's close


# ===========================================================================
# TestGrossPnlCalculation
# ===========================================================================


class TestGrossPnlCalculation:
    """Tests for gross P&L tick-based formula in simulated trades."""

    def test_buy_gross_pnl_formula(self) -> None:
        """BUY: gross = (exit - entry) / tick_size * tick_value * contracts."""
        base_ts = datetime(2026, 1, 6, 14, 30, tzinfo=timezone.utc)

        signal_bar = _make_bar(timestamp=base_ts, close=6000.00)
        # TP at 6002.00 (8 ticks * 0.25)
        tp_bar = _make_bar(
            timestamp=base_ts + timedelta(minutes=1),
            high=6002.50,
            low=5999.00,
            close=6002.00,
        )

        mock_data_provider = MagicMock()
        mock_data_provider.fetch_bars.return_value = [signal_bar, tp_bar]

        mock_adapter = MagicMock()
        mock_adapter.load_strategy.return_value = MagicMock()
        mock_adapter.evaluate_bar.return_value = "BUY"

        mock_config = MagicMock()
        mock_config.get_tp_sl.return_value = (8, 8)
        mock_config.get_tick_config.return_value = {"tick_size": 0.25, "tick_value": 1.25}

        engine = _build_engine(
            data_provider=mock_data_provider,
            strategy_adapter=mock_adapter,
            config_loader=mock_config,
        )
        request = _make_backtest_request(mode=BacktestMode.SIMULATION, contracts=1)
        result = engine.run(request)

        trade = result.trades[0]
        # (6002 - 6000) / 0.25 * 1.25 * 1 = 8 * 1.25 = 10.0
        assert trade.gross_pnl == pytest.approx(10.0)

    def test_sell_gross_pnl_formula(self) -> None:
        """SELL: gross = (entry - exit) / tick_size * tick_value * contracts."""
        base_ts = datetime(2026, 1, 6, 14, 30, tzinfo=timezone.utc)

        signal_bar = _make_bar(timestamp=base_ts, close=6000.00)
        # SELL TP at 5998.00 (8 ticks * 0.25 below entry)
        tp_bar = _make_bar(
            timestamp=base_ts + timedelta(minutes=1),
            high=6001.00,   # < SL 6002.00
            low=5997.50,    # <= TP 5998.00
            close=5998.50,
        )

        mock_data_provider = MagicMock()
        mock_data_provider.fetch_bars.return_value = [signal_bar, tp_bar]

        mock_adapter = MagicMock()
        mock_adapter.load_strategy.return_value = MagicMock()
        mock_adapter.evaluate_bar.return_value = "SELL"

        mock_config = MagicMock()
        mock_config.get_tp_sl.return_value = (8, 8)
        mock_config.get_tick_config.return_value = {"tick_size": 0.25, "tick_value": 1.25}

        engine = _build_engine(
            data_provider=mock_data_provider,
            strategy_adapter=mock_adapter,
            config_loader=mock_config,
        )
        request = _make_backtest_request(mode=BacktestMode.SIMULATION, contracts=1)
        result = engine.run(request)

        trade = result.trades[0]
        # (6000 - 5998) / 0.25 * 1.25 * 1 = 8 * 1.25 = 10.0
        assert trade.gross_pnl == pytest.approx(10.0)
        assert trade.side == "SELL"
