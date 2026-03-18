"""Integration tests for complete mem_prediction -> mem_outcome event flow."""
import pytest
from unittest.mock import patch, MagicMock, call
from datetime import datetime, timezone
from ledgers.confidence.live_scorer import LiveMEMScorer, MEMScoreResult
from exit_engine_loop import ExitOrderItem, ExitOrderThread


class TestMemEventsIntegration:
    """Test the complete event flow from entry prediction to exit outcome."""

    @pytest.fixture
    def scorer(self):
        """Create a LiveMEMScorer instance for testing."""
        return LiveMEMScorer(combo_table={})

    @pytest.fixture
    def exit_thread(self):
        """Create an ExitOrderThread for testing."""
        mock_exit_engine = MagicMock()
        return ExitOrderThread(
            order_queue=MagicMock(),
            exit_engine=mock_exit_engine,
            execute_fn=MagicMock(return_value=True),
            retry_manager=None,
            price_snapshot=None,
        )

    def test_full_winning_trade_event_sequence(self, scorer, exit_thread):
        """Test complete event sequence for a winning trade: prediction -> outcome."""
        with patch('ledgers.confidence.live_scorer.capture_event') as mock_scorer_capture:
            with patch('exit_engine_loop.capture_event') as mock_exit_capture:
                # Step 1: Entry signal generates mem_prediction event
                with patch.object(scorer, '_lookup_combo', return_value=("MES|BUY|DaysRange_v4|RTH", 0.75, {})):
                    result = scorer.score_trade(
                        symbol="MES",
                        side="BUY",
                        entry_price=4720.0,
                        strategy_name="DaysRange_v4"
                    )
                    assert result.ensemble == 0.75

                # Verify mem_prediction event was emitted
                assert mock_scorer_capture.called, "mem_prediction event should be captured on entry"
                pred_event = mock_scorer_capture.call_args[0]
                assert pred_event[0] == "mem_prediction"
                assert pred_event[1]["symbol"] == "MES"
                assert pred_event[1]["side"] == "BUY"

                # Reset for exit
                mock_scorer_capture.reset_mock()

                # Step 2: Exit fills with profit
                exit_thread.exit_engine.get_position.return_value = MagicMock(
                    entry_price=4720.0,
                    entry_time=datetime.now(timezone.utc),
                    side="BUY",
                    strategy_name="DaysRange_v4",
                )

                item = ExitOrderItem(
                    position_id="pos-001",
                    symbol="MES",
                    side="SELL",
                    contracts=1,
                    exit_price=4725.75,
                    exit_reason="TP",
                    queued_at=0,
                )

                exit_thread._store_trade_outcome_in_memory(item)

                # Verify mem_outcome event was emitted
                assert mock_exit_capture.called, "mem_outcome event should be captured on exit"
                outcome_event = mock_exit_capture.call_args[0]
                assert outcome_event[0] == "mem_outcome"
                assert outcome_event[1]["symbol"] == "MES"
                assert outcome_event[1]["outcome"] == "WIN"
                assert outcome_event[1]["exit_reason"] == "TP"

    def test_event_sequence_for_losing_trade(self, scorer, exit_thread):
        """Test event sequence for a losing trade that stops out."""
        with patch('ledgers.confidence.live_scorer.capture_event') as mock_scorer_capture:
            with patch('exit_engine_loop.capture_event') as mock_exit_capture:
                # Entry with prediction
                with patch.object(scorer, '_lookup_combo', return_value=("MNQ|SELL|Strategy|RTH", 0.60, {})):
                    scorer.score_trade(
                        symbol="MNQ",
                        side="SELL",
                        entry_price=19800.0,
                        strategy_name="Strategy"
                    )

                assert mock_scorer_capture.called
                pred_event = mock_scorer_capture.call_args[0]
                assert pred_event[1]["confidence_level"] == "L2"  # 0.60 >= 0.55

                # Exit with loss (stopped out)
                exit_thread.exit_engine.get_position.return_value = MagicMock(
                    entry_price=19800.0,
                    entry_time=datetime.now(timezone.utc),
                    side="SELL",
                    strategy_name="Strategy",
                )

                item = ExitOrderItem(
                    position_id="pos-002",
                    symbol="MNQ",
                    side="BUY",
                    contracts=1,
                    exit_price=19810.0,
                    exit_reason="SL",
                    queued_at=0,
                )

                exit_thread._store_trade_outcome_in_memory(item)

                # Verify outcome event
                assert mock_exit_capture.called
                outcome_event = mock_exit_capture.call_args[0]
                assert outcome_event[1]["outcome"] == "LOSS"
                assert outcome_event[1]["confidence_level"] == "L1"  # SL maps to L1

    def test_event_sequence_multiple_symbols_and_sides(self, scorer, exit_thread):
        """Test event sequence across multiple symbols and sides."""
        symbols_and_sides = [
            ("MES", "BUY", 4720.0, 4725.75, "TP", "WIN"),
            ("MNQ", "SELL", 19800.0, 19790.0, "TP", "WIN"),
            ("MGC", "BUY", 3800.0, 3795.0, "SL", "LOSS"),
        ]

        for symbol, side, entry_price, exit_price, exit_reason, expected_outcome in symbols_and_sides:
            with patch('ledgers.confidence.live_scorer.capture_event') as mock_scorer_capture:
                with patch('exit_engine_loop.capture_event') as mock_exit_capture:
                    # Entry event
                    with patch.object(scorer, '_lookup_combo', return_value=(f"{symbol}|{side}|Strategy|RTH", 0.70, {})):
                        scorer.score_trade(
                            symbol=symbol,
                            side=side,
                            entry_price=entry_price,
                            strategy_name="Strategy"
                        )

                    assert mock_scorer_capture.called
                    pred_props = mock_scorer_capture.call_args[0][1]
                    assert pred_props["symbol"] == symbol
                    assert pred_props["side"] == side

                    # Exit event
                    exit_thread.exit_engine.get_position.return_value = MagicMock(
                        entry_price=entry_price,
                        entry_time=datetime.now(timezone.utc),
                        side=side,
                        strategy_name="Strategy",
                    )

                    item = ExitOrderItem(
                        position_id=f"pos-{symbol}",
                        symbol=symbol,
                        side="SELL" if side == "BUY" else "BUY",
                        contracts=1,
                        exit_price=exit_price,
                        exit_reason=exit_reason,
                        queued_at=0,
                    )

                    exit_thread._store_trade_outcome_in_memory(item)

                    assert mock_exit_capture.called
                    outcome_props = mock_exit_capture.call_args[0][1]
                    assert outcome_props["symbol"] == symbol
                    assert outcome_props["outcome"] == expected_outcome

    def test_event_timestamps_are_iso8601(self, scorer, exit_thread):
        """Test that all event timestamps are ISO8601 formatted."""
        with patch('ledgers.confidence.live_scorer.capture_event') as mock_scorer_capture:
            with patch('exit_engine_loop.capture_event') as mock_exit_capture:
                # Entry event
                with patch.object(scorer, '_lookup_combo', return_value=("MES|BUY|Strategy|RTH", 0.75, {})):
                    scorer.score_trade(
                        symbol="MES",
                        side="BUY",
                        entry_price=4720.0,
                        strategy_name="Strategy"
                    )

                pred_timestamp = mock_scorer_capture.call_args[0][1]["timestamp"]
                assert "T" in pred_timestamp
                assert "Z" in pred_timestamp
                assert "+" not in pred_timestamp or pred_timestamp.endswith("Z")

                # Exit event
                exit_thread.exit_engine.get_position.return_value = MagicMock(
                    entry_price=4720.0,
                    entry_time=datetime.now(timezone.utc),
                    side="BUY",
                    strategy_name="Strategy",
                )

                item = ExitOrderItem(
                    position_id="pos-001",
                    symbol="MES",
                    side="SELL",
                    contracts=1,
                    exit_price=4725.75,
                    exit_reason="TP",
                    queued_at=0,
                )

                exit_thread._store_trade_outcome_in_memory(item)

                outcome_timestamp = mock_exit_capture.call_args[0][1]["timestamp"]
                assert "T" in outcome_timestamp
                assert "Z" in outcome_timestamp
                assert "+" not in outcome_timestamp or outcome_timestamp.endswith("Z")

    def test_both_events_have_matching_symbol_metadata(self, scorer, exit_thread):
        """Test that prediction and outcome events have consistent metadata."""
        with patch('ledgers.confidence.live_scorer.capture_event') as mock_scorer_capture:
            with patch('exit_engine_loop.capture_event') as mock_exit_capture:
                # Entry
                with patch.object(scorer, '_lookup_combo', return_value=("MGC|BUY|TrendFollow|RTH", 0.72, {})):
                    scorer.score_trade(
                        symbol="MGC",
                        side="BUY",
                        entry_price=3800.0,
                        strategy_name="TrendFollow"
                    )

                pred_props = mock_scorer_capture.call_args[0][1]
                symbol = pred_props["symbol"]
                side = pred_props["side"]
                strategy = pred_props["strategy_name"]

                # Exit with same metadata
                exit_thread.exit_engine.get_position.return_value = MagicMock(
                    entry_price=3800.0,
                    entry_time=datetime.now(timezone.utc),
                    side=side,
                    strategy_name=strategy,
                )

                item = ExitOrderItem(
                    position_id="pos-001",
                    symbol=symbol,
                    side="SELL" if side == "BUY" else "BUY",
                    contracts=1,
                    exit_price=3805.0,
                    exit_reason="TP",
                    queued_at=0,
                )

                exit_thread._store_trade_outcome_in_memory(item)

                outcome_props = mock_exit_capture.call_args[0][1]

                # Verify consistency
                assert outcome_props["symbol"] == symbol
                assert "strategy_name" in pred_props  # Prediction has strategy
                # Note: outcome event uses exit_reason instead of strategy_name
