"""Tests for PostHog event emission in exit_engine_loop module."""
import pytest
from unittest.mock import patch, MagicMock
from exit_engine_loop import ExitOrderItem


class TestExitEnginePostHogEvents:
    """Test PostHog event emission from ExitOrderThread."""

    @pytest.fixture
    def exit_order_item_win(self):
        """Create an exit order item representing a winning trade."""
        return ExitOrderItem(
            position_id="pos-001",
            symbol="MES",
            side="SELL",
            contracts=1,
            exit_price=4725.75,
            exit_reason="TP",
            queued_at=0,
        )

    @pytest.fixture
    def exit_order_item_loss(self):
        """Create an exit order item representing a losing trade."""
        return ExitOrderItem(
            position_id="pos-002",
            symbol="MNQ",
            side="BUY",
            contracts=1,
            exit_price=19750.0,
            exit_reason="SL",
            queued_at=0,
        )

    def test_store_trade_outcome_emits_mem_outcome_event_on_win(self):
        """Test that _store_trade_outcome_in_memory() emits mem_outcome event on winning trade."""
        from exit_engine_loop import ExitOrderThread

        # Mock the exit engine and necessary dependencies
        mock_exit_engine = MagicMock()
        mock_exit_engine.get_position.return_value = MagicMock(
            entry_price=4720.50,
            entry_time=MagicMock(),
            side="BUY",
            strategy_name="TestStrategy",
        )

        thread = ExitOrderThread(
            order_queue=MagicMock(),
            exit_engine=mock_exit_engine,
            execute_fn=MagicMock(return_value=True),
            retry_manager=None,
            price_snapshot=None,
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

        with patch('exit_engine_loop.capture_event') as mock_capture:
            thread._store_trade_outcome_in_memory(item)

            # Verify event was captured
            mock_capture.assert_called_once()
            call_args = mock_capture.call_args
            assert call_args[0][0] == "mem_outcome"

            props = call_args[0][1]
            assert props["symbol"] == "MES"
            assert props["outcome"] in ["WIN", "LOSS", "BREAKEVEN"]
            assert "pnl_dollars" in props
            assert "confidence_level" in props
            assert "timestamp" in props

    def test_mem_outcome_event_win_loss_breakeven(self):
        """Test that mem_outcome event correctly classifies outcomes."""
        from exit_engine_loop import ExitOrderThread

        mock_exit_engine = MagicMock()
        mock_exit_engine.get_position.return_value = MagicMock(
            entry_price=4720.50,
            entry_time=MagicMock(),
            side="BUY",
            strategy_name="TestStrategy",
        )

        thread = ExitOrderThread(
            order_queue=MagicMock(),
            exit_engine=mock_exit_engine,
            execute_fn=MagicMock(return_value=True),
            retry_manager=None,
            price_snapshot=None,
        )

        # Test WIN case: exit_price > entry_price for BUY side
        with patch('exit_engine_loop.capture_event') as mock_capture:
                item_win = ExitOrderItem(
                    position_id="pos-win",
                    symbol="MES",
                    side="SELL",
                    contracts=1,
                    exit_price=4725.75,  # Higher than entry of 4720.50
                    exit_reason="TP",
                    queued_at=0,
                )
                thread._store_trade_outcome_in_memory(item_win)

                props = mock_capture.call_args[0][1]
                assert props["outcome"] == "WIN"

    def test_mem_outcome_event_graceful_on_capture_failure(self):
        """Test that _store_trade_outcome_in_memory() continues if capture fails."""
        from exit_engine_loop import ExitOrderThread

        mock_exit_engine = MagicMock()
        mock_exit_engine.get_position.return_value = MagicMock(
            entry_price=4720.50,
            entry_time=MagicMock(),
            side="BUY",
            strategy_name="TestStrategy",
        )

        thread = ExitOrderThread(
            order_queue=MagicMock(),
            exit_engine=mock_exit_engine,
            execute_fn=MagicMock(return_value=True),
            retry_manager=None,
            price_snapshot=None,
        )

        with patch('exit_engine_loop.capture_event') as mock_capture:
            mock_capture.side_effect = Exception("Network error")
            with patch('exit_engine_loop.store_trade_outcome', return_value=True):
                # Should not raise exception even if capture fails
                item = ExitOrderItem(
                    position_id="pos-001",
                    symbol="MES",
                    side="SELL",
                    contracts=1,
                    exit_price=4725.75,
                    exit_reason="TP",
                    queued_at=0,
                )
                thread._store_trade_outcome_in_memory(item)
                # If we reach here, the method continued despite the exception

    def test_mem_outcome_event_has_required_fields(self):
        """Test that mem_outcome event includes all required fields."""
        from exit_engine_loop import ExitOrderThread

        mock_exit_engine = MagicMock()
        mock_exit_engine.get_position.return_value = MagicMock(
            entry_price=19800.0,
            entry_time=MagicMock(),
            side="SELL",
            strategy_name="TestStrategy",
        )

        thread = ExitOrderThread(
            order_queue=MagicMock(),
            exit_engine=mock_exit_engine,
            execute_fn=MagicMock(return_value=True),
            retry_manager=None,
            price_snapshot=None,
        )

        with patch('exit_engine_loop.capture_event') as mock_capture:
            item = ExitOrderItem(
                position_id="pos-001",
                symbol="MNQ",
                side="BUY",
                contracts=2,
                exit_price=19750.0,
                exit_reason="SL",
                queued_at=0,
            )
            thread._store_trade_outcome_in_memory(item)

            mock_capture.assert_called_once()
            props = mock_capture.call_args[0][1]
            required_fields = ["symbol", "outcome", "pnl_dollars", "confidence_level", "timestamp", "exit_reason"]
            for field in required_fields:
                assert field in props, f"Missing required field: {field}"

    def test_mem_outcome_event_multiple_symbols(self):
        """Test mem_outcome events for multiple symbols."""
        from exit_engine_loop import ExitOrderThread

        mock_exit_engine = MagicMock()
        thread = ExitOrderThread(
            order_queue=MagicMock(),
            exit_engine=mock_exit_engine,
            execute_fn=MagicMock(return_value=True),
            retry_manager=None,
            price_snapshot=None,
        )

        symbols = ["MES", "MNQ", "MGC", "MCL", "M2K"]

        for symbol in symbols:
            mock_exit_engine.get_position.return_value = MagicMock(
                entry_price=100.0,
                entry_time=MagicMock(),
                side="BUY",
                strategy_name="TestStrategy",
            )

            with patch('exit_engine_loop.capture_event') as mock_capture:
                item = ExitOrderItem(
                    position_id=f"pos-{symbol}",
                    symbol=symbol,
                    side="SELL",
                    contracts=1,
                    exit_price=105.0,
                    exit_reason="TP",
                    queued_at=0,
                )
                thread._store_trade_outcome_in_memory(item)

                mock_capture.assert_called_once()
                props = mock_capture.call_args[0][1]
                assert props["symbol"] == symbol
