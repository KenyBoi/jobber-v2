"""
Unit tests for Letta agent memory integration (INFRA-005).

Tests the memory schemas, memory operations, and graceful degradation
when Letta is not available or configured.
"""

import pytest
from datetime import datetime, timezone, timedelta
from unittest.mock import patch, MagicMock, PropertyMock
import json


class TestMemorySchemas:
    """Tests for the Pydantic memory schemas."""

    def test_trade_outcome_required_fields(self):
        """Test TradeOutcome creation with required fields."""
        from infrastructure.memory_schemas import TradeOutcome

        trade = TradeOutcome(
            symbol="MES",
            side="BUY",
            entry_price=5200.50,
            exit_price=5202.00,
            contracts=1,
            pnl_dollars=7.50,
            pnl_ticks=6,
            entry_time=datetime.now(timezone.utc),
            exit_time=datetime.now(timezone.utc),
            exit_reason="target",
        )

        assert trade.symbol == "MES"
        assert trade.side == "BUY"
        assert trade.pnl_dollars == 7.50
        assert trade.exit_reason == "target"
        assert trade.setup_type == "unknown"  # default

    def test_trade_outcome_all_fields(self):
        """Test TradeOutcome with all optional fields."""
        from infrastructure.memory_schemas import TradeOutcome

        entry_time = datetime(2026, 2, 9, 14, 30, 0, tzinfo=timezone.utc)
        exit_time = datetime(2026, 2, 9, 14, 35, 0, tzinfo=timezone.utc)

        trade = TradeOutcome(
            symbol="MNQ",
            side="SELL",
            entry_price=18500.00,
            exit_price=18490.00,
            contracts=2,
            pnl_dollars=20.00,
            pnl_ticks=40,
            entry_time=entry_time,
            exit_time=exit_time,
            exit_reason="stop",
            setup_type="momentum",
            strategy_name="StrategySupportBounce[MNQ]",
            position_id="pos_123",
            session_type="RTH",
            market_context={"vix": 15.5, "atr_14": 100.0},
        )

        assert trade.symbol == "MNQ"
        assert trade.strategy_name == "StrategySupportBounce[MNQ]"
        assert trade.session_type == "RTH"
        assert trade.market_context["vix"] == 15.5

    def test_trade_outcome_serialization(self):
        """Test TradeOutcome JSON serialization/deserialization."""
        from infrastructure.memory_schemas import TradeOutcome

        trade = TradeOutcome(
            symbol="MES",
            side="BUY",
            entry_price=5200.50,
            exit_price=5202.00,
            contracts=1,
            pnl_dollars=7.50,
            pnl_ticks=6,
            entry_time=datetime.now(timezone.utc),
            exit_time=datetime.now(timezone.utc),
            exit_reason="target",
        )

        # Serialize to JSON
        json_str = trade.model_dump_json()
        assert isinstance(json_str, str)

        # Deserialize back
        data = json.loads(json_str)
        trade2 = TradeOutcome(**data)
        assert trade2.symbol == trade.symbol
        assert trade2.pnl_dollars == trade.pnl_dollars

    def test_trade_outcome_invalid_side(self):
        """Test TradeOutcome rejects invalid side."""
        from infrastructure.memory_schemas import TradeOutcome
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            TradeOutcome(
                symbol="MES",
                side="INVALID",  # Invalid
                entry_price=5200.0,
                exit_price=5202.0,
                contracts=1,
                pnl_dollars=7.50,
                pnl_ticks=6,
                entry_time=datetime.now(timezone.utc),
                exit_time=datetime.now(timezone.utc),
                exit_reason="target",
            )

    def test_trade_outcome_invalid_exit_reason(self):
        """Test TradeOutcome rejects invalid exit_reason."""
        from infrastructure.memory_schemas import TradeOutcome
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            TradeOutcome(
                symbol="MES",
                side="BUY",
                entry_price=5200.0,
                exit_price=5202.0,
                contracts=1,
                pnl_dollars=7.50,
                pnl_ticks=6,
                entry_time=datetime.now(timezone.utc),
                exit_time=datetime.now(timezone.utc),
                exit_reason="invalid_reason",  # Invalid
            )

    def test_session_context_defaults(self):
        """Test SessionContext with default values."""
        from infrastructure.memory_schemas import SessionContext

        ctx = SessionContext()

        assert ctx.current_position == "FLAT"
        assert ctx.session_pnl == 0.0
        assert ctx.session_trades == 0
        assert ctx.active_symbol is None

    def test_session_context_with_values(self):
        """Test SessionContext with custom values."""
        from infrastructure.memory_schemas import SessionContext

        ctx = SessionContext(
            current_position="LONG",
            active_symbol="MES",
            session_pnl=150.00,
            session_trades=5,
            session_wins=3,
            session_losses=2,
            current_vix=15.5,
            market_regime="trending",
        )

        assert ctx.current_position == "LONG"
        assert ctx.session_pnl == 150.00
        assert ctx.current_vix == 15.5
        assert ctx.market_regime == "trending"

    def test_memory_search_query_defaults(self):
        """Test MemorySearchQuery with defaults."""
        from infrastructure.memory_schemas import MemorySearchQuery

        query = MemorySearchQuery()

        assert query.limit == 10
        assert query.symbol is None
        assert query.setup_type is None

    def test_memory_search_query_with_filters(self):
        """Test MemorySearchQuery with filters."""
        from infrastructure.memory_schemas import MemorySearchQuery

        query = MemorySearchQuery(
            symbol="MES",
            setup_type="momentum",
            exit_reason="target",
            min_pnl=0.0,
            limit=5,
        )

        assert query.symbol == "MES"
        assert query.setup_type == "momentum"
        assert query.limit == 5

    def test_memory_summary(self):
        """Test MemorySummary schema."""
        from infrastructure.memory_schemas import MemorySummary

        summary = MemorySummary(
            archival_memory_count=100,
            total_trades_stored=50,
            symbols_traded=["MES", "MNQ"],
            win_rate=60.0,
            total_pnl=1500.0,
        )

        assert summary.archival_memory_count == 100
        assert summary.total_trades_stored == 50
        assert "MES" in summary.symbols_traded
        assert summary.win_rate == 60.0

    def test_agent_persona_defaults(self):
        """Test AgentPersona default values."""
        from infrastructure.memory_schemas import AgentPersona

        persona = AgentPersona()

        assert persona.name == "AlgoTrendy Trading Agent"
        assert persona.role == "futures_trader"
        assert persona.risk_tolerance == "moderate"
        assert len(persona.goals) > 0
        assert len(persona.constraints) > 0


class TestLettaMemoryClient:
    """Tests for the Letta memory client."""

    def test_import_without_letta_installed(self):
        """Test that module imports gracefully when letta is not installed."""
        from infrastructure.letta_memory import (
            store_trade_outcome,
            recall_similar_trades,
            update_session_context,
            get_memory_summary,
            LETTA_AVAILABLE,
        )

        assert callable(store_trade_outcome)
        assert callable(recall_similar_trades)
        assert callable(update_session_context)
        assert callable(get_memory_summary)
        # LETTA_AVAILABLE may be True or False depending on environment

    def test_store_trade_outcome_without_letta(self):
        """Test store_trade_outcome returns False when Letta not available."""
        from infrastructure.letta_memory import store_trade_outcome
        from infrastructure.memory_schemas import TradeOutcome

        trade = TradeOutcome(
            symbol="MES",
            side="BUY",
            entry_price=5200.0,
            exit_price=5202.0,
            contracts=1,
            pnl_dollars=7.50,
            pnl_ticks=6,
            entry_time=datetime.now(timezone.utc),
            exit_time=datetime.now(timezone.utc),
            exit_reason="target",
        )

        # When Letta client is None, should return False gracefully
        with patch('infrastructure.letta_memory._get_letta_client', return_value=None):
            result = store_trade_outcome(trade)
            assert result is False

    def test_recall_similar_trades_without_letta(self):
        """Test recall_similar_trades returns empty list when Letta not available."""
        from infrastructure.letta_memory import recall_similar_trades

        with patch('infrastructure.letta_memory._get_letta_client', return_value=None):
            result = recall_similar_trades(symbol="MES", limit=5)
            assert result == []

    def test_update_session_context_without_letta(self):
        """Test update_session_context returns False when Letta not available."""
        from infrastructure.letta_memory import update_session_context

        with patch('infrastructure.letta_memory._get_letta_client', return_value=None):
            result = update_session_context(position="LONG", pnl=100.0)
            assert result is False

    def test_get_memory_summary_without_letta(self):
        """Test get_memory_summary returns None when Letta not available."""
        from infrastructure.letta_memory import get_memory_summary

        with patch('infrastructure.letta_memory._get_letta_client', return_value=None):
            result = get_memory_summary()
            assert result is None


class TestTradingMemoryWithMock:
    """Tests using mocked Letta client."""

    @patch('infrastructure.letta_memory._get_letta_client')
    @patch('infrastructure.letta_memory._ensure_agent')
    def test_trading_memory_store_trade(self, mock_ensure_agent, mock_get_client):
        """Test TradingMemory.store_trade_outcome with mock client."""
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        mock_ensure_agent.return_value = "agent-123"

        from infrastructure.letta_memory import TradingMemory
        from infrastructure.memory_schemas import TradeOutcome

        memory = TradingMemory(mock_client, "agent-123")

        trade = TradeOutcome(
            symbol="MES",
            side="BUY",
            entry_price=5200.0,
            exit_price=5202.0,
            contracts=1,
            pnl_dollars=7.50,
            pnl_ticks=6,
            entry_time=datetime.now(timezone.utc),
            exit_time=datetime.now(timezone.utc),
            exit_reason="target",
        )

        result = memory.store_trade_outcome(trade)

        assert result is True
        mock_client.send_message.assert_called_once()
        mock_client.insert_archival_memory.assert_called_once()

    @patch('infrastructure.letta_memory._get_letta_client')
    @patch('infrastructure.letta_memory._ensure_agent')
    def test_trading_memory_recall_trades(self, mock_ensure_agent, mock_get_client):
        """Test TradingMemory.recall_similar_trades with mock client."""
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        mock_ensure_agent.return_value = "agent-123"

        # Mock archival memory search results
        mock_result = MagicMock()
        mock_result.text = json.dumps({
            "symbol": "MES",
            "side": "BUY",
            "entry_price": 5200.0,
            "exit_price": 5202.0,
            "contracts": 1,
            "pnl_dollars": 7.50,
            "pnl_ticks": 6,
            "entry_time": "2026-02-09T14:30:00Z",
            "exit_time": "2026-02-09T14:35:00Z",
            "exit_reason": "target",
        })
        mock_result.score = 0.95
        mock_client.search_archival_memory.return_value = [mock_result]

        from infrastructure.letta_memory import TradingMemory
        from infrastructure.memory_schemas import MemorySearchQuery

        memory = TradingMemory(mock_client, "agent-123")

        query = MemorySearchQuery(symbol="MES", limit=5)
        result = memory.recall_similar_trades(query)

        assert result.total_count == 1
        assert len(result.trades) == 1
        assert result.trades[0].symbol == "MES"
        assert result.trades[0].pnl_dollars == 7.50
        mock_client.search_archival_memory.assert_called_once()

    @patch('infrastructure.letta_memory._get_letta_client')
    @patch('infrastructure.letta_memory._ensure_agent')
    def test_trading_memory_update_context(self, mock_ensure_agent, mock_get_client):
        """Test TradingMemory.update_session_context with mock client."""
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        mock_ensure_agent.return_value = "agent-123"

        from infrastructure.letta_memory import TradingMemory
        from infrastructure.memory_schemas import SessionContext

        memory = TradingMemory(mock_client, "agent-123")

        context = SessionContext(
            current_position="LONG",
            active_symbol="MES",
            session_pnl=150.0,
        )

        result = memory.update_session_context(context)

        assert result is True
        mock_client.update_block.assert_called_once()
        call_args = mock_client.update_block.call_args
        assert call_args.kwargs["block_name"] == "session_context"

    @patch('infrastructure.letta_memory._get_letta_client')
    @patch('infrastructure.letta_memory._ensure_agent')
    def test_trading_memory_get_context(self, mock_ensure_agent, mock_get_client):
        """Test TradingMemory.get_session_context with mock client."""
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        mock_ensure_agent.return_value = "agent-123"

        # Mock memory response
        mock_block = MagicMock()
        mock_block.name = "session_context"
        mock_block.value = json.dumps({
            "current_position": "LONG",
            "active_symbol": "MES",
            "session_pnl": 150.0,
        })

        mock_memory = MagicMock()
        mock_memory.blocks = [mock_block]
        mock_client.get_agent_memory.return_value = mock_memory

        from infrastructure.letta_memory import TradingMemory

        memory = TradingMemory(mock_client, "agent-123")
        context = memory.get_session_context()

        assert context is not None
        assert context.current_position == "LONG"
        assert context.session_pnl == 150.0

    @patch('infrastructure.letta_memory._get_letta_client')
    @patch('infrastructure.letta_memory._ensure_agent')
    def test_trading_memory_error_handling(self, mock_ensure_agent, mock_get_client):
        """Test TradingMemory handles errors gracefully."""
        mock_client = MagicMock()
        mock_client.send_message.side_effect = Exception("Connection error")
        mock_get_client.return_value = mock_client
        mock_ensure_agent.return_value = "agent-123"

        from infrastructure.letta_memory import TradingMemory
        from infrastructure.memory_schemas import TradeOutcome

        memory = TradingMemory(mock_client, "agent-123")

        trade = TradeOutcome(
            symbol="MES",
            side="BUY",
            entry_price=5200.0,
            exit_price=5202.0,
            contracts=1,
            pnl_dollars=7.50,
            pnl_ticks=6,
            entry_time=datetime.now(timezone.utc),
            exit_time=datetime.now(timezone.utc),
            exit_reason="target",
        )

        # Should return False on error, not raise
        result = memory.store_trade_outcome(trade)
        assert result is False


class TestConvenienceFunctions:
    """Tests for the convenience functions."""

    @patch('infrastructure.letta_memory.get_trading_memory')
    def test_store_trade_outcome_convenience(self, mock_get_memory):
        """Test store_trade_outcome convenience function."""
        mock_memory = MagicMock()
        mock_memory.store_trade_outcome.return_value = True
        mock_get_memory.return_value = mock_memory

        from infrastructure.letta_memory import store_trade_outcome
        from infrastructure.memory_schemas import TradeOutcome

        trade = TradeOutcome(
            symbol="MES",
            side="BUY",
            entry_price=5200.0,
            exit_price=5202.0,
            contracts=1,
            pnl_dollars=7.50,
            pnl_ticks=6,
            entry_time=datetime.now(timezone.utc),
            exit_time=datetime.now(timezone.utc),
            exit_reason="target",
        )

        result = store_trade_outcome(trade)

        assert result is True
        mock_memory.store_trade_outcome.assert_called_once()

    @patch('infrastructure.letta_memory.get_trading_memory')
    def test_recall_similar_trades_convenience(self, mock_get_memory):
        """Test recall_similar_trades convenience function."""
        from infrastructure.memory_schemas import TradeOutcome, MemorySearchResult

        mock_trade = TradeOutcome(
            symbol="MES",
            side="BUY",
            entry_price=5200.0,
            exit_price=5202.0,
            contracts=1,
            pnl_dollars=7.50,
            pnl_ticks=6,
            entry_time=datetime.now(timezone.utc),
            exit_time=datetime.now(timezone.utc),
            exit_reason="target",
        )

        mock_memory = MagicMock()
        mock_memory.recall_similar_trades.return_value = MemorySearchResult(
            trades=[mock_trade],
            total_count=1,
            query_text="symbol MES",
        )
        mock_get_memory.return_value = mock_memory

        from infrastructure.letta_memory import recall_similar_trades

        trades = recall_similar_trades(symbol="MES", limit=5)

        assert len(trades) == 1
        assert trades[0].symbol == "MES"

    @patch('infrastructure.letta_memory.get_trading_memory')
    def test_update_session_context_convenience(self, mock_get_memory):
        """Test update_session_context convenience function."""
        from infrastructure.memory_schemas import SessionContext

        mock_memory = MagicMock()
        mock_memory.get_session_context.return_value = SessionContext()
        mock_memory.update_session_context.return_value = True
        mock_get_memory.return_value = mock_memory

        from infrastructure.letta_memory import update_session_context

        result = update_session_context(position="LONG", pnl=100.0, wins=3)

        assert result is True
        mock_memory.update_session_context.assert_called_once()


class TestMemoryFilters:
    """Tests for memory query filtering logic."""

    def test_matches_filters_symbol(self):
        """Test filter matching by symbol."""
        from infrastructure.letta_memory import TradingMemory
        from infrastructure.memory_schemas import TradeOutcome, MemorySearchQuery

        trade = TradeOutcome(
            symbol="MES",
            side="BUY",
            entry_price=5200.0,
            exit_price=5202.0,
            contracts=1,
            pnl_dollars=7.50,
            pnl_ticks=6,
            entry_time=datetime.now(timezone.utc),
            exit_time=datetime.now(timezone.utc),
            exit_reason="target",
        )

        # Create minimal mock for filter testing
        mock_client = MagicMock()
        memory = TradingMemory(mock_client, "agent-123")

        # Matching symbol
        query_match = MemorySearchQuery(symbol="MES")
        assert memory._matches_filters(trade, query_match) is True

        # Non-matching symbol
        query_no_match = MemorySearchQuery(symbol="MNQ")
        assert memory._matches_filters(trade, query_no_match) is False

    def test_matches_filters_pnl_range(self):
        """Test filter matching by P&L range."""
        from infrastructure.letta_memory import TradingMemory
        from infrastructure.memory_schemas import TradeOutcome, MemorySearchQuery

        trade = TradeOutcome(
            symbol="MES",
            side="BUY",
            entry_price=5200.0,
            exit_price=5202.0,
            contracts=1,
            pnl_dollars=7.50,
            pnl_ticks=6,
            entry_time=datetime.now(timezone.utc),
            exit_time=datetime.now(timezone.utc),
            exit_reason="target",
        )

        mock_client = MagicMock()
        memory = TradingMemory(mock_client, "agent-123")

        # Within range
        query_in_range = MemorySearchQuery(min_pnl=0.0, max_pnl=10.0)
        assert memory._matches_filters(trade, query_in_range) is True

        # Below min_pnl
        query_below = MemorySearchQuery(min_pnl=10.0)
        assert memory._matches_filters(trade, query_below) is False

        # Above max_pnl
        query_above = MemorySearchQuery(max_pnl=5.0)
        assert memory._matches_filters(trade, query_above) is False

    def test_matches_filters_date_range(self):
        """Test filter matching by date range."""
        from infrastructure.letta_memory import TradingMemory
        from infrastructure.memory_schemas import TradeOutcome, MemorySearchQuery

        entry_time = datetime(2026, 2, 9, 14, 30, 0, tzinfo=timezone.utc)

        trade = TradeOutcome(
            symbol="MES",
            side="BUY",
            entry_price=5200.0,
            exit_price=5202.0,
            contracts=1,
            pnl_dollars=7.50,
            pnl_ticks=6,
            entry_time=entry_time,
            exit_time=entry_time + timedelta(minutes=5),
            exit_reason="target",
        )

        mock_client = MagicMock()
        memory = TradingMemory(mock_client, "agent-123")

        # Within date range
        query_in_range = MemorySearchQuery(
            start_date=datetime(2026, 2, 1, tzinfo=timezone.utc),
            end_date=datetime(2026, 2, 28, tzinfo=timezone.utc),
        )
        assert memory._matches_filters(trade, query_in_range) is True

        # Before start_date
        query_before = MemorySearchQuery(
            start_date=datetime(2026, 2, 10, tzinfo=timezone.utc),
        )
        assert memory._matches_filters(trade, query_before) is False


class TestSearchQueryBuilder:
    """Tests for search query building logic."""

    def test_build_search_query_empty(self):
        """Test search query building with empty filters."""
        from infrastructure.letta_memory import TradingMemory
        from infrastructure.memory_schemas import MemorySearchQuery

        mock_client = MagicMock()
        memory = TradingMemory(mock_client, "agent-123")

        query = MemorySearchQuery()
        search_text = memory._build_search_query(query)

        assert search_text == "recent trades"

    def test_build_search_query_with_filters(self):
        """Test search query building with filters."""
        from infrastructure.letta_memory import TradingMemory
        from infrastructure.memory_schemas import MemorySearchQuery

        mock_client = MagicMock()
        memory = TradingMemory(mock_client, "agent-123")

        query = MemorySearchQuery(
            symbol="MES",
            setup_type="momentum",
            session_type="RTH",
        )
        search_text = memory._build_search_query(query)

        assert "symbol MES" in search_text
        assert "setup type momentum" in search_text
        assert "session RTH" in search_text


class TestTradeFormatting:
    """Tests for trade formatting for memory storage."""

    def test_format_trade_for_memory(self):
        """Test trade formatting as human-readable text."""
        from infrastructure.letta_memory import TradingMemory
        from infrastructure.memory_schemas import TradeOutcome

        entry_time = datetime(2026, 2, 9, 14, 30, 0, tzinfo=timezone.utc)
        exit_time = datetime(2026, 2, 9, 14, 35, 0, tzinfo=timezone.utc)

        trade = TradeOutcome(
            symbol="MES",
            side="BUY",
            entry_price=5200.50,
            exit_price=5202.00,
            contracts=1,
            pnl_dollars=7.50,
            pnl_ticks=6,
            entry_time=entry_time,
            exit_time=exit_time,
            exit_reason="target",
            setup_type="momentum",
        )

        mock_client = MagicMock()
        memory = TradingMemory(mock_client, "agent-123")

        formatted = memory._format_trade_for_memory(trade)

        assert "MES" in formatted
        assert "BUY" in formatted
        assert "5200.50" in formatted
        assert "5202.00" in formatted
        assert "7.50" in formatted
        assert "target" in formatted
        assert "momentum" in formatted
        assert "WIN" in formatted  # Positive P&L


class TestFlushMemory:
    """Tests for memory flush operation."""

    def test_flush_memory_returns_true(self):
        """Test flush_memory always returns True (no-op for Letta)."""
        from infrastructure.letta_memory import flush_memory

        result = flush_memory()
        assert result is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
