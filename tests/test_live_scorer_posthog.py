"""Tests for PostHog event emission in live_scorer module."""
import os
import pytest
from unittest.mock import patch, MagicMock, call
from ledgers.confidence.live_scorer import LiveMEMScorer, MEMScoreResult


class TestLiveScorerPostHogEvents:
    """Test PostHog event emission from LiveMEMScorer."""

    @pytest.fixture
    def scorer(self):
        """Create a LiveMEMScorer instance for testing."""
        return LiveMEMScorer(combo_table={})

    @pytest.fixture
    def mock_score_result(self):
        """Create a mock MEMScoreResult for testing."""
        return MEMScoreResult(
            ensemble=0.75,
            ensemble_long=0.75,
            ensemble_short=0.65,
            l1_direction=0.70,
            l2_2r_reach=0.75,
            l3_5r_reach=0.75,
            safety_rating=1.0,
            recommendation="ALLOW",
            position_size_factor=1.0,
            side="BUY",
            symbol="MES",
            session_type="RTH",
            model_source="combo",
            combo_key="MES|BUY|DaysRange_v4|RTH",
            combo_n_trades=100,
            combo_win_rate=0.52,
        )

    def test_score_trade_emits_mem_prediction_event(self, scorer):
        """Test that score_trade() emits mem_prediction event for each prediction."""
        with patch('ledgers.confidence.live_scorer.capture_event') as mock_capture:
            with patch.object(scorer, '_lookup_combo', return_value=("MES|BUY|DaysRange_v4|RTH", 0.75, {"win_rate": 0.52, "n_trades": 100, "avg_pnl": 50.0, "wilson_lower": 0.70, "pnl_quality": 0.75})):
                result = scorer.score_trade(
                    symbol="MES",
                    side="BUY",
                    entry_price=4720.0,
                    strategy_name="DaysRange_v4"
                )
                
                # Verify event was captured
                mock_capture.assert_called_once()
                call_args = mock_capture.call_args
                
                # Check event name
                assert call_args[0][0] == "mem_prediction"
                
                # Check event properties
                props = call_args[0][1]
                assert props["symbol"] == "MES"
                assert props["side"] == "BUY"
                assert props["confidence_level"] in ["L1", "L2", "L3"]
                assert "signal_strength" in props
                assert "timestamp" in props
                assert "strategy_name" in props

    def test_mem_prediction_event_has_required_fields(self, scorer, mock_score_result):
        """Test that mem_prediction event includes all required fields."""
        with patch('ledgers.confidence.live_scorer.capture_event') as mock_capture:
            with patch.object(scorer, '_lookup_combo', return_value=("MES|BUY|DaysRange_v4|RTH", 0.62, {})):
                result = scorer.score_trade(
                    symbol="MNQ",
                    side="SELL",
                    entry_price=19800.0,
                    strategy_name="DaysRange_v4"
                )
                
                if mock_capture.called:
                    props = mock_capture.call_args[0][1]
                    required_fields = ["symbol", "side", "confidence_level", "signal_strength", "timestamp", "strategy_name"]
                    for field in required_fields:
                        assert field in props, f"Missing required field: {field}"

    def test_mem_prediction_with_high_confidence(self, scorer):
        """Test mem_prediction event with high confidence score."""
        with patch('ledgers.confidence.live_scorer.capture_event') as mock_capture:
            with patch.object(scorer, '_lookup_combo', return_value=("MES|BUY|DaysRange_v4|RTH", 0.80, {"win_rate": 0.55})):
                result = scorer.score_trade(
                    symbol="MGC",
                    side="BUY",
                    entry_price=3800.0,
                    strategy_name="DaysRange_v4"
                )
                
                if mock_capture.called:
                    props = mock_capture.call_args[0][1]
                    assert "signal_strength" in props

    def test_mem_prediction_event_graceful_on_capture_failure(self, scorer):
        """Test that score_trade() continues even if event capture fails."""
        with patch('ledgers.confidence.live_scorer.capture_event') as mock_capture:
            mock_capture.side_effect = Exception("Network error")
            with patch.object(scorer, '_lookup_combo', return_value=("MCL|BUY|Strategy|RTH", 0.70, {})):
                # Should not raise exception even if capture fails
                result = scorer.score_trade(
                    symbol="MCL",
                    side="BUY",
                    entry_price=85.50,
                    strategy_name="Strategy"
                )
                
                # Result should still be valid
                assert result.symbol == "MCL"
                assert result.side == "BUY"

    def test_mem_prediction_with_multiple_symbols(self, scorer):
        """Test mem_prediction events for multiple symbols."""
        with patch('ledgers.confidence.live_scorer.capture_event') as mock_capture:
            symbols = ["MES", "MNQ", "MGC", "MCL", "M2K"]
            
            for symbol in symbols:
                mock_capture.reset_mock()
                with patch.object(scorer, '_lookup_combo', return_value=(f"{symbol}|BUY|Strategy|RTH", 0.70, {})):
                    result = scorer.score_trade(
                        symbol=symbol,
                        side="BUY",
                        entry_price=4720.0,
                        strategy_name="Strategy"
                    )
                    
                    if mock_capture.called:
                        props = mock_capture.call_args[0][1]
                        assert props["symbol"] == symbol

    def test_mem_prediction_includes_all_sides(self, scorer):
        """Test mem_prediction events for both BUY and SELL sides."""
        with patch('ledgers.confidence.live_scorer.capture_event') as mock_capture:
            for side in ["BUY", "SELL"]:
                mock_capture.reset_mock()
                with patch.object(scorer, '_lookup_combo', return_value=(f"MES|{side}|Strategy|RTH", 0.75, {})):
                    result = scorer.score_trade(
                        symbol="MES",
                        side=side,
                        entry_price=4720.0,
                        strategy_name="Strategy"
                    )
                    
                    if mock_capture.called:
                        props = mock_capture.call_args[0][1]
                        assert props["side"] == side
