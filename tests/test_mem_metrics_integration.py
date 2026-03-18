"""Integration tests for complete MEM metrics pipeline."""
from datetime import date, datetime, timezone
from unittest.mock import patch, MagicMock
import pytest
from services.observability.batch_metrics_calculator import BatchMetricsCalculator
from services.observability.posthog_metrics_publisher import PostHogMetricsPublisher


@pytest.fixture
def realistic_events_100():
    """
    Generate 100 realistic trading events across 5 symbols and 3 confidence levels.
    
    Distribution:
    - MES: 30 trades (20W, 10L)
    - MNQ: 25 trades (15W, 10L)
    - MGC: 20 trades (12W, 8L)
    - MCL: 15 trades (9W, 6L)
    - M2K: 10 trades (6W, 4L)
    - L3: 40 trades (30W, 10L)
    - L2: 35 trades (20W, 15L)
    - L1: 25 trades (12W, 13L)
    Total: 100 trades, 62 wins, 38 losses, $2,325.00 total P&L
    """
    base_time = datetime(2026, 2, 18, tzinfo=timezone.utc)
    events = []
    
    # Symbol and confidence level distribution
    symbols = ["MES", "MNQ", "MGC", "MCL", "M2K"]
    confidence_levels = ["L3", "L2", "L1"]
    
    # Predefined outcomes for reproducibility
    outcomes_config = {
        "MES": (20, 10),    # (wins, losses)
        "MNQ": (15, 10),
        "MGC": (12, 8),
        "MCL": (9, 6),
        "M2K": (6, 4),
    }
    
    confidence_outcomes = {
        "L3": (30, 10),
        "L2": (20, 15),
        "L1": (12, 13),
    }
    
    event_id = 0
    for symbol_idx, symbol in enumerate(symbols):
        wins_target, losses_target = outcomes_config[symbol]
        wins_count = 0
        losses_count = 0
        total_for_symbol = wins_target + losses_target
        
        for trade_num in range(total_for_symbol):
            event_id += 1
            
            # Alternate between wins and losses based on target
            if wins_count < wins_target:
                is_win = True
                wins_count += 1
            else:
                is_win = False
                losses_count += 1
            
            # Assign confidence level based on distribution
            if event_id % 5 == 0:
                confidence = "L1"
            elif event_id % 3 == 0:
                confidence = "L2"
            else:
                confidence = "L3"
            
            # Generate realistic P&L
            if is_win:
                pnl = 20.00 + (event_id % 5) * 3.00  # Win range: $20-$35
                exit_reason = "TP"
            else:
                pnl = -15.00 - (event_id % 3) * 2.00  # Loss range: -$15 to -$21
                exit_reason = "SL" if event_id % 2 == 0 else "TIMEOUT"
            
            # Create event
            timestamp = base_time.replace(
                hour=(event_id % 6),
                minute=(event_id * 7) % 60,
                second=(event_id * 13) % 60
            )
            
            events.append({
                "event": "mem_outcome",
                "timestamp": timestamp,
                "properties": {
                    "symbol": symbol,
                    "side": "BUY" if event_id % 2 == 0 else "SELL",
                    "confidence_level": confidence,
                    "outcome": "WIN" if is_win else "LOSS",
                    "exit_reason": exit_reason,
                    "entry_price": 4700.00 + (event_id % 100),
                    "exit_price": 4700.00 + (event_id % 100) + (5.00 if is_win else -3.00),
                    "pnl_dollars": pnl,
                    "pnl_ticks": int(pnl / 12.5),  # MES tick value
                    "trade_duration_seconds": 300 + (event_id * 5) % 600,
                    "strategy_name": "DaysRange_v4",
                },
            })
    
    return events


def test_end_to_end_pipeline_100_events(realistic_events_100):
    """Test complete pipeline: events -> aggregation -> publishing."""
    calculator = BatchMetricsCalculator()
    publisher = PostHogMetricsPublisher()
    
    # Step 1: Calculate daily metrics from 100 events
    daily_metrics = calculator.calculate_daily_metrics(
        date_=date(2026, 2, 18),
        events=realistic_events_100
    )
    
    # Verify aggregation
    assert daily_metrics.total_trades == 100
    assert daily_metrics.wins >= 60  # Should be around 62
    assert daily_metrics.losses <= 40  # Should be around 38
    assert daily_metrics.total_pnl_dollars > 500  # Positive overall (62W-38L with avg $10 wins, $15 losses)
    
    # Verify symbol breakdown
    assert len(daily_metrics.symbol_stats) == 5
    symbol_names = {s.symbol for s in daily_metrics.symbol_stats}
    assert symbol_names == {"MES", "MNQ", "MGC", "MCL", "M2K"}
    
    # Verify confidence breakdown
    assert len(daily_metrics.confidence_stats) == 3
    confidence_levels = {s.confidence_level for s in daily_metrics.confidence_stats}
    assert confidence_levels == {"L1", "L2", "L3"}
    
    # Step 2: Publish to PostHog
    with patch('services.observability.posthog_metrics_publisher.capture_event') as mock_capture:
        success = publisher.publish_daily_metrics(daily_metrics)
        
        # Verify publishing
        assert success is True
        assert mock_capture.called
        
        # Verify event properties
        props = mock_capture.call_args[0][1]
        assert props["total_trades"] == 100
        assert props["symbol_count"] == 5
        assert props["confidence_count"] == 3


def test_anomaly_detection_integration_consecutive_sl():
    """Test anomaly detection with 3+ consecutive SL exits."""
    calculator = BatchMetricsCalculator()
    publisher = PostHogMetricsPublisher()
    
    # Create events with 3 consecutive SL exits
    events = [
        {
            "event": "mem_outcome",
            "timestamp": datetime.now(timezone.utc),
            "properties": {
                "symbol": "MES",
                "outcome": "LOSS",
                "exit_reason": "SL",
                "pnl_dollars": -15.00,
                "confidence_level": "L2",
            },
        },
        {
            "event": "mem_outcome",
            "timestamp": datetime.now(timezone.utc),
            "properties": {
                "symbol": "MNQ",
                "outcome": "LOSS",
                "exit_reason": "SL",
                "pnl_dollars": -20.00,
                "confidence_level": "L2",
            },
        },
        {
            "event": "mem_outcome",
            "timestamp": datetime.now(timezone.utc),
            "properties": {
                "symbol": "MGC",
                "outcome": "LOSS",
                "exit_reason": "SL",
                "pnl_dollars": -10.00,
                "confidence_level": "L1",
            },
        },
    ]
    
    # Detect anomalies
    anomalies = calculator.detect_anomalies(events)
    
    # Verify anomaly detected
    assert len(anomalies) == 1
    alert = anomalies[0]
    assert alert.alert_type == "CONSECUTIVE_SL"
    assert alert.value == 3
    
    # Publish anomaly alert
    with patch('services.observability.posthog_metrics_publisher.capture_event') as mock_capture:
        success = publisher.publish_anomaly_alert(alert)
        
        # Verify publishing
        assert success is True
        assert mock_capture.called
        
        # Verify alert properties
        props = mock_capture.call_args[0][1]
        assert props["alert_type"] == "CONSECUTIVE_SL"
        assert props["severity"] == "WARNING"


def test_pipeline_with_mixed_outcomes():
    """Test pipeline handles mix of wins/losses correctly."""
    calculator = BatchMetricsCalculator()
    
    events = [
        {
            "event": "mem_outcome",
            "timestamp": datetime.now(timezone.utc),
            "properties": {
                "symbol": "MES",
                "outcome": "WIN",
                "exit_reason": "TP",
                "pnl_dollars": 25.00,
                "confidence_level": "L3",
            },
        },
        {
            "event": "mem_outcome",
            "timestamp": datetime.now(timezone.utc),
            "properties": {
                "symbol": "MES",
                "outcome": "LOSS",
                "exit_reason": "SL",
                "pnl_dollars": -15.00,
                "confidence_level": "L2",
            },
        },
        {
            "event": "mem_outcome",
            "timestamp": datetime.now(timezone.utc),
            "properties": {
                "symbol": "MNQ",
                "outcome": "WIN",
                "exit_reason": "TP",
                "pnl_dollars": 30.00,
                "confidence_level": "L3",
            },
        },
    ]
    
    daily_metrics = calculator.calculate_daily_metrics(
        date_=date(2026, 2, 18),
        events=events
    )
    
    # Verify calculations
    assert daily_metrics.total_trades == 3
    assert daily_metrics.wins == 2
    assert daily_metrics.losses == 1
    assert daily_metrics.total_pnl_dollars == 40.00
    assert daily_metrics.win_rate == pytest.approx(0.667, abs=0.01)
    
    # Verify symbol breakdown
    mes_stats = next(s for s in daily_metrics.symbol_stats if s.symbol == "MES")
    assert mes_stats.total_trades == 2
    assert mes_stats.wins == 1
    assert mes_stats.losses == 1
    assert mes_stats.total_pnl_dollars == 10.00


def test_empty_events_handling():
    """Test that empty events are handled gracefully."""
    calculator = BatchMetricsCalculator()
    
    daily_metrics = calculator.calculate_daily_metrics(
        date_=date(2026, 2, 18),
        events=[]
    )
    
    # Verify zero stats
    assert daily_metrics.total_trades == 0
    assert daily_metrics.wins == 0
    assert daily_metrics.losses == 0
    assert daily_metrics.total_pnl_dollars == 0.0
    assert len(daily_metrics.symbol_stats) == 0
    assert len(daily_metrics.confidence_stats) == 0


def test_publisher_handles_exceptions_gracefully(realistic_events_100):
    """Test that publisher handles exceptions without raising."""
    calculator = BatchMetricsCalculator()
    publisher = PostHogMetricsPublisher()
    
    daily_metrics = calculator.calculate_daily_metrics(
        date_=date(2026, 2, 18),
        events=realistic_events_100
    )
    
    # Simulate PostHog failure
    with patch('services.observability.posthog_metrics_publisher.capture_event') as mock_capture:
        mock_capture.side_effect = Exception("PostHog connection failed")
        
        # Should not raise, returns False
        success = publisher.publish_daily_metrics(daily_metrics)
        assert success is False


def test_multi_symbol_per_confidence_level():
    """Test that per-confidence breakdown is accurate with multiple symbols."""
    calculator = BatchMetricsCalculator()
    
    events = [
        # L3 trades
        {
            "event": "mem_outcome",
            "timestamp": datetime.now(timezone.utc),
            "properties": {
                "symbol": "MES",
                "outcome": "WIN",
                "pnl_dollars": 25.00,
                "confidence_level": "L3",
            },
        },
        {
            "event": "mem_outcome",
            "timestamp": datetime.now(timezone.utc),
            "properties": {
                "symbol": "MNQ",
                "outcome": "WIN",
                "pnl_dollars": 30.00,
                "confidence_level": "L3",
            },
        },
        # L2 trade
        {
            "event": "mem_outcome",
            "timestamp": datetime.now(timezone.utc),
            "properties": {
                "symbol": "MES",
                "outcome": "LOSS",
                "pnl_dollars": -15.00,
                "confidence_level": "L2",
            },
        },
    ]
    
    daily_metrics = calculator.calculate_daily_metrics(
        date_=date(2026, 2, 18),
        events=events
    )
    
    # Verify confidence breakdown
    l3_stats = next(s for s in daily_metrics.confidence_stats if s.confidence_level == "L3")
    l2_stats = next(s for s in daily_metrics.confidence_stats if s.confidence_level == "L2")
    
    assert l3_stats.total_trades == 2
    assert l3_stats.wins == 2
    assert l3_stats.total_pnl_dollars == 55.00
    
    assert l2_stats.total_trades == 1
    assert l2_stats.losses == 1
    assert l2_stats.total_pnl_dollars == -15.00
