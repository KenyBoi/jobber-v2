"""Tests for PostHog metrics publisher."""
from datetime import date, datetime, timezone
from unittest.mock import patch, MagicMock
import pytest
from services.observability.metrics_models import (
    SymbolStats,
    ConfidenceStats,
    DailyMetrics,
    AnomalyAlert,
    AlertSeverity,
)
from services.observability.posthog_metrics_publisher import (
    PostHogMetricsPublisher,
)


@pytest.fixture
def publisher():
    """Create a PostHogMetricsPublisher instance."""
    return PostHogMetricsPublisher()


@pytest.fixture
def daily_metrics():
    """Create sample DailyMetrics."""
    return DailyMetrics(
        date=date(2026, 2, 18),
        total_trades=3,
        wins=2,
        losses=1,
        total_pnl_dollars=75.00,
        max_drawdown=-25.00,
        symbol_stats=[
            SymbolStats(
                symbol="MES",
                total_trades=2,
                wins=1,
                losses=1,
                breakevens=0,
                total_pnl_dollars=50.00,
                avg_pnl_per_trade=25.00,
                avg_trade_duration_seconds=300.0,
            ),
            SymbolStats(
                symbol="MNQ",
                total_trades=1,
                wins=1,
                losses=0,
                breakevens=0,
                total_pnl_dollars=25.00,
                avg_pnl_per_trade=25.00,
                avg_trade_duration_seconds=250.0,
            ),
        ],
        confidence_stats=[
            ConfidenceStats(
                confidence_level="L3",
                total_trades=2,
                wins=2,
                losses=0,
                total_pnl_dollars=50.00,
            ),
            ConfidenceStats(
                confidence_level="L2",
                total_trades=1,
                wins=0,
                losses=1,
                total_pnl_dollars=25.00,
            ),
        ],
    )


@pytest.fixture
def anomaly_alert():
    """Create sample AnomalyAlert."""
    return AnomalyAlert(
        timestamp=datetime.now(timezone.utc),
        alert_type="CONSECUTIVE_SL",
        severity=AlertSeverity.WARNING,
        description="3 consecutive SL exits detected",
        value=3,
        threshold=3,
    )


def test_publish_daily_metrics_event_captured(publisher, daily_metrics):
    """Test that publish_daily_metrics captures PostHog event."""
    with patch('services.observability.posthog_metrics_publisher.capture_event') as mock_capture:
        publisher.publish_daily_metrics(daily_metrics)
        
        # Verify capture_event was called once
        assert mock_capture.called
        call_args = mock_capture.call_args
        
        # Get event name and properties
        event_name = call_args[0][0]
        props = call_args[0][1]
        
        # Verify event name
        assert event_name == "daily_metrics"
        
        # Verify key properties
        assert props["date"] == "2026-02-18"
        assert props["total_trades"] == 3
        assert props["wins"] == 2
        assert props["losses"] == 1
        assert props["total_pnl_dollars"] == 75.00


def test_publish_daily_metrics_properties_complete(publisher, daily_metrics):
    """Test that daily metrics properties are complete."""
    with patch('services.observability.posthog_metrics_publisher.capture_event') as mock_capture:
        publisher.publish_daily_metrics(daily_metrics)
        
        props = mock_capture.call_args[0][1]
        
        # Verify calculated fields
        assert props["win_rate"] == pytest.approx(0.667, abs=0.01)
        assert props["breakevens"] == 0
        assert props["max_drawdown"] == -25.00
        
        # Verify symbol count
        assert props["symbol_count"] == 2
        
        # Verify confidence count
        assert props["confidence_count"] == 2
        
        # Verify symbols list
        assert "MES" in props["symbols"]
        assert "MNQ" in props["symbols"]
        
        # Verify confidence levels list
        assert "L3" in props["confidence_levels"]
        assert "L2" in props["confidence_levels"]


def test_publish_daily_metrics_symbol_breakdown(publisher, daily_metrics):
    """Test that symbol breakdown is included in daily metrics."""
    with patch('services.observability.posthog_metrics_publisher.capture_event') as mock_capture:
        publisher.publish_daily_metrics(daily_metrics)
        
        props = mock_capture.call_args[0][1]
        
        # Verify symbol breakdowns
        assert "symbol_stats" in props
        symbol_stats = props["symbol_stats"]
        
        # Find MES stats
        mes_stats = next((s for s in symbol_stats if s["symbol"] == "MES"), None)
        assert mes_stats is not None
        assert mes_stats["total_trades"] == 2
        assert mes_stats["wins"] == 1
        assert mes_stats["win_rate"] == 0.5


def test_publish_daily_metrics_confidence_breakdown(publisher, daily_metrics):
    """Test that confidence breakdown is included in daily metrics."""
    with patch('services.observability.posthog_metrics_publisher.capture_event') as mock_capture:
        publisher.publish_daily_metrics(daily_metrics)
        
        props = mock_capture.call_args[0][1]
        
        # Verify confidence breakdowns
        assert "confidence_stats" in props
        confidence_stats = props["confidence_stats"]
        
        # Find L3 stats
        l3_stats = next((s for s in confidence_stats if s["confidence_level"] == "L3"), None)
        assert l3_stats is not None
        assert l3_stats["total_trades"] == 2
        assert l3_stats["wins"] == 2
        assert l3_stats["win_rate"] == 1.0


def test_publish_anomaly_alert_event_captured(publisher, anomaly_alert):
    """Test that publish_anomaly_alert captures PostHog event."""
    with patch('services.observability.posthog_metrics_publisher.capture_event') as mock_capture:
        publisher.publish_anomaly_alert(anomaly_alert)
        
        # Verify capture_event was called once
        assert mock_capture.called
        call_args = mock_capture.call_args
        
        # Get event name and properties
        event_name = call_args[0][0]
        props = call_args[0][1]
        
        # Verify event name
        assert event_name == "anomaly_detected"
        
        # Verify key properties
        assert props["alert_type"] == "CONSECUTIVE_SL"
        assert props["severity"] == "WARNING"
        assert props["value"] == 3
        assert props["threshold"] == 3


def test_publish_anomaly_alert_properties_complete(publisher, anomaly_alert):
    """Test that anomaly alert properties are complete."""
    with patch('services.observability.posthog_metrics_publisher.capture_event') as mock_capture:
        publisher.publish_anomaly_alert(anomaly_alert)
        
        props = mock_capture.call_args[0][1]
        
        # Verify all properties
        assert "timestamp" in props
        assert props["description"] == "3 consecutive SL exits detected"
        assert props["severity"] == AlertSeverity.WARNING.value
        assert isinstance(props["timestamp"], str)


def test_publish_anomaly_alert_critical_severity(publisher):
    """Test anomaly alert with CRITICAL severity."""
    alert = AnomalyAlert(
        timestamp=datetime.now(timezone.utc),
        alert_type="DRAWDOWN_THRESHOLD",
        severity=AlertSeverity.CRITICAL,
        description="Maximum drawdown exceeded",
        value=-1000.00,
        threshold=-500.00,
    )
    
    with patch('services.observability.posthog_metrics_publisher.capture_event') as mock_capture:
        publisher.publish_anomaly_alert(alert)
        
        props = mock_capture.call_args[0][1]
        
        assert props["severity"] == "CRITICAL"
        assert props["value"] == -1000.00
