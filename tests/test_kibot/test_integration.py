import pytest
from unittest.mock import Mock, patch, MagicMock
from src.kibot.fetcher import KibotFetcher, FetchJob
from src.kibot.models import KibotInterval, OHLCVBar


@pytest.fixture
def integration_setup():
    """Setup for integration tests"""
    datahub_router = Mock()
    supervisor = Mock()
    fetcher = KibotFetcher("test-key", datahub_router, supervisor)
    return {
        "fetcher": fetcher,
        "datahub_router": datahub_router,
        "supervisor": supervisor,
    }


def test_full_fetch_to_datahub(integration_setup):
    """Test complete flow: fetch → validate → datahub write"""
    fetcher = integration_setup["fetcher"]
    datahub = integration_setup["datahub_router"]

    bars = [
        OHLCVBar(date="03/01/2026", open=5500.0, high=5510.0, low=5490.0, close=5505.0, volume=1000000),
    ]

    with patch.object(fetcher.kibot_client, 'fetch') as mock_fetch:
        mock_response = Mock()
        mock_response.bars = bars
        mock_response.fetch_timestamp = Mock()
        mock_response.fetch_timestamp.isoformat = Mock(return_value="2026-03-01T12:00:00")
        mock_fetch.return_value = mock_response

        job = FetchJob(symbol="ES", interval=KibotInterval.DAILY)
        result = fetcher.execute_fetch_job(job)

        assert result["status"] == "success"
        datahub.write_ohlcv.assert_called_once()
        call_args = datahub.write_ohlcv.call_args
        assert call_args[1]["source"] == "kibot"
        assert call_args[1]["symbol"] == "ES"
        assert len(call_args[1]["bars"]) == 1


def test_error_recovery_transient_then_success(integration_setup):
    """Test transient error recovery"""
    import requests
    fetcher = integration_setup["fetcher"]

    bars = [OHLCVBar(date="03/01/2026", open=5500.0, high=5510.0, low=5490.0, close=5505.0, volume=1000000)]

    with patch.object(fetcher.kibot_client, 'fetch') as mock_fetch:
        # First call: timeout, second call: success
        mock_response = Mock()
        mock_response.bars = bars
        mock_response.fetch_timestamp = Mock()
        mock_response.fetch_timestamp.isoformat = Mock(return_value="2026-03-01T12:00:00")
        mock_fetch.side_effect = [
            requests.Timeout("timeout"),
            mock_response
        ]

        job = FetchJob(symbol="ES", interval=KibotInterval.DAILY)
        result = fetcher.execute_fetch_job(job)

        assert result["status"] == "success"
        assert result["retry_count"] == 1


def test_datahub_routing_with_multiple_intervals(integration_setup):
    """Test datahub routing for multiple intervals"""
    fetcher = integration_setup["fetcher"]
    datahub = integration_setup["datahub_router"]

    bars = [OHLCVBar(date="03/01/2026", time="10:00", open=5500.0, high=5510.0, low=5490.0, close=5505.0, volume=10000)]

    with patch.object(fetcher.kibot_client, 'fetch') as mock_fetch:
        mock_response = Mock()
        mock_response.bars = bars
        mock_response.fetch_timestamp = Mock()
        mock_response.fetch_timestamp.isoformat = Mock(return_value="2026-03-01T12:00:00")
        mock_fetch.return_value = mock_response

        # Fetch multiple intervals for same symbol
        for interval_str in ["1", "5", "15", "30"]:
            interval = KibotInterval(interval_str)
            job = FetchJob(symbol="ES", interval=interval)
            result = fetcher.execute_fetch_job(job)
            assert result["status"] == "success"

        # Verify datahub was called 4 times with different intervals
        assert datahub.write_ohlcv.call_count == 4
