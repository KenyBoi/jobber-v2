import pytest
from unittest.mock import Mock, patch, MagicMock
from src.kibot.fetcher import KibotFetcher, FetchJob
from src.kibot.models import KibotFetchRequest, KibotInterval, OHLCVBar


@pytest.fixture
def fetcher():
    """Fixture for KibotFetcher with mocked dependencies"""
    return KibotFetcher(
        api_key="test-key",
        datahub_router=Mock(),
        supervisor_client=Mock()
    )


def test_fetch_job_success(fetcher):
    """Test successful fetch job"""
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

        assert result is not None
        assert result["status"] == "success"
        assert result["bars_fetched"] == 1


def test_fetch_job_transient_retry(fetcher):
    """Test fetcher retries on transient error"""
    import requests

    bars = [
        OHLCVBar(date="03/01/2026", open=5500.0, high=5510.0, low=5490.0, close=5505.0, volume=1000000),
    ]

    with patch.object(fetcher.kibot_client, 'fetch') as mock_fetch:
        # Simulate timeout on first attempt, success on second
        mock_response = Mock()
        mock_response.bars = bars
        mock_response.fetch_timestamp = Mock()
        mock_response.fetch_timestamp.isoformat = Mock(return_value="2026-03-01T12:00:00")

        mock_fetch.side_effect = [
            requests.Timeout(),
            mock_response
        ]

        job = FetchJob(symbol="ES", interval=KibotInterval.DAILY)
        result = fetcher.execute_fetch_job(job)

        assert result["status"] == "success"
        assert result["retry_count"] == 1


def test_fetch_job_permanent_failure(fetcher):
    """Test fetcher doesn't retry on permanent error"""
    with patch.object(fetcher.kibot_client, 'fetch') as mock_fetch:
        mock_fetch.side_effect = ValueError("Invalid symbol")

        job = FetchJob(symbol="INVALID", interval=KibotInterval.DAILY)
        result = fetcher.execute_fetch_job(job)

        assert result["status"] == "failed"
        assert "Invalid symbol" in result["error"]
        assert result["retry_count"] == 0
