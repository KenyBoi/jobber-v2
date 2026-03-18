import pytest
from datetime import datetime
from src.kibot.client import KibotClient
from src.kibot.models import KibotFetchRequest, KibotInterval, KibotConfig


@pytest.fixture
def kibot_client():
    """Fixture for KibotClient with test config"""
    config = KibotConfig(timeout_seconds=10)
    return KibotClient(api_key="test-key", config=config)


def test_kibot_client_init():
    """Test client initializes with valid config"""
    client = KibotClient(api_key="test-key")
    assert client.api_key == "test-key"
    assert client.config.timeout_seconds == 30


def test_kibot_client_fetch_with_invalid_symbol(kibot_client):
    """Test fetch raises error for invalid symbol"""
    request = KibotFetchRequest(symbol="INVALID_SYMBOL", interval=KibotInterval.DAILY)
    with pytest.raises(ValueError, match="Invalid symbol"):
        kibot_client.fetch(request)


def test_kibot_client_parse_csv_response(kibot_client):
    """Test parsing CSV response from Kibot"""
    csv_response = """Date,Time,Open,High,Low,Close,Volume
08/31/2011,09:30,12.52,12.68,12.5,12.66,1004620
08/31/2011,09:35,12.65,12.65,12.58,12.63,696432"""

    bars = kibot_client._parse_csv_response(csv_response, KibotInterval.MIN_5)
    assert len(bars) == 2
    assert bars[0].open == 12.52
    assert bars[0].close == 12.66
    assert bars[1].volume == 696432


def test_kibot_client_build_request_url(kibot_client):
    """Test URL building with all parameters"""
    request = KibotFetchRequest(
        symbol="ES",
        interval=KibotInterval.MIN_1,
        period=30,
        regularsession=1,
        timezone="UTC"
    )
    url = kibot_client._build_request_url(request)
    assert "symbol=ES" in url
    assert "interval=1" in url
    assert "period=30" in url
    assert "regularsession=1" in url
    assert "timezone=UTC" in url
