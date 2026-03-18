import pytest
from fastapi.testclient import TestClient
from fastapi import FastAPI
from unittest.mock import Mock, patch
from src.kibot.manager import KibotManager, KibotManagerConfig


@pytest.fixture
def mock_db_service():
    """Mock database service"""
    return Mock()


@pytest.fixture
def mock_scheduler():
    """Mock APScheduler instance"""
    return Mock()


@pytest.fixture
def manager(mock_db_service, mock_scheduler):
    """Fixture for KibotManager"""
    return KibotManager(mock_db_service, mock_scheduler)


@pytest.fixture
def client(manager):
    """Fixture for FastAPI test client"""
    from services.unified_backend.routers.kibot import router, set_kibot_manager

    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    set_kibot_manager(manager)
    return TestClient(app)


def test_kibot_status_endpoint_connected(client):
    """Test /kibot/status returns connection status"""
    response = client.get("/api/v1/kibot/status")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "last_sync" in data


def test_kibot_config_get(client):
    """Test GET /kibot/config returns current configuration"""
    response = client.get("/api/v1/kibot/config")
    assert response.status_code == 200
    data = response.json()
    assert "symbols" in data
    assert "intervals" in data
    assert "schedule_daily_enabled" in data


def test_kibot_config_update(client):
    """Test PUT /kibot/config updates configuration"""
    config_update = {
        "symbols": ["ES", "NQ", "YM"],
        "intervals": ["1", "5", "daily"],
        "schedule_daily_enabled": True,
        "schedule_daily_time": "09:30"
    }
    response = client.put("/api/v1/kibot/config", json=config_update)
    assert response.status_code == 200
    data = response.json()
    assert data["symbols"] == ["ES", "NQ", "YM"]


def test_kibot_fetch_trigger(client):
    """Test POST /kibot/fetch triggers on-demand fetch"""
    fetch_request = {"symbol": "ES", "interval": "daily"}
    response = client.post("/api/v1/kibot/fetch", json=fetch_request)
    assert response.status_code == 200
    data = response.json()
    assert "job_id" in data
    assert data["status"] == "accepted"


def test_kibot_coverage(client):
    """Test GET /kibot/coverage returns data availability"""
    response = client.get("/api/v1/kibot/coverage")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    if data:
        assert "symbol" in data[0]
        assert "intervals" in data[0]
