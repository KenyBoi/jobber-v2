import pytest
from fastapi import HTTPException

from services.unified_backend.routers import health
from services.unified_backend.routers import temporal_ml_metrics as temporal


@pytest.mark.asyncio
async def test_health_internal_api_key_fails_closed_when_missing(monkeypatch):
    monkeypatch.delenv("INTERNAL_API_KEY", raising=False)

    with pytest.raises(HTTPException) as exc_info:
        await health._require_internal_api_key(None)

    assert exc_info.value.status_code == 401
    assert "authenticated requests" in exc_info.value.detail


@pytest.mark.asyncio
async def test_temporal_internal_api_key_accepts_matching_key(monkeypatch):
    monkeypatch.setenv("INTERNAL_API_KEY", "router-secret")

    await temporal._require_internal_api_key("router-secret")


@pytest.mark.asyncio
async def test_list_ml_workflows_preserves_temporal_unavailable_503(monkeypatch):
    async def fake_get_temporal_client():
        return None

    monkeypatch.setattr(temporal, "_get_temporal_client", fake_get_temporal_client)

    with pytest.raises(HTTPException) as exc_info:
        await temporal.list_ml_workflows()

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == "Temporal service unavailable"


def test_calculate_hub_score_rejects_unknown_hub(monkeypatch):
    monkeypatch.setattr(health, "_hub_scorer_factories", lambda: {})

    with pytest.raises(HTTPException) as exc_info:
        health._calculate_hub_score("unknown_hub")

    assert exc_info.value.status_code == 404
    assert exc_info.value.detail == "Unsupported hub: unknown_hub"


def test_calculate_hub_score_wraps_runtime_failure(monkeypatch):
    class BrokenScorer:
        def calculate_score(self):
            raise RuntimeError("boom")

    monkeypatch.setattr(health, "_hub_scorer_factories", lambda: {"ml_hub": BrokenScorer})

    with pytest.raises(HTTPException) as exc_info:
        health._calculate_hub_score("ml_hub")

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == "Hub scorer unavailable for ml_hub"
