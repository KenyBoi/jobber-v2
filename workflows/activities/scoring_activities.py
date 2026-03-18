"""Scoring Activities for Daily Scoring Workflow

Temporal activities that call FastAPI endpoints to score hubs, publish metrics,
and check for degradations.

Architecture:
- score_all_hubs: Calls 5 FastAPI /score/{hub} endpoints in parallel
- publish_to_victoriametrics: Pushes metrics to VM push gateway
- check_for_degradations: Calls /baseline/compare for each hub
- ping_healthchecks: HTTP GET to healthchecks.io UUID endpoint
"""

import logging
import os
import asyncio
from typing import Dict, Any, List
from datetime import datetime

import requests
from temporalio import activity

logger = logging.getLogger(__name__)

# Service configuration from environment
FASTAPI_BASE_URL = os.getenv("FASTAPI_BASE_URL", "http://localhost:8000/api/v1")
VICTORIA_METRICS_PUSH_URL = os.getenv(
    "VICTORIA_METRICS_PUSH_URL",
    "http://localhost:8428/api/v1/import/prometheus"
)
HEALTHCHECKS_UUID = os.getenv("HEALTHCHECKS_UUID", None)

# Hub identifiers (must match FastAPI router paths)
HUBS = ["data_hub", "ai_hub", "broker_hub", "ml_hub", "health_hub"]

# Baseline comparison tolerance (5 point degradation threshold)
BASELINE_TOLERANCE = 5.0


@activity.defn
async def score_all_hubs() -> Dict[str, float]:
    """
    Score all 5 strategy hubs via FastAPI endpoints.

    Makes parallel requests to:
    - GET /api/v1/score/data_hub
    - GET /api/v1/score/ai_hub
    - GET /api/v1/score/broker_hub
    - GET /api/v1/score/ml_hub
    - GET /api/v1/score/health_hub

    Returns:
        Dict mapping hub_name -> overall_score (0-100)

    Raises:
        RuntimeError: If all hub requests fail (Layer 3: critical)
        ActivityError: If FastAPI service is unreachable (Layer 1: transient)
    """
    activity.logger.info(f"Scoring {len(HUBS)} hubs via {FASTAPI_BASE_URL}")

    # Parallel scoring using asyncio
    tasks = [_score_hub(hub) for hub in HUBS]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Collect successful scores
    scores = {}
    errors = []

    for hub, result in zip(HUBS, results):
        if isinstance(result, Exception):
            activity.logger.error(f"Failed to score {hub}: {result}")
            errors.append(f"{hub}: {str(result)}")
        else:
            scores[hub] = result
            activity.logger.info(f"✓ {hub}: {result:.2f}")

    # Fail-fast if all hubs failed (critical)
    if not scores:
        raise RuntimeError(
            f"All hub scoring failed. Errors: {'; '.join(errors)}"
        )

    # Log partial failures but continue
    if errors:
        activity.logger.warning(
            f"Partial failure: {len(errors)}/{len(HUBS)} hubs failed"
        )

    activity.logger.info(f"Scored {len(scores)}/{len(HUBS)} hubs successfully")
    return scores


async def _score_hub(hub: str) -> float:
    """
    Score a single hub via FastAPI endpoint.

    Args:
        hub: Hub identifier (e.g., "data_hub")

    Returns:
        Overall score (0-100)

    Raises:
        RuntimeError: If hub scoring fails
    """
    url = f"{FASTAPI_BASE_URL}/score/{hub}"

    try:
        # Use asyncio-friendly http client
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: requests.get(url, timeout=30)
        )

        response.raise_for_status()
        data = response.json()

        overall_score = data.get("overall_score")
        if overall_score is None:
            raise RuntimeError(f"Missing overall_score in response from {hub}")

        return float(overall_score)

    except requests.Timeout:
        raise RuntimeError(f"Timeout scoring {hub} (30s exceeded)")
    except requests.ConnectionError:
        raise RuntimeError(f"Connection error to {url}")
    except requests.HTTPError as e:
        raise RuntimeError(f"HTTP {e.response.status_code} from {hub}: {e.response.text}")
    except (KeyError, ValueError, TypeError) as e:
        raise RuntimeError(f"Invalid response format from {hub}: {e}")


@activity.defn
async def publish_to_victoriametrics(scores: Dict[str, float]) -> None:
    """
    Publish hub scores to VictoriaMetrics.

    Pushes metrics in Prometheus exposition format:
        algotrendy_hub_health_score{hub="data_hub"} 85.0

    Args:
        scores: Dict mapping hub_name -> overall_score

    Raises:
        RuntimeError: If VictoriaMetrics push fails (Layer 1: transient)
    """
    activity.logger.info(f"Publishing {len(scores)} metrics to VictoriaMetrics")

    # Build metric lines in Prometheus format
    metric_lines = []
    timestamp_ms = int(datetime.utcnow().timestamp() * 1000)

    for hub, score in scores.items():
        # Format: metric_name{labels} value timestamp_ms
        line = f'algotrendy_hub_health_score{{hub="{hub}"}} {score} {timestamp_ms}'
        metric_lines.append(line)

    payload = "\n".join(metric_lines)

    try:
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: requests.post(
                VICTORIA_METRICS_PUSH_URL,
                data=payload,
                headers={"Content-Type": "text/plain"},
                timeout=10,
            )
        )

        if response.status_code == 204:
            activity.logger.info(f"✓ Published {len(scores)} metrics to VictoriaMetrics")
        else:
            raise RuntimeError(
                f"VictoriaMetrics push failed: HTTP {response.status_code}"
            )

    except requests.Timeout:
        raise RuntimeError(f"VictoriaMetrics push timeout (10s exceeded)")
    except requests.ConnectionError:
        raise RuntimeError(f"Connection error to VictoriaMetrics: {VICTORIA_METRICS_PUSH_URL}")


@activity.defn
async def check_for_degradations(scores: Dict[str, float]) -> List[Dict[str, Any]]:
    """
    Check each hub score against 7-day baseline for degradations.

    Calls FastAPI /baseline/compare for each hub to detect:
    - DEGRADED (current < baseline - tolerance)
    - STABLE (within tolerance)
    - IMPROVED (current > baseline + tolerance)

    Args:
        scores: Dict mapping hub_name -> overall_score

    Returns:
        List of alert dicts for degraded hubs:
        [
            {
                "hub": "data_hub",
                "status": "DEGRADED",
                "severity": "MODERATE",
                "current": 75.0,
                "baseline": 85.0,
                "delta": -10.0
            }
        ]

    Raises:
        RuntimeError: If baseline comparison fails for all hubs (Layer 3: critical)
    """
    activity.logger.info(f"Checking {len(scores)} hubs for degradations")

    # Parallel baseline checks
    tasks = [_check_hub_baseline(hub, score) for hub, score in scores.items()]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Collect alerts (DEGRADED hubs only)
    alerts = []
    errors = []

    for (hub, score), result in zip(scores.items(), results):
        if isinstance(result, Exception):
            activity.logger.warning(f"Baseline check failed for {hub}: {result}")
            errors.append(f"{hub}: {str(result)}")
        elif result and result.get("status") == "DEGRADED":
            alerts.append({
                "hub": hub,
                "status": result["status"],
                "severity": result["severity"],
                "current": result["current"],
                "baseline": result["baseline"],
                "delta": result["delta"],
            })
            activity.logger.warning(
                f"⚠ {hub} DEGRADED: {result['current']:.1f} vs {result['baseline']:.1f} "
                f"(Δ {result['delta']:.1f}, severity: {result['severity']})"
            )
        else:
            activity.logger.info(f"✓ {hub}: {result.get('status', 'STABLE')}")

    # Log summary
    if alerts:
        activity.logger.warning(f"Degradation alerts: {len(alerts)}/{len(scores)} hubs degraded")
    else:
        activity.logger.info(f"No degradations detected ({len(scores)} hubs checked)")

    return alerts


async def _check_hub_baseline(hub: str, current_score: float) -> Dict[str, Any]:
    """
    Check a single hub score against baseline.

    Args:
        hub: Hub identifier
        current_score: Current overall score

    Returns:
        Baseline comparison result dict

    Raises:
        RuntimeError: If baseline check fails
    """
    url = f"{FASTAPI_BASE_URL}/baseline/compare"
    payload = {
        "hub_name": hub,
        "current_score": current_score,
    }

    try:
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: requests.post(url, json=payload, timeout=30)
        )

        # Handle 404 (no baseline data) gracefully
        if response.status_code == 404:
            activity.logger.warning(f"No baseline data for {hub} (insufficient history)")
            return {"status": "NO_BASELINE", "hub": hub}

        response.raise_for_status()
        return response.json()

    except requests.Timeout:
        raise RuntimeError(f"Timeout checking baseline for {hub} (30s exceeded)")
    except requests.ConnectionError:
        raise RuntimeError(f"Connection error to {url}")
    except requests.HTTPError as e:
        # 503 = VictoriaMetrics unavailable (transient)
        if e.response.status_code == 503:
            raise RuntimeError(f"VictoriaMetrics unavailable for {hub}")
        raise RuntimeError(f"HTTP {e.response.status_code} from baseline check: {e.response.text}")


@activity.defn
async def ping_healthchecks() -> None:
    """
    Ping healthchecks.io to signal successful execution.

    Sends HTTP GET to https://hc-ping.com/<uuid> to indicate workflow success.
    Skips ping if HEALTHCHECKS_UUID is not configured.

    Raises:
        RuntimeError: If ping fails (Layer 1: transient)
    """
    if not HEALTHCHECKS_UUID:
        activity.logger.info("Healthchecks.io UUID not configured, skipping ping")
        return

    url = f"https://hc-ping.com/{HEALTHCHECKS_UUID}"
    activity.logger.info(f"Pinging healthchecks.io: {HEALTHCHECKS_UUID[:8]}...")

    try:
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: requests.get(url, timeout=10)
        )

        if response.status_code == 200:
            activity.logger.info("✓ Healthchecks.io ping successful")
        else:
            raise RuntimeError(f"Healthchecks.io ping failed: HTTP {response.status_code}")

    except requests.Timeout:
        raise RuntimeError("Healthchecks.io ping timeout (10s exceeded)")
    except requests.ConnectionError:
        raise RuntimeError(f"Connection error to healthchecks.io: {url}")
