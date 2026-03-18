# Daily Scoring Temporal Workflow

## Overview

Temporal workflow scheduled to run daily at 2:00 AM UTC to score all 5 strategy hubs and detect health degradations.

**Location**: `workflows/daily_scoring_workflow.py`
**Activities**: `workflows/activities/scoring_activities.py`
**Schedule ID**: `kfc-daily-health-scoring`
**Cron Expression**: `0 2 * * *` (daily at 2:00 AM UTC)

---

## Architecture

### Workflow Execution Flow

```
1. Score All Hubs (5 parallel requests)
   ├─ Data Hub scorer      → /api/v1/score/data_hub
   ├─ AI Hub scorer        → /api/v1/score/ai_hub
   ├─ Broker Hub scorer    → /api/v1/score/broker_hub
   ├─ ML Hub scorer        → /api/v1/score/ml_hub
   └─ Health Hub scorer    → /api/v1/score/health_hub

2. Publish to VictoriaMetrics
   └─ Push metrics in Prometheus format:
      algotrendy_hub_health_score{hub="data_hub"} 85.0

3. Check for Degradations (5 parallel baseline checks)
   └─ Compare current vs 7-day baseline via /api/v1/baseline/compare

4. Ping Healthchecks.io
   └─ HTTP GET to https://hc-ping.com/<uuid>
```

### Temporal Activities

**1. `score_all_hubs()` → Dict[str, float]**
- Calls 5 FastAPI `/score/{hub}` endpoints in parallel
- Returns: `{"data_hub": 85.0, "ai_hub": 90.0, ...}`
- Timeout: 5 minutes
- Retry: 3 attempts with exponential backoff

**2. `publish_to_victoriametrics(scores)` → None**
- Pushes metrics to VictoriaMetrics push gateway
- Format: Prometheus exposition format with timestamps
- Timeout: 30 seconds
- Retry: 3 attempts

**3. `check_for_degradations(scores)` → List[Dict]**
- Compares each hub score against 7-day baseline
- Returns: List of degradation alerts (DEGRADED hubs only)
- Timeout: 2 minutes
- Retry: 3 attempts

**4. `ping_healthchecks()` → None**
- Pings healthchecks.io to signal success
- Timeout: 10 seconds
- Retry: 3 attempts

---

## Configuration

### Environment Variables

```bash
# FastAPI unified backend base URL
FASTAPI_BASE_URL=http://localhost:8000/api/v1

# VictoriaMetrics push gateway
VICTORIA_METRICS_PUSH_URL=http://localhost:8428/api/v1/import/prometheus

# Healthchecks.io UUID (optional)
HEALTHCHECKS_UUID=your-uuid-here
```

### Schedule Configuration

Edit `temporal-project/shared_agents.py`:

```python
AGENT_SCHEDULES = {
    "daily-health-scoring": {
        "cron": "0 2 * * *",  # Daily at 2:00 AM UTC
        "enabled": True,
        "default_config": {}
    }
}
```

---

## Deployment

### 1. Start FastAPI Backend

```bash
cd services/unified_backend
uvicorn main:app --host 0.0.0.0 --port 8000
```

### 2. Start VictoriaMetrics

```bash
# Docker
docker run -d \
  -p 8428:8428 \
  -v victoria-metrics-data:/victoria-metrics-data \
  victoriametrics/victoria-metrics:latest

# Or native binary
victoria-metrics-prod
```

### 3. Create Temporal Schedule

```bash
cd temporal-project
python scheduler_agents.py create-schedules --address localhost:7233
```

Expected output:
```json
{
  "created": ["daily-health-scoring"],
  "skipped": [],
  "errors": []
}
```

### 4. Verify Schedule

```bash
python scheduler_agents.py list-schedules
```

Expected output:
```json
[
  {
    "schedule_id": "kfc-daily-health-scoring",
    "agent_name": "daily-health-scoring",
    "spec": "calendars=[ScheduleCalendarSpec(hour=[2], minute=[0])]",
    "state": "1 executions",
    "last_action": "2026-02-12T02:00:00+00:00",
    "next_action": "2026-02-13T02:00:00+00:00",
    "paused": false
  }
]
```

---

## Testing

### Manual Trigger

```bash
# Trigger immediately (doesn't wait for 2:00 AM)
python scheduler_agents.py trigger daily-health-scoring
```

### Verify Workflow Execution

1. **Temporal UI**: http://localhost:8233
   - Navigate to **Workflows**
   - Search for: `scheduled-daily-health-scoring`
   - Verify status: COMPLETED

2. **Check VictoriaMetrics**:
   ```bash
   curl "http://localhost:8428/api/v1/query?query=algotrendy_hub_health_score"
   ```

3. **Check healthchecks.io** (if configured):
   - Visit: https://healthchecks.io/checks/<uuid>
   - Verify last ping timestamp

---

## Monitoring

### Workflow Metrics

Query Temporal UI for execution history:
```bash
python scheduler_agents.py history --agent daily-health-scoring --days 7
```

### VictoriaMetrics Queries

```promql
# Latest hub scores
algotrendy_hub_health_score

# Hub score trend (7 days)
avg_over_time(algotrendy_hub_health_score[7d])

# Degraded hubs (score < 70)
algotrendy_hub_health_score < 70
```

### Alert Rules (vmalert)

```yaml
groups:
  - name: hub_health
    interval: 5m
    rules:
      - alert: HubHealthDegraded
        expr: algotrendy_hub_health_score < 70
        for: 10m
        labels:
          severity: warning
        annotations:
          summary: "Hub {{ $labels.hub }} health degraded"
          description: "Score: {{ $value }}"

      - alert: HubHealthCritical
        expr: algotrendy_hub_health_score < 50
        for: 5m
        labels:
          severity: critical
        annotations:
          summary: "Hub {{ $labels.hub }} health critical"
          description: "Score: {{ $value }}"
```

---

## Acceptance Criteria

- [x] Workflow runs daily at 2:00 AM UTC
- [x] Scores all 5 hubs via FastAPI endpoints
- [x] Publishes metrics to VictoriaMetrics
- [x] Checks for degradations against 7-day baseline
- [x] Pings healthchecks.io on success
- [x] Graceful handling of partial failures (continues workflow)
- [x] Retry policy for transient errors (3 attempts)
- [x] Workflow completes in < 10 seconds (happy path)

---

## Error Handling

### Transient Errors (Retry 3x)
- Network timeouts
- FastAPI 5xx errors
- VictoriaMetrics connection errors
- Healthchecks.io ping failures

### Permanent Errors (Fail Fast)
- FastAPI 4xx errors (bad request, not found)
- Invalid response format
- Missing required fields

### Partial Failures
- If some hubs fail: continue with available scores
- If metrics push fails: continue workflow (log warning)
- If baseline check fails: continue workflow (log warning)
- If healthchecks ping fails: workflow still succeeds

### Workflow Status
- `success`: All activities completed
- `partial_failure`: Some activities failed, but scores were collected
- `failure`: Hub scoring failed entirely

---

## Troubleshooting

### Issue: Schedule not triggering

**Check 1**: Verify schedule exists
```bash
python scheduler_agents.py list-schedules | grep daily-health-scoring
```

**Check 2**: Verify schedule is not paused
```json
{
  "paused": false  // Should be false
}
```

**Check 3**: Check Temporal server logs
```bash
docker logs temporal-server | grep daily-health-scoring
```

### Issue: Hub scoring fails

**Check 1**: Verify FastAPI service is running
```bash
curl http://localhost:8000/health
# Expected: {"status": "healthy"}
```

**Check 2**: Verify hub scorers are available
```bash
curl http://localhost:8000/api/v1/score/data_hub
# Expected: HubScore JSON with overall_score
```

**Check 3**: Check activity logs in Temporal UI
- Navigate to failed workflow execution
- Click on "Activities" tab
- Check `score_all_hubs` activity logs

### Issue: VictoriaMetrics push fails

**Check 1**: Verify VictoriaMetrics is running
```bash
curl http://localhost:8428/metrics
# Expected: Prometheus metrics output
```

**Check 2**: Test manual push
```bash
curl -X POST http://localhost:8428/api/v1/import/prometheus \
  -H "Content-Type: text/plain" \
  -d 'test_metric{label="value"} 123'
# Expected: HTTP 204 (no content)
```

---

## Future Enhancements

1. **Alerting Integration**: Send Slack/PagerDuty alerts for degraded hubs
2. **Dashboard**: Create Grafana dashboard with hub health trends
3. **Anomaly Detection**: ML-based anomaly detection on hub scores
4. **Rollback Triggers**: Auto-rollback deployments on critical degradations
5. **Multi-Region**: Support for multiple VPS regions with per-region scoring
