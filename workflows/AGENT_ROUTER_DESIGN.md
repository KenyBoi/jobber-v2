# Agent Router Design Document

**Version**: 1.0
**Date**: 2026-02-18
**Status**: Design Phase Complete
**Task**: pt-f367960c
**Sprint**: spr-adf2faac (comprehensive-build-sprint-2026-02-18)

---

## Executive Summary

This document specifies the **Agent Router** — a three-layer orchestration system for intelligent multi-agent task dispatch. The router routes incoming requests (from Telegram, API webhooks, webhooks, scheduled health checks, or manual CLI) to specialist agents based on:

1. **Request classification** (data hub, broker connectivity, strategy performance, optimization, infrastructure)
2. **Failure dimension analysis** (tick quality, supabase uptime, auth health, order submission rate, etc.)
3. **Agent capability matching** (skill profiles, tool availability, capacity constraints)

The design builds on three proven patterns deployed in production:
- **KFC Auto-Cascade Protocol** (polling-based orchestration with phase-state machine)
- **Agent Dispatch Workflow** (health-based specialist selection with Temporal coordination)
- **A2A Sprint Pool** (stateless task management with dependency resolution and file-scope conflict detection)

**Target Deployment**: Phase 3 (spec-impl) will implement this design.

---

## Architecture Overview

### Three-Layer Model

```
┌─────────────────────────────────────────────────────────────────┐
│ LAYER 1: ORCHESTRATION                                          │
│ • Polling-based phase-state machine (5-10s intervals)           │
│ • Request detection (Telegram, API, webhook, scheduler)         │
│ • Validation subsystem (schema, exit code, idempotency)         │
│ • Audit trail (JSON-L with full context)                        │
│ ResponsibleAgent: agent-router-orchestrator (singleton)         │
└────────────────────────────┬────────────────────────────────────┘
                             │
                    [Classification]
                             │
┌─────────────────────────────┼────────────────────────────────────┐
│ LAYER 2: SELECTION (MAPPING)                                    │
│ • Request type classification (5+ categories)                   │
│ • Specialist agent mapping matrix (type × dimension → agent)    │
│ • Capability scoring for tie-breaking                           │
│ • Fallback escalation (generic ops-health-check)                │
│ ResponsibleAgent: agent-router-classifier (singleton)           │
└────────────────────────────┬────────────────────────────────────┘
                             │
                    [Dispatch]
                             │
┌─────────────────────────────┼────────────────────────────────────┐
│ LAYER 3: POOL EXECUTION                                         │
│ • A2A sprint creation with dependency tracking                  │
│ • Atomic task claiming (no double-claim via file locks)         │
│ • File-scope conflict detection                                 │
│ • Auto-unlock on dependency completion                          │
│ ResponsibleAgent: A2A Pool (stateless, JSON-backed)             │
└──────────────────────────────────────────────────────────────────┘
```

### Data Flow

```mermaid
graph LR
    A[Incoming Request] -->|detect| B[Layer 1: Orchestration]
    B -->|validate| C{Pass?}
    C -->|no| D[Log Error, Notify]
    C -->|yes| E[Layer 2: Classification]
    E -->|classify| F[Request Type]
    F -->|select specialist| G[Agent Mapping Matrix]
    G -->|score| H[Selected Agent]
    H -->|dispatch| I[Layer 3: A2A Pool]
    I -->|claim| J[Specialist Agent]
    J -->|execute| K[Task Completion]
    K -->|record| L[Audit Trail]
```

### System Architecture Diagram

```mermaid
graph TB
    subgraph "Request Sources"
        TG["Telegram Bot"]
        API["REST API"]
        WH["Webhooks"]
        SC["Scheduler"]
        CLI["Manual CLI"]
    end

    subgraph "Layer 1: Orchestration"
        ORCH["Polling Orchestrator"]
        DETECT["Request Detector"]
        VALID["Validation Subsystem"]
        AUDIT["Audit Trail Logger"]
    end

    subgraph "Layer 2: Selection"
        CLASS["Classifier"]
        MATRIX["Agent Mapping Matrix"]
        SCORE["Capability Scorer"]
    end

    subgraph "Layer 3: Execution"
        POOL["A2A Sprint Pool"]
        LOCK["Atomic Claim Lock"]
        CONFLICT["Conflict Detector"]
    end

    subgraph "Agent Ecosystem"
        SA1["Specialist A1"]
        SA2["Specialist A2"]
        SA3["Specialist A3"]
        FALLBACK["ops-health-check"]
    end

    subgraph "State Management"
        MEM0["Mem0 Memory"]
        ART["A2A Artifacts"]
        JSON["JSON State Files"]
    end

    TG --> DETECT
    API --> DETECT
    WH --> DETECT
    SC --> DETECT
    CLI --> DETECT

    DETECT --> ORCH
    ORCH --> VALID
    VALID --> CLASS

    CLASS --> MATRIX
    MATRIX --> SCORE
    SCORE --> POOL

    POOL --> LOCK
    LOCK --> CONFLICT
    CONFLICT --> SA1
    CONFLICT --> SA2
    CONFLICT --> SA3
    CONFLICT --> FALLBACK

    AUDIT --> JSON
    ORCH --> MEM0
    CLASS --> ART
    SA1 --> JSON
```

---

## Request Classification Schema

### Categories (5+ minimum)

#### 1. Data Hub Remediation
**Trigger**: Health metric degradation in data ingestion pipeline

| Failed Dimension | Specialist Agent | Rationale |
|------------------|------------------|-----------|
| `tick_quality` | mem-indicator-calculator | Rebuild technical indicators |
| `supabase_uptime` | ops-database-optimizer | Diagnose DB connectivity |
| `parquet_ingestion` | ops-health-check | Validate data pipeline |

**Example Request**:
```json
{
  "type": "data_hub",
  "hub_name": "market_microstructure",
  "failed_dimensions": ["tick_quality"],
  "severity": "high",
  "current_score": 42,
  "threshold": 70
}
```

**Router Decision**: Dispatch to mem-indicator-calculator with task to rebuild ATR, RSI, MACD indicators.

#### 2. Broker Connectivity Issues
**Trigger**: Authentication failures, order submission degradation, API errors

| Failed Dimension | Specialist Agent | Rationale |
|------------------|------------------|-----------|
| `auth_health` | ops-tradestation-debugger | Debug credential flow, endpoint typos |
| `order_submission_rate` | ops-health-check | Validate broker connection state |
| `api_responsiveness` | ops-tradestation-debugger | Check rate limits, network latency |

**Example Request**:
```json
{
  "type": "broker_hub",
  "broker": "tradestation",
  "failed_dimensions": ["auth_health"],
  "last_error": "Unauthorized: Invalid credentials",
  "error_count": 15
}
```

**Router Decision**: Dispatch to ops-tradestation-debugger with task to validate credentials, check endpoint configuration, test connectivity.

#### 3. Strategy Performance Degradation
**Trigger**: Win rate drops, negative PnL trend, reduced trade frequency

| Failed Dimension | Specialist Agent | Rationale |
|------------------|------------------|-----------|
| `win_rate` | mem-confidence-trainer | Retrain confidence model |
| `entry_signal_frequency` | mem-indicator-calculator | Validate entry signal indicators |
| `position_sizing` | ops-codestack-optimizer | Analyze position-sizing logic |

**Example Request**:
```json
{
  "type": "strategy_hub",
  "strategy_name": "NQ_Breakout_V2",
  "failed_dimensions": ["win_rate"],
  "win_rate_before": 0.65,
  "win_rate_after": 0.38,
  "trade_count": 27
}
```

**Router Decision**: Dispatch to mem-confidence-trainer with task to reanalyze entry/exit training data.

#### 4. Optimization Requests
**Trigger**: Manual request to improve performance metrics, test new parameters

| Sub-Type | Specialist Agent | Rationale |
|----------|------------------|-----------|
| `parameter_sweep` | optimization-implementer | Grid/Bayesian search over parameters |
| `indicator_tuning` | mem-indicator-calculator | Fine-tune indicator thresholds |
| `gate_configuration` | ops-health-check | Validate gate ordering, thresholds |

**Example Request**:
```json
{
  "type": "optimization",
  "subtype": "parameter_sweep",
  "strategy_name": "MES_RangeBreak",
  "parameters": ["entry_threshold", "sl_ticks"],
  "optimization_method": "bayesian",
  "target_metric": "sharpe_ratio"
}
```

**Router Decision**: Dispatch to optimization-implementer with task to run Bayesian optimization.

#### 5. Infrastructure Monitoring
**Trigger**: Scheduled health checks, alert thresholds, proactive analysis

| Sub-Type | Specialist Agent | Rationale |
|----------|------------------|-----------|
| `memory_analysis` | infrastructure-monitor | Analyze memory usage, leaks |
| `performance_profiling` | ops-codestack-optimizer | Profile CPU/I/O hotspots |
| `test_coverage` | test-automation-builder | Analyze gaps in test suite |

**Example Request**:
```json
{
  "type": "infrastructure",
  "subtype": "performance_profiling",
  "component": "futures_position_ledger",
  "recent_cpu_usage_pct": 78,
  "alert_threshold": 70
}
```

**Router Decision**: Dispatch to ops-codestack-optimizer with task to profile and identify optimization opportunities.

---

## Specialist Agent Mapping Matrix

### Complete Mapping Table

```
Request Type        | Failed Dimension         | Primary Agent              | Secondary (Fallback)
────────────────────┼──────────────────────────┼────────────────────────────┼──────────────────────
data_hub            | tick_quality             | mem-indicator-calculator   | ops-health-check
data_hub            | supabase_uptime          | ops-database-optimizer     | ops-health-check
data_hub            | parquet_ingestion        | ops-health-check           | -
broker_hub          | auth_health              | ops-tradestation-debugger  | ops-health-check
broker_hub          | order_submission_rate    | ops-tradestation-debugger  | ops-health-check
broker_hub          | api_responsiveness       | ops-tradestation-debugger  | ops-health-check
strategy_hub        | win_rate                 | mem-confidence-trainer     | mem-indicator-calculator
strategy_hub        | entry_signal_frequency   | mem-indicator-calculator   | ops-codestack-optimizer
strategy_hub        | position_sizing          | ops-codestack-optimizer    | ops-health-check
optimization        | parameter_sweep          | optimization-implementer   | ops-codestack-optimizer
optimization        | indicator_tuning         | mem-indicator-calculator   | ops-codestack-optimizer
infrastructure      | memory_analysis          | infrastructure-monitor     | ops-codestack-optimizer
infrastructure      | performance_profiling    | ops-codestack-optimizer    | infrastructure-monitor
infrastructure      | test_coverage            | test-automation-builder    | ops-codestack-optimizer
```

### Agent Capability Profiles

#### mem-indicator-calculator
- **Skills**: indicator-calculation, feature-engineering, technical-analysis
- **Tools**: RAG (codebase search), Mem0 (context), A2A (task dispatch)
- **Capacity**: 2 parallel tasks
- **Typical Task Duration**: 30-120 min (rebuild 9 indicators on historical bars)

#### ops-tradestation-debugger
- **Skills**: broker-debugging, api-integration, authentication, error-diagnosis
- **Tools**: RAG (API docs), Mem0 (error history), A2A (dispatch)
- **Capacity**: 3 parallel tasks (concurrent broker tests safe)
- **Typical Task Duration**: 15-60 min (validate credentials, test order flow)

#### mem-confidence-trainer
- **Skills**: ml-training, model-calibration, validation, threshold-optimization
- **Tools**: RAG (training data patterns), Mem0 (model history), A2A (dispatch)
- **Capacity**: 1 parallel task (GPU-intensive)
- **Typical Task Duration**: 60-240 min (retrain on full VPS dataset)

#### ops-codestack-optimizer
- **Skills**: performance-analysis, code-profiling, roi-scoring, benchmarking
- **Tools**: RAG (codebase analysis), Mem0 (baseline metrics), A2A (dispatch)
- **Capacity**: 2 parallel tasks
- **Typical Task Duration**: 45-120 min (profile, identify, propose fixes)

#### ops-health-check
- **Skills**: health-monitoring, diagnostic, broad-domain, fallback
- **Tools**: RAG (error patterns), A2A (dispatch)
- **Capacity**: 5+ parallel tasks (generic handler)
- **Typical Task Duration**: 5-30 min (diagnostic sweep)

---

## Polling Orchestrator Pseudocode

### Main Loop (Layer 1)

```python
class PollingOrchestrator:
    """
    Singleton polling orchestrator for agent router.
    Monitors incoming requests and routes to specialists.
    """

    def __init__(self):
        self.polling_interval_ms = 5000  # 5-second polls
        self.request_queue = []  # In-memory or backed by A2A
        self.audit_trail = AuditTrail()  # JSON-L at ~/.claude/specs/agent-router/audit.jsonl
        self.state_file = "~/.claude/mcp-servers/admem-a2a/data/algotrendy-v6/router-state.json"
        self.is_running = False

    async def run(self):
        """Main polling loop. Runs indefinitely."""
        self.is_running = True
        logger.info("Agent Router started")

        while self.is_running:
            try:
                await self._poll_once()
            except Exception as e:
                logger.error(f"Polling cycle error: {e}", exc_info=True)

            await asyncio.sleep(self.polling_interval_ms / 1000.0)

    async def _poll_once(self):
        """Single polling cycle: detect, validate, classify, dispatch."""

        # Step 1: Detect incoming requests
        requests = await self._detect_requests()
        if not requests:
            return  # No requests this cycle

        for request in requests:
            try:
                # Step 2: Validate request
                is_valid, errors = self._validate_request(request)
                if not is_valid:
                    self.audit_trail.log_error(request, errors)
                    await self._notify_invalid_request(request, errors)
                    continue

                # Step 3: Classify request
                request_type, failed_dimensions = self._classify_request(request)

                # Step 4: Select specialist
                specialist_agent = self._select_specialist(request_type, failed_dimensions)

                # Step 5: Dispatch to A2A sprint pool
                sprint_id, task_ids = await self._dispatch_to_pool(
                    request=request,
                    specialist=specialist_agent
                )

                # Step 6: Log to audit trail
                self.audit_trail.log_dispatch(
                    request_id=request['id'],
                    request_type=request_type,
                    specialist=specialist_agent,
                    sprint_id=sprint_id,
                    task_ids=task_ids,
                    timestamp=datetime.utcnow()
                )

                logger.info(f"Dispatched {request['id']} to {specialist_agent}")

            except Exception as e:
                logger.error(f"Error processing request {request.get('id')}: {e}", exc_info=True)
                self.audit_trail.log_error(request, str(e))

    async def _detect_requests(self) -> List[dict]:
        """
        Detect incoming requests from multiple sources:
        - Telegram message queue
        - REST API endpoint
        - Webhook buffer
        - Scheduled job triggers
        - Manual CLI invocation
        """
        requests = []

        # Check Telegram queue
        telegram_requests = await self._check_telegram_queue()
        requests.extend(telegram_requests)

        # Check REST API endpoint
        api_requests = await self._check_api_endpoint()
        requests.extend(api_requests)

        # Check webhook buffer
        webhook_requests = await self._check_webhook_buffer()
        requests.extend(webhook_requests)

        # Check scheduled triggers
        scheduled_requests = await self._check_scheduled_triggers()
        requests.extend(scheduled_requests)

        return requests

    def _validate_request(self, request: dict) -> Tuple[bool, List[str]]:
        """
        Three-part validation: schema, dependencies, idempotency.
        Returns (is_valid, error_list).
        """
        errors = []

        # Part 1: Schema validation
        required_fields = ['id', 'type', 'source', 'timestamp']
        for field in required_fields:
            if field not in request:
                errors.append(f"Missing required field: {field}")

        # Part 2: Type validation
        valid_types = ['data_hub', 'broker_hub', 'strategy_hub', 'optimization', 'infrastructure']
        if request.get('type') not in valid_types:
            errors.append(f"Invalid request type: {request.get('type')}")

        # Part 3: Idempotency check (prevent duplicate processing)
        request_id = request.get('id')
        if self.audit_trail.has_processed(request_id):
            errors.append(f"Request already processed: {request_id}")

        return len(errors) == 0, errors

    def _classify_request(self, request: dict) -> Tuple[str, List[str]]:
        """
        Classify request by type and extract failed dimensions.
        Returns (request_type, [dimensions]).
        """
        request_type = request.get('type')
        failed_dimensions = request.get('failed_dimensions', [])

        # Could add ML-based classification here if needed
        # For now: explicit mapping

        return request_type, failed_dimensions

    def _select_specialist(self, request_type: str, failed_dimensions: List[str]) -> str:
        """
        Select specialist agent using mapping matrix.
        Implement tie-breaking via capability scoring.
        Falls back to ops-health-check if no match.
        """
        # Build candidate list
        candidates = []
        for dimension in failed_dimensions:
            mapping_key = (request_type, dimension)
            specialist = AGENT_MAPPING_MATRIX.get(mapping_key)
            if specialist:
                candidates.append(specialist)

        # Deduplicate
        candidates = list(set(candidates))

        if len(candidates) == 0:
            logger.warning(f"No mapping for {request_type}/{failed_dimensions}")
            return "ops-health-check"  # Fallback

        if len(candidates) == 1:
            return candidates[0]

        # Tie-breaking: score by capacity + recent performance
        scorer = CapabilityScorer()
        scores = {agent: scorer.score(agent) for agent in candidates}
        selected = max(scores, key=scores.get)

        logger.info(f"Selected {selected} (scores: {scores})")
        return selected

    async def _dispatch_to_pool(
        self, request: dict, specialist: str
    ) -> Tuple[str, List[str]]:
        """
        Create A2A sprint with tasks and dispatch to specialist.
        Returns (sprint_id, task_ids).
        """
        # Create sprint
        sprint_name = f"router-request-{request['id']}"
        sprint_result = await a2a_pool_sprint_create(
            name=sprint_name,
            description=f"Route request {request['id']} to {specialist}",
            created_by="agent-router-orchestrator"
        )
        sprint_id = sprint_result['id']

        # Create task(s)
        task_title = f"Process {request['type']}: {request.get('summary', 'N/A')}"
        tasks = [
            {
                "title": task_title,
                "description": json.dumps(request),
                "input": f"Specialist: {specialist}\n\nRequest: {json.dumps(request, indent=2)}",
                "fileScope": ["workflows/", "ledgers/", "docs/"],
                "estimatedComplexity": "medium"
            }
        ]

        task_result = await a2a_pool_add_tasks(sprint_id, tasks)
        task_ids = task_result['task_ids']

        # Activate sprint
        await a2a_pool_sprint_activate(sprint_id)

        return sprint_id, task_ids

    async def _notify_invalid_request(self, request: dict, errors: List[str]):
        """Notify source of validation failure."""
        source = request.get('source', 'unknown')
        request_id = request.get('id')

        message = f"Router validation failed for {request_id}: {'; '.join(errors)}"

        if source == 'telegram':
            await self._notify_telegram(request['chat_id'], message)
        elif source == 'api':
            # API will receive error response via HTTP
            pass
        else:
            logger.warning(f"Cannot notify source {source}")


class AuditTrail:
    """JSON-L format audit trail with full context."""

    def __init__(self, filepath: str = "~/.claude/specs/agent-router/audit.jsonl"):
        self.filepath = filepath
        self._processed_ids = set()  # Cache for quick idempotency checks
        self._load_processed_ids()

    def log_dispatch(self, request_id: str, request_type: str, specialist: str,
                     sprint_id: str, task_ids: List[str], timestamp: datetime):
        """Log successful dispatch."""
        entry = {
            "timestamp": timestamp.isoformat(),
            "event": "dispatch",
            "request_id": request_id,
            "request_type": request_type,
            "specialist": specialist,
            "sprint_id": sprint_id,
            "task_ids": task_ids
        }
        self._write_entry(entry)
        self._processed_ids.add(request_id)

    def log_error(self, request: dict, error: str):
        """Log validation or processing error."""
        entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "event": "error",
            "request_id": request.get('id'),
            "request_type": request.get('type'),
            "error": error,
            "request": request
        }
        self._write_entry(entry)

    def has_processed(self, request_id: str) -> bool:
        """Check idempotency."""
        return request_id in self._processed_ids

    def _write_entry(self, entry: dict):
        """Append entry to JSON-L file."""
        with open(self.filepath, 'a') as f:
            f.write(json.dumps(entry) + '\n')

    def _load_processed_ids(self):
        """Load cache of processed IDs on startup."""
        if not os.path.exists(self.filepath):
            return

        with open(self.filepath, 'r') as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    if entry['event'] == 'dispatch':
                        self._processed_ids.add(entry['request_id'])
                except json.JSONDecodeError:
                    pass
```

---

## Validation Rules

### Three-Part Validation Subsystem

#### Part 1: Schema Validation

**Purpose**: Ensure request has all required fields and correct types.

**Rules**:
- `id` (string, UUID): Unique request identifier for idempotency
- `type` (enum): Must be one of `['data_hub', 'broker_hub', 'strategy_hub', 'optimization', 'infrastructure']`
- `source` (enum): Origin of request — `['telegram', 'api', 'webhook', 'scheduler', 'cli']`
- `timestamp` (ISO-8601): Request creation time
- `failed_dimensions` (list[string]): List of failure reasons for routing logic
- `severity` (enum, optional): `['low', 'medium', 'high', 'critical']` — defaults to `'medium'`

**Schema (JSON Schema format)**:
```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "type": "object",
  "required": ["id", "type", "source", "timestamp"],
  "properties": {
    "id": { "type": "string", "pattern": "^[a-f0-9-]{36}$" },
    "type": { "enum": ["data_hub", "broker_hub", "strategy_hub", "optimization", "infrastructure"] },
    "source": { "enum": ["telegram", "api", "webhook", "scheduler", "cli"] },
    "timestamp": { "type": "string", "format": "date-time" },
    "failed_dimensions": { "type": "array", "items": { "type": "string" } },
    "severity": { "enum": ["low", "medium", "high", "critical"], "default": "medium" },
    "request_body": { "type": "object" }
  }
}
```

#### Part 2: Exit Code Validation

**Purpose**: Ensure request came from a valid source with permission to dispatch.

**Rules**:
- Telegram source: Verify request came from authorized chat/channel (whitelist of chat_ids)
- API source: Verify request has valid API key (check against credentials file)
- Webhook source: Verify request signature (HMAC-SHA256 with shared secret)
- Scheduler source: Verify cron job ID in registry
- CLI source: Verify invoking user is in sudoers list

**Implementation**:
```python
def validate_exit_code(request: dict) -> Tuple[bool, str]:
    """Validate request source authorization."""

    source = request.get('source')

    if source == 'telegram':
        chat_id = request.get('chat_id')
        if chat_id not in TELEGRAM_AUTHORIZED_CHATS:
            return False, f"Unauthorized chat: {chat_id}"

    elif source == 'api':
        api_key = request.get('api_key')
        if not validate_api_key(api_key):
            return False, "Invalid API key"

    elif source == 'webhook':
        signature = request.get('X-Router-Signature')
        body = request.get('body_raw')
        if not validate_webhook_signature(signature, body):
            return False, "Invalid webhook signature"

    elif source == 'scheduler':
        cron_id = request.get('cron_id')
        if cron_id not in SCHEDULER_REGISTRY:
            return False, f"Unknown cron ID: {cron_id}"

    elif source == 'cli':
        # CLI requests from local user — minimal validation
        pass

    return True, ""
```

#### Part 3: Idempotency Validation

**Purpose**: Prevent duplicate processing of the same request.

**Rules**:
- Track processed request IDs in audit trail
- If request with same ID seen before, check status:
  - If COMPLETED: Return cached result
  - If IN_PROGRESS: Skip (wait for completion)
  - If FAILED: Retry (allow reprocessing)

**Implementation**:
```python
def validate_idempotency(request: dict, audit_trail: AuditTrail) -> Tuple[bool, Optional[dict]]:
    """
    Check if request has been processed before.
    Returns (should_process, cached_result).
    """
    request_id = request.get('id')

    previous = audit_trail.get_entry(request_id)
    if not previous:
        return True, None  # First time seeing this request

    if previous['event'] == 'dispatch' and previous['status'] == 'COMPLETED':
        # Return cached result
        return False, previous.get('result')

    if previous['event'] == 'error' and (datetime.utcnow() - previous['timestamp']).seconds > 3600:
        # Retry failed requests after 1 hour
        return True, None

    # In progress or recent failure — skip
    return False, None
```

---

## Error Handling and Escalation Logic

### Error Categories

#### Layer 1 Errors (Orchestration)

| Error | Severity | Action | Escalation |
|-------|----------|--------|-----------|
| Polling cycle exception | High | Log, continue next cycle | Alert if > 3 consecutive failures |
| Request queue overflow | Medium | Reject new requests, notify source | ops-health-check |
| State file corruption | Critical | Halt router, manual intervention | HALT_TRADING file + alert |

#### Layer 2 Errors (Classification)

| Error | Severity | Action | Escalation |
|-------|----------|--------|-----------|
| No mapping for request type | Low | Use fallback (ops-health-check) | Log as unknown pattern |
| All candidates unavailable | High | Queue request, retry in next cycle | ops-health-check as fallback |
| Capability scoring error | Medium | Skip scoring, use primary agent | Log error, continue |

#### Layer 3 Errors (Pool Dispatch)

| Error | Severity | Action | Escalation |
|-------|----------|--------|-----------|
| A2A sprint creation failure | High | Retry with backoff (1s, 2s, 4s, 8s) | ops-health-check |
| Task claim conflict | Medium | Reassign to secondary agent | Fallback to ops-health-check |
| File-scope conflict detected | Low | Queue task, retry next cycle | Monitor for deadlock |

### Escalation Paths

```mermaid
graph TD
    A["Layer 1 Error"] -->|retry failed| B["Backoff 1s"]
    B -->|still fails| C["Backoff 2s"]
    C -->|still fails| D["Backoff 4s"]
    D -->|still fails| E["Alert + Escalate"]
    E -->|critical| F["HALT_TRADING + ops-health-check"]

    G["Layer 2 Error"] -->|no mapping| H["Use fallback: ops-health-check"]

    I["Layer 3 Error"] -->|dispatch fails| J["Retry sprint creation"]
    J -->|succeeds| K["Task submitted"]
    J -->|fails| L["ops-health-check investigates"]
```

### Fallback Strategy

If any layer fails to identify a specialist:

1. **Primary Fallback**: Route to `ops-health-check` (generic handler)
2. **Secondary Fallback**: If ops-health-check unavailable, queue request for manual review
3. **Tertiary Fallback**: If queue full, create alert and halt non-critical operations

---

## Integration with Existing Systems

### A2A Pool Integration

**Sprint Creation**:
- Name: `router-request-{request_id}`
- Description: `Route {type} request for {summary}`
- CreatedBy: `agent-router-orchestrator`

**Task Creation**:
- Title: `Process {type}: {summary}`
- Description: Full request JSON
- Input: Specialist + request context
- FileScope: `["workflows/", "ledgers/", "docs/"]`
- Complexity: `medium` (most requests)

**Example Integration**:
```python
await a2a_pool_sprint_create(
    name="router-request-f367960c",
    description="Route data_hub remediation: tick_quality",
    created_by="agent-router-orchestrator"
)

await a2a_pool_add_tasks(sprint_id, [{
    "title": "Process data_hub: Rebuild indicators",
    "description": json.dumps(request),
    "input": "Specialist: mem-indicator-calculator\n\n...",
    "estimatedComplexity": "medium"
}])

await a2a_pool_sprint_activate(sprint_id)
```

### Mem0 Memory Integration

**Store router findings**:
```python
mem0.add_memory({
    "text": "Agent router classified request as data_hub → selected mem-indicator-calculator",
    "user_id": "algotrendy-v6",
    "agent_id": "agent-router-orchestrator",
    "metadata": {
        "request_id": request_id,
        "type": "data_hub",
        "specialist": "mem-indicator-calculator"
    }
})
```

**Retrieve router context**:
```python
findings = mem0.search_memories({
    "query": "agent router specialist selection patterns",
    "filters": { "agent_id": "agent-router-orchestrator" }
})
```

### RAG Server Integration

**Find similar request patterns**:
```python
rag_query(
    query="routing logic for specialist agent selection based on capabilities",
    top_k=5
)
```

Returns existing implementations (e.g., dispatch_workflow.py) for consistency.

---

## Deployment Architecture

### Local Development

```
~/.claude/mcp-servers/admem-a2a/
├── data/
│   └── algotrendy-v6/
│       ├── sprints/
│       ├── pool-tasks/
│       └── router-state.json
└── AGENT_ROUTER_DESIGN.md

~/.claude/specs/agent-router/
├── audit.jsonl                  # JSON-L audit trail
├── agent-router-orchestrator.py # Running process
└── config.json                  # Polling config
```

### Production Deployment (VPS)

```
/opt/algotrendy/
├── router/
│   ├── agent_router_orchestrator.py
│   ├── config.json
│   └── requirements.txt
├── logs/
│   └── agent-router.log
└── systemd/
    └── agent-router.service
```

### Systemd Service Configuration

```ini
[Unit]
Description=Agent Router Orchestrator
After=network.target

[Service]
Type=simple
User=algotrendy
WorkingDirectory=/opt/algotrendy/router
ExecStart=/usr/bin/python3 agent_router_orchestrator.py
Restart=on-failure
RestartSec=10s
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

---

## Testing Strategy

### Unit Tests (Layer 1)

- `test_polling_cycle_success`: Verify happy path (detect → validate → classify → dispatch)
- `test_schema_validation_required_fields`: Reject missing fields
- `test_schema_validation_invalid_type`: Reject invalid request types
- `test_idempotency_cached_result`: Return cached result for repeated request
- `test_idempotency_retry_failed`: Allow reprocessing after 1 hour

### Unit Tests (Layer 2)

- `test_classify_data_hub_tick_quality`: Route to mem-indicator-calculator
- `test_classify_broker_hub_auth`: Route to ops-tradestation-debugger
- `test_select_specialist_mapping_found`: Return primary specialist
- `test_select_specialist_no_mapping`: Fallback to ops-health-check
- `test_select_specialist_tie_breaking`: Choose based on capacity score

### Integration Tests (Layer 3)

- `test_dispatch_creates_sprint`: Verify sprint creation in A2A
- `test_dispatch_creates_task`: Verify task in pool with correct metadata
- `test_dispatch_activates_sprint`: Sprint transitions to active state
- `test_end_to_end_telegram_to_dispatch`: Full flow from Telegram message to task

### Performance Tests

- `test_polling_latency_p99`: Dispatch completes within 5 seconds (p99)
- `test_concurrent_requests`: Handle 10+ concurrent requests without blocking
- `test_audit_trail_write_performance`: Audit trail writes < 10ms per entry

---

## Maintenance and Monitoring

### Key Metrics

- **Dispatch Latency** (p50, p99): Time from request detection to task creation
- **Success Rate**: % of requests successfully classified and dispatched
- **Specialist Availability**: % uptime of each specialist agent
- **Queue Depth**: Number of pending requests

### Alerting Thresholds

| Metric | Threshold | Action |
|--------|-----------|--------|
| Dispatch Latency p99 | > 10s | Investigate orchestrator performance |
| Success Rate | < 95% | Review classification logic |
| Specialist Availability | < 90% | Alert on-call engineer |
| Queue Depth | > 50 requests | Scale orchestrator or add capacity |

### Log Formats

**Info Logs**:
```
[2026-02-18T23:45:50] INFO: Dispatched f367960c to ops-tradestation-debugger (sprint: spr-123)
```

**Error Logs**:
```
[2026-02-18T23:45:55] ERROR: Polling cycle failed: <exception>. Retry in 5s.
```

---

## Future Enhancements

- **ML-based Classification**: Learn from historical routing patterns to improve specialist selection
- **Dynamic Specialist Scoring**: Consider real-time agent load, recent success rates
- **Multi-Specialist Coordination**: Route complex requests to multiple specialists in parallel
- **Request Prioritization**: VIP requests (severity=critical) bypass queue
- **Webhook Callbacks**: Notify request source of task completion status

---

## References

- **Phase 0 Research**: `phase-0-agent-router-mcp-research` (A2A artifact)
- **KFC Auto-Cascade Protocol**: `.claude/specs/kfc-auto-cascade-protocol/design.md`
- **Agent Dispatch Workflow**: `workflows/agent_dispatch_workflow.py`
- **A2A Pool Documentation**: A2A MCP server (JSON-based state management)
- **Mem0 Integration**: Cross-session memory patterns in agent profiles

---

**Document Status**: Design Phase Complete
**Next Phase**: spec-tasks (pt-XXXXX) will break design into 15-20 implementation tasks
**Acceptance Criteria**: All sections present ✓, Diagrams included ✓, Mapping matrix complete ✓, Pseudocode detailed ✓
