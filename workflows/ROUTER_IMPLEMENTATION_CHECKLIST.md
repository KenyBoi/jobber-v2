# Agent Router Implementation Checklist

**Version**: 1.0
**Date**: 2026-02-18
**Status**: Design Phase Complete
**Task**: pt-f367960c (Phase 1 Design) → pt-XXXXX (Phase 2 Tasks)
**Sprint**: spr-adf2faac

---

## Executive Summary

This checklist breaks the **Agent Router Design** into 10 core deliverables for Phase 2 (spec-tasks) and Phase 3 (spec-impl). Each item specifies:
- **What** needs to be built
- **Where** (file/module location)
- **How** (implementation approach)
- **Tests** (acceptance criteria)

The checklist is organized by dependency order — earlier items unblock later ones.

---

## Implementation Checklist

### Item 1: Router State & Configuration Module

**Deliverable**: `workflows/router_config.py`

**What**:
- Load router config from JSON file + Mem0 overrides
- Define config dataclasses (OrchestratorConfig, SourceConfig, SpecialistConfig, ClassificationMatrix)
- Implement config validation and merge logic

**File/Module**:
```
workflows/
├── router_config.py          # NEW
│   ├── OrchestratorConfig
│   ├── RequestSourceConfig
│   ├── SpecialistAgentConfig
│   ├── ClassificationMatrixConfig
│   ├── RouterConfig (root)
│   └── load_config()
└── config/
    └── router_config.json    # NEW
```

**Implementation Approach**:
- Use Pydantic v2 for config validation
- Define nested dataclasses matching JSON structure
- Implement `load_config(file_path: str, override_from_mem0: bool = True)` function
- Handle file not found gracefully (use defaults)
- Store merged config back to Mem0 for next session

**Example**:
```python
from pydantic import BaseModel, Field

class OrchestratorConfig(BaseModel):
    polling_interval_ms: int = 5000
    max_retry_backoff_ms: int = 8000
    max_queue_depth: int = 100
    audit_trail_path: str

class RouterConfig(BaseModel):
    orchestrator: OrchestratorConfig
    request_sources: dict[str, RequestSourceConfig]
    specialist_agents: dict[str, SpecialistAgentConfig]
    classification_matrix: dict[str, dict[str, str]]

async def load_config(file_path: str) -> RouterConfig:
    # Load from file
    # Override with Mem0 if present
    # Store merged back to Mem0
```

**Tests** (`tests/test_router_config.py`):
- [ ] Load config from JSON file
- [ ] Override config from Mem0 memory
- [ ] Merge file + Mem0 configs correctly
- [ ] Validate required fields present
- [ ] Handle missing file (use defaults)
- [ ] Store merged config to Mem0

**Depends On**: None
**Unblocks**: Items 2-10

---

### Item 2: Audit Trail Logger

**Deliverable**: `workflows/router_audit.py`

**What**:
- JSON-L format audit trail logger
- Append events to file at startup
- Load processed request IDs for idempotency checks
- Query audit trail by event type, outcome, specialist

**File/Module**:
```
workflows/
├── router_audit.py           # NEW
│   ├── AuditEntry (dataclass)
│   ├── AuditTrail
│   │   ├── log_dispatch()
│   │   ├── log_error()
│   │   ├── log_retry()
│   │   ├── has_processed()
│   │   └── query()
│   └── audit_entry_to_json()
└── logs/
    └── agent-router/         # NEW
        └── (audit.jsonl files)
```

**Implementation Approach**:
- Use dataclass for AuditEntry (matches JSON schema from design)
- Implement `_write_entry()` to append JSON-L line
- Implement `_load_processed_ids()` to read on startup
- Implement `query()` to search audit trail (date range, event type, outcome)

**Example**:
```python
from dataclasses import dataclass, field
from datetime import datetime
import json

@dataclass
class AuditEntry:
    timestamp: datetime
    event_type: str  # dispatch, error, validation_failure, retry, escalation
    request_id: str
    request_type: str
    source: str
    severity: str
    specialist_selected: Optional[str] = None
    sprint_id: Optional[str] = None
    task_ids: list[str] = field(default_factory=list)
    processing_time_ms: int = 0
    error_message: Optional[str] = None
    outcome: str = "pending"
    metadata: dict = field(default_factory=dict)

class AuditTrail:
    def __init__(self, filepath: str):
        self.filepath = filepath
        self._processed_ids = set()
        self._load_processed_ids()

    def log_dispatch(self, ...):
        entry = AuditEntry(...)
        self._write_entry(entry)

    def has_processed(self, request_id: str) -> bool:
        return request_id in self._processed_ids

    def query(self, event_type=None, outcome=None, date_from=None) -> list[AuditEntry]:
        # Read JSON-L, filter, return matching entries
```

**Tests** (`tests/test_router_audit.py`):
- [ ] Write dispatch entry to JSON-L
- [ ] Write error entry with full context
- [ ] Load processed IDs on startup
- [ ] Has_processed returns True for previous entries
- [ ] Query by event_type returns correct entries
- [ ] Query by outcome filters correctly
- [ ] Audit trail file format valid JSON-L

**Depends On**: None
**Unblocks**: Items 3-10

---

### Item 3: Request Validator

**Deliverable**: `workflows/router_validator.py`

**What**:
- Three-part validation: schema, exit code, idempotency
- Return (is_valid, errors) tuple
- Handle all request types (data_hub, broker_hub, etc.)

**File/Module**:
```
workflows/
├── router_validator.py       # NEW
│   ├── validate_request()
│   ├── validate_schema()
│   ├── validate_exit_code()
│   ├── validate_idempotency()
│   └── RequestValidationError (exception)
└── (uses router_config.py, router_audit.py)
```

**Implementation Approach**:
- Use JSON Schema for schema validation
- Implement source-specific authorization checks (Telegram whitelist, API key, webhook HMAC, etc.)
- Check audit trail for idempotency
- Return detailed error list

**Example**:
```python
import json
from jsonschema import validate, ValidationError

REQUEST_SCHEMA = {
    "type": "object",
    "required": ["id", "type", "source", "timestamp"],
    "properties": {
        "id": {"type": "string", "pattern": "^[a-f0-9-]{36}$"},
        "type": {"enum": ["data_hub", "broker_hub", ...]}
    }
}

def validate_request(request: dict, audit_trail: AuditTrail, config: RouterConfig) -> tuple[bool, list[str]]:
    errors = []

    # Part 1: Schema
    try:
        validate(instance=request, schema=REQUEST_SCHEMA)
    except ValidationError as e:
        errors.append(f"Schema error: {e.message}")

    # Part 2: Exit code (authorization)
    source = request.get('source')
    if source == 'telegram':
        chat_id = request.get('chat_id')
        if chat_id not in config.request_sources['telegram'].authorized_chat_ids:
            errors.append(f"Unauthorized chat: {chat_id}")

    # Part 3: Idempotency
    request_id = request.get('id')
    if audit_trail.has_processed(request_id):
        errors.append(f"Request already processed: {request_id}")

    return len(errors) == 0, errors
```

**Tests** (`tests/test_router_validator.py`):
- [ ] Valid request passes all checks
- [ ] Missing required field rejected
- [ ] Invalid request type rejected
- [ ] Invalid source rejected
- [ ] Unauthorized Telegram chat rejected
- [ ] Invalid API key rejected
- [ ] Webhook signature validation works
- [ ] Already-processed request rejected
- [ ] Failed request allowed for retry after 1 hour

**Depends On**: Item 1 (config), Item 2 (audit)
**Unblocks**: Items 4-10

---

### Item 4: Request Detector

**Deliverable**: `workflows/router_detector.py`

**What**:
- Poll 5 request sources (Telegram, API, webhook buffer, scheduler, CLI)
- Return list of detected requests each cycle
- Handle source-specific message formats

**File/Module**:
```
workflows/
├── router_detector.py        # NEW
│   ├── RequestDetector
│   │   ├── detect_requests()
│   │   ├── _check_telegram_queue()
│   │   ├── _check_api_endpoint()
│   │   ├── _check_webhook_buffer()
│   │   ├── _check_scheduled_triggers()
│   │   └── _check_cli_input()
│   └── normalize_request()   # Convert source format → canonical Request
└── (uses router_config.py)
```

**Implementation Approach**:
- Use async/await for concurrent source polling
- Normalize each source to canonical request format
- Handle timeouts gracefully (skip source, log warning)
- Support test fixtures for unit testing

**Example**:
```python
import asyncio
from typing import List

class RequestDetector:
    def __init__(self, config: RouterConfig):
        self.config = config
        self.telegram_client = TelegramClient()
        self.api_queue = asyncio.Queue()
        self.webhook_buffer = []
        self.scheduler_registry = SchedulerRegistry()

    async def detect_requests(self) -> List[dict]:
        """Poll all enabled sources concurrently."""
        tasks = []

        if self.config.request_sources['telegram'].enabled:
            tasks.append(self._check_telegram_queue())
        if self.config.request_sources['api'].enabled:
            tasks.append(self._check_api_endpoint())
        # ... other sources

        results = await asyncio.gather(*tasks, return_exceptions=True)
        requests = []
        for result in results:
            if isinstance(result, list):
                requests.extend(result)

        return requests

    async def _check_telegram_queue(self) -> List[dict]:
        """Poll Telegram for new messages."""
        try:
            messages = await self.telegram_client.get_new_messages(timeout=2)
            return [normalize_telegram_message(msg) for msg in messages]
        except asyncio.TimeoutError:
            return []

    async def _check_api_endpoint(self) -> List[dict]:
        """Poll REST API for requests."""
        # Read from async queue or HTTP endpoint
        requests = []
        try:
            while True:
                req = self.api_queue.get_nowait()
                requests.append(req)
        except asyncio.QueueEmpty:
            pass
        return requests
```

**Tests** (`tests/test_router_detector.py`):
- [ ] Detect Telegram message from authorized chat
- [ ] Detect API request with valid key
- [ ] Detect webhook in buffer
- [ ] Detect scheduled trigger
- [ ] Detect CLI invocation
- [ ] Timeout on unavailable source doesn't block others
- [ ] Normalize all sources to canonical format
- [ ] Empty detection cycle returns empty list

**Depends On**: Item 1 (config)
**Unblocks**: Items 5-10

---

### Item 5: Request Classifier

**Deliverable**: `workflows/router_classifier.py`

**What**:
- Classify request by type and failed dimensions
- Query Mem0 for classification rules
- Use RAG to validate against existing patterns
- Return (request_type, failed_dimensions)

**File/Module**:
```
workflows/
├── router_classifier.py      # NEW
│   ├── RequestClassifier
│   │   ├── classify()
│   │   ├── _extract_dimensions()
│   │   ├── _validate_with_rag()
│   │   └── _store_classification()
│   └── ClassificationResult
└── (uses router_config.py, mcp-rag-server, mem0)
```

**Implementation Approach**:
- Extract request_type from request object
- Parse failed_dimensions field
- Query RAG for similar classification patterns
- Store classification decision to Mem0 for learning
- Log to audit trail

**Example**:
```python
from enum import Enum

class RequestType(str, Enum):
    DATA_HUB = "data_hub"
    BROKER_HUB = "broker_hub"
    STRATEGY_HUB = "strategy_hub"
    OPTIMIZATION = "optimization"
    INFRASTRUCTURE = "infrastructure"

class RequestClassifier:
    def __init__(self, config: RouterConfig):
        self.config = config
        self.rag = RAGClient()
        self.mem0 = Mem0Client()

    def classify(self, request: dict) -> tuple[str, list[str]]:
        """Classify request into type and dimensions."""

        request_type = request.get('type')
        failed_dimensions = request.get('failed_dimensions', [])

        # Validate with RAG
        await self._validate_with_rag(request_type, failed_dimensions)

        # Store to Mem0 for learning
        await self._store_classification(request['id'], request_type, failed_dimensions)

        return request_type, failed_dimensions

    async def _validate_with_rag(self, request_type: str, dimensions: list[str]):
        """Query RAG for similar patterns."""
        results = self.rag.query(
            f"classification {request_type} {' '.join(dimensions)}",
            top_k=3
        )
        if not results:
            logger.warning(f"No existing patterns for {request_type}")

    async def _store_classification(self, request_id: str, req_type: str, dims: list[str]):
        """Store to Mem0 for model learning."""
        self.mem0.add_memory({
            "text": f"Classified {request_id}: {req_type} → {', '.join(dims)}",
            "user_id": "algotrendy-v6",
            "agent_id": "agent-router-classifier",
            "metadata": {
                "request_id": request_id,
                "type": req_type,
                "dimensions": dims
            }
        })
```

**Tests** (`tests/test_router_classifier.py`):
- [ ] Classify data_hub request correctly
- [ ] Classify broker_hub request correctly
- [ ] Extract failed dimensions from request
- [ ] RAG validation doesn't crash on no results
- [ ] Store classification to Mem0
- [ ] Unknown request type handled gracefully

**Depends On**: Item 1 (config), RAG/Mem0 MCP
**Unblocks**: Items 6-10

---

### Item 6: Specialist Agent Selector

**Deliverable**: `workflows/router_selector.py`

**What**:
- Select specialist agent using mapping matrix
- Implement tie-breaking via capability scoring
- Check agent availability
- Fall back to ops-health-check if needed

**File/Module**:
```
workflows/
├── router_selector.py        # NEW
│   ├── SpecialistSelector
│   │   ├── select_specialist()
│   │   ├── _lookup_matrix()
│   │   ├── _score_candidates()
│   │   ├── _check_availability()
│   │   └── CapabilityScore (dataclass)
│   └── (uses router_config.py, mem0)
└── (references AGENT_MAPPING_MATRIX from design)
```

**Implementation Approach**:
- Look up mapping matrix by (request_type, failed_dimension)
- Build candidate list
- Score candidates by capacity, availability, recent performance
- Check Mem0 for agent health status
- Fallback to ops-health-check if all candidates unavailable

**Example**:
```python
from dataclasses import dataclass

@dataclass
class CapabilityScore:
    agent: str
    overall_score: float
    skill_match: float      # 0-1
    capacity: float         # 0-1 (free capacity vs max)
    availability: float     # 0-1 (uptime)
    performance: float      # 0-1 (recent success rate)

class SpecialistSelector:
    def __init__(self, config: RouterConfig, mem0: Mem0Client):
        self.config = config
        self.mem0 = mem0

    async def select_specialist(self, request_type: str, failed_dimensions: list[str]) -> str:
        """Select best specialist agent for request."""

        candidates = []
        for dim in failed_dimensions:
            mapping_key = (request_type, dim)
            specialist = self.config.classification_matrix.get(request_type, {}).get(dim)
            if specialist:
                candidates.append(specialist)

        candidates = list(set(candidates))  # Deduplicate

        if not candidates:
            logger.warning(f"No mapping for {request_type}")
            return "ops-health-check"

        if len(candidates) == 1:
            return candidates[0]

        # Tie-breaking: score by availability + capacity
        scores = {}
        for agent in candidates:
            score = await self._score_candidate(agent)
            scores[agent] = score

        selected = max(scores, key=lambda a: scores[a].overall_score)
        logger.info(f"Selected {selected.agent} (score: {selected.overall_score:.2f})")

        return selected.agent

    async def _score_candidate(self, agent: str) -> CapabilityScore:
        """Score agent by capacity, availability, recent performance."""

        # Check Mem0 for recent health metrics
        perf = self.mem0.search_memories({
            "query": f"agent {agent} capacity availability performance",
            "filters": {"metadata.scope": "specialist_performance"}
        })

        # Calculate scores (example)
        capacity_score = 0.8 if perf else 0.5
        availability_score = 0.95 if perf else 0.7
        performance_score = perf[0]['metadata'].get('success_rate', 0.8) if perf else 0.7

        overall = (0.3 * 1.0 +  # skill_match (all candidates matched)
                   0.3 * capacity_score +
                   0.25 * availability_score +
                   0.15 * performance_score)

        return CapabilityScore(
            agent=agent,
            overall_score=overall,
            skill_match=1.0,
            capacity=capacity_score,
            availability=availability_score,
            performance=performance_score
        )
```

**Tests** (`tests/test_router_selector.py`):
- [ ] Select primary specialist when available
- [ ] Tie-break between equal candidates by capacity
- [ ] Fallback to ops-health-check if no mapping
- [ ] Fallback to ops-health-check if all unavailable
- [ ] Score considers agent capacity
- [ ] Score considers agent availability
- [ ] Score considers recent performance

**Depends On**: Item 1 (config), Item 5 (classifier), Mem0
**Unblocks**: Items 7-10

---

### Item 7: A2A Pool Integration

**Deliverable**: `workflows/router_dispatcher.py`

**What**:
- Create A2A sprint for each request
- Store request context in artifact
- Add tasks to sprint with correct metadata
- Activate sprint
- Track sprint/task IDs

**File/Module**:
```
workflows/
├── router_dispatcher.py      # NEW
│   ├── RequestDispatcher
│   │   ├── dispatch_to_pool()
│   │   ├── _create_sprint()
│   │   ├── _store_artifact()
│   │   ├── _add_tasks()
│   │   ├── _activate_sprint()
│   │   └── DispatchResult (dataclass)
│   └── (uses a2a_pool MCP)
└── (references A2A integration from design)
```

**Implementation Approach**:
- Call a2a_pool_sprint_create with request ID as sprint name
- Store full request + specialist + mapping rationale in artifact
- Create task with request context as input
- Set fileScope to ["workflows/", "ledgers/", "docs/"]
- Set priority based on severity
- Activate sprint

**Example**:
```python
from dataclasses import dataclass

@dataclass
class DispatchResult:
    sprint_id: str
    task_ids: list[str]
    artifact_name: str
    dispatch_time_ms: float

class RequestDispatcher:
    def __init__(self, a2a_client):
        self.a2a = a2a_client

    async def dispatch_to_pool(
        self,
        request: dict,
        specialist: str,
        request_type: str,
        failed_dimensions: list[str]
    ) -> DispatchResult:
        """Dispatch request to A2A pool."""

        start_time = time.time()

        # Step 1: Create sprint
        sprint_result = await self.a2a.a2a_pool_sprint_create(
            name=f"router-request-{request['id']}",
            description=f"Route {request_type} request to {specialist}",
            created_by="agent-router-orchestrator"
        )
        sprint_id = sprint_result['id']

        # Step 2: Store request context in artifact
        artifact_name = f"router-request-{request['id']}-context"
        await self.a2a.a2a_artifact_store(
            name=artifact_name,
            from_="agent-router-orchestrator",
            content=json.dumps({
                "request": request,
                "specialist": specialist,
                "request_type": request_type,
                "failed_dimensions": failed_dimensions,
                "created_at": datetime.utcnow().isoformat(),
                "mapping_rationale": f"{request_type} + {failed_dimensions[0]} → {specialist}"
            }, indent=2),
            contentType="application/json"
        )

        # Step 3: Create task
        priority = 5 if request.get('severity') == 'critical' else 10
        tasks = [{
            "title": f"Process {request_type}: {request.get('summary', 'Router Request')}",
            "description": f"Execute remediation for {specialist}",
            "input": f"""Specialist: {specialist}
Request artifact: {artifact_name}

Retrieve artifact and execute remediation.""",
            "fileScope": ["workflows/", "ledgers/", "docs/"],
            "estimatedComplexity": "medium",
            "priority": priority
        }]

        task_result = await self.a2a.a2a_pool_add_tasks(sprint_id, tasks)
        task_ids = task_result['task_ids']

        # Step 4: Activate sprint
        await self.a2a.a2a_pool_sprint_activate(sprint_id)

        dispatch_time = (time.time() - start_time) * 1000
        logger.info(f"Dispatched {request['id']} to {specialist} (sprint: {sprint_id}, {dispatch_time:.1f}ms)")

        return DispatchResult(
            sprint_id=sprint_id,
            task_ids=task_ids,
            artifact_name=artifact_name,
            dispatch_time_ms=dispatch_time
        )
```

**Tests** (`tests/test_router_dispatcher.py`):
- [ ] Create sprint with correct name/description
- [ ] Store artifact with full request context
- [ ] Add task to sprint
- [ ] Task has correct fileScope
- [ ] Priority set based on severity
- [ ] Activate sprint
- [ ] DispatchResult contains sprint_id and task_ids

**Depends On**: Item 1 (config), A2A MCP
**Unblocks**: Items 8-10

---

### Item 8: Polling Orchestrator Main Loop

**Deliverable**: `workflows/agent_router_orchestrator.py`

**What**:
- Main polling loop (5-10s intervals)
- Coordinate Items 2-7 (audit, validator, detector, classifier, selector, dispatcher)
- Handle errors gracefully with backoff
- Update Mem0 with health metrics

**File/Module**:
```
workflows/
├── agent_router_orchestrator.py  # NEW
│   ├── PollingOrchestrator
│   │   ├── run()               # Main loop
│   │   ├── _poll_once()
│   │   ├── _handle_request()
│   │   ├── _retry_failed()
│   │   └── _update_health_metrics()
│   └── main() (entry point)
└── (uses Items 1-7)
```

**Implementation Approach**:
- Implement polling loop with configurable interval
- Catch and log all exceptions
- Implement exponential backoff for transient errors
- Update Mem0 with health metrics every N polls
- Graceful shutdown on SIGTERM

**Example**:
```python
import asyncio
import signal
from datetime import datetime

class PollingOrchestrator:
    def __init__(self, config_path: str):
        self.config = load_config(config_path)
        self.audit_trail = AuditTrail(self.config.orchestrator.audit_trail_path)
        self.detector = RequestDetector(self.config)
        self.validator = RequestValidator()
        self.classifier = RequestClassifier(self.config)
        self.selector = SpecialistSelector(self.config)
        self.dispatcher = RequestDispatcher()
        self.mem0 = Mem0Client()
        self.is_running = True
        self.poll_count = 0
        self.requests_processed = 0
        self.errors = 0

    async def run(self):
        """Main polling loop."""
        logger.info("Agent Router started")

        signal.signal(signal.SIGTERM, lambda s, f: setattr(self, 'is_running', False))

        while self.is_running:
            try:
                await self._poll_once()
                self.poll_count += 1

                if self.poll_count % 12 == 0:  # Every 60s (12 * 5s polls)
                    await self._update_health_metrics()

            except Exception as e:
                logger.error(f"Polling cycle error: {e}", exc_info=True)
                self.errors += 1

            await asyncio.sleep(self.config.orchestrator.polling_interval_ms / 1000.0)

        logger.info("Agent Router stopped")

    async def _poll_once(self):
        """Single polling cycle."""

        # Step 1: Detect requests
        requests = await self.detector.detect_requests()
        if not requests:
            return

        # Step 2-7: Handle each request
        for request in requests:
            try:
                await self._handle_request(request)
            except Exception as e:
                logger.error(f"Error handling request {request.get('id')}: {e}", exc_info=True)
                self.audit_trail.log_error(request, str(e))

    async def _handle_request(self, request: dict):
        """Process single request through validation → classification → dispatch."""

        # Step 2: Validate
        is_valid, errors = self.validator.validate_request(
            request, self.audit_trail, self.config
        )
        if not is_valid:
            await self._notify_invalid(request, errors)
            self.audit_trail.log_error(request, errors)
            return

        # Step 3: Classify
        request_type, failed_dimensions = self.classifier.classify(request)

        # Step 4: Select specialist
        specialist = await self.selector.select_specialist(request_type, failed_dimensions)

        # Step 5: Dispatch
        result = await self.dispatcher.dispatch_to_pool(
            request, specialist, request_type, failed_dimensions
        )

        # Step 6: Log to audit trail
        self.audit_trail.log_dispatch(
            request_id=request['id'],
            request_type=request_type,
            specialist=specialist,
            sprint_id=result.sprint_id,
            task_ids=result.task_ids,
            processing_time_ms=int(result.dispatch_time_ms)
        )

        self.requests_processed += 1

    async def _notify_invalid(self, request: dict, errors: list[str]):
        """Notify source of validation failure."""
        source = request.get('source')
        message = f"Validation failed: {'; '.join(errors)}"

        if source == 'telegram':
            # Send Telegram message
            pass
        elif source == 'api':
            # API caller gets error response
            pass

    async def _update_health_metrics(self):
        """Update Mem0 with health metrics."""
        success_rate = (self.requests_processed / (self.requests_processed + self.errors + 1)) * 100

        self.mem0.add_memory({
            "text": f"Router health: {self.requests_processed} processed, {self.errors} errors, {success_rate:.1f}% success",
            "user_id": "algotrendy-v6",
            "agent_id": "agent-router-orchestrator",
            "metadata": {
                "timestamp": datetime.utcnow().isoformat(),
                "requests_processed": self.requests_processed,
                "errors": self.errors,
                "success_rate_pct": success_rate
            }
        })

async def main():
    """Entry point."""
    parser = argparse.ArgumentParser(description="Agent Router Orchestrator")
    parser.add_argument("--config", default="~/.claude/specs/agent-router/config.json")
    args = parser.parse_args()

    orchestrator = PollingOrchestrator(args.config)
    await orchestrator.run()

if __name__ == "__main__":
    asyncio.run(main())
```

**Tests** (`tests/test_router_orchestrator.py`):
- [ ] Polling loop detects and processes requests
- [ ] Exception in one request doesn't block others
- [ ] Health metrics updated to Mem0
- [ ] Graceful shutdown on SIGTERM
- [ ] Retry loop with backoff
- [ ] Error logging includes full context

**Depends On**: Items 1-7
**Unblocks**: Item 9

---

### Item 9: Systemd Service & Deployment

**Deliverable**: `workflows/systemd/agent-router.service` + deployment guide

**What**:
- Systemd service unit file
- Deployment script for VPS
- Logging configuration
- Health check endpoint

**Files**:
```
workflows/
├── systemd/
│   └── agent-router.service      # NEW
├── deploy/
│   ├── deploy_router.sh          # NEW
│   └── health_check.py           # NEW
└── (deployment guide in docs)
```

**Service Configuration**:
```ini
[Unit]
Description=Agent Router Orchestrator
After=network.target
Wants=agent-router-health-check.timer

[Service]
Type=simple
User=algotrendy
WorkingDirectory=/opt/algotrendy
ExecStart=/usr/bin/python3 -m workflows.agent_router_orchestrator --config /opt/algotrendy/config/router_config.json
Restart=on-failure
RestartSec=10s
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

**Deployment Script**:
```bash
#!/bin/bash
set -e

DEPLOY_PATH="/opt/algotrendy"

# Copy files
cp workflows/agent_router_orchestrator.py $DEPLOY_PATH/
cp workflows/router_*.py $DEPLOY_PATH/
cp config/router_config.json $DEPLOY_PATH/config/
cp workflows/systemd/agent-router.service /etc/systemd/system/

# Enable service
systemctl daemon-reload
systemctl enable agent-router.service

# Start service
systemctl restart agent-router.service

echo "Agent Router deployed"
```

**Tests** (`tests/test_router_deployment.py`):
- [ ] Service file valid syntax
- [ ] Deployment script copies all files
- [ ] Service starts and reaches ready state
- [ ] Service restarts on failure
- [ ] Logs go to journalctl
- [ ] Health check endpoint responds

**Depends On**: Item 8 (orchestrator)
**Unblocks**: Item 10

---

### Item 10: Integration Tests & Performance Benchmarks

**Deliverable**: `tests/test_router_integration.py` + `tests/test_router_performance.py`

**What**:
- End-to-end tests (request → dispatch → specialist claims)
- Performance benchmarks (latency p50/p99, throughput)
- Failure scenario tests (agent unavailable, A2A failure, etc.)

**Integration Tests**:
- [ ] Telegram message → Detection → Classification → Dispatch → Task in pool
- [ ] API request with valid key → Dispatch
- [ ] Invalid request rejected → Error logged → Notified
- [ ] Duplicate request → Idempotency check → Cached result
- [ ] Multi-phase request → Dependencies resolved → Phase 2 unlocks
- [ ] Specialist unavailable → Fallback to ops-health-check
- [ ] A2A sprint creation fails → Backoff → Retry → Success

**Performance Benchmarks**:
- [ ] Single request dispatch latency p50 < 500ms
- [ ] Single request dispatch latency p99 < 2s
- [ ] 10 concurrent requests process without blocking
- [ ] Audit trail write < 10ms per entry
- [ ] Polling cycle completes in < 4s (within 5s interval)

**Example Test**:
```python
@pytest.mark.asyncio
async def test_end_to_end_telegram_to_dispatch():
    """Full flow: Telegram message → dispatch → task in pool."""

    orchestrator = PollingOrchestrator(config_path="tests/fixtures/router_config_test.json")

    # Simulate Telegram message
    message = {
        "id": str(uuid.uuid4()),
        "type": "data_hub",
        "source": "telegram",
        "chat_id": 123456789,  # Authorized
        "timestamp": datetime.utcnow().isoformat(),
        "failed_dimensions": ["tick_quality"],
        "summary": "Check indicators"
    }

    # Inject into detector
    orchestrator.detector.telegram_queue.append(message)

    # Run single poll cycle
    await orchestrator._poll_once()

    # Verify: task created in A2A pool
    sprints = await orchestrator.dispatcher.a2a.a2a_pool_list()
    assert len(sprints) > 0

    # Verify: specialist selected correctly
    assert sprints[0]['specialist'] == 'mem-indicator-calculator'

    # Verify: audit trail logged
    entries = orchestrator.audit_trail.query(event_type='dispatch')
    assert len(entries) > 0
```

**Depends On**: Items 1-9
**Unblocks**: None (final item)

---

## Dependency Graph

```mermaid
graph TD
    Item1["Item 1: Config Module"]
    Item2["Item 2: Audit Trail"]
    Item3["Item 3: Validator"]
    Item4["Item 4: Detector"]
    Item5["Item 5: Classifier"]
    Item6["Item 6: Selector"]
    Item7["Item 7: Dispatcher"]
    Item8["Item 8: Orchestrator"]
    Item9["Item 9: Systemd"]
    Item10["Item 10: Integration Tests"]

    Item1 --> Item3
    Item1 --> Item5
    Item1 --> Item4
    Item1 --> Item6
    Item2 --> Item3
    Item2 --> Item8
    Item3 --> Item8
    Item4 --> Item8
    Item5 --> Item8
    Item5 --> Item6
    Item6 --> Item8
    Item7 --> Item8
    Item8 --> Item9
    Item8 --> Item10
    Item9 --> Item10
```

---

## Testing Strategy

### Unit Tests (60% coverage target)
- Item 1-7: ~8-12 tests each (config, audit, validator, detector, classifier, selector, dispatcher)
- Total: ~70 unit tests

### Integration Tests (20% coverage target)
- Item 8-10: ~5-8 integration tests
- Total: ~20 integration tests

### Performance Tests (10% coverage target)
- Latency benchmarks (p50, p99)
- Throughput under load
- Audit trail write performance

### Coverage Targets
- Items 1-8: ≥ 85% code coverage
- Handlers: ≥ 90% exception path coverage

---

## Acceptance Criteria for Phase 2 (spec-tasks)

When creating implementation tasks from this checklist, ensure:

- [ ] Each item creates 1-3 focused spec-impl tasks
- [ ] All file paths and module names specified
- [ ] All test cases listed (acceptance criteria per item)
- [ ] Dependencies clearly documented
- [ ] Estimated complexity assigned (small/medium/large)
- [ ] Clear owner assignment (spec-impl agent)

**Total Implementation Tasks**: ~25-30 (3 per item, some items spawn more)

---

## Acceptance Criteria for Phase 3 (spec-impl)

When implementing tasks, ensure:

- [ ] All files created at specified paths
- [ ] All required functions/classes implemented
- [ ] All tests passing (unit + integration)
- [ ] Code follows Python style guide (PEP 8, type hints)
- [ ] Docstrings on public functions
- [ ] Error handling follows three-layer model
- [ ] Logging includes sufficient context
- [ ] Audit trail entries written for all major events

---

## References

- **Agent Router Design**: `workflows/AGENT_ROUTER_DESIGN.md` (Item 8 master spec)
- **MCP Router Integration**: `docs/MCP_ROUTER_INTEGRATION.md` (Items 7, 8, 10 integration patterns)
- **Phase 0 Research**: `phase-0-agent-router-mcp-research` (A2A artifact) (all items)
- **KFC Auto-Cascade**: `.claude/specs/kfc-auto-cascade-protocol/design.md` (Item 8 reference)
- **Agent Dispatch Workflow**: `workflows/agent_dispatch_workflow.py` (Items 5, 6 reference)

---

**Document Status**: Design Phase Complete — Ready for Phase 2 (spec-tasks) to create implementation tasks
**Next Step**: Phase 2 agent will read this checklist and create 25-30 spec-impl tasks with dependencies
**Acceptance**: All 10 items have clear deliverables, file paths, implementation approach, and tests ✓
