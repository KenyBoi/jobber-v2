# Jobber v2 - Independent Repository

> **Jobber v2** is the next-generation orchestration system for AlgoTrendy-v6, designed to replace the current poolbridge with a four-lane architecture (Planning, Prep, Execution, Retirement) using Supabase + Temporal + NATS JetStream.

## Repository Context

This repository contains the **jobber-v2-full-02** implementation extracted from the algotrendy-v6 worktree. It is now an independent project that integrates with AlgoTrendy-v6 via Supabase coordination pool.

### Architecture Overview

**Four-Lane Orchestration Model:**
- **Planning Lane**: Research packets, design packets → validated design artifacts
- **Prep Lane**: Strategy builders, fixture builders → validated execution artifacts
- **Execution Lane**: Builder jobs, repair jobs with strict size caps
- **Retirement Lane**: Completed/failed jobs → archived with full audit trail

**Tech Stack:**
- **Canonical State**: Supabase `coordination_jobs` table (primary source of truth)
- **Orchestration**: Temporal workflows (async job lifecycle management)
- **Job Delivery**: NATS JetStream (pull-based, durable, fault-tolerant)
- **Dashboard**: Qt6 UI integration in algotrendy-v6 (displays Jobber pool status)

### Implementation Status

- **Slice 2 (Lifecycle & Retirement Semantics)**: ✅ COMPLETE
- **Slice 3 & 4 (Temporal integration, NATS delivery)**: Status TBD — check with team lead
- **Current Pool Bridge**: VPS has active `poolbridge_*.py` (4,479 LOC) as transitional layer
- **Local Stubs**: algotrendy-v6/workflows/poolbridge_*.py are retired and fail-closed

## Key Concepts

### Job Classes

Four primary job types enforced by `pool_validator.py`:

1. **build_full_slice** — Builder job (e.g., strategy builder, data aggregator)
   - Max size: 5 contracts/symbol, 10 hour deadline
   - Requires validated design artifact in `design_artifact_id`

2. **repair_full_slice** — Repair job (e.g., position reconciliation, trade recovery)
   - Max size: 3 contracts/symbol, 2 hour deadline
   - Requires failed job ID in `failed_job_id`

3. **research_packet** — Exploratory job (e.g., market scan, indicator backtest)
   - No size cap, 24 hour deadline
   - Produces research artifact for design phase

4. **design_packet** — Design job (e.g., strategy design, indicator optimization)
   - No size cap, 8 hour deadline
   - Produces design artifact for execution phase

### Lifecycle States

```
draft
  ↓
validated        # pool_validator passes strict admission
  ↓
preparing        # Agent preparing workspace, downloading dependencies
  ↓
ready           # Agent claims job, about to execute
  ↓
running         # Agent executing (heartbeat every 30s)
  ↓
completed       # Success: agent reports result
failed          # Failure: agent reports error or timeout
  ↓
retired         # Removed from active pool, archived with audit log
```

**Removed state**: `manual_review` — v2 eliminates ambiguous terminal states. All jobs must reach either `completed` or `failed`.

### Pool Validator

`pool_validator.py` enforces strict admission rules:

```python
validate_job_class(job)      # Check job type in [build_full_slice, repair_full_slice, research_packet, design_packet]
validate_required_fields(job)  # Check symbol, side, contracts, etc.
validate_size_caps(job)        # Size caps per job type
validate_deadlines(job)        # Deadline vs. job type
validate_references(job)       # design_artifact_id, failed_job_id exist
```

Any violation → job stays `draft`, logged with reason.

## Integration with AlgoTrendy-v6

### Supabase Connection

The `coordination_jobs` table in Supabase is the canonical pool. Both Jobber v2 and algotrendy-v6 read/write this table:

- **Supabase URL**: `https://mvqbnqyffihrlspgrgvq.supabase.co`
- **Table**: `coordination_jobs`
- **Sync Interval**: 30s (poolbridge poller on VPS)
- **Columns**: sprint_id, task_id, job_class, status, symbol, side, contracts, design_artifact_id, failed_job_id, created_at, updated_at, retry_count, agent_id, result_json

### Qt6 Dashboard Integration

The Qt6 atv6-desktop application displays Jobber pool status via a new `PoolDashboard` widget. This reads from Supabase in real-time.

### Local A2A Pool (Compatibility Only)

The local `~/.claude/mcp-servers/admem-a2a/` JSON files are **archived**. A2A has been migrated to Supabase as of 2026-03-06.

Do NOT use local A2A pool files for new work. All new pool jobs go directly to Supabase.

## Development Workflow

### Running Tests

```bash
# Install dependencies
pip install -r requirements.txt

# Run all tests
pytest -v

# Run specific test suite
pytest tests/test_pool_validator.py -v
pytest tests/test_pool_orchestrator.py -v
pytest tests/stress/ -v  # Stress tests (long-running)
```

### Adding New Workflows

1. Create `workflows/my_workflow.py` inheriting from Temporal `@workflow` or `@activity`
2. Add corresponding test in `tests/test_my_workflow.py`
3. Register in `workflows/pool_orchestrator.py` dispatch table
4. Update docstring with lifecycle states and expected artifacts

### Configuration

Copy `.env.example` to `.env` and configure:

```bash
SUPABASE_URL=https://mvqbnqyffihrlspgrgvq.supabase.co
SUPABASE_KEY=<your-key>
TEMPORAL_HOST=localhost
TEMPORAL_PORT=7233
NATS_URL=nats://localhost:4222
```

For VPS production deployment, see `algotrendy-v6/DEPLOYMENT_CHECKLIST.md`.

## Key Files

### Core Orchestration
- `workflows/pool_orchestrator.py` — Main daemon (polling, claiming, dispatching)
- `workflows/pool_validator.py` — Job admission validation
- `workflows/pool_task_manager.py` — State machine and lifecycle

### Workflows
- `workflows/a2a_sprint_workflow.py` — Sprint lifecycle (create, activate, list)
- `workflows/hardened_pipeline.py` — 6-stage pipeline (plan → dispatch → execute → review)
- `workflows/hatchet_worker.py` — Hatchet integration (remote execution)
- `workflows/ml_training_workflow.py` — ML model training coordination

### Utilities
- `workflows/pipeline_config.py` — Fail-safe configuration defaults
- `workflows/pipeline_types.py` — Pydantic data models
- `workflows/coordination_store.py` — Supabase CRUD operations

## Rules & Conventions

### Hard Rules

1. **NO synthetic data** — All training data must come from real VPS trades
2. **Fail-closed by default** — Gates deny on any exception; never allow on error
3. **Supabase is canonical** — Local JSON is compatibility-only; all truth lives in Supabase
4. **Heartbeats every 30s** — Agents must report status or be assumed dead
5. **No manual_review state** — All jobs reach completed/failed within deadline

### Naming Conventions

- Job IDs: `job-{uuid4}` (Supabase auto-generates)
- Sprint IDs: `spr-{prefix}-{random-6-char}` (e.g., `spr-smoke-abc123`)
- Artifact IDs: `art-{uuid4}` (design, research, model artifacts)
- Agent IDs: `agent-{name}-{run-id}` (e.g., `agent-spec-impl-run123`)

## How This Repo Connects to AlgoTrendy-v6

This repository is **imported as a git submodule** in algotrendy-v6:

```bash
# In algotrendy-v6 root
git submodule add https://github.com/your-org/jobber-v2 workflows/jobber-v2
```

### Import Pattern (from algotrendy-v6 code)

```python
# From algotrendy-v6/run_futures_strategies.py or agent code:
from workflows.jobber_v2.pool_orchestrator import PoolOrchestrator
from workflows.jobber_v2.pool_validator import JobValidator

# Submit a job to Supabase pool
validator = JobValidator()
validator.validate_job(job_dict)  # Raises if invalid

orchestrator = PoolOrchestrator()
orchestrator.submit_job(job_dict)  # Writes to Supabase
```

### Dashboard Integration (Qt6)

The Qt6 atv6-desktop reads pool status via REST:

```cpp
// src/ui/pages/pool_dashboard_page.cpp
#include "workflows/jobber_v2/coordination_store.h"  // Or via REST

auto jobs = coordination_store.list_jobs({"status": "ready"});
// Display in tree widget
```

## Next Steps

1. ✅ Extract jobber-v2-full-02 to independent repo
2. ✅ Create project metadata (CLAUDE.md, requirements.txt, .gitignore)
3. 🔄 Set up as git submodule in algotrendy-v6
4. 🔄 Implement Slice 3 (Temporal workflows)
5. 🔄 Implement Slice 4 (NATS JetStream integration)
6. 🔄 Deploy to VPS (replace poolbridge with full v2)
7. 🔄 Integration tests (Supabase ↔ Temporal ↔ NATS)

## Architecture Documentation

See `C:\Users\kenne\algotrendy\algotrendy-v6\docs\specs\jobber-v2-optimal-throughput\` for:
- `JOBBER_V2_OPTIMAL_THROUGHPUT_ARCHITECTURE_2026-03-16.md` — Full architectural vision
- Problem statement, slices 1-4, acceptance criteria
- Tech stack rationale (Supabase vs. Temporal vs. NATS)
