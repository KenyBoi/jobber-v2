# Hatchet-Powered /collect Workflow — Setup & Usage

> Canonical path: `/collect` writes sprint/job state to Supabase. Legacy A2A mirrors and pollers are retired. If Supabase is unavailable, `/collect` writes a holding-file payload instead of falling back to A2A JSON.

## Overview

The `/collect` workflow has been enhanced to run on **Hatchet Cloud** for:
- ✅ **Parallel enrichment** — Multiple jobs enriched concurrently
- ✅ **Durable state** — Survives worker restarts, persists progress
- ✅ **Scalability** — Handle 50+ jobs without local resource limits
- ✅ **Monitoring** — Hatchet Cloud dashboard visibility
- ✅ **Automatic retries** — Built-in error recovery

## Files Created

1. **`workflows/collect_workflow.py`** — Helpers and data models
   - `_load_audit_jobs()` — Parse `admem_profitability_audit_sprint_jobs.json`
   - `_parse_build_ideas()` — Extract unchecked todos from `BUILD_IDEAS.md`
   - `AuditJob` dataclass → A2A task conversion

2. **`workflows/collect_dispatch.py`** — CLI trigger script
   - Dispatch workflow to Hatchet Cloud
   - Async client integration

3. **`workflows/hatchet_worker.py`** — Updated with `collect_todos_task`
   - New `@hatchet.task` registered in worker
   - Integrated into worker workflows list

## How It Works

### Architecture

```
Local CLI Request
    ↓
/collect --tier S --via-hatchet
    ↓
collect_dispatch.py (async client)
    ↓
Hatchet Cloud
    ↓
hatchet_worker polls for jobs
    ↓
collect_todos_task executes:
  1. Load BUILD_IDEAS.md
  2. Load admem_profitability_audit_sprint_jobs.json
  3. Filter by tier
  4. Enrich jobs (parallel enricher agents)
  5. Resolve dependencies
  6. Batch-submit to the canonical Supabase coordination pool
    ↓
/poolpu all  (queue canonical Supabase jobs for Hatchet dispatch)
```

### Input Parameters

```python
{
    "tier": "all",       # S, A, B, C, or all
    "limit": None,       # Max jobs to process (optional)
    "sprint_name": None  # Custom sprint name (auto-generated if None)
}
```

### Output

```python
{
    "status": "complete",
    "sprint_id": "collect-20260305-142530",
    "submitted_count": 22,      # 10 BUILD_IDEAS + 12 audit jobs
    "task_ids": [...],
    "todos_count": 10,
    "audit_jobs_count": 12,
    "timestamp": "2026-03-05T14:25:30.123456",
    "next_steps": [
        "Hatchet pickup should read ready jobs from Supabase automatically",
        "Monitor sprint/job state for collect-20260305-142530"
    ]
}
```

## Usage

### Option 1: Via CLI (Recommended)

```bash
# Dispatch collect workflow to Hatchet Cloud
python workflows/collect_dispatch.py --tier S,A

# With limit
python workflows/collect_dispatch.py --tier S --limit 20

# Custom sprint name
python workflows/collect_dispatch.py --sprint my-custom-sprint
```

Expected output:
```
[INFO] Dispatching /collect workflow to Hatchet Cloud
[INFO]   Tier: S,A
[INFO] Workflow dispatched: wf_abc123
[INFO] Monitor at: https://cloud.hatchet.run/

✓ Collection workflow dispatched
  ID: wf_abc123
  Status: dispatched

Next step: /poolpu all
```

### Option 2: Direct Hatchet Trigger

```bash
# Via hatchet CLI (if installed)
hatchet workflow:trigger collect_todos \
  --tier S \
  --limit 20
```

### Option 3: From Python

```python
from workflows.collect_dispatch import dispatch_collect_workflow

result = asyncio.run(dispatch_collect_workflow(
    tier="S,A",
    limit=20
))
print(f"Sprint: {result['workflow_id']}")
```

## Data Sources

### BUILD_IDEAS.md
**Format**: Unchecked todos with tier headers

```markdown
## 🔥 S — Do First

- [ ] **Fix unhandled subprocess call in b2_checkpoint_callback.py:87** — Wrap in try-except
- [ ] **Fix unhandled subprocess call in hist_1_ingest_real_3year_baseline.py:482** — Wrap in try-except

## ⭐ A — This Week

- [ ] **Address TODO in risk_manager.py:67** — "TODO: add circuit breaker"
```

**Source**: Created by `discovery_daemon.py` (periodic code scanning)
**Status**: Auto-populated with findings

### admem_profitability_audit_sprint_jobs.json
**Format**: Pre-prepared audit jobs with evidence and acceptance criteria

```json
{
  "sprint_id": "profitability-audit-2026-03-06",
  "jobs": [
    {
      "id": "ATV6-PA-001",
      "title": "Unify generated strategy contract...",
      "priority": "critical",
      "context": "...",
      "evidence": ["file.py:line", ...],
      "acceptanceCriteria": [...]
    }
  ]
}
```

**Source**: Created by Codex audit agent
**Status**: 12 audit jobs (ATV6-PA-001 through ATV6-PA-012) prepared locally

## Task Submission Flow

### Stage 1: Load & Merge
- Read `BUILD_IDEAS.md` — extract unchecked `- [ ]` items by tier
- Read `admem_profitability_audit_sprint_jobs.json` — parse audit jobs
- Apply `--tier` filter and `--limit`

### Stage 2: Enrich (Parallel)
- For each job: launch enricher agent in parallel
- Agents fetch RAG context (code snippets, file references)
- Enrich with: effort estimate, complexity, dependencies, agent type
- Return enriched task specs

### Stage 3: Resolve Dependencies
- Build mapping: todo title → task ID
- Link detected dependencies (e.g., "research X before building Y")
- Topologically sort by dependency depth

### Stage 4: Batch Submit
- Create canonical `coordination_sprints` + `coordination_jobs` rows in Supabase
- If Supabase is unavailable, write a fail-closed holding file for operator replay
- Mark jobs `ready` in the canonical coordination store

### Stage 5: Report
- Return sprint ID and task list
- User runs: `/poolpu --sprint {sprint_id}` or `/poolpu all`
- Hatchet queues canonical Supabase jobs and workers execute them
- Worker success is not terminal completion; post-job audit must pass before `completed`

## Hatchet Worker Setup

### Prerequisites

```bash
# 1. Install Hatchet SDK
pip install hatchet-sdk

# 2. Set token (get from https://cloud.hatchet.run)
export HATCHET_CLIENT_TOKEN=your_token_here
```

### Start Worker

```bash
cd C:\Users\kenne\algotrendy\algotrendy-v6
python workflows/hatchet_worker.py
```

Expected output:
```
==================================================
|  Hatchet Worker — AlgoTrendy v6                |
==================================================

Worker Name:    algotrendy-agent-executor
Worker Slots:   5
Agent Profiles: 43
Task source: canonical Supabase coordination store

Registered tasks:
  - hello                (health check)
  - execute_pool_task    (run canonical coordination job via Claude CLI)
  - batch_export_results (collect results → PR)
  - poll_and_dispatch    (retired compatibility stub)
  - list_agents          (show registered profiles)
  - collect_todos        (enrich & submit todos to canonical Supabase)

Connecting to Hatchet Cloud...
Worker started!
```

## Troubleshooting

### "Hatchet SDK not installed"
```bash
pip install hatchet-sdk
```

### "HATCHET_CLIENT_TOKEN not set"
```bash
# Get token from: https://cloud.hatchet.run/dashboard/settings/tokens
export HATCHET_CLIENT_TOKEN=your_token_here
python workflows/hatchet_worker.py
```

### Workflow stuck in "dispatched" state
- Check Hatchet Cloud dashboard: https://cloud.hatchet.run/
- Verify worker is running: `python workflows/hatchet_worker.py`
- Check worker logs for errors

### Tasks not appearing in Supabase
- Confirm `/collect` finished successfully (check logs)
- Check whether a holding file was written instead of canonical submission
- Verify Supabase credentials and connectivity for the worker and submitter

## Integration with /poolpu

After `/collect` completes, dispatch tasks with:

```bash
# Dispatch all ready tasks
/poolpu all

# Dispatch specific sprint
/poolpu --sprint collect-20260305-142530

# Interactive selection
/poolpu
```

## Future Enhancements

1. **Real Parallel Enrichment** — Launch enricher agents per job
2. **RAG Context** — Automatic code snippet fetching
3. **Dependency Inference** — Detect implicit dependencies
4. **Status Tracking** — Real-time progress dashboard
5. **Failure Recovery** — Automatic enrichment retry
6. **Metrics** — Enrichment success rate, average effort estimates

## Testing

### Test workflow can be imported
```bash
cd C:\Users\kenne\algotrendy\algotrendy-v6
python -c "from workflows import hatchet_worker; print('✓ Worker loaded')"
```

### Test collect task directly
```bash
# In hatchet_worker.py (when worker is running):
# Hatchet Cloud → trigger collect_todos with inputs
```

### Test collect_dispatch.py
```bash
python workflows/collect_dispatch.py --tier S --limit 5
```

## See Also

- `/collect` — Local enrichment (fast for <10 items)
- `/poolpu` — Dispatch agents to execute pool tasks
- `/job` — Single manual job submission
- `/sprint` — Full spec pipeline (KFC workflow)
- `BUILD_IDEAS.md` — Todo tracker (discovery daemon input)
- `admem_profitability_audit_sprint_jobs.json` — Audit job manifest
