# Jobber v2 — Four-Lane Orchestration System

**Jobber v2** is the next-generation job orchestration system for [AlgoTrendy-v6](https://github.com/your-org/algotrendy-v6), designed to eliminate failure patterns in research/design/build pipeline coordination. It replaces the current poolbridge with a structured four-lane architecture: Planning → Prep → Execution → Retirement.

## Quick Start

### Installation

```bash
# Clone this repo
git clone https://github.com/your-org/jobber-v2.git
cd jobber-v2

# Create virtual environment
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install dependencies
pip install -r requirements.txt

# Copy environment template
cp .env.example .env
# Edit .env with your Supabase, Temporal, NATS credentials
```

### Run Tests

```bash
# Run full test suite
pytest -v

# Run with coverage
pytest --cov=workflows tests/

# Run specific test file
pytest tests/test_pool_validator.py -v

# Run stress tests (long-running)
pytest tests/stress/ -v -m stress
```

## Architecture

### Four Lanes

| Lane | Purpose | Input | Output | SLA |
|------|---------|-------|--------|-----|
| **Planning** | Research & design | Exploratory question | Design artifact | 24h |
| **Prep** | Strategy/fixture building | Design artifact | Execution artifact | 10h |
| **Execution** | Live job execution | Execution artifact | Trade ledger, metrics | 10h |
| **Retirement** | Archive & audit | Completed/failed job | Audit log | 1h |

### Job Classes

- `build_full_slice` — Builder jobs (5 contract cap)
- `repair_full_slice` — Repair jobs (3 contract cap)
- `research_packet` — Research (no cap, 24h deadline)
- `design_packet` — Design (no cap, 8h deadline)

### Lifecycle

```
draft → validated → preparing → ready → running → [completed|failed] → retired
```

**Key**: No `manual_review` state. All jobs reach terminal state within deadline.

## Key Files

### Core
- `workflows/pool_orchestrator.py` — Main daemon
- `workflows/pool_validator.py` — Job admission validation
- `workflows/coordination_store.py` — Supabase CRUD

### Workflows
- `workflows/a2a_sprint_workflow.py` — Sprint management
- `workflows/hardened_pipeline.py` — 6-stage pipeline
- `workflows/ml_training_workflow.py` — ML coordination
- `workflows/hatchet_worker.py` — Remote execution

## Integration with AlgoTrendy-v6

### Canonical State

All job state is in **Supabase** `coordination_jobs` table (primary source of truth).

### VPS Deployment

Runs as systemd service on VPS (`bybit-demo-sg`):

```bash
systemctl start jobber-v2
systemctl status jobber-v2
```

## Configuration

Copy `.env.example` to `.env`:

```env
SUPABASE_URL=https://mvqbnqyffihrlspgrgvq.supabase.co
SUPABASE_KEY=your-api-key
TEMPORAL_HOST=localhost
TEMPORAL_PORT=7233
NATS_URL=nats://localhost:4222
```

## Testing

```bash
pytest -v
pytest --cov=workflows tests/
pytest tests/stress/ -v  # Long-running stress tests
```

## Implementation Status

- ✅ **Slice 1-2**: Core architecture + lifecycle (complete)
- 🔄 **Slice 3**: Temporal workflows (in progress)
- 🔄 **Slice 4**: NATS integration (planned)

## Documentation

See `CLAUDE.md` for detailed project rules and `algotrendy-v6/docs/specs/jobber-v2-optimal-throughput/` for architectural vision.

---

**Repository**: jobber-v2 (independent)  
**Integration**: Git submodule in algotrendy-v6  
**Last Updated**: 2026-03-18
