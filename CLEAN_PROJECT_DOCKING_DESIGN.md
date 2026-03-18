# Clean Project Docking Design for Jobber v2

## Overview

Projects dock to Jobber through a **clean, minimal contract** that ensures:
- ✅ No project metadata bleeds into Jobber core
- ✅ No Jobber state contaminates projects
- ✅ Safe, isolated disconnection without side effects
- ✅ Multiple projects can coexist without interference

## Agnostic (Core) Job Fields

These fields form the **Jobber protocol contract**. They are project-agnostic and managed entirely by Jobber:

### Identity & Tracking
```
job_id: str                          # UUID, Jobber-assigned, immutable
sprint_id: str | None                # Which sprint batch this job belongs to
status: JobStatus                    # Canonical lifecycle state
```

### Core Metadata
```
title: str                           # Job title (immutable, concise)
description: str                     # Job description (can be long)
priority: JobPriority               # S, A, B, C (execution ordering)
estimated_complexity: str            # small, medium, large (effort estimate)
```

### Execution Model
```
required_skills: list[str]           # Agent capabilities needed
preferred_domain: str | None         # Preferred agent specialization
owner: str | None                    # Current assignee (nullable)
dependencies: list[str]              # Job IDs this depends on
```

### Artifact Chain (Clean Output)
```
artifacts: list[JobArtifact]         # [
    # {
    #   kind: str,       # "design", "model", "dataset", "report"
    #   uri: str,        # S3/GCS/local path, resolvable by consumer
    #   label: str | None  # Human-friendly name
    # }
# ]
```

### Audit Trail
```
evidence_refs: list[str]             # Links to external evidence (e.g., PR, commit)
retirement: JobRetirementRecord | None  # Terminal state record (typed)
```

**Total**: 12 core fields, all Jobber-managed, project-agnostic.

## Project-Specific (Isolated) Fields

### metadata: dict[str, Any]

**Purpose**: Project-specific extensions, **kept completely isolated**.

**Design rules**:
1. Projects can write arbitrary keys into this dict
2. Jobber ignores the contents (never reads, only stores)
3. On disconnection, metadata is archived with job
4. Jobber core logic never depends on metadata contents
5. No metadata is passed to other projects

**Example: AlgoTrendy metadata**

```python
job = UnifiedJob(
    job_id="job-abc123",
    title="Build strategy: NQ long 1min",
    status=JobStatus.READY,
    metadata={
        # AlgoTrendy-specific — completely isolated
        "symbol": "NQ",
        "timeframe": "1min",
        "strategy_class": "TrendFollower",
        "backtest_params": {
            "initial_capital": 10000,
            "commission_per_contract": 1.24,
        },
    }
)
```

**Jobber guarantee**: Metadata is **write-once, read-never** by Jobber.

## Clean Input/Output Contract

### Input: Submitting a Job

Core fields validated, project metadata accepted as-is (no validation).

### Output: Receiving Results

```python
# Artifacts are project-agnostic URIs
for artifact in job_record["artifacts"]:
    model = load_from_uri(artifact["uri"])  # S3, GCS, file://
    # Process artifact
```

**Guarantees**:
- Artifacts are external URIs (Jobber doesn't host)
- Jobber doesn't parse artifact contents
- Project metadata returned unchanged

## Disconnection Guarantees

When a project disconnects:

1. **No State Contamination**: All AlgoTrendy jobs remain archived, other projects unaffected
2. **Metadata Intact**: Job records preserved with metadata as-is
3. **Artifacts Durable**: Stored externally, survive disconnection
4. **Clean Removal**: Delete archived jobs, Jobber continues serving other projects

## Field Reference Summary

| Field | Agnostic? | Managed By | Project Visible? |
|-------|-----------|-----------|-----------------|
| job_id | ✅ Yes | Jobber | ✅ Both |
| title | ✅ Yes | Project | ✅ Both |
| status | ✅ Yes | Jobber | ✅ Both |
| priority | ✅ Yes | Project | ✅ Both |
| metadata | ❌ No | Project | ✅ Project only |
| artifacts | ✅ Yes | Jobber | ✅ Both (URIs only) |
| owner | ✅ Yes | Jobber | ✅ Both |
| dependencies | ✅ Yes | Project | ✅ Both |

## Multi-Project Example

### Project A (AlgoTrendy)
```json
{
  "metadata": {
    "symbol": "NQ",
    "strategy_class": "TrendFollower"
  }
}
```

### Project B (Research Lab)
```json
{
  "metadata": {
    "experiment_id": "exp-llm-001",
    "model": "gpt-4"
  }
}
```

**Zero overlap, zero bleed.** Jobber stores both job records side-by-side, completely isolated.

## Implementation Checklist

- [ ] Job protocol: UnifiedJob with clear core vs. project-specific split
- [ ] Metadata isolation: No Jobber core logic reads metadata
- [ ] Artifact URIs: External storage (S3, GCS), Jobber doesn't host
- [ ] Disconnection test: Verify project can disconnect without side effects
- [ ] Multi-project test: Two projects submit jobs simultaneously, no bleed
- [ ] Documentation: Integration guide for new projects

---

**Design Principle**: Jobber is a **dumb orchestrator**. It manages state machines, artifacts, and dependencies, but **never interprets project data**.
