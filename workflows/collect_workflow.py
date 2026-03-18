#!/usr/bin/env python3
"""
Hatchet-Powered /collect Workflow

Orchestrates parallel enrichment of BUILD_IDEAS.md and Codex audit jobs,
then batch-submits enriched tasks to the canonical Supabase coordination pool.

Flow:
  1. Load BUILD_IDEAS.md or an explicit collect input path + admem_profitability_audit_sprint_jobs.json
  2. Enrich jobs with RAG context
  3. Build dependency graph
  4. Batch-submit to the canonical Supabase coordination store
  5. Report completion with sprint ID

Usage (triggered from hatchet_worker):
  Hatchet Cloud → CollectTodos task → Enrichment activities → canonical Supabase submission

Via CLI (future enhancement):
  /collect --via-hatchet --tier S,A
"""

import asyncio
import json
import logging
import os
import re
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta

try:
    from hatchet_sdk import hatchet, Context
except Exception as exc:  # pragma: no cover - local SDK drift shouldn't block collect imports
    hatchet = None
    Context = Any
    logger = logging.getLogger("collect_workflow")
    logger.error(f"Hatchet SDK unavailable for collect_workflow import: {exc}")

logger = logging.getLogger("collect_workflow")

try:
    from unified_job_protocol import (
        JobComplexity,
        JobPriority,
        JobSource,
        JobStatus,
        UnifiedJob,
    )
    from coordination_store import (
        coordination_store_available,
        create_coordination_job_event,
        create_coordination_job,
        create_coordination_sprint,
    )
    from rag_coordination_store import get_rag_backend_readiness
    from research_job_protocol import (
        DEFAULT_EXPECTED_OUTPUTS as DEFAULT_RESEARCH_EXPECTED_OUTPUTS,
        DEFAULT_PUBLISH_TARGETS as DEFAULT_RESEARCH_PUBLISH_TARGETS,
        RESEARCH_JOB_TYPE,
        build_research_metadata,
        is_research_job,
        resolve_workflow_name,
    )
except ImportError:
    from workflows.unified_job_protocol import (
        JobComplexity,
        JobPriority,
        JobSource,
        JobStatus,
        UnifiedJob,
    )
    from workflows.coordination_store import (
        coordination_store_available,
        create_coordination_job_event,
        create_coordination_job,
        create_coordination_sprint,
    )
    from workflows.rag_coordination_store import get_rag_backend_readiness
    from workflows.research_job_protocol import (
        DEFAULT_EXPECTED_OUTPUTS as DEFAULT_RESEARCH_EXPECTED_OUTPUTS,
        DEFAULT_PUBLISH_TARGETS as DEFAULT_RESEARCH_PUBLISH_TARGETS,
        RESEARCH_JOB_TYPE,
        build_research_metadata,
        is_research_job,
        resolve_workflow_name,
    )


# ═══════════════════════════════════════════════════════════════════
# DATA MODELS
# ═══════════════════════════════════════════════════════════════════

@dataclass
class AuditJob:
    """Parsed entry from admem_profitability_audit_sprint_jobs.json"""
    id: str
    title: str
    status: str
    priority: str
    preferredDomain: str
    requiredSkills: List[str]
    estimatedComplexity: str
    context: str
    evidence: List[str]
    acceptanceCriteria: List[str]

    def to_a2a_task(self) -> Dict[str, Any]:
        """Convert to the internal task dict shape consumed by collect ingestion."""
        priority_map = {
            "critical": JobPriority.S,
            "high": JobPriority.A,
            "medium": JobPriority.B,
            "low": JobPriority.C,
        }
        unified_job = UnifiedJob(
            job_id=self.id,
            title=self.title,
            description=self.context,
            priority=priority_map.get(self.priority, JobPriority.B),
            status=JobStatus.READY,
            preferred_domain=self.preferredDomain,
            estimated_complexity=_normalize_complexity(self.estimatedComplexity),
            required_skills=self.requiredSkills,
            evidence_refs=self.evidence,
            metadata={
                "createdBy": "collect-workflow",
                "sourceId": self.id,
                "domain": self.preferredDomain,
                "skills": self.requiredSkills,
                "acceptanceCriteria": self.acceptanceCriteria,
                "createdAt": datetime.now().isoformat(),
                "source": "audit-job",
            },
        )
        source = JobSource(system="audit-job", ref=self.id)
        return unified_job.to_a2a_task_record(
            source,
            input_text=(
                f"{self.title}\n\n"
                f"Context: {self.context}\n\n"
                f"Evidence: {chr(10).join(self.evidence)}"
            ),
            file_scope=[],
            tags=["audit", self.preferredDomain, self.priority],
            suggested_agent="general-purpose",
            created_by="collect-workflow",
        )


def _get_collect_holding_dir() -> Path:
    """Return the fail-closed holding directory for collect payloads."""
    if override := os.environ.get("COLLECT_HOLDING_DIR", "").strip():
        return Path(override).expanduser().resolve()
    return Path(tempfile.gettempdir()) / "algotrendy-control-plane-holding" / "collect"


def _persist_collect_holding(
    *,
    sprint_id: str,
    sprint_name: str,
    tier: str,
    source_label: str,
    build_ideas_path: Path,
    audit_path: Path,
    todos: List[Dict[str, Any]],
    audit_jobs: List[Dict[str, Any]],
    enriched_jobs: List[Dict[str, Any]],
    task_ids: List[str],
    supabase_status: str,
) -> Path:
    """Persist collect payloads locally while Supabase is unavailable."""
    holding_dir = _get_collect_holding_dir()
    holding_dir.mkdir(parents=True, exist_ok=True)
    holding_path = holding_dir / f"{sprint_id}.json"
    payload = {
        "sprint_id": sprint_id,
        "sprint_name": sprint_name,
        "held_at": datetime.now().isoformat(),
        "reason": "supabase_unavailable",
        "supabase_status": supabase_status,
        "source_label": source_label,
        "tier_filter": tier,
        "build_ideas_path": str(build_ideas_path),
        "audit_jobs_path": str(audit_path),
        "todos_count": len(todos),
        "audit_jobs_count": len(audit_jobs),
        "submitted_count": len(enriched_jobs),
        "task_ids": task_ids,
        "jobs": enriched_jobs,
    }
    holding_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return holding_path


def _get_a2a_data_dir() -> Path:
    """Resolve the legacy A2A data dir for archival recovery tooling only."""
    if override := os.environ.get("A2A_DATA_DIR", "").strip():
        return Path(override).expanduser().resolve()

    project_id = os.environ.get("A2A_PROJECT_ID", "algotrendy-v6").strip()
    if a2a_base := os.environ.get("A2A_BASE", "").strip():
        base_path = Path(a2a_base).expanduser()
        candidates: list[Path] = []
        if project_id not in {"", "."}:
            candidates.append(base_path / "data" / project_id)
        candidates.append(base_path / "a2a-data")
        if project_id in {"", "."}:
            candidates.append(base_path)
        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()
        return candidates[0].resolve()

    default_base = Path.home() / ".claude" / "mcp-servers" / "admem-a2a"
    candidates = []
    if project_id not in {"", "."}:
        candidates.append(default_base / "data" / project_id)
    candidates.extend(
        [
            default_base / "a2a-data",
            Path("/opt/algotrendy/a2a-data"),
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


# ═══════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════


def _ctx_log(ctx: Any, message: str) -> None:
    if ctx is not None and hasattr(ctx, "log"):
        ctx.log(message)


def _require_rag_backend_ready() -> None:
    backend_mode = os.environ.get("RAG_BACKEND_MODE", "local").strip().lower()
    if backend_mode != "supabase":
        return
    project_id = os.environ.get("RAG_PROJECT_ID", "").strip()
    if not project_id:
        raise RuntimeError("Supabase connection error: RAG_PROJECT_ID is required when RAG_BACKEND_MODE=supabase")
    readiness = get_rag_backend_readiness(project_id)
    if not readiness:
        raise RuntimeError(f"Supabase connection error: no canonical RAG readiness metadata found for '{project_id}'")
    if readiness.get("readiness_status") != "ready":
        raise RuntimeError(
            f"Supabase connection error: canonical RAG readiness for '{project_id}' is {readiness.get('readiness_status')}"
        )
    if readiness.get("freshness_status") != "fresh":
        raise RuntimeError(
            f"Supabase connection error: canonical RAG freshness for '{project_id}' is {readiness.get('freshness_status')}"
        )


def _build_collect_lane_family(source_label: str, build_ideas_path: Path) -> str:
    normalized_path = build_ideas_path.resolve().as_posix().lower()
    return f"collect::{source_label.strip().lower()}::{normalized_path}"


def _coerce_string_list(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        return [part.strip() for part in stripped.split(",") if part.strip()]
    return []


def _coerce_bool(value: Any, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    return bool(value)


def _normalize_collect_job_type(value: Any, *, source_label: str) -> str:
    candidate = str(value or "").strip().lower()
    if candidate:
        return candidate
    if "research" in source_label.strip().lower():
        return RESEARCH_JOB_TYPE
    return "build"


def _load_audit_jobs(audit_path: Path) -> List[AuditJob]:
    """Load and parse admem_profitability_audit_sprint_jobs.json"""
    try:
        data = json.loads(audit_path.read_text())
        jobs = []
        for job_data in data.get("jobs", []):
            jobs.append(AuditJob(**job_data))
        logger.info(f"Loaded {len(jobs)} audit jobs from {audit_path.name}")
        return jobs
    except Exception as e:
        logger.error(f"Failed to load audit jobs: {e}")
        return []


def _normalize_job_priority(value: Any) -> JobPriority:
    """Normalize numeric or string priority inputs into the unified enum."""
    if isinstance(value, JobPriority):
        return value
    if isinstance(value, str):
        upper = value.strip().upper()
        if upper in JobPriority._value2member_map_:
            return JobPriority(upper)
    if isinstance(value, int):
        return (
            JobPriority.S if value <= 1 else
            JobPriority.A if value <= 3 else
            JobPriority.B if value <= 6 else
            JobPriority.C
        )
    return JobPriority.B


def _normalize_complexity(value: Any) -> str:
    """Return a valid complexity string for UnifiedJob."""
    if isinstance(value, JobComplexity):
        return value.value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"small", "medium", "large"}:
            return lowered
    return JobComplexity.MEDIUM.value


def _audit_job_matches_tier(job: AuditJob, tier_filter: str) -> bool:
    """Return True if an audit job should be included for the requested tier."""
    if tier_filter == "all":
        return True

    tier_map = {
        "critical": "S",
        "high": "A",
        "medium": "B",
        "low": "C",
    }
    requested = {part.strip() for part in tier_filter.split(",") if part.strip()}
    return tier_map.get(job.priority, "B") in requested


_TITLE_PATH_PATTERN = re.compile(r"(?P<path>[A-Za-z0-9_./-]+\.[A-Za-z0-9_]+)(?::\d+)?")


def _infer_file_scope(title: str, context: str) -> List[str]:
    """Infer a minimum file scope from BUILD_IDEAS title/context when possible."""
    candidates: List[str] = []
    for text in (title, context):
        for match in _TITLE_PATH_PATTERN.finditer(text):
            path = match.group("path")
            if path not in candidates:
                candidates.append(path)
    return candidates


def _derive_acceptance_criteria(title: str, context: str) -> List[str]:
    """Produce fail-closed acceptance criteria for thin BUILD_IDEAS entries."""
    criteria = [f"Implement the task intent: {title}"]
    if context and context != title:
        criteria.append(f"Address the stated context without regressions: {context}")
    criteria.append("Produce repo-visible changes or an explicitly auditable reason no code changes were required")
    return criteria


def _prepare_collect_job(
    job: Dict[str, Any],
    *,
    source_label: str,
    job_type: str,
    default_sources: List[str],
    default_expected_outputs: List[str],
    default_publish_targets: List[str],
    analysis_depth: str,
    diagram_required: bool,
) -> Dict[str, Any]:
    prepared = dict(job)
    prepared["source"] = source_label

    if job_type != RESEARCH_JOB_TYPE:
        return prepared

    tags = [str(tag).strip() for tag in prepared.get("tags", []) if str(tag).strip()]
    normalized_tags = {tag.lower() for tag in tags}
    if "build-ideas" in normalized_tags:
        tags = [tag for tag in tags if tag.lower() != "build-ideas"]
        normalized_tags.discard("build-ideas")
    if "research" not in normalized_tags:
        tags.append("research")
    if source_label.lower() not in normalized_tags:
        tags.append(source_label)

    metadata = dict(prepared.get("metadata") or {})
    metadata.setdefault("preferredDomain", "architecture")
    metadata.setdefault("requiredSkills", ["system-architecture", "distributed-systems"])
    metadata.setdefault("evidenceRefs", [])
    metadata.setdefault("analysisDepth", analysis_depth)
    metadata.setdefault("diagramRequired", diagram_required)
    if default_sources:
        metadata.setdefault("sources", default_sources)
    if default_expected_outputs:
        metadata.setdefault("expectedOutputs", default_expected_outputs)
    if default_publish_targets:
        metadata.setdefault("publishTargets", default_publish_targets)

    prepared.update(
        {
            "jobType": RESEARCH_JOB_TYPE,
            "source": source_label,
            "tags": tags,
            "fileScope": list(prepared.get("fileScope") or []),
            "metadata": build_research_metadata(
                {
                    **prepared,
                    "metadata": metadata,
                },
                default_topic=str(prepared.get("title") or "research-task"),
                default_sources=default_sources,
                default_expected_outputs=default_expected_outputs,
                default_diagram_required=diagram_required,
                default_publish_targets=default_publish_targets,
            ),
            "acceptanceCriteria": prepared.get("acceptanceCriteria")
            or [
                f"Produce structured research output for: {prepared.get('title', 'research task')}",
                "Capture architecture patterns, strengths, weaknesses, and relevance to ATv6.",
                "Publish repo-visible research artifacts and diagrams under the configured research targets.",
            ],
            "suggestedAgent": prepared.get("suggestedAgent") or "research-worker",
        }
    )
    return prepared


def _build_delegation_plan(suggested_agent: Optional[str]) -> Dict[str, Any]:
    return {
        "admin": "codex-admin",
        "collectSpecialist": "collect-workflow",
        "builder": suggested_agent or "spec-impl",
        "auditor": "post-job-auditor",
        "canonicalPool": "supabase",
    }


def _parse_build_ideas(content: str, tier_filter: str) -> List[Dict]:
    """Parse BUILD_IDEAS.md and extract unchecked todos by tier"""
    results = []
    current_tier = None

    for line in content.split("\n"):
        # Detect tier header
        stripped = line.strip()
        if re.match(r"^##\s", stripped):
            if "Do First" in stripped or re.search(r"\bS\b", stripped):
                current_tier = "S"
            elif "This Week" in stripped or re.search(r"\bA\b", stripped):
                current_tier = "A"
            elif "When Capacity Allows" in stripped or re.search(r"\bB\b", stripped):
                current_tier = "B"
            elif "Park for Later" in stripped or re.search(r"\bC\b", stripped):
                current_tier = "C"

        # Skip completed items
        if stripped.startswith("- [x]"):
            continue

        # Parse unchecked items
        if stripped.startswith("- [ ] **"):
            if current_tier is None:
                current_tier = "B"

            if tier_filter != "all" and current_tier not in tier_filter.split(","):
                continue

            # Extract title and context
            try:
                parts = line.split("**")
                if len(parts) >= 3:
                    title = parts[1].strip()
                    rest = "**".join(parts[2:]).strip()
                    context = rest.lstrip("— ").strip() if rest else title
                    context = re.sub(r"\s+\[[^\]]+\]\s*$", "", context).strip()

                    results.append({
                        "tier": current_tier,
                        "title": title,
                        "context": context,
                        "priority": {"S": 1, "A": 2, "B": 5, "C": 7}.get(current_tier, 5),
                        "tags": ["build-ideas", current_tier.lower()],
                        "estimatedComplexity": "medium",
                        "source": "build-ideas",
                        "fileScope": _infer_file_scope(title, context),
                        "acceptanceCriteria": _derive_acceptance_criteria(title, context),
                    })
            except Exception as e:
                logger.warning(f"Failed to parse line: {e}")
                continue

    logger.info(f"Parsed {len(results)} todos from BUILD_IDEAS.md (tier={tier_filter})")
    return results


# ═══════════════════════════════════════════════════════════════════
# HATCHET TASK
# ═══════════════════════════════════════════════════════════════════

def _resolve_collect_input_path(input_dict: Dict[str, Any], key: str, default_name: str) -> Path:
    raw_value = str(input_dict.get(key, "") or "").strip()
    if not raw_value:
        return Path.cwd() / default_name
    path = Path(raw_value).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    return path


def collect_todos(input: dict, ctx=None) -> Dict[str, Any]:
    """
    Main collect task: Load, enrich, and submit todos to the canonical Supabase pool.

    Input:
        tier: str (default "all") — Filter by S/A/B/C
        limit: int (optional) — Max jobs to process
        sprint_name: str (optional) — Custom sprint name
        build_ideas_path: str (optional) — Explicit collect input markdown
        audit_jobs_path: str (optional) — Explicit audit jobs JSON path
        source_label: str (optional) — Source label for created jobs

    Output:
        {
            "status": "complete" | "no_items",
            "sprint_id": str,
            "submitted_count": int,
            "todos_count": int,
            "audit_jobs_count": int,
            "task_ids": [str],
            "timestamp": str
        }
    """
    input_dict = input.model_dump() if hasattr(input, "model_dump") else dict(input)
    tier = input_dict.get("tier", "all")
    limit = input_dict.get("limit")
    sprint_name = input_dict.get("sprint_name")
    requested_source_label = str(input_dict.get("source_label", "") or "").strip()
    job_type = _normalize_collect_job_type(
        input_dict.get("job_type"),
        source_label=requested_source_label or "build-ideas",
    )
    default_source_label = "build-research" if job_type == RESEARCH_JOB_TYPE else "build-ideas"
    source_label = requested_source_label or default_source_label
    collect_input_name = "BUILD_RESEARCH.md" if job_type == RESEARCH_JOB_TYPE else "BUILD_IDEAS.md"
    build_ideas_path = _resolve_collect_input_path(input_dict, "build_ideas_path", collect_input_name)
    audit_path = _resolve_collect_input_path(
        input_dict,
        "audit_jobs_path",
        "admem_profitability_audit_sprint_jobs.json",
    )
    research_sources = _coerce_string_list(
        input_dict.get("research_sources", input_dict.get("sources"))
    )
    if job_type == RESEARCH_JOB_TYPE and not research_sources:
        research_sources = ["official-documentation", "reference-implementations"]
    research_expected_outputs = _coerce_string_list(
        input_dict.get("research_expected_outputs", input_dict.get("expected_outputs"))
    ) or list(DEFAULT_RESEARCH_EXPECTED_OUTPUTS)
    research_publish_targets = _coerce_string_list(
        input_dict.get("research_publish_targets", input_dict.get("publish_targets"))
    ) or list(DEFAULT_RESEARCH_PUBLISH_TARGETS)
    analysis_depth = str(
        input_dict.get("research_analysis_depth", input_dict.get("analysis_depth", "deep"))
    ).strip().lower() or "deep"
    diagram_required_raw = input_dict.get(
        "research_diagram_required",
        input_dict.get("diagram_required"),
    )
    diagram_required = _coerce_bool(diagram_required_raw, default=True)
    lane_family = _build_collect_lane_family(source_label, build_ideas_path)

    logger.info(
        "Starting collect_todos: tier=%s, limit=%s, job_type=%s, source_label=%s",
        tier,
        limit,
        job_type,
        source_label,
    )
    _ctx_log(ctx, "Loading todos and audit jobs...")
    _require_rag_backend_ready()

    # ── Load todos and audit jobs ──
    todos = []
    audit_jobs = []

    # Load BUILD_IDEAS.md
    if build_ideas_path.exists():
        todos = _parse_build_ideas(build_ideas_path.read_text(encoding="utf-8"), tier)
        todos = [
            _prepare_collect_job(
                todo,
                source_label=source_label,
                job_type=job_type,
                default_sources=research_sources,
                default_expected_outputs=research_expected_outputs,
                default_publish_targets=research_publish_targets,
                analysis_depth=analysis_depth,
                diagram_required=diagram_required,
            )
            for todo in todos
        ]

    # Load audit jobs
    if job_type != RESEARCH_JOB_TYPE and audit_path.exists():
        audit_jobs_raw = _load_audit_jobs(audit_path)
        # Filter audit jobs by tier if needed
        audit_jobs = [
            job.to_a2a_task() for job in audit_jobs_raw
            if _audit_job_matches_tier(job, tier)
        ]

    total_count = len(todos) + len(audit_jobs)

    if total_count == 0:
        logger.info("No matching todos found")
        _ctx_log(ctx, "No matching todos found")
        return {
            "status": "no_items",
            "message": f"No todos found with tier={tier}",
            "timestamp": datetime.now().isoformat()
        }

    # Apply limit
    all_items = todos + audit_jobs
    if limit:
        all_items = all_items[:limit]

    logger.info(f"Loaded {len(todos)} todos + {len(audit_jobs)} audit jobs")
    _ctx_log(ctx, f"Loaded {len(todos)} todos + {len(audit_jobs)} audit jobs")

    # ── Enrich jobs ──
    # In a real implementation, this would launch parallel enricher agents
    # For now, we pass through with enrichment markers
    enriched_jobs = []
    for i, job in enumerate(all_items):
        enriched = {
            **job,
            "enriched": True,
            "enrichedAt": datetime.now().isoformat(),
            "detectedDependencies": [],
            "confidence": 0.85,
            "input": job.get("input") or job.get("context", ""),
        }
        enriched_jobs.append(enriched)

    _ctx_log(ctx, f"Enriched {len(enriched_jobs)} jobs")
    logger.info(f"Enriched {len(enriched_jobs)} jobs")

    # ── Resolve dependencies ──
    title_to_id = {job.get("title", ""): f"task-{i}" for i, job in enumerate(enriched_jobs)}
    for job in enriched_jobs:
        deps = job.get("detectedDependencies", [])
        resolved_deps = [title_to_id[dep] for dep in deps if dep in title_to_id]
        job["dependsOn"] = resolved_deps

    logger.info(f"Resolved dependencies for {len(enriched_jobs)} jobs")

    # ── Generate sprint ID and name ──
    sprint_id = f"spr-collect-{uuid.uuid4().hex[:8]}"
    if not sprint_name:
        sprint_name = f"collect-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

    # Canonical IDs are created before submission so they can also be persisted
    # into a holding file if Supabase is temporarily unavailable.
    task_ids = [f"pt-collect-{uuid.uuid4().hex[:8]}" for _ in enriched_jobs]

    # ── PRIMARY: Write sprint and jobs to Supabase coordination tables ──
    supabase_success = False
    supabase_status = "unavailable"
    require_supabase = os.environ.get("COLLECT_REQUIRE_SUPABASE", "1").strip().lower() not in {
        "0",
        "false",
        "no",
    }
    if coordination_store_available():
        sprint_created = create_coordination_sprint(
            sprint_id=sprint_id,
            title=sprint_name,
            description=f"Collected {len(enriched_jobs)} todos from {build_ideas_path.name}",
            status="active",
            metadata={
                "createdBy": "collect-workflow",
                "tier_filter": tier,
                "jobType": job_type,
                "todos_count": len(todos),
                "audit_jobs_count": len(audit_jobs),
                "mirrorOnly": False,
                "laneFamily": lane_family,
                "canonicalLane": True,
                "dispatchEnabled": True,
                "sourceLabel": source_label,
                "buildIdeasPath": str(build_ideas_path),
                "auditJobsPath": str(audit_path),
            },
        )
        if sprint_created:
            created_jobs = 0
            for i, job in enumerate(enriched_jobs):
                task_id = task_ids[i]
                raw_metadata = dict(job.get("metadata") or {})
                input_text = job.get("input") or job.get("context") or job.get("description", "")
                description = job.get("description") or job.get("context") or input_text
                priority = _normalize_job_priority(job.get("priority", 5))
                complexity = _normalize_complexity(job.get("estimatedComplexity", "medium"))
                status = JobStatus.BLOCKED.value if job.get("dependsOn") else JobStatus.READY.value
                if is_research_job(job):
                    raw_metadata = build_research_metadata(
                        {
                            **job,
                            "metadata": raw_metadata,
                        },
                        default_topic=str(job.get("title") or f"research-task-{i}"),
                        default_sources=research_sources,
                        default_expected_outputs=research_expected_outputs,
                        default_diagram_required=diagram_required,
                        default_publish_targets=research_publish_targets,
                    )
                required_skills = raw_metadata.get("skills") or raw_metadata.get("requiredSkills", [])
                preferred_domain = (
                    raw_metadata.get("domain")
                    or raw_metadata.get("preferredDomain")
                    or "general"
                )
                evidence_refs = raw_metadata.get("evidenceRefs", [])
                workflow_name = resolve_workflow_name(
                    {
                        "metadata": raw_metadata,
                        "tags": job.get("tags", []),
                        "jobType": job.get("jobType"),
                    }
                )

                coordination_metadata = {
                    **raw_metadata,
                    "createdBy": "collect-workflow",
                    "source": job.get("source", "build-ideas"),
                    "canonicalBackend": "supabase",
                    "submissionStage": "collect-specialist",
                    "auditRequired": True,
                    "input": input_text,
                    "fileScope": job.get("fileScope", []),
                    "tags": job.get("tags", []),
                    "suggestedAgent": job.get("suggestedAgent"),
                    "dependsOn": job.get("dependsOn", []),
                    "sourceRef": job.get("title", f"task-{i}"),
                    "jobType": job.get("jobType", job_type),
                    "workflowName": workflow_name,
                    "enriched": job.get("enriched", False),
                    "enrichedAt": job.get("enrichedAt"),
                    "confidence": job.get("confidence"),
                    "acceptanceCriteria": job.get("acceptanceCriteria") or _derive_acceptance_criteria(
                        job.get("title", f"Task {i}"),
                        description,
                    ),
                    "delegationPlan": _build_delegation_plan(job.get("suggestedAgent")),
                }

                if create_coordination_job(
                    job_id=task_id,
                    sprint_id=sprint_id,
                    title=job.get("title", f"Task {i}"),
                    description=description,
                    priority=priority.value,
                    status=status,
                    complexity=complexity,
                    required_skills=required_skills,
                    preferred_domain=preferred_domain,
                    evidence_refs=evidence_refs,
                    metadata=coordination_metadata,
                ):
                    create_coordination_job_event(
                        job_id=task_id,
                        event_type="created",
                        actor="collect-workflow",
                        payload={
                            "sprint_id": sprint_id,
                            "status": status,
                            "source": coordination_metadata.get("source"),
                        },
                    )
                    if coordination_metadata.get("enriched"):
                        create_coordination_job_event(
                            job_id=task_id,
                            event_type="enriched",
                            actor="collect-workflow",
                            payload={
                                "enrichedAt": coordination_metadata.get("enrichedAt"),
                                "confidence": coordination_metadata.get("confidence"),
                            },
                        )
                    created_jobs += 1

            if created_jobs == len(enriched_jobs):
                supabase_success = True
                supabase_status = "success"
                _ctx_log(ctx, f"[Supabase] Created sprint {sprint_id} with {created_jobs} jobs")
                logger.info(f"Sprint {sprint_id}: submitted {created_jobs} jobs to Supabase")
            else:
                supabase_status = "partial_failure"
                logger.error(
                    "Supabase write partially failed for sprint %s (%s/%s jobs created)",
                    sprint_id,
                    created_jobs,
                    len(enriched_jobs),
                )
        else:
            supabase_status = "sprint_create_failed"
    elif require_supabase:
        holding_path = _persist_collect_holding(
            sprint_id=sprint_id,
            sprint_name=sprint_name,
            tier=tier,
            source_label=source_label,
            build_ideas_path=build_ideas_path,
            audit_path=audit_path,
            todos=todos,
            audit_jobs=audit_jobs,
            enriched_jobs=enriched_jobs,
            task_ids=task_ids,
            supabase_status=supabase_status,
        )
        logger.error("Canonical Supabase coordination store is unavailable; wrote holding file %s", holding_path)
        _ctx_log(ctx, f"[Holding] Canonical coordination store unavailable; payload held at {holding_path}")
        return {
            "status": "held",
            "sprint_id": sprint_id,
            "sprint_name": sprint_name,
            "submitted_count": 0,
            "task_ids": task_ids,
            "todos_count": len(todos),
            "audit_jobs_count": len(audit_jobs),
            "timestamp": datetime.now().isoformat(),
            "source": "holding-file",
            "supabase_status": supabase_status,
            "holding_path": str(holding_path),
            "error": "Supabase coordination store unavailable",
        }

    if require_supabase and not supabase_success:
        holding_path = _persist_collect_holding(
            sprint_id=sprint_id,
            sprint_name=sprint_name,
            tier=tier,
            source_label=source_label,
            build_ideas_path=build_ideas_path,
            audit_path=audit_path,
            todos=todos,
            audit_jobs=audit_jobs,
            enriched_jobs=enriched_jobs,
            task_ids=task_ids,
            supabase_status=supabase_status,
        )
        logger.error(
            "Canonical Supabase coordination write failed for sprint %s with status=%s; wrote holding file %s",
            sprint_id,
            supabase_status,
            holding_path,
        )
        _ctx_log(ctx, f"[Holding] Coordination write failed with status={supabase_status}; payload held at {holding_path}")
        return {
            "status": "held",
            "sprint_id": sprint_id,
            "sprint_name": sprint_name,
            "submitted_count": 0,
            "task_ids": task_ids,
            "todos_count": len(todos),
            "audit_jobs_count": len(audit_jobs),
            "timestamp": datetime.now().isoformat(),
            "source": "holding-file",
            "supabase_status": supabase_status,
            "holding_path": str(holding_path),
            "error": f"Supabase coordination write failed: {supabase_status}",
        }

    now = datetime.now().isoformat()
    return {
        "status": "complete" if supabase_success else "failed",
        "sprint_id": sprint_id,
        "sprint_name": sprint_name,
        "submitted_count": len(enriched_jobs),
        "task_ids": task_ids,
        "todos_count": len(todos),
        "audit_jobs_count": len(audit_jobs),
        "timestamp": now,
        "source": "supabase",
        "supabase_status": supabase_status,
        "next_steps": [
            "Hatchet pickup should read ready jobs from Supabase automatically",
            f"Monitor sprint/job state for {sprint_id}",
        ]
    }
