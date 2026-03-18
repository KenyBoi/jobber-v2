"""
Hardened Pipeline -- Stage 3: Agent Matching & Claiming

Temporal activity that polls for ready tasks in the sprint pool,
scores available agents using the compatibility scorer, and auto-claims
the best match for each task.

Integration points:
- A2A pool: pool-manager.ts (listClaimable, claim)
- Matcher: src/matcher/compatibility-scorer.ts (7-component v2)
- Escalation: src/matcher/escalation-handler.ts (threshold tiers)

The matcher activity reads pool task JSON files and agent profiles
to perform scoring. It writes claim results back to pool task files.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from temporalio import activity

from .pipeline_config import HardenedPipelineConfig, get_default_config
from .pipeline_types import ClaimReceipt, SprintManifest

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════
# AGENT PROFILE DISCOVERY
# ════════════════════════════════════════════════════════════

# Known agent profiles with their capabilities
# This is the Python-side mirror of what the TypeScript matcher daemon uses
AGENT_REGISTRY: dict[str, dict[str, Any]] = {
    "spec-impl": {
        "skills": ["python", "typescript", "implementation", "coding", "testing"],
        "tools": ["Read", "Write", "Edit", "Bash", "Grep", "Glob"],
        "tier": "BUILDER",
        "domain": "implementation",
        "max_capacity": 3,
    },
    "spec-test": {
        "skills": ["python", "typescript", "testing", "pytest", "jest"],
        "tools": ["Read", "Write", "Edit", "Bash", "Grep", "Glob"],
        "tier": "BUILDER",
        "domain": "testing",
        "max_capacity": 3,
    },
    "spec-judge": {
        "skills": ["code-review", "quality", "grading", "evaluation"],
        "tools": ["Read", "Grep", "Glob"],
        "tier": "REVIEWER",
        "domain": "review",
        "max_capacity": 5,
    },
    "ops-cicd-architect": {
        "skills": ["cicd", "github-actions", "devops", "packaging", "python"],
        "tools": ["Read", "Write", "Edit", "Bash", "Grep", "Glob"],
        "tier": "BUILDER",
        "domain": "devops",
        "max_capacity": 3,
    },
    "ops-cicd-security": {
        "skills": ["security", "secrets", "authentication", "cicd"],
        "tools": ["Read", "Write", "Edit", "Bash", "Grep", "Glob"],
        "tier": "BUILDER",
        "domain": "security",
        "max_capacity": 2,
    },
    "ops-cicd-optimizer": {
        "skills": ["performance", "caching", "optimization", "cicd"],
        "tools": ["Read", "Write", "Edit", "Bash", "Grep", "Glob"],
        "tier": "BUILDER",
        "domain": "devops",
        "max_capacity": 2,
    },
    "ops-cicd-monitor": {
        "skills": ["monitoring", "metrics", "alerting", "cicd"],
        "tools": ["Read", "Write", "Edit", "Bash", "Grep", "Glob"],
        "tier": "ANALYST",
        "domain": "devops",
        "max_capacity": 3,
    },
    "ops-health-check": {
        "skills": ["health-check", "diagnostics", "monitoring", "python"],
        "tools": ["Read", "Bash", "Grep", "Glob"],
        "tier": "ANALYST",
        "domain": "operations",
        "max_capacity": 2,
    },
}

# Tier hierarchy for alignment scoring
TIER_ORDER = ["REVIEWER", "ANALYST", "BUILDER", "ARCHITECT"]


# ════════════════════════════════════════════════════════════
# MATCHING ACTIVITY
# ════════════════════════════════════════════════════════════


@activity.defn
async def match_and_claim_tasks(
    manifest_dict: dict[str, Any],
    config_dict: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Match ready tasks to agents and auto-claim.

    Returns list of serialized ClaimReceipts for successfully claimed tasks.
    """
    config = _config_from_dict(config_dict)
    a2a_data = Path(config.a2a_data_dir)
    pool_tasks_dir = a2a_data / "pool-tasks"

    sprint_id = manifest_dict["sprint_id"]
    pool_task_ids = manifest_dict.get("pool_task_ids", [])

    claims: list[ClaimReceipt] = []

    # Find ready tasks in this sprint
    ready_tasks = _find_ready_tasks(pool_tasks_dir, pool_task_ids)
    if not ready_tasks:
        logger.info(f"No ready tasks in sprint {sprint_id}")
        return []

    # Get current agent workload
    agent_workload = _get_agent_workload(pool_tasks_dir)

    for task_data in ready_tasks:
        task_id = task_data["id"]
        task_title = task_data.get("title", "")

        # Score all agents for this task
        scores = _score_agents_for_task(task_data, agent_workload, config)

        if not scores:
            logger.warning(
                f"No qualified agent for task {task_id}: {task_title}"
            )
            continue

        # Claim the top-scoring agent
        best_agent, best_score, breakdown = scores[0]

        # Attempt claim (check for race conditions)
        claimed = _claim_task(pool_tasks_dir, task_id, best_agent)
        if not claimed:
            logger.warning(
                f"Claim failed for {task_id} by {best_agent} (race condition)"
            )
            continue

        # Update agent workload
        agent_workload[best_agent] = agent_workload.get(best_agent, 0) + 1

        receipt = ClaimReceipt(
            pool_task_id=task_id,
            agent_name=best_agent,
            compatibility_score=best_score,
            score_breakdown=breakdown,
            claimed_at=datetime.now().isoformat(),
            task_title=task_title,
        )
        claims.append(receipt)
        logger.info(
            f"Claimed {task_id} -> {best_agent} (score: {best_score:.1f})"
        )

    return [asdict(c) for c in claims]


# ════════════════════════════════════════════════════════════
# SCORING ENGINE (Python mirror of compatibility-scorer.ts)
# ════════════════════════════════════════════════════════════

# Weights from compatibility-scorer.ts v2
WEIGHTS = {
    "skill": 0.32,
    "tool": 0.15,
    "availability": 0.22,
    "reliability": 0.13,
    "tier": 0.08,
    "domain": 0.10,
}


def _score_agents_for_task(
    task_data: dict[str, Any],
    agent_workload: dict[str, int],
    config: HardenedPipelineConfig,
) -> list[tuple[str, float, dict[str, float]]]:
    """Score all agents for a task, return sorted by score descending.

    Returns list of (agent_name, total_score, breakdown) tuples.
    """
    # Extract job requirements from task
    required_skills = task_data.get("tags", [])
    required_tools = task_data.get("metadata", {}).get("required_tools", [])
    preferred_tier = _infer_tier(task_data)
    job_domain = task_data.get("metadata", {}).get("category", "")
    suggested = task_data.get("metadata", {}).get("suggested_agent")

    results: list[tuple[str, float, dict[str, float]]] = []

    for agent_name, profile in AGENT_REGISTRY.items():
        # Skill match
        if required_skills:
            agent_skills = set(profile.get("skills", []))
            matched = sum(1 for s in required_skills if s in agent_skills)
            skill_score = (matched / len(required_skills)) * 100
        else:
            skill_score = 100.0

        # Hard threshold: skip if skill match too low
        if skill_score < config.minimum_skill_match:
            continue

        # Tool match
        if required_tools:
            agent_tools = set(profile.get("tools", []))
            tool_matched = sum(1 for t in required_tools if t in agent_tools)
            tool_score = (tool_matched / len(required_tools)) * 100
        else:
            tool_score = 100.0

        # Availability
        current_load = agent_workload.get(agent_name, 0)
        max_cap = profile.get("max_capacity", 3)
        if max_cap > 0:
            avail_score = max(0, (1 - current_load / max_cap)) * 100
        else:
            avail_score = 0.0

        # Hard threshold: skip if at capacity
        if avail_score < 10:
            continue

        # Reliability (default 85 for all agents — updated at runtime)
        reliability_score = 85.0

        # Tier alignment
        agent_tier = profile.get("tier", "BUILDER")
        if agent_tier == preferred_tier:
            tier_score = 100.0
        elif abs(TIER_ORDER.index(agent_tier) - TIER_ORDER.index(preferred_tier)) == 1:
            tier_score = 70.0
        else:
            tier_score = 40.0

        # Domain match
        agent_domain = profile.get("domain", "")
        if agent_domain == job_domain:
            domain_score = 100.0
        elif agent_domain and job_domain:
            domain_score = 50.0
        else:
            domain_score = 70.0  # No domain specified = neutral

        # Suggested agent bonus
        bonus = 10.0 if agent_name == suggested else 0.0

        # Composite score
        total = (
            skill_score * WEIGHTS["skill"]
            + tool_score * WEIGHTS["tool"]
            + avail_score * WEIGHTS["availability"]
            + reliability_score * WEIGHTS["reliability"]
            + tier_score * WEIGHTS["tier"]
            + domain_score * WEIGHTS["domain"]
            + bonus
        )
        total = min(100.0, total)

        if total >= config.minimum_acceptable_score:
            breakdown = {
                "skill": round(skill_score, 1),
                "tool": round(tool_score, 1),
                "availability": round(avail_score, 1),
                "reliability": round(reliability_score, 1),
                "tier": round(tier_score, 1),
                "domain": round(domain_score, 1),
                "bonus": round(bonus, 1),
            }
            results.append((agent_name, round(total, 1), breakdown))

    # Sort by score descending
    results.sort(key=lambda x: x[1], reverse=True)
    return results


# ════════════════════════════════════════════════════════════
# POOL TASK I/O
# ════════════════════════════════════════════════════════════


def _find_ready_tasks(
    pool_tasks_dir: Path,
    pool_task_ids: list[str],
) -> list[dict[str, Any]]:
    """Find tasks with status 'ready' in this sprint."""
    ready = []
    for task_id in pool_task_ids:
        task_file = pool_tasks_dir / f"{task_id}.json"
        if not task_file.exists():
            continue
        data = json.loads(task_file.read_text(encoding="utf-8"))
        if data.get("status") == "ready":
            ready.append(data)
    # Sort by priority (lower = higher priority)
    ready.sort(key=lambda t: t.get("priority", 5))
    return ready


def _claim_task(
    pool_tasks_dir: Path,
    task_id: str,
    agent_name: str,
) -> bool:
    """Attempt to claim a task. Returns True on success."""
    task_file = pool_tasks_dir / f"{task_id}.json"
    if not task_file.exists():
        return False

    data = json.loads(task_file.read_text(encoding="utf-8"))

    # Only claim if still ready (race condition check)
    if data.get("status") != "ready":
        return False

    data["status"] = "claimed"
    data["claimedBy"] = agent_name
    data["claimedAt"] = datetime.now().isoformat()
    data["updatedAt"] = datetime.now().isoformat()

    task_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return True


def _get_agent_workload(pool_tasks_dir: Path) -> dict[str, int]:
    """Count tasks currently claimed/working per agent."""
    workload: dict[str, int] = {}
    for task_file in pool_tasks_dir.glob("pt-*.json"):
        try:
            data = json.loads(task_file.read_text(encoding="utf-8"))
            agent = data.get("claimedBy")
            status = data.get("status", "")
            if agent and status in ("claimed", "working"):
                workload[agent] = workload.get(agent, 0) + 1
        except (json.JSONDecodeError, OSError):
            continue
    return workload


def _infer_tier(task_data: dict[str, Any]) -> str:
    """Infer preferred agent tier from task metadata."""
    category = task_data.get("metadata", {}).get("category", "")
    if category in ("review", "analysis"):
        return "REVIEWER"
    if category in ("security",):
        return "BUILDER"
    if category in ("devops",):
        return "BUILDER"
    return "BUILDER"  # Default


def _config_from_dict(d: dict[str, Any] | None) -> HardenedPipelineConfig:
    """Reconstruct config from dict or return defaults."""
    if not d:
        return get_default_config()
    return HardenedPipelineConfig(**d)
