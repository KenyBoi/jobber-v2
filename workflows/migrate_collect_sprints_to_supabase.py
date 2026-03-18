#!/usr/bin/env python3
"""
Recover stranded local /collect sprints into the canonical Supabase pool.

This tool is meant for migration/recovery when local A2A mirrors were claimed by
the Windows poller before the shared Supabase-backed poolbridge could pick them
up. It:

1. Discovers active local collect sprints.
2. Detects exact duplicates and subset sprints.
3. Rehydrates thin task payloads from BUILD_IDEAS / audit jobs where possible.
4. Upserts canonical sprint/job rows into Supabase.
5. Pauses local sprint mirrors so they cannot be claimed again locally.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from workflows.collect_workflow import (
    _get_a2a_data_dir,
    _load_audit_jobs,
    _normalize_complexity,
    _normalize_job_priority,
    _parse_build_ideas,
)
from workflows.coordination_store import (
    coordination_store_available,
    create_coordination_job,
    create_coordination_job_dependency,
    create_coordination_sprint,
    get_supabase_client,
    list_coordination_jobs_for_sprint,
)
from workflows.unified_job_protocol import JobStatus

logger = logging.getLogger("migrate_collect_sprints_to_supabase")


@dataclass
class LocalTask:
    task_id: str
    title: str
    description: str
    status: str
    raw: Dict[str, Any]


@dataclass
class LocalSprint:
    sprint_id: str
    status: str
    created_at: str
    updated_at: str
    task_ids: List[str]
    raw: Dict[str, Any]
    tasks: List[LocalTask] = field(default_factory=list)

    @property
    def title_set(self) -> set[str]:
        return {task.title for task in self.tasks if task.title}


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_timestamp(value: Optional[str]) -> datetime:
    if not value:
        return datetime.fromtimestamp(0, tz=timezone.utc)
    try:
        normalized = value.replace("Z", "+00:00")
        parsed = datetime.fromisoformat(normalized)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except ValueError:
        return datetime.fromtimestamp(0, tz=timezone.utc)


def _load_local_sprints(a2a_data_dir: Path, sprint_ids: Optional[Iterable[str]] = None) -> List[LocalSprint]:
    sprints_dir = a2a_data_dir / "sprints"
    tasks_dir = a2a_data_dir / "pool-tasks"
    explicit_ids = set(sprint_ids or [])

    sprint_paths = sorted(sprints_dir.glob("spr-collect-*.json"))
    sprints: List[LocalSprint] = []
    for sprint_path in sprint_paths:
        sprint = _load_json(sprint_path)
        sprint_id = sprint.get("id")
        if explicit_ids and sprint_id not in explicit_ids:
            continue
        if not explicit_ids and sprint.get("status") != "active":
            continue

        local_sprint = LocalSprint(
            sprint_id=sprint_id,
            status=sprint.get("status", "unknown"),
            created_at=sprint.get("createdAt") or "",
            updated_at=sprint.get("updatedAt") or "",
            task_ids=list(sprint.get("taskIds") or []),
            raw=sprint,
        )
        for task_id in local_sprint.task_ids:
            task_path = tasks_dir / f"{task_id}.json"
            if not task_path.exists():
                logger.warning("Missing task file for %s in sprint %s", task_id, sprint_id)
                continue
            task = _load_json(task_path)
            local_sprint.tasks.append(
                LocalTask(
                    task_id=task_id,
                    title=task.get("title", ""),
                    description=task.get("description", ""),
                    status=task.get("status", "unknown"),
                    raw=task,
                )
            )
        sprints.append(local_sprint)

    return sprints


def _build_title_catalog(repo_root: Path) -> Dict[str, Dict[str, Any]]:
    catalog: Dict[str, Dict[str, Any]] = {}

    build_ideas_path = repo_root / "BUILD_IDEAS.md"
    if build_ideas_path.exists():
        for item in _parse_build_ideas(build_ideas_path.read_text(encoding="utf-8"), "all"):
            catalog[item["title"]] = {
                "title": item["title"],
                "description": item.get("context") or item["title"],
                "input": item.get("context") or item["title"],
                "priority": _normalize_job_priority(item.get("priority", 5)).value,
                "complexity": _normalize_complexity(item.get("estimatedComplexity", "medium")),
                "preferred_domain": "general",
                "required_skills": [],
                "evidence_refs": [],
                "metadata": {
                    "source": item.get("source", "build-ideas"),
                    "tags": item.get("tags", []),
                    "fileScope": item.get("fileScope", []),
                    "suggestedAgent": item.get("suggestedAgent"),
                    "sourceRef": item["title"],
                },
            }

    audit_path = repo_root / "admem_profitability_audit_sprint_jobs.json"
    if audit_path.exists():
        for audit_job in _load_audit_jobs(audit_path):
            task = audit_job.to_a2a_task()
            catalog[audit_job.title] = {
                "title": audit_job.title,
                "description": audit_job.context,
                "input": task.get("input") or audit_job.context,
                "priority": task.get("priority", "B"),
                "complexity": _normalize_complexity(audit_job.estimatedComplexity),
                "preferred_domain": audit_job.preferredDomain or "general",
                "required_skills": audit_job.requiredSkills,
                "evidence_refs": audit_job.evidence,
                "metadata": {
                    **(task.get("metadata") or {}),
                    "source": "audit-job",
                    "tags": task.get("tags", []),
                    "fileScope": task.get("fileScope", []),
                    "suggestedAgent": task.get("suggestedAgent"),
                    "sourceRef": audit_job.id,
                },
            }

    return catalog


def _select_sprints_to_migrate(sprints: List[LocalSprint]) -> Tuple[List[LocalSprint], List[Dict[str, Any]]]:
    if not sprints:
        return [], []

    exact_groups: Dict[Tuple[str, ...], List[LocalSprint]] = {}
    for sprint in sprints:
        signature = tuple(sorted(sprint.title_set))
        exact_groups.setdefault(signature, []).append(sprint)

    selected: List[LocalSprint] = []
    skipped: List[Dict[str, Any]] = []

    exact_kept: Dict[str, LocalSprint] = {}
    for group in exact_groups.values():
        ordered = sorted(
            group,
            key=lambda sprint: (_parse_timestamp(sprint.updated_at), _parse_timestamp(sprint.created_at)),
            reverse=True,
        )
        keep = ordered[0]
        exact_kept[keep.sprint_id] = keep
        selected.append(keep)
        for duplicate in ordered[1:]:
            skipped.append(
                {
                    "sprint_id": duplicate.sprint_id,
                    "reason": "exact_duplicate",
                    "replacement_sprint_id": keep.sprint_id,
                }
            )

    kept_sorted = sorted(
        selected,
        key=lambda sprint: (len(sprint.title_set), _parse_timestamp(sprint.updated_at), _parse_timestamp(sprint.created_at)),
        reverse=True,
    )
    final_selection: List[LocalSprint] = []
    for sprint in kept_sorted:
        covered_by = next(
            (
                existing
                for existing in final_selection
                if sprint.title_set and sprint.title_set.issubset(existing.title_set)
            ),
            None,
        )
        if covered_by:
            skipped.append(
                {
                    "sprint_id": sprint.sprint_id,
                    "reason": "subset_duplicate",
                    "replacement_sprint_id": covered_by.sprint_id,
                }
            )
            continue
        final_selection.append(sprint)

    final_selection.sort(key=lambda sprint: _parse_timestamp(sprint.created_at))
    skipped.sort(key=lambda item: item["sprint_id"])
    return final_selection, skipped


def _rehydrate_task(task: LocalTask, catalog: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    raw = dict(task.raw)
    recovered = catalog.get(task.title, {})
    thin_local_shape = {
        "id",
        "taskId",
        "sprintId",
        "title",
        "status",
        "description",
        "priority",
        "claimedBy",
        "startedAt",
        "completedAt",
        "output",
        "error",
        "updatedAt",
    }
    if not recovered and set(raw.keys()).issubset(thin_local_shape):
        return {}
    raw_metadata = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
    recovered_metadata = recovered.get("metadata", {})
    merged_metadata = {
        **recovered_metadata,
        **raw_metadata,
        "migratedFromA2A": True,
        "migratedAt": datetime.now(timezone.utc).isoformat(),
        "originalLocalStatus": task.status,
    }

    description = raw.get("description") or recovered.get("description") or task.title
    input_text = raw.get("input") or recovered.get("input") or description
    depends_on = raw.get("dependsOn") or merged_metadata.get("dependsOn") or []

    canonical_status = raw.get("status", "ready")
    if canonical_status in {"working", "queued", "claimed", "in_progress", "unknown"}:
        canonical_status = JobStatus.BLOCKED.value if depends_on else JobStatus.READY.value
    elif canonical_status not in {
        JobStatus.DRAFT.value,
        JobStatus.READY.value,
        JobStatus.BLOCKED.value,
        JobStatus.QUEUED.value,
        JobStatus.CLAIMED.value,
        JobStatus.IN_PROGRESS.value,
        JobStatus.COMPLETED.value,
        JobStatus.FAILED.value,
        JobStatus.CANCELLED.value,
    }:
        canonical_status = JobStatus.BLOCKED.value if depends_on else JobStatus.READY.value

    return {
        "job_id": task.task_id,
        "title": task.title,
        "description": description,
        "priority": raw.get("priority") or recovered.get("priority") or "B",
        "status": canonical_status,
        "complexity": recovered.get("complexity") or "medium",
        "required_skills": recovered.get("required_skills") or [],
        "preferred_domain": recovered.get("preferred_domain") or "general",
        "evidence_refs": recovered.get("evidence_refs") or [],
        "metadata": {
            **merged_metadata,
            "input": input_text,
            "fileScope": raw.get("fileScope") or recovered_metadata.get("fileScope", []),
            "tags": raw.get("tags") or recovered_metadata.get("tags", []),
            "suggestedAgent": raw.get("suggestedAgent") or recovered_metadata.get("suggestedAgent"),
            "dependsOn": depends_on,
            "sourceRef": recovered_metadata.get("sourceRef") or task.title,
            "legacyLocalTask": {
                "claimedBy": raw.get("claimedBy"),
                "startedAt": raw.get("startedAt"),
                "completedAt": raw.get("completedAt"),
            },
        },
    }


def _write_local_task_mirror(task_path: Path, task: Dict[str, Any], replacement_sprint_id: Optional[str]) -> None:
    updated = dict(task)
    metadata = updated.get("metadata") if isinstance(updated.get("metadata"), dict) else {}
    metadata.update(
        {
            "mirrorOnly": True,
            "migratedToSupabase": True,
            "migratedAt": datetime.now(timezone.utc).isoformat(),
        }
    )
    if replacement_sprint_id:
        metadata["replacementSprintId"] = replacement_sprint_id
    updated["metadata"] = metadata

    depends_on = updated.get("dependsOn") or metadata.get("dependsOn") or []
    updated["status"] = "blocked" if depends_on else "ready"
    updated["claimedBy"] = None
    updated["startedAt"] = None
    updated["completedAt"] = None
    updated["updatedAt"] = datetime.now(timezone.utc).isoformat()
    task_path.write_text(json.dumps(updated, indent=2), encoding="utf-8")


def _create_dependency_edges(task_payloads: List[Dict[str, Any]]) -> int:
    resolvable_ids: Dict[str, str] = {}
    for payload in task_payloads:
        job_id = str(payload["job_id"])
        title = str(payload["title"])
        resolvable_ids[job_id] = job_id
        resolvable_ids[title] = job_id

    created_edges = 0
    for payload in task_payloads:
        current_job_id = str(payload["job_id"])
        metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
        depends_on = metadata.get("dependsOn") or []
        for dependency in depends_on:
            dependency_id = resolvable_ids.get(str(dependency))
            if dependency_id is None or dependency_id == current_job_id:
                continue
            if create_coordination_job_dependency(
                job_id=current_job_id,
                depends_on_job_id=dependency_id,
            ):
                created_edges += 1
    return created_edges


def _pause_local_sprint(
    a2a_data_dir: Path,
    sprint: LocalSprint,
    *,
    reason: str,
    replacement_sprint_id: Optional[str] = None,
) -> None:
    sprint_path = a2a_data_dir / "sprints" / f"{sprint.sprint_id}.json"
    sprint_json = dict(sprint.raw)
    metadata = sprint_json.get("metadata") if isinstance(sprint_json.get("metadata"), dict) else {}
    metadata.update(
        {
            "mirrorOnly": True,
            "pausedReason": reason,
            "migratedToSupabase": True,
            "migratedAt": datetime.now(timezone.utc).isoformat(),
        }
    )
    if replacement_sprint_id:
        metadata["replacementSprintId"] = replacement_sprint_id
    sprint_json["metadata"] = metadata
    sprint_json["status"] = "paused"
    sprint_json["updatedAt"] = datetime.now(timezone.utc).isoformat()
    sprint_path.write_text(json.dumps(sprint_json, indent=2), encoding="utf-8")

    tasks_dir = a2a_data_dir / "pool-tasks"
    for task in sprint.tasks:
        task_path = tasks_dir / f"{task.task_id}.json"
        if task_path.exists():
            _write_local_task_mirror(task_path, task.raw, replacement_sprint_id)


def migrate_collect_sprints(
    *,
    repo_root: Path,
    a2a_data_dir: Path,
    sprint_ids: Optional[List[str]] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    if not coordination_store_available():
        raise RuntimeError("Supabase coordination store is unavailable")

    local_sprints = _load_local_sprints(a2a_data_dir, sprint_ids)
    selected, skipped = _select_sprints_to_migrate(local_sprints)
    catalog = _build_title_catalog(repo_root)

    migrated: List[Dict[str, Any]] = []
    existing_counts: Dict[str, int] = {}
    if not dry_run:
        client = get_supabase_client()
        _ = client  # satisfy linters while keeping the fail-closed client initialization.

    for sprint in selected:
        if not dry_run:
            create_coordination_sprint(
                sprint_id=sprint.sprint_id,
                title=sprint.raw.get("name") or sprint.sprint_id,
                description=sprint.raw.get("description") or f"Migrated local collect sprint {sprint.sprint_id}",
                status="active",
                metadata={
                    **(sprint.raw.get("metadata") if isinstance(sprint.raw.get("metadata"), dict) else {}),
                    "migratedFromA2A": True,
                    "migratedAt": datetime.now(timezone.utc).isoformat(),
                    "originalLocalStatus": sprint.status,
                },
            )

        created_jobs = 0
        created_dependency_edges = 0
        skipped_tasks: List[Dict[str, str]] = []
        created_payloads: List[Dict[str, Any]] = []
        for task in sprint.tasks:
            payload = _rehydrate_task(task, catalog)
            if not payload:
                skipped_tasks.append(
                    {
                        "task_id": task.task_id,
                        "title": task.title,
                        "reason": "obsolete_or_unrecoverable",
                    }
                )
                continue

            created_payloads.append(payload)
            if not dry_run:
                if create_coordination_job(
                    job_id=payload["job_id"],
                    sprint_id=sprint.sprint_id,
                    title=payload["title"],
                    description=payload["description"],
                    priority=payload["priority"],
                    status=payload["status"],
                    complexity=payload["complexity"],
                    required_skills=payload["required_skills"],
                    preferred_domain=payload["preferred_domain"],
                    evidence_refs=payload["evidence_refs"],
                    metadata=payload["metadata"],
                ):
                    created_jobs += 1
            else:
                created_jobs += 1

        if not dry_run and created_payloads:
            created_dependency_edges = _create_dependency_edges(created_payloads)

        if not dry_run:
            existing_counts[sprint.sprint_id] = len(list_coordination_jobs_for_sprint(sprint.sprint_id))
            _pause_local_sprint(
                a2a_data_dir,
                sprint,
                reason="migrated_to_supabase",
                replacement_sprint_id=sprint.sprint_id,
            )

        migrated.append(
            {
                "sprint_id": sprint.sprint_id,
                "task_count": len(sprint.tasks),
                "migrated_task_count": created_jobs,
                "skipped_task_count": len(skipped_tasks),
                "skipped_tasks": skipped_tasks,
                "supabase_job_count": existing_counts.get(sprint.sprint_id),
                "created_jobs": created_jobs,
                "created_dependency_edges": created_dependency_edges,
            }
        )

    if not dry_run:
        for skipped_sprint in skipped:
            sprint = next((item for item in local_sprints if item.sprint_id == skipped_sprint["sprint_id"]), None)
            if sprint:
                _pause_local_sprint(
                    a2a_data_dir,
                    sprint,
                    reason=skipped_sprint["reason"],
                    replacement_sprint_id=skipped_sprint.get("replacement_sprint_id"),
                )

    return {
        "dry_run": dry_run,
        "local_sprints_found": len(local_sprints),
        "selected_for_migration": migrated,
        "skipped": skipped,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate local collect sprints into Supabase coordination tables")
    parser.add_argument(
        "--sprint-id",
        action="append",
        dest="sprint_ids",
        help="Specific sprint ID to migrate. Can be used multiple times.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect and plan the migration without writing to Supabase or local files.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="[%(asctime)s] %(name)s - %(levelname)s - %(message)s",
    )

    repo_root = Path(__file__).resolve().parents[1]
    result = migrate_collect_sprints(
        repo_root=repo_root,
        a2a_data_dir=_get_a2a_data_dir(),
        sprint_ids=args.sprint_ids,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
