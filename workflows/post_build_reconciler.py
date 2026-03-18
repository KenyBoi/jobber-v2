#!/usr/bin/env python3
"""Post-build reconciliation for PR-backed Hatchet jobs."""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from workflows.coordination_store import (
    _list_coordination_job_dependencies,
    _postgrest_request,
    create_coordination_job_event,
    get_coordination_job,
    list_coordination_jobs_for_sprint,
    list_coordination_jobs_needing_reconciliation,
    update_coordination_job,
)

logger = logging.getLogger("post_build_reconciler")

PR_URL_RE = re.compile(r"https://github\.com/(?P<repo>[^/]+/[^/]+)/pull/(?P<number>\d+)")
DEFAULT_STALE_AFTER_HOURS = 72
DEFAULT_MAX_JOBS = 50
REPAIR_READY_STATES = {"merged", "superseded"}
FAILED_REBUILD_SOURCE_STATUSES = {"failed", "audit_failed", "needs_review"}


@dataclass(slots=True)
class PullRequestSnapshot:
    repo: str
    number: int
    url: str
    state: str
    closed_at: str | None
    merged_at: str | None
    merged_by: str | None
    head_ref_name: str | None
    base_ref_name: str | None
    merge_commit_sha: str | None


def _run_command(
    cmd: List[str],
    *,
    cwd: Path | None = None,
    timeout: int = 120,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if check and result.returncode != 0:
        stderr = result.stderr.strip() or result.stdout.strip() or "unknown error"
        raise RuntimeError(f"{' '.join(cmd)} failed: {stderr}")
    return result


def _parse_pr_url(pr_url: str | None) -> tuple[str, int] | None:
    if not pr_url:
        return None
    match = PR_URL_RE.match(pr_url.strip())
    if not match:
        return None
    return match.group("repo"), int(match.group("number"))


def _github_remote_url(repo: str) -> str:
    return f"https://github.com/{repo}.git"


def _parse_iso8601(value: str | None) -> datetime | None:
    if not value:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    normalized = cleaned.replace("Z", "+00:00")
    return datetime.fromisoformat(normalized)


def _is_stale(completed_at: str | None, stale_after_hours: int) -> bool:
    completed_dt = _parse_iso8601(completed_at)
    if completed_dt is None:
        return False
    threshold = timedelta(hours=max(stale_after_hours, 0))
    return datetime.now(timezone.utc) - completed_dt >= threshold


def _gh_pr_view(repo: str, pr_number: int) -> PullRequestSnapshot:
    result = _run_command(
        [
            "gh",
            "pr",
            "view",
            str(pr_number),
            "--repo",
            repo,
            "--json",
            "url,number,state,closedAt,mergedAt,mergedBy,headRefName,baseRefName,mergeCommit",
        ],
        timeout=60,
    )
    payload = json.loads(result.stdout)
    merged_by = payload.get("mergedBy")
    merge_commit = payload.get("mergeCommit")
    return PullRequestSnapshot(
        repo=repo,
        number=int(payload["number"]),
        url=str(payload.get("url") or ""),
        state=str(payload.get("state") or "").upper(),
        closed_at=payload.get("closedAt"),
        merged_at=payload.get("mergedAt"),
        merged_by=str(merged_by.get("login")) if isinstance(merged_by, dict) and merged_by.get("login") else None,
        head_ref_name=str(payload.get("headRefName")) if payload.get("headRefName") else None,
        base_ref_name=str(payload.get("baseRefName")) if payload.get("baseRefName") else None,
        merge_commit_sha=str(merge_commit.get("oid")) if isinstance(merge_commit, dict) and merge_commit.get("oid") else None,
    )


def _branch_exists(remote_url: str, branch_name: str | None) -> bool:
    if not branch_name:
        return False
    result = _run_command(
        ["git", "ls-remote", "--heads", remote_url, f"refs/heads/{branch_name}"],
        timeout=60,
        check=False,
    )
    return bool(result.stdout.strip())


def _commit_is_reachable_from_base(remote_url: str, base_branch: str, commit_sha: str | None) -> bool:
    if not commit_sha:
        return False
    repo_dir = Path(tempfile.mkdtemp(prefix="post-build-reconcile-"))
    try:
        _run_command(["git", "init"], cwd=repo_dir, timeout=30)
        _run_command(["git", "remote", "add", "origin", remote_url], cwd=repo_dir, timeout=30)
        _run_command(
            ["git", "fetch", "--depth", "1000", "origin", base_branch],
            cwd=repo_dir,
            timeout=120,
        )
        commit_present = _run_command(
            ["git", "cat-file", "-e", f"{commit_sha}^{{commit}}"],
            cwd=repo_dir,
            timeout=30,
            check=False,
        )
        if commit_present.returncode != 0:
            return False
        ancestor_check = _run_command(
            ["git", "merge-base", "--is-ancestor", commit_sha, "FETCH_HEAD"],
            cwd=repo_dir,
            timeout=30,
            check=False,
        )
        return ancestor_check.returncode == 0
    finally:
        shutil.rmtree(repo_dir, ignore_errors=True)


def _infer_merge_method(snapshot: PullRequestSnapshot, commit_in_base_branch: bool) -> str | None:
    if not snapshot.merged_at:
        return None
    if commit_in_base_branch:
        return "merge"
    return "squash_or_rebase"


def _event_type_for_reconciliation(old_state: str, new_state: str) -> str:
    if new_state == "merged":
        return "merged"
    if new_state == "superseded":
        return "superseded"
    if new_state == "closed_unmerged":
        return "closed_unmerged"
    if new_state == "stale":
        return "stale_branch_detected"
    if not old_state:
        return "reconciliation_started"
    return "reconciliation_refreshed"


def _metadata(job: Dict[str, Any] | None) -> Dict[str, Any]:
    if not isinstance(job, dict):
        return {}
    raw_metadata = job.get("metadata")
    return raw_metadata if isinstance(raw_metadata, dict) else {}


def reconcile_coordination_job(
    job: Dict[str, Any],
    *,
    actor: str = "post-build-reconciler",
    stale_after_hours: int = DEFAULT_STALE_AFTER_HOURS,
) -> Dict[str, Any]:
    job_id = str(job.get("job_id", "")).strip()
    if not job_id:
        raise RuntimeError("reconciliation requires job_id")
    if str(job.get("status", "")).strip().lower() != "completed":
        return {"job_id": job_id, "status": "skipped", "reason": "job-not-completed"}

    metadata = _metadata(job)
    pr_ref = _parse_pr_url(str(metadata.get("prUrl") or ""))
    if pr_ref is None:
        repo = str(metadata.get("repoSlug") or "").strip()
        raw_pr_number = metadata.get("prNumber")
        if not repo or raw_pr_number in (None, ""):
            return {
                "job_id": job_id,
                "status": "skipped",
                "reason": "missing-pr-metadata",
            }
        pr_number = int(raw_pr_number)
    else:
        repo, pr_number = pr_ref
    snapshot = _gh_pr_view(repo, pr_number)
    branch_name = str(metadata.get("prHeadRef") or metadata.get("branch") or snapshot.head_ref_name or "").strip() or None
    base_branch = str(metadata.get("prBaseRef") or metadata.get("baseBranch") or snapshot.base_ref_name or "main").strip()
    commit_sha = str(metadata.get("commitSha") or "").strip() or None
    remote_url = _github_remote_url(repo)
    branch_exists = _branch_exists(remote_url, branch_name)
    commit_in_base_branch = _commit_is_reachable_from_base(remote_url, base_branch, commit_sha)

    current_state = str(metadata.get("reconciliationState", "")).strip().lower()
    next_state = "pending"
    if snapshot.state == "MERGED" or snapshot.merged_at:
        next_state = "merged"
    elif snapshot.state == "CLOSED":
        next_state = "superseded" if commit_in_base_branch else "closed_unmerged"
    elif snapshot.state == "OPEN" and _is_stale(metadata.get("completedAt"), stale_after_hours):
        next_state = "stale"

    checked_at = datetime.now(timezone.utc).isoformat()
    merge_method = _infer_merge_method(snapshot, commit_in_base_branch)
    updated_metadata = {
        **metadata,
        "dependencyResolutionPolicy": str(metadata.get("dependencyResolutionPolicy") or "completed").strip().lower() or "completed",
        "repoSlug": repo,
        "prNumber": snapshot.number,
        "prState": snapshot.state.lower(),
        "prHeadRef": snapshot.head_ref_name or branch_name,
        "prBaseRef": snapshot.base_ref_name or base_branch,
        "prClosedAt": snapshot.closed_at,
        "mergedAt": snapshot.merged_at,
        "mergedCommitSha": snapshot.merge_commit_sha,
        "mergeMethod": merge_method,
        "mergedBy": snapshot.merged_by,
        "reconciliationState": next_state,
        "reconciliationCheckedAt": checked_at,
        "reconciliationCheckedBy": actor,
        "branchExists": branch_exists,
    }

    if not update_coordination_job(job_id, {"metadata": updated_metadata}):
        raise RuntimeError(f"failed to update reconciliation metadata for {job_id}")

    event_type = _event_type_for_reconciliation(current_state, next_state)
    payload = {
        "reconciliationState": next_state,
        "reconciliationCheckedAt": checked_at,
        "prUrl": snapshot.url,
        "prNumber": snapshot.number,
        "prState": snapshot.state.lower(),
        "branch": branch_name,
        "branchExists": branch_exists,
        "baseBranch": base_branch,
        "commitSha": commit_sha,
        "commitInBaseBranch": commit_in_base_branch,
        "mergeMethod": merge_method,
        "mergedAt": snapshot.merged_at,
        "closedAt": snapshot.closed_at,
    }
    if not create_coordination_job_event(
        job_id=job_id,
        event_type=event_type,
        actor=actor,
        payload=payload,
    ):
        raise RuntimeError(f"failed to append reconciliation event for {job_id}")

    return {
        "job_id": job_id,
        "status": "reconciled",
        "reconciliation_state": next_state,
        "pr_number": snapshot.number,
        "pr_state": snapshot.state.lower(),
        "branch": branch_name,
        "branch_exists": branch_exists,
        "commit_in_base_branch": commit_in_base_branch,
        "merge_method": merge_method,
    }


def _jobs_for_reconciliation(
    *,
    job_id: str | None,
    sprint_id: str | None,
    max_jobs: int,
) -> List[Dict[str, Any]]:
    if job_id:
        job = get_coordination_job(job_id)
        return [job] if job else []
    if sprint_id:
        sprint_jobs = list_coordination_jobs_for_sprint(sprint_id)
        return [
            job for job in sprint_jobs[: max(max_jobs, 0) or None]
            if str(job.get("status", "")).strip().lower() == "completed"
        ]
    jobs = list_coordination_jobs_needing_reconciliation()
    return jobs[: max(max_jobs, 0) or None]


def reconcile_completed_jobs(
    *,
    job_id: str | None = None,
    sprint_id: str | None = None,
    max_jobs: int = DEFAULT_MAX_JOBS,
    actor: str = "post-build-reconciler",
    stale_after_hours: int = DEFAULT_STALE_AFTER_HOURS,
) -> Dict[str, Any]:
    jobs = _jobs_for_reconciliation(job_id=job_id, sprint_id=sprint_id, max_jobs=max_jobs)
    if not jobs:
        return {
            "status": "skipped",
            "count": 0,
            "results": [],
            "errors": [],
        }

    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    for job in jobs:
        try:
            results.append(
                reconcile_coordination_job(
                    job,
                    actor=actor,
                    stale_after_hours=stale_after_hours,
                )
            )
        except (RuntimeError, subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError, OSError, ValueError) as exc:
            job_ref = str(job.get("job_id", "")).strip() or "unknown"
            logger.warning("Post-build reconciliation failed for %s: %s", job_ref, exc)
            errors.append({"job_id": job_ref, "error": str(exc)})

    return {
        "status": "completed" if not errors else "partial",
        "count": len(results),
        "results": results,
        "errors": errors,
    }


def _repair_targets(job: Dict[str, Any]) -> List[str]:
    metadata = _metadata(job)
    raw = metadata.get("repairTargets") or []
    if not isinstance(raw, list):
        return []
    return [str(item).strip() for item in raw if str(item).strip()]


def _repair_job_is_ready(job: Dict[str, Any]) -> bool:
    if str(job.get("status", "")).strip().lower() != "completed":
        return False
    metadata = _metadata(job)
    state = str(metadata.get("reconciliationState", "")).strip().lower()
    return state in REPAIR_READY_STATES


def _replacement_target_ids(job: Dict[str, Any]) -> List[str]:
    metadata = _metadata(job)
    raw_targets: List[Any] = []

    retry_of = metadata.get("retryOf")
    if isinstance(retry_of, str) and retry_of.strip():
        raw_targets.append(retry_of)

    supersedes = metadata.get("supersedesJobs") or []
    if isinstance(supersedes, list):
        raw_targets.extend(supersedes)

    targets: List[str] = []
    seen: set[str] = set()
    for raw_target in raw_targets:
        normalized = str(raw_target).strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        targets.append(normalized)
    return targets


def _normalized_file_scope(job: Dict[str, Any]) -> List[str]:
    metadata = _metadata(job)
    raw_scope = job.get("fileScope")
    if not isinstance(raw_scope, list):
        raw_scope = metadata.get("fileScope") or []
    if not isinstance(raw_scope, list):
        return []

    normalized_scope: List[str] = []
    seen: set[str] = set()
    for raw_path in raw_scope:
        normalized = str(raw_path).replace("\\", "/").strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        normalized_scope.append(normalized)
    return normalized_scope


def _replacement_job_is_ready(job: Dict[str, Any]) -> bool:
    if str(job.get("status", "")).strip().lower() != "completed":
        return False
    metadata = _metadata(job)
    dependency_policy = str(metadata.get("dependencyResolutionPolicy", "completed")).strip().lower() or "completed"
    if dependency_policy != "merged":
        return True
    state = str(metadata.get("reconciliationState", "")).strip().lower()
    return state in REPAIR_READY_STATES


def _replacement_covers_target_scope(
    replacement_job: Dict[str, Any],
    target_job: Dict[str, Any],
) -> bool:
    replacement_scope = set(_normalized_file_scope(replacement_job))
    target_scope = set(_normalized_file_scope(target_job))
    if not replacement_scope or not target_scope:
        return False
    return target_scope.issubset(replacement_scope)


def _job_dependency_edges(job_id: str) -> Dict[str, List[Dict[str, Any]]]:
    return {
        "depends_on_rows": list(_list_coordination_job_dependencies(job_id=job_id)),
        "dependent_rows": list(_list_coordination_job_dependencies(depends_on_job_id=job_id)),
    }


def _delete_failed_job_and_events(job_id: str) -> Dict[str, int]:
    deleted_events = _postgrest_request(
        "DELETE",
        "coordination_job_events",
        params={"job_id": f"eq.{job_id}"},
        prefer="return=representation",
    )
    deleted_jobs = _postgrest_request(
        "DELETE",
        "coordination_jobs",
        params={"job_id": f"eq.{job_id}"},
        prefer="return=representation",
    )
    if deleted_events is None or deleted_jobs is None:
        raise RuntimeError(f"failed to delete superseded failed job {job_id}")
    return {
        "events_deleted_count": len(deleted_events),
        "jobs_deleted_count": len(deleted_jobs),
    }


def _mark_failed_job_superseded_by_rebuild(
    *,
    job: Dict[str, Any],
    replacement_job: Dict[str, Any],
    actor: str,
    edges: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    job_id = str(job.get("job_id", "")).strip()
    replacement_job_id = str(replacement_job.get("job_id", "")).strip()
    replacement_metadata = _metadata(replacement_job)
    marked_at = datetime.now(timezone.utc).isoformat()
    updated_metadata = {
        **_metadata(job),
        "supersededByRebuild": True,
        "supersededByJobId": replacement_job_id,
        "supersededByPrUrl": str(replacement_metadata.get("prUrl") or "").strip() or None,
        "supersededByMergedCommitSha": str(replacement_metadata.get("mergedCommitSha") or "").strip() or None,
        "supersededByRebuildAt": marked_at,
        "supersededByRebuildBy": actor,
    }
    if not update_coordination_job(job_id, {"metadata": updated_metadata}):
        raise RuntimeError(f"failed to mark superseded failed job {job_id}")
    if not create_coordination_job_event(
        job_id=job_id,
        event_type="superseded_by_rebuild",
        actor=actor,
        payload={
            "supersededByJobId": replacement_job_id,
            "supersededByPrUrl": updated_metadata.get("supersededByPrUrl"),
            "supersededByMergedCommitSha": updated_metadata.get("supersededByMergedCommitSha"),
            "dependsOnCount": len(edges["depends_on_rows"]),
            "dependentCount": len(edges["dependent_rows"]),
            "markedAt": marked_at,
        },
    ):
        raise RuntimeError(f"failed to append rebuild supersede event for {job_id}")
    return {
        "target_job_id": job_id,
        "status": "marked",
        "reason": "dependency-edges-preserved",
        "superseded_by_job_id": replacement_job_id,
        "depends_on_count": len(edges["depends_on_rows"]),
        "dependent_count": len(edges["dependent_rows"]),
    }


def _retire_superseded_failed_job(
    *,
    replacement_job: Dict[str, Any],
    target_job_id: str,
    actor: str,
) -> Optional[Dict[str, Any]]:
    if not target_job_id:
        return None

    target_job = get_coordination_job(target_job_id)
    if not target_job:
        return {
            "target_job_id": target_job_id,
            "status": "skipped",
            "reason": "missing-target-job",
        }

    target_status = str(target_job.get("status", "")).strip().lower()
    target_metadata = _metadata(target_job)
    original_status = str(target_metadata.get("originalStatus") or "").strip().lower()
    reconciliation_state = str(target_metadata.get("reconciliationState") or "").strip().lower()
    target_is_rebuild_source = target_status in FAILED_REBUILD_SOURCE_STATUSES or (
        target_status == "completed"
        and reconciliation_state == "superseded"
        and original_status in FAILED_REBUILD_SOURCE_STATUSES
    )
    if not target_is_rebuild_source:
        return {
            "target_job_id": target_job_id,
            "status": "skipped",
            "reason": "target-not-rebuild-source",
        }

    if not _replacement_covers_target_scope(replacement_job, target_job):
        return {
            "target_job_id": target_job_id,
            "status": "skipped",
            "reason": "replacement-scope-does-not-cover-target",
        }

    edges = _job_dependency_edges(target_job_id)
    if not edges["depends_on_rows"] and not edges["dependent_rows"]:
        delete_counts = _delete_failed_job_and_events(target_job_id)
        return {
            "target_job_id": target_job_id,
            "status": "deleted",
            "reason": "orphaned-failed-job-replaced",
            **delete_counts,
        }

    return _mark_failed_job_superseded_by_rebuild(
        job=target_job,
        replacement_job=replacement_job,
        actor=actor,
        edges=edges,
    )


def retire_rebuilt_failed_jobs_from_results(
    *,
    reconciled_results: List[Dict[str, Any]],
    actor: str,
) -> List[Dict[str, Any]]:
    retirement_results: List[Dict[str, Any]] = []
    seen_targets: set[str] = set()

    for result in reconciled_results:
        if result.get("status") != "reconciled":
            continue
        replacement_job_id = str(result.get("job_id", "")).strip()
        if not replacement_job_id:
            continue
        replacement_job = get_coordination_job(replacement_job_id)
        if not replacement_job or not _replacement_job_is_ready(replacement_job):
            continue
        for target_job_id in _replacement_target_ids(replacement_job):
            if target_job_id in seen_targets:
                continue
            seen_targets.add(target_job_id)
            retirement_results.append(
                _retire_superseded_failed_job(
                    replacement_job=replacement_job,
                    target_job_id=target_job_id,
                    actor=actor,
                )
                or {
                    "target_job_id": target_job_id,
                    "status": "skipped",
                    "reason": "no-op",
                }
            )

    return retirement_results


def _maybe_adopt_repair_target(
    *,
    source_job: Dict[str, Any],
    target_job_id: str,
    actor: str,
) -> Optional[Dict[str, Any]]:
    sprint_id = str(source_job.get("sprint_id", "")).strip()
    if not sprint_id:
        return None

    sprint_jobs = list_coordination_jobs_for_sprint(sprint_id)
    repair_jobs = [
        job
        for job in sprint_jobs
        if target_job_id in _repair_targets(job)
    ]
    if not repair_jobs:
        return None
    if not all(_repair_job_is_ready(job) for job in repair_jobs):
        return {
            "target_job_id": target_job_id,
            "status": "waiting",
            "reason": "repair-batch-not-fully-reconciled",
            "required_job_ids": [str(job.get("job_id", "")).strip() for job in repair_jobs],
        }

    target_job = get_coordination_job(target_job_id)
    if not target_job:
        return {
            "target_job_id": target_job_id,
            "status": "error",
            "reason": "missing-target-job",
        }

    target_metadata = _metadata(target_job)
    current_state = str(target_metadata.get("reconciliationState", "")).strip().lower()
    if (
        str(target_job.get("status", "")).strip().lower() == "completed"
        and current_state in REPAIR_READY_STATES
    ):
        return {
            "target_job_id": target_job_id,
            "status": "skipped",
            "reason": "target-already-reconciled",
        }

    adopted_at = datetime.now(timezone.utc).isoformat()
    repaired_by_jobs = sorted(str(job.get("job_id", "")).strip() for job in repair_jobs if str(job.get("job_id", "")).strip())
    repair_pr_urls = [
        str((job.get("metadata") or {}).get("prUrl")).strip()
        for job in repair_jobs
        if str((job.get("metadata") or {}).get("prUrl") or "").strip()
    ]
    repair_merge_commits = [
        str((job.get("metadata") or {}).get("mergedCommitSha")).strip()
        for job in repair_jobs
        if str((job.get("metadata") or {}).get("mergedCommitSha") or "").strip()
    ]

    updated_metadata = {
        **target_metadata,
        "originalStatus": str(target_job.get("status") or target_metadata.get("originalStatus") or "").strip().lower() or None,
        "reconciliationState": "superseded",
        "reconciliationCheckedAt": adopted_at,
        "reconciliationCheckedBy": actor,
        "repairAdoptedAt": adopted_at,
        "repairAdoptedBy": actor,
        "repairSprintId": sprint_id,
        "repairSourcePacket": str((source_job.get("metadata") or {}).get("sourcePacket") or "").strip() or None,
        "repairedByJobs": repaired_by_jobs,
        "repairPrUrls": repair_pr_urls,
        "repairMergedCommitShas": repair_merge_commits,
        "completedAt": str(target_metadata.get("completedAt") or adopted_at),
    }

    if not update_coordination_job(
        target_job_id,
        {
            "status": "completed",
            "metadata": updated_metadata,
        },
    ):
        raise RuntimeError(f"failed to adopt repair outputs for {target_job_id}")

    payload = {
        "reconciliationState": "superseded",
        "repairSprintId": sprint_id,
        "repairedByJobs": repaired_by_jobs,
        "repairPrUrls": repair_pr_urls,
        "repairMergedCommitShas": repair_merge_commits,
        "repairAdoptedAt": adopted_at,
    }
    if not create_coordination_job_event(
        job_id=target_job_id,
        event_type="superseded",
        actor=actor,
        payload=payload,
    ):
        raise RuntimeError(f"failed to append repair supersede event for {target_job_id}")

    return {
        "target_job_id": target_job_id,
        "status": "adopted",
        "reconciliation_state": "superseded",
        "repaired_by_jobs": repaired_by_jobs,
    }


def adopt_repair_targets_from_results(
    *,
    reconciled_results: List[Dict[str, Any]],
    actor: str,
) -> List[Dict[str, Any]]:
    adoption_results: List[Dict[str, Any]] = []
    seen_targets: set[str] = set()

    for result in reconciled_results:
        if result.get("status") != "reconciled":
            continue
        source_job_id = str(result.get("job_id", "")).strip()
        if not source_job_id:
            continue
        source_job = get_coordination_job(source_job_id)
        if not source_job:
            continue
        for target_job_id in _repair_targets(source_job):
            if target_job_id in seen_targets:
                continue
            seen_targets.add(target_job_id)
            adoption_results.append(
                _maybe_adopt_repair_target(
                    source_job=source_job,
                    target_job_id=target_job_id,
                    actor=actor,
                )
                or {
                    "target_job_id": target_job_id,
                    "status": "skipped",
                    "reason": "no-op",
                }
            )

    return adoption_results


def reconcile_post_build_jobs(
    *,
    job_id: str | None = None,
    sprint_id: str | None = None,
    max_jobs: int = DEFAULT_MAX_JOBS,
    actor: str = "post-build-reconciler",
    stale_after_hours: int = DEFAULT_STALE_AFTER_HOURS,
) -> Dict[str, Any]:
    reconciliation = reconcile_completed_jobs(
        job_id=job_id,
        sprint_id=sprint_id,
        max_jobs=max_jobs,
        actor=actor,
        stale_after_hours=stale_after_hours,
    )
    adoption_results = adopt_repair_targets_from_results(
        reconciled_results=list(reconciliation.get("results") or []),
        actor=actor,
    )
    retirement_results = retire_rebuilt_failed_jobs_from_results(
        reconciled_results=list(reconciliation.get("results") or []),
        actor=actor,
    )
    return {
        **reconciliation,
        "repair_target_adoptions": adoption_results,
        "failed_job_retirements": retirement_results,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="post_build_reconciler",
        description="Refresh merge/accounting state for completed PR-backed coordination jobs.",
    )
    parser.add_argument("--job-id", help="Optional specific job id to reconcile.")
    parser.add_argument("--sprint-id", help="Optional sprint id to scope reconciliation.")
    parser.add_argument("--max", type=int, default=DEFAULT_MAX_JOBS, help="Maximum jobs to reconcile.")
    parser.add_argument(
        "--actor",
        default="post-build-reconciler",
        help="Actor name recorded on reconciliation events.",
    )
    parser.add_argument(
        "--stale-after-hours",
        type=int,
        default=DEFAULT_STALE_AFTER_HOURS,
        help="Mark open PRs stale after this many hours since completion.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    result = reconcile_post_build_jobs(
        job_id=args.job_id,
        sprint_id=args.sprint_id,
        max_jobs=args.max,
        actor=args.actor,
        stale_after_hours=args.stale_after_hours,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
