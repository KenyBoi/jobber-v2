#!/usr/bin/env python3
"""
Shared Supabase coordination store helpers.

Canonical control-plane storage should live in Supabase. Any legacy A2A/file
paths are archival-only and must not be used as an active runtime backend.
"""

from __future__ import annotations

import logging
import os
import sys
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib import error, parse, request

logger = logging.getLogger("coordination_store")

_supabase_client = None
_supabase_ready = False

CANONICAL_POOL_BACKEND = "supabase"

# Terminal statuses after the post-build audit lane.  Jobs in these states have
# no outgoing transitions in the state machine (see unified_job_protocol.TERMINAL_STATUSES).
# completed  — audit passed, job is done
# audit_failed — terminal retirement: explicit audit failure with typed reason
# needs_review — terminal retirement: human escalation with typed reason
# failed     — execution failure (pre-audit)
# cancelled  — voluntarily cancelled
AUDITED_TERMINAL_STATUSES = {"completed", "audit_failed", "needs_review"}
ALL_TERMINAL_STATUSES = {"completed", "audit_failed", "needs_review", "failed", "cancelled"}

RECONCILIATION_READY_STATES = {"merged", "superseded"}


def _metadata_for_job(job: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(job, dict):
        return {}
    metadata = job.get("metadata")
    return metadata if isinstance(metadata, dict) else {}


def _dependency_resolution_policy(job: Optional[Dict[str, Any]]) -> str:
    policy = str(_metadata_for_job(job).get("dependencyResolutionPolicy", "completed")).strip().lower()
    return policy if policy in {"completed", "merged"} else "completed"


def _job_satisfies_dependency_gate(job: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(job, dict):
        return False
    if str(job.get("status", "")).strip().lower() != "completed":
        return False
    if _dependency_resolution_policy(job) != "merged":
        return True
    reconciliation_state = str(_metadata_for_job(job).get("reconciliationState", "")).strip().lower()
    return reconciliation_state in RECONCILIATION_READY_STATES


def _reconciliation_dependency_gate_became_ready(
    current: Optional[Dict[str, Any]],
    merged_job: Optional[Dict[str, Any]],
) -> bool:
    if not isinstance(merged_job, dict):
        return False
    if str(merged_job.get("status", "")).strip().lower() != "completed":
        return False
    current_state = str(_metadata_for_job(current).get("reconciliationState", "")).strip().lower()
    merged_state = str(_metadata_for_job(merged_job).get("reconciliationState", "")).strip().lower()
    return (
        current_state not in RECONCILIATION_READY_STATES
        and merged_state in RECONCILIATION_READY_STATES
    )


RECONCILIATION_PENDING_STATES = {"pending", "stale"}
MERGED_RECONCILIATION_STATES = RECONCILIATION_READY_STATES
VALID_DEPENDENCY_RESOLUTION_POLICIES = {"completed", "merged"}


def _load_env_file(path: Path) -> Dict[str, str]:
    env: Dict[str, str] = {}
    if not path.exists():
        return env

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip()
    return env


def _resolve_supabase_env() -> Dict[str, str]:
    env = dict(os.environ)
    repo_root = Path(__file__).resolve().parent.parent

    candidate_paths = []
    if configured := env.get("SUPABASE_ENV_FILE", "").strip():
        candidate_paths.append(Path(configured).expanduser())
    candidate_paths.append(Path.cwd() / ".env.supabase")
    candidate_paths.append(repo_root / ".env.supabase")

    for path in candidate_paths:
        if path.exists():
            env.update(_load_env_file(path))
            break

    return env


def get_supabase_client():
    global _supabase_client, _supabase_ready
    if _supabase_ready:
        return _supabase_client

    _supabase_ready = True
    try:
        from supabase import create_client
        from supabase.lib.client_options import SyncClientOptions
        import httpx
    except Exception as exc:
        repo_root = Path(__file__).resolve().parent.parent
        original_sys_path = list(sys.path)
        try:
            # The repo contains a local `supabase/` directory for infra assets.
            # Remove the repo root temporarily so we can import the real client package.
            sys.path = [
                entry for entry in sys.path
                if Path(entry or ".").resolve() != repo_root.resolve()
            ]
            from supabase import create_client  # type: ignore
            from supabase.lib.client_options import SyncClientOptions  # type: ignore
            import httpx  # type: ignore
            logger.info("Loaded Supabase client after bypassing repo-local supabase directory shadow")
        except Exception as retry_exc:
            logger.warning(
                "Supabase client library unavailable after shadow-bypass attempt: %s (initial import: %s)",
                retry_exc,
                exc,
            )
            _supabase_client = None
            return None
        finally:
            sys.path = original_sys_path

    env = _resolve_supabase_env()
    url = env.get("SUPABASE_URL", "").strip()
    key = env.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not url or not key:
        logger.warning("Supabase credentials not configured")
        _supabase_client = None
        return None

    try:
        options = SyncClientOptions(httpx_client=httpx.Client(timeout=120.0))
        _supabase_client = create_client(url, key, options=options)
    except Exception as exc:
        logger.warning(f"Failed to initialize Supabase client: {exc}")
        _supabase_client = None
    return _supabase_client


def coordination_store_available() -> bool:
    return get_supabase_client() is not None or _supabase_rest_available()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_metadata(metadata: Any) -> Dict[str, Any]:
    return dict(metadata) if isinstance(metadata, dict) else {}


def _file_scope_looks_code_bearing(file_scope: List[Any]) -> bool:
    for raw_path in file_scope:
        if not isinstance(raw_path, str):
            continue
        normalized = raw_path.replace("\\", "/").strip().lower()
        if not normalized:
            continue
        if normalized.startswith("docs/") or normalized.endswith((".md", ".rst", ".txt")):
            continue
        return True
    return False


def infer_coordination_dependency_resolution_policy(job: Dict[str, Any]) -> str:
    metadata = _normalize_metadata(job.get("metadata"))
    explicit = str(metadata.get("dependencyResolutionPolicy", "")).strip().lower()
    if explicit in VALID_DEPENDENCY_RESOLUTION_POLICIES:
        return explicit

    depends_on = job.get("dependsOn")
    if not isinstance(depends_on, list):
        depends_on = metadata.get("dependsOn")
    if not isinstance(depends_on, list) or not depends_on:
        return "completed"

    file_scope = job.get("fileScope")
    if not isinstance(file_scope, list):
        file_scope = metadata.get("fileScope", [])
    if isinstance(file_scope, list) and _file_scope_looks_code_bearing(file_scope):
        return "merged"
    return "completed"


def _get_supabase_rest_config() -> Optional[Dict[str, str]]:
    env = _resolve_supabase_env()
    url = env.get("SUPABASE_URL", "").strip().rstrip("/")
    key = env.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not url or not key:
        return None
    return {
        "rest_url": f"{url}/rest/v1",
        "key": key,
    }


def _supabase_rest_available() -> bool:
    return _get_supabase_rest_config() is not None


def _postgrest_request(
    method: str,
    table: str,
    *,
    params: Optional[Dict[str, str]] = None,
    payload: Optional[Dict[str, Any]] = None,
    prefer: Optional[str] = None,
) -> Optional[List[Dict[str, Any]]]:
    config = _get_supabase_rest_config()
    if not config:
        return None

    query = ""
    if params:
        query = "?" + parse.urlencode(params, safe="(),.*")

    req = request.Request(
        f"{config['rest_url']}/{table}{query}",
        method=method,
        headers={
            "apikey": config["key"],
            "Authorization": f"Bearer {config['key']}",
            "Content-Type": "application/json",
            **({"Prefer": prefer} if prefer else {}),
        },
        data=json.dumps(payload).encode("utf-8") if payload is not None else None,
    )

    try:
        with request.urlopen(req) as response:
            body = response.read().decode("utf-8")
            return json.loads(body) if body else []
    except error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="ignore")
        logger.error("Supabase REST request failed for %s %s: %s %s", method, table, exc.code, details)
        return None
    except Exception as exc:
        logger.error("Supabase REST request failed for %s %s: %s", method, table, exc)
        return None


def create_coordination_sprint(
    *,
    sprint_id: str,
    title: str,
    description: str,
    status: str = "active",
    source: str = "collect-workflow",
    metadata: Optional[Dict[str, Any]] = None,
) -> bool:
    client = get_supabase_client()

    now = _utc_now()
    payload = {
        "sprint_id": sprint_id,
        "title": title,
        "description": description,
        "status": status,
        "source": source,
        "metadata": metadata or {},
        "created_at": now,
        "updated_at": now,
    }
    if not client:
        rows = _postgrest_request(
            "POST",
            "coordination_sprints",
            payload=payload,
            prefer="resolution=merge-duplicates,return=representation",
        )
        return rows is not None
    try:
        client.table("coordination_sprints").upsert(payload).execute()
        return True
    except Exception as exc:
        logger.error(f"Failed to create coordination_sprint {sprint_id}: {exc}")
        return False


def get_coordination_sprint(sprint_id: str) -> Optional[Dict[str, Any]]:
    client = get_supabase_client()
    if not client:
        rows = _postgrest_request(
            "GET",
            "coordination_sprints",
            params={"select": "*", "sprint_id": f"eq.{sprint_id}", "limit": "1"},
        )
        return rows[0] if rows else None
    try:
        response = (
            client.table("coordination_sprints")
            .select("*")
            .eq("sprint_id", sprint_id)
            .limit(1)
            .execute()
        )
        return response.data[0] if response.data else None
    except Exception as exc:
        logger.error(f"Failed to load coordination_sprint {sprint_id}: {exc}")
        return None


def update_coordination_sprint(sprint_id: str, updates: Dict[str, Any]) -> bool:
    client = get_supabase_client()

    current = get_coordination_sprint(sprint_id)
    merged_updates = dict(updates)
    if isinstance(current.get("metadata"), dict) if current else False:
        incoming_metadata = updates.get("metadata")
        if isinstance(incoming_metadata, dict):
            merged_updates["metadata"] = {
                **current["metadata"],
                **incoming_metadata,
            }
    merged_updates["updated_at"] = _utc_now()

    if not client:
        rows = _postgrest_request(
            "PATCH",
            "coordination_sprints",
            params={"sprint_id": f"eq.{sprint_id}"},
            payload=merged_updates,
            prefer="return=representation",
        )
        return rows is not None
    try:
        client.table("coordination_sprints").update(merged_updates).eq("sprint_id", sprint_id).execute()
        return True
    except Exception as exc:
        logger.error(f"Failed to update coordination_sprint {sprint_id}: {exc}")
        return False


def create_coordination_job(
    *,
    job_id: str,
    sprint_id: Optional[str],
    title: str,
    description: str,
    priority: str,
    status: str,
    complexity: str,
    required_skills: Optional[List[str]] = None,
    preferred_domain: Optional[str] = None,
    evidence_refs: Optional[List[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> bool:
    client = get_supabase_client()

    now = _utc_now()
    payload = {
        "job_id": job_id,
        "sprint_id": sprint_id,
        "title": title,
        "description": description,
        "priority": priority,
        "status": status,
        "required_skills": required_skills or [],
        "preferred_domain": preferred_domain,
        "estimated_complexity": complexity,
        "evidence_refs": evidence_refs or [],
        "metadata": metadata or {},
        "created_at": now,
        "updated_at": now,
    }
    if not client:
        rows = _postgrest_request(
            "POST",
            "coordination_jobs",
            payload=payload,
            prefer="resolution=merge-duplicates,return=representation",
        )
        return rows is not None
    try:
        client.table("coordination_jobs").upsert(payload).execute()
        return True
    except Exception as exc:
        logger.error(f"Failed to create coordination_job {job_id}: {exc}")
        return False


def create_coordination_job_dependency(*, job_id: str, depends_on_job_id: str) -> bool:
    """Persist a canonical job dependency edge."""
    client = get_supabase_client()
    payload = {
        "job_id": job_id,
        "depends_on_job_id": depends_on_job_id,
        "created_at": _utc_now(),
    }
    if not client:
        rows = _postgrest_request(
            "POST",
            "coordination_job_dependencies",
            payload=payload,
            prefer="resolution=merge-duplicates,return=representation",
        )
        return rows is not None
    try:
        client.table("coordination_job_dependencies").upsert(payload).execute()
        return True
    except Exception as exc:
        logger.error(
            "Failed to create coordination_job_dependency %s -> %s: %s",
            job_id,
            depends_on_job_id,
            exc,
        )
        return False


def _list_coordination_job_dependencies(
    *,
    job_id: Optional[str] = None,
    depends_on_job_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Read canonical dependency edges from Supabase REST.

    This helper is intentionally fail-closed: if the dependency table cannot be
    read, callers receive an empty list and should avoid promoting jobs.
    """
    if job_id is None and depends_on_job_id is None:
        return []

    params: Dict[str, str] = {"select": "job_id,depends_on_job_id,created_at"}
    if job_id is not None:
        params["job_id"] = f"eq.{job_id}"
    if depends_on_job_id is not None:
        params["depends_on_job_id"] = f"eq.{depends_on_job_id}"

    rows = _postgrest_request("GET", "coordination_job_dependencies", params=params)
    return rows or []


def _blocked_job_dependencies_are_completed(blocked_job: Dict[str, Any]) -> tuple[bool, List[str]]:
    job_id = str(blocked_job.get("job_id", "")).strip()
    if not job_id:
        return False, []

    dependency_rows = _list_coordination_job_dependencies(job_id=job_id)
    if not dependency_rows:
        return False, []

    dependency_policy = infer_coordination_dependency_resolution_policy(blocked_job)
    resolved_dependency_ids: List[str] = []
    for dependency_row in dependency_rows:
        dependency_id = str(dependency_row["depends_on_job_id"])
        dependency_job = get_coordination_job(dependency_id)
        if dependency_job is None or dependency_job.get("status") != "completed":
            return False, []
        if dependency_policy == "merged":
            dependency_metadata = _normalize_metadata(dependency_job.get("metadata"))
            if dependency_metadata.get("reconciliationState") not in MERGED_RECONCILIATION_STATES:
                return False, []
        resolved_dependency_ids.append(dependency_id)

    return True, resolved_dependency_ids


def promote_coordination_jobs_with_resolved_dependencies(
    completed_job_id: Optional[str] = None,
) -> List[str]:
    """Promote blocked jobs to ready once all canonical dependencies complete."""
    blocked_jobs: List[Dict[str, Any]] = []

    if completed_job_id is not None:
        dependent_rows = _list_coordination_job_dependencies(depends_on_job_id=completed_job_id)
        dependent_ids = sorted({str(row["job_id"]) for row in dependent_rows})
        for dependent_id in dependent_ids:
            dependent_job = get_coordination_job(dependent_id)
            if dependent_job is not None:
                blocked_jobs.append(dependent_job)
    else:
        blocked_jobs = list_coordination_jobs_by_status(["blocked"])

    promoted_job_ids: List[str] = []
    for blocked_job in blocked_jobs:
        job_id = str(blocked_job.get("job_id", "")).strip()
        if not job_id or blocked_job.get("status") != "blocked":
            continue

        dependencies_completed, resolved_dependency_ids = _blocked_job_dependencies_are_completed(blocked_job)
        if not dependencies_completed:
            continue

        metadata = _normalize_metadata(blocked_job.get("metadata"))
        ready_at = _utc_now()
        metadata_update: Dict[str, Any] = {
            **metadata,
            "unblockedAt": ready_at,
            "unblockedBy": "coordination-dependency-resolver",
            "resolvedDependencyIds": resolved_dependency_ids,
            "dependencyResolutionPolicy": infer_coordination_dependency_resolution_policy(blocked_job),
        }
        if completed_job_id is not None:
            metadata_update["resolvedFromJobId"] = completed_job_id

        updated = update_coordination_job(
            job_id,
            {
                "status": "ready",
                "metadata": metadata_update,
            },
        )
        if not updated:
            continue

        payload: Dict[str, Any] = {
            "readyAt": ready_at,
            "resolvedDependencyIds": resolved_dependency_ids,
            "dependencyResolutionPolicy": infer_coordination_dependency_resolution_policy(blocked_job),
        }
        if completed_job_id is not None:
            payload["resolvedFromJobId"] = completed_job_id
        create_coordination_job_event(
            job_id=job_id,
            event_type="dependencies_resolved",
            actor="coordination-dependency-resolver",
            payload=payload,
        )
        promoted_job_ids.append(job_id)

    return promoted_job_ids


def create_coordination_job_event(
    *,
    job_id: str,
    event_type: str,
    actor: str,
    payload: Optional[Dict[str, Any]] = None,
) -> bool:
    """Append an immutable coordination job event.

    Event writes are best-effort at runtime, but should fail closed inside any
    caller that treats auditability as a hard requirement.
    """
    client = get_supabase_client()
    event_payload = {
        "job_id": job_id,
        "event_type": event_type,
        "actor": actor,
        "payload": payload or {},
        "created_at": _utc_now(),
    }
    if not client:
        rows = _postgrest_request(
            "POST",
            "coordination_job_events",
            payload=event_payload,
            prefer="return=representation",
        )
        return rows is not None
    try:
        client.table("coordination_job_events").insert(event_payload).execute()
        return True
    except Exception as exc:
        logger.error(
            "Failed to create coordination_job_event %s for %s: %s",
            event_type,
            job_id,
            exc,
        )
        return False


def get_coordination_job(job_id: str) -> Optional[Dict[str, Any]]:
    client = get_supabase_client()
    if not client:
        rows = _postgrest_request(
            "GET",
            "coordination_jobs",
            params={"select": "*", "job_id": f"eq.{job_id}", "limit": "1"},
        )
        return rows[0] if rows else None
    try:
        response = (
            client.table("coordination_jobs")
            .select("*")
            .eq("job_id", job_id)
            .limit(1)
            .execute()
        )
        return response.data[0] if response.data else None
    except Exception as exc:
        logger.error(f"Failed to load coordination_job {job_id}: {exc}")
        return None


def update_coordination_job(job_id: str, updates: Dict[str, Any]) -> bool:
    client = get_supabase_client()
    current = get_coordination_job(job_id)
    merged_updates = dict(updates)
    if isinstance(current.get("metadata"), dict) if current else False:
        incoming_metadata = updates.get("metadata")
        if isinstance(incoming_metadata, dict):
            merged_updates["metadata"] = {
                **current["metadata"],
                **incoming_metadata,
            }
    merged_updates["updated_at"] = _utc_now()
    merged_job = {
        **(current or {}),
        **merged_updates,
        "job_id": job_id,
        "metadata": _normalize_metadata(merged_updates.get("metadata")),
    }
    should_promote_dependents = (
        (
            not _job_satisfies_dependency_gate(current)
            and _job_satisfies_dependency_gate(merged_job)
        )
        or _reconciliation_dependency_gate_became_ready(current, merged_job)
    )

    if not client:
        rows = _postgrest_request(
            "PATCH",
            "coordination_jobs",
            params={"job_id": f"eq.{job_id}"},
            payload=merged_updates,
            prefer="return=representation",
        )
        if rows is None:
            return False
        if should_promote_dependents:
            promote_coordination_jobs_with_resolved_dependencies(job_id)
        return True
    try:
        client.table("coordination_jobs").update(merged_updates).eq("job_id", job_id).execute()
        if should_promote_dependents:
            promote_coordination_jobs_with_resolved_dependencies(job_id)
        return True
    except Exception as exc:
        logger.error(f"Failed to update coordination_job {job_id}: {exc}")
        return False


def transition_coordination_job_status(
    job_id: str,
    *,
    from_statuses: List[str],
    to_status: str,
    metadata_updates: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Atomically move a job between canonical statuses via PostgREST filters."""
    if not from_statuses:
        return None

    current = get_coordination_job(job_id)
    if current is None or current.get("status") not in from_statuses:
        return None

    merged_metadata = dict(current.get("metadata") or {})
    if metadata_updates:
        merged_metadata.update(metadata_updates)

    rows = _postgrest_request(
        "PATCH",
        "coordination_jobs",
        params={
            "job_id": f"eq.{job_id}",
            "status": f"in.({','.join(from_statuses)})",
        },
        payload={
            "status": to_status,
            "metadata": merged_metadata,
            "updated_at": _utc_now(),
        },
        prefer="return=representation",
    )
    return rows[0] if rows else None


def list_active_coordination_sprints() -> List[Dict[str, Any]]:
    client = get_supabase_client()
    if not client:
        rows = _postgrest_request(
            "GET",
            "coordination_sprints",
            params={"select": "*", "status": "eq.active"},
        )
        return rows or []
    try:
        response = (
            client.table("coordination_sprints")
            .select("*")
            .eq("status", "active")
            .execute()
        )
        return response.data or []
    except Exception as exc:
        logger.error(f"Failed to list active coordination_sprints: {exc}")
        return []


def list_ready_coordination_jobs(active_sprint_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    client = get_supabase_client()

    if not client:
        params = {"select": "*", "status": "eq.ready"}
        if active_sprint_ids:
            joined = ",".join(active_sprint_ids)
            params["sprint_id"] = f"in.({joined})"
        rows = _postgrest_request("GET", "coordination_jobs", params=params)
        return rows or []
    try:
        query = client.table("coordination_jobs").select("*").eq("status", "ready")
        if active_sprint_ids:
            query = query.in_("sprint_id", active_sprint_ids)
        response = query.execute()
        return response.data or []
    except Exception as exc:
        logger.error(f"Failed to list ready coordination_jobs: {exc}")
        return []


def list_coordination_jobs_by_status(
    statuses: List[str],
    *,
    active_sprint_ids: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Return coordination jobs matching any status in `statuses`."""
    if not statuses:
        return []

    client = get_supabase_client()
    joined_statuses = ",".join(statuses)

    if not client:
        params = {"select": "*", "status": f"in.({joined_statuses})"}
        if active_sprint_ids:
            params["sprint_id"] = f"in.({','.join(active_sprint_ids)})"
        rows = _postgrest_request("GET", "coordination_jobs", params=params)
        return rows or []

    try:
        query = client.table("coordination_jobs").select("*").in_("status", statuses)
        if active_sprint_ids:
            query = query.in_("sprint_id", active_sprint_ids)
        response = query.execute()
        return response.data or []
    except Exception as exc:
        logger.error(
            "Failed to list coordination_jobs for statuses %s: %s",
            statuses,
            exc,
        )
        return []


def list_coordination_jobs_needing_audit(
    active_sprint_ids: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Return jobs that have work/PR metadata and still require audit."""
    return list_coordination_jobs_by_status(
        ["pr_open", "awaiting_audit"],
        active_sprint_ids=active_sprint_ids,
    )


def list_coordination_jobs_needing_reconciliation(
    active_sprint_ids: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    jobs = list_coordination_jobs_by_status(
        ["completed"],
        active_sprint_ids=active_sprint_ids,
    )
    pending_jobs: List[Dict[str, Any]] = []
    for job in jobs:
        metadata = _normalize_metadata(job.get("metadata"))
        reconciliation_state = str(metadata.get("reconciliationState", "")).strip().lower()
        if not reconciliation_state or reconciliation_state in RECONCILIATION_PENDING_STATES:
            pending_jobs.append(job)
    return pending_jobs


def list_coordination_jobs_for_sprint(sprint_id: str) -> List[Dict[str, Any]]:
    client = get_supabase_client()
    if not client:
        rows = _postgrest_request(
            "GET",
            "coordination_jobs",
            params={"select": "*", "sprint_id": f"eq.{sprint_id}"},
        )
        return rows or []

    try:
        response = (
            client.table("coordination_jobs")
            .select("*")
            .eq("sprint_id", sprint_id)
            .execute()
        )
        return response.data or []
    except Exception as exc:
        logger.error(f"Failed to list coordination_jobs for sprint {sprint_id}: {exc}")
        return []


def create_coordination_dispatch_run(
    *,
    sprint_id: Optional[str],
    trigger_source: str,
    status: str,
    payload: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    now = _utc_now()
    rows = _postgrest_request(
        "POST",
        "coordination_dispatch_runs",
        payload={
            "sprint_id": sprint_id,
            "trigger_source": trigger_source,
            "status": status,
            "payload": payload or {},
            "created_at": now,
            "updated_at": now,
        },
        prefer="return=representation",
    )
    return rows[0] if rows else None


def update_coordination_dispatch_run(
    dispatch_run_id: int,
    updates: Dict[str, Any],
) -> bool:
    current_rows = _postgrest_request(
        "GET",
        "coordination_dispatch_runs",
        params={"select": "*", "dispatch_run_id": f"eq.{dispatch_run_id}", "limit": "1"},
    )
    current = current_rows[0] if current_rows else None
    merged_updates = dict(updates)
    if current and isinstance(current.get("payload"), dict):
        incoming_payload = updates.get("payload")
        if isinstance(incoming_payload, dict):
            merged_updates["payload"] = {
                **current["payload"],
                **incoming_payload,
            }
    merged_updates["updated_at"] = _utc_now()
    rows = _postgrest_request(
        "PATCH",
        "coordination_dispatch_runs",
        params={"dispatch_run_id": f"eq.{dispatch_run_id}"},
        payload=merged_updates,
        prefer="return=representation",
    )
    return rows is not None


def create_coordination_prompt(
    *,
    prompt_id: str,
    name: str,
    purpose: str,
    status: str = "active",
    owner: Optional[str] = None,
    current_version: int = 1,
    tags: Optional[List[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> bool:
    client = get_supabase_client()
    now = _utc_now()
    payload = {
        "prompt_id": prompt_id,
        "name": name,
        "purpose": purpose,
        "status": status,
        "owner": owner,
        "current_version": current_version,
        "tags": tags or [],
        "metadata": metadata or {},
        "created_at": now,
        "updated_at": now,
    }
    if not client:
        rows = _postgrest_request(
            "POST",
            "coordination_prompts",
            payload=payload,
            prefer="resolution=merge-duplicates,return=representation",
        )
        return rows is not None
    try:
        client.table("coordination_prompts").upsert(payload).execute()
        return True
    except Exception as exc:
        logger.error("Failed to create coordination_prompt %s: %s", prompt_id, exc)
        return False


def get_coordination_prompt(prompt_id: str) -> Optional[Dict[str, Any]]:
    client = get_supabase_client()
    if not client:
        rows = _postgrest_request(
            "GET",
            "coordination_prompts",
            params={"select": "*", "prompt_id": f"eq.{prompt_id}", "limit": "1"},
        )
        return rows[0] if rows else None
    try:
        response = (
            client.table("coordination_prompts")
            .select("*")
            .eq("prompt_id", prompt_id)
            .limit(1)
            .execute()
        )
        return response.data[0] if response.data else None
    except Exception as exc:
        logger.error("Failed to load coordination_prompt %s: %s", prompt_id, exc)
        return None


def create_coordination_prompt_version(
    *,
    prompt_id: str,
    version: int,
    system_prompt: str,
    user_template: str,
    variables_schema: Optional[Dict[str, Any]] = None,
    output_contract: Optional[Dict[str, Any]] = None,
    safety_policy: Optional[Dict[str, Any]] = None,
    provider_overrides: Optional[Dict[str, Any]] = None,
    created_by: Optional[str] = None,
) -> bool:
    client = get_supabase_client()
    payload = {
        "prompt_id": prompt_id,
        "version": version,
        "system_prompt": system_prompt,
        "user_template": user_template,
        "variables_schema": variables_schema or {},
        "output_contract": output_contract or {},
        "safety_policy": safety_policy or {},
        "provider_overrides": provider_overrides or {},
        "created_by": created_by,
        "created_at": _utc_now(),
    }
    if not client:
        rows = _postgrest_request(
            "POST",
            "coordination_prompt_versions",
            payload=payload,
            prefer="resolution=merge-duplicates,return=representation",
        )
        return rows is not None
    try:
        client.table("coordination_prompt_versions").upsert(payload).execute()
        return True
    except Exception as exc:
        logger.error(
            "Failed to create coordination_prompt_version %s@%s: %s",
            prompt_id,
            version,
            exc,
        )
        return False


def get_coordination_prompt_version(prompt_id: str, version: int) -> Optional[Dict[str, Any]]:
    client = get_supabase_client()
    if not client:
        rows = _postgrest_request(
            "GET",
            "coordination_prompt_versions",
            params={
                "select": "*",
                "prompt_id": f"eq.{prompt_id}",
                "version": f"eq.{version}",
                "limit": "1",
            },
        )
        return rows[0] if rows else None
    try:
        response = (
            client.table("coordination_prompt_versions")
            .select("*")
            .eq("prompt_id", prompt_id)
            .eq("version", version)
            .limit(1)
            .execute()
        )
        return response.data[0] if response.data else None
    except Exception as exc:
        logger.error(
            "Failed to load coordination_prompt_version %s@%s: %s",
            prompt_id,
            version,
            exc,
        )
        return None


def get_latest_coordination_prompt_version(prompt_id: str) -> Optional[Dict[str, Any]]:
    client = get_supabase_client()
    if not client:
        rows = _postgrest_request(
            "GET",
            "coordination_prompt_versions",
            params={
                "select": "*",
                "prompt_id": f"eq.{prompt_id}",
                "order": "version.desc",
                "limit": "1",
            },
        )
        return rows[0] if rows else None
    try:
        response = (
            client.table("coordination_prompt_versions")
            .select("*")
            .eq("prompt_id", prompt_id)
            .order("version", desc=True)
            .limit(1)
            .execute()
        )
        return response.data[0] if response.data else None
    except Exception as exc:
        logger.error("Failed to load latest coordination_prompt_version for %s: %s", prompt_id, exc)
        return None


def create_coordination_prompt_binding(
    *,
    binding_key: str,
    provider: str,
    prompt_id: str,
    prompt_version: Optional[int] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> bool:
    client = get_supabase_client()
    now = _utc_now()
    payload = {
        "binding_key": binding_key,
        "provider": provider,
        "prompt_id": prompt_id,
        "prompt_version": prompt_version,
        "metadata": metadata or {},
        "created_at": now,
        "updated_at": now,
    }
    if not client:
        rows = _postgrest_request(
            "POST",
            "coordination_prompt_bindings",
            payload=payload,
            prefer="resolution=merge-duplicates,return=representation",
        )
        return rows is not None
    try:
        client.table("coordination_prompt_bindings").upsert(payload).execute()
        return True
    except Exception as exc:
        logger.error(
            "Failed to create coordination_prompt_binding %s (%s): %s",
            binding_key,
            provider,
            exc,
        )
        return False


def get_coordination_prompt_binding(binding_key: str, provider: str) -> Optional[Dict[str, Any]]:
    client = get_supabase_client()
    if not client:
        rows = _postgrest_request(
            "GET",
            "coordination_prompt_bindings",
            params={
                "select": "*",
                "binding_key": f"eq.{binding_key}",
                "provider": f"eq.{provider}",
                "limit": "1",
            },
        )
        return rows[0] if rows else None
    try:
        response = (
            client.table("coordination_prompt_bindings")
            .select("*")
            .eq("binding_key", binding_key)
            .eq("provider", provider)
            .limit(1)
            .execute()
        )
        return response.data[0] if response.data else None
    except Exception as exc:
        logger.error(
            "Failed to load coordination_prompt_binding %s (%s): %s",
            binding_key,
            provider,
            exc,
        )
        return None


def create_coordination_prompt_run(
    *,
    run_id: str,
    prompt_id: str,
    prompt_version: int,
    binding_key: Optional[str],
    provider: str,
    model: Optional[str],
    variables: Optional[Dict[str, Any]] = None,
    render_metadata: Optional[Dict[str, Any]] = None,
    output_summary: str = "",
    status: str = "rendered",
    created_by: Optional[str] = None,
) -> bool:
    client = get_supabase_client()
    payload = {
        "run_id": run_id,
        "prompt_id": prompt_id,
        "prompt_version": prompt_version,
        "binding_key": binding_key,
        "provider": provider,
        "model": model,
        "variables": variables or {},
        "render_metadata": render_metadata or {},
        "output_summary": output_summary,
        "status": status,
        "created_by": created_by,
        "created_at": _utc_now(),
    }
    if not client:
        rows = _postgrest_request(
            "POST",
            "coordination_prompt_runs",
            payload=payload,
            prefer="resolution=merge-duplicates,return=representation",
        )
        return rows is not None
    try:
        client.table("coordination_prompt_runs").upsert(payload).execute()
        return True
    except Exception as exc:
        logger.error("Failed to create coordination_prompt_run %s: %s", run_id, exc)
        return False
