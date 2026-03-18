#!/usr/bin/env python3
"""
Canonical Supabase-backed helpers for repo-owned RAG metadata.

These helpers intentionally stop at schema/store metadata. Retrieval execution,
ingestion orchestration, and evaluation are downstream workstreams.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from workflows.coordination_store import get_supabase_client

logger = logging.getLogger("rag_coordination_store")

VALID_BACKEND_MODES = {"local", "supabase"}
VALID_READINESS_STATUSES = {"ready", "blocked", "degraded"}
VALID_FRESHNESS_STATUSES = {"fresh", "stale", "unknown"}
VALID_INGESTION_STATUSES = {"running", "completed", "failed", "cancelled"}
DEFAULT_RAG_FRESHNESS_WINDOW_HOURS = 24


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _require_supabase_client():
    client = get_supabase_client()
    if client is None:
        raise RuntimeError(
            "Supabase connection error: canonical RAG store requires SUPABASE_URL "
            "and SUPABASE_SERVICE_ROLE_KEY."
        )
    return client


def _validate_enum(value: str, *, allowed: set[str], field: str) -> str:
    normalized = (value or "").strip()
    if normalized not in allowed:
        raise ValueError(f"{field} must be one of {sorted(allowed)}")
    return normalized


def _ensure_project_id(project_id: str) -> str:
    normalized = (project_id or "").strip()
    if not normalized:
        raise ValueError("project_id is required")
    return normalized


def get_rag_project(project_id: str) -> Optional[Dict[str, Any]]:
    client = _require_supabase_client()
    normalized_project_id = _ensure_project_id(project_id)
    try:
        response = (
            client.table("rag_projects")
            .select("*")
            .eq("project_id", normalized_project_id)
            .limit(1)
            .execute()
        )
    except Exception as exc:
        raise RuntimeError(f"Supabase connection error: failed to load rag_projects: {exc}") from exc
    return response.data[0] if response.data else None


def upsert_rag_project(
    *,
    project_id: str,
    display_name: str,
    description: str = "",
    backend_mode: str = "supabase",
    readiness_status: str = "blocked",
    freshness_status: str = "unknown",
    source_count: int = 0,
    last_indexed_at: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    readiness_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    client = _require_supabase_client()
    normalized_project_id = _ensure_project_id(project_id)
    normalized_display_name = (display_name or "").strip()
    if not normalized_display_name:
        raise ValueError("display_name is required")
    if source_count < 0:
        raise ValueError("source_count cannot be negative")

    existing = get_rag_project(normalized_project_id)
    now = _utc_now()
    payload = {
        "project_id": normalized_project_id,
        "display_name": normalized_display_name,
        "description": description or "",
        "backend_mode": _validate_enum(
            backend_mode,
            allowed=VALID_BACKEND_MODES,
            field="backend_mode",
        ),
        "readiness_status": _validate_enum(
            readiness_status,
            allowed=VALID_READINESS_STATUSES,
            field="readiness_status",
        ),
        "freshness_status": _validate_enum(
            freshness_status,
            allowed=VALID_FRESHNESS_STATUSES,
            field="freshness_status",
        ),
        "source_count": source_count,
        "last_indexed_at": last_indexed_at,
        "last_checked_at": now,
        "metadata": metadata or {},
        "readiness_metadata": readiness_metadata or {},
        "created_at": existing.get("created_at", now) if existing else now,
        "updated_at": now,
    }
    try:
        response = client.table("rag_projects").upsert(payload).execute()
    except Exception as exc:
        raise RuntimeError(f"Supabase connection error: failed to upsert rag_projects: {exc}") from exc
    return response.data[0] if response.data else payload


def record_rag_backend_readiness(
    *,
    project_id: str,
    backend_mode: str,
    readiness_status: str,
    freshness_status: str,
    blocked_reason: Optional[str] = None,
    source_count: int = 0,
    last_indexed_at: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    project = get_rag_project(project_id)
    display_name = project["display_name"] if project else project_id
    description = project.get("description", "") if project else ""
    readiness_metadata = dict(metadata or {})
    if blocked_reason:
        readiness_metadata["blocked_reason"] = blocked_reason
    return upsert_rag_project(
        project_id=project_id,
        display_name=display_name,
        description=description,
        backend_mode=backend_mode,
        readiness_status=readiness_status,
        freshness_status=freshness_status,
        source_count=source_count,
        last_indexed_at=last_indexed_at,
        metadata=(project or {}).get("metadata", {}),
        readiness_metadata=readiness_metadata,
    )


def get_rag_backend_readiness(project_id: str) -> Optional[Dict[str, Any]]:
    project = get_rag_project(project_id)
    if not project:
        return None
    readiness_metadata = project.get("readiness_metadata") or {}
    return {
        "project_id": project["project_id"],
        "backend_mode": project["backend_mode"],
        "readiness_status": project["readiness_status"],
        "freshness_status": project["freshness_status"],
        "checked_at": project.get("last_checked_at"),
        "last_indexed_at": project.get("last_indexed_at"),
        "source_count": project.get("source_count", 0),
        "blocked_reason": readiness_metadata.get("blocked_reason"),
        "metadata": readiness_metadata,
    }


def list_rag_projects(*, backend_mode: Optional[str] = None) -> List[Dict[str, Any]]:
    client = _require_supabase_client()
    try:
        query = client.table("rag_projects").select("*")
        if backend_mode:
            query = query.eq(
                "backend_mode",
                _validate_enum(
                    backend_mode,
                    allowed=VALID_BACKEND_MODES,
                    field="backend_mode",
                ),
            )
        response = query.order("project_id").execute()
    except Exception as exc:
        raise RuntimeError(f"Supabase connection error: failed to list rag_projects: {exc}") from exc
    return response.data or []


def record_rag_ingestion_run(
    *,
    project_id: str,
    source_type: str,
    status: str,
    documents_seen: int = 0,
    chunks_written: int = 0,
    completed_at: Optional[str] = None,
    error_message: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    ingestion_run_id: Optional[str] = None,
) -> Dict[str, Any]:
    client = _require_supabase_client()
    normalized_project_id = _ensure_project_id(project_id)
    normalized_source_type = (source_type or "").strip()
    if not normalized_source_type:
        raise ValueError("source_type is required")
    if documents_seen < 0 or chunks_written < 0:
        raise ValueError("ingestion counters cannot be negative")

    payload = {
        "project_id": normalized_project_id,
        "source_type": normalized_source_type,
        "status": _validate_enum(
            status,
            allowed=VALID_INGESTION_STATUSES,
            field="status",
        ),
        "documents_seen": documents_seen,
        "chunks_written": chunks_written,
        "completed_at": completed_at,
        "error_message": error_message,
        "metadata": metadata or {},
    }
    if ingestion_run_id:
        payload["ingestion_run_id"] = ingestion_run_id

    try:
        response = client.table("rag_ingestion_runs").insert(payload).execute()
    except Exception as exc:
        raise RuntimeError(
            f"Supabase connection error: failed to insert rag_ingestion_runs: {exc}"
        ) from exc
    row = response.data[0] if response.data else payload
    logger.info(
        "Recorded RAG ingestion run for %s (%s, %s docs, %s chunks)",
        normalized_project_id,
        normalized_source_type,
        documents_seen,
        chunks_written,
    )
    return row


def _ensure_iso8601(timestamp: Optional[str], *, field: str) -> Optional[str]:
    if timestamp is None:
        return None
    normalized = (timestamp or "").strip()
    if not normalized:
        return None
    try:
        parsed = datetime.fromisoformat(normalized.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO-8601 timestamp") from exc
    return parsed.astimezone(timezone.utc).isoformat()


def _ensure_non_negative(value: int, *, field: str) -> int:
    if value < 0:
        raise ValueError(f"{field} cannot be negative")
    return value


def get_rag_document(*, project_id: str, source_uri: str) -> Optional[Dict[str, Any]]:
    client = _require_supabase_client()
    normalized_project_id = _ensure_project_id(project_id)
    normalized_source_uri = (source_uri or "").strip()
    if not normalized_source_uri:
        raise ValueError("source_uri is required")
    try:
        response = (
            client.table("rag_documents")
            .select("*")
            .eq("project_id", normalized_project_id)
            .eq("source_uri", normalized_source_uri)
            .limit(1)
            .execute()
        )
    except Exception as exc:
        raise RuntimeError(f"Supabase connection error: failed to load rag_documents: {exc}") from exc
    return response.data[0] if response.data else None


def list_rag_documents(*, project_id: str) -> List[Dict[str, Any]]:
    client = _require_supabase_client()
    normalized_project_id = _ensure_project_id(project_id)
    try:
        response = (
            client.table("rag_documents")
            .select("*")
            .eq("project_id", normalized_project_id)
            .order("source_uri")
            .execute()
        )
    except Exception as exc:
        raise RuntimeError(f"Supabase connection error: failed to list rag_documents: {exc}") from exc
    return response.data or []


def upsert_rag_document(
    *,
    project_id: str,
    source_uri: str,
    source_type: str,
    path: Optional[str] = None,
    checksum: Optional[str] = None,
    tag_set: Optional[List[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    client = _require_supabase_client()
    normalized_project_id = _ensure_project_id(project_id)
    normalized_source_uri = (source_uri or "").strip()
    normalized_source_type = (source_type or "").strip()
    if not normalized_source_uri:
        raise ValueError("source_uri is required")
    if not normalized_source_type:
        raise ValueError("source_type is required")
    existing = get_rag_document(project_id=normalized_project_id, source_uri=normalized_source_uri)
    now = _utc_now()
    payload = {
        "document_id": existing.get("document_id") if existing else None,
        "project_id": normalized_project_id,
        "source_uri": normalized_source_uri,
        "source_type": normalized_source_type,
        "path": (path or "").strip() or None,
        "checksum": (checksum or "").strip() or None,
        "tag_set": tag_set or [],
        "metadata": metadata or {},
        "created_at": existing.get("created_at", now) if existing else now,
        "updated_at": now,
    }
    try:
        response = client.table("rag_documents").upsert(payload).execute()
    except Exception as exc:
        raise RuntimeError(f"Supabase connection error: failed to upsert rag_documents: {exc}") from exc
    return response.data[0] if response.data else payload


def list_rag_chunks(
    *,
    project_id: str,
    path_prefix: Optional[str] = None,
    limit: int = 200,
) -> List[Dict[str, Any]]:
    client = _require_supabase_client()
    normalized_project_id = _ensure_project_id(project_id)
    if limit <= 0:
        raise ValueError("limit must be positive")
    try:
        query = (
            client.table("rag_chunks")
            .select("*")
            .eq("project_id", normalized_project_id)
            .order("updated_at", desc=True)
            .limit(limit)
        )
        if path_prefix:
            normalized_path_prefix = (path_prefix or "").strip()
            if normalized_path_prefix:
                query = query.ilike("path", f"{normalized_path_prefix}%")
        response = query.execute()
    except Exception as exc:
        raise RuntimeError(f"Supabase connection error: failed to list rag_chunks: {exc}") from exc
    return response.data or []


def replace_rag_document_chunks(
    *,
    project_id: str,
    document_id: str,
    chunks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    client = _require_supabase_client()
    normalized_project_id = _ensure_project_id(project_id)
    normalized_document_id = (document_id or "").strip()
    if not normalized_document_id:
        raise ValueError("document_id is required")

    normalized_rows: List[Dict[str, Any]] = []
    for index, chunk in enumerate(chunks):
        content = (chunk.get("content") or "").strip()
        if not content:
            raise ValueError(f"chunks[{index}].content is required")
        chunk_index = chunk.get("chunk_index", index)
        token_count = chunk.get("token_count")
        if token_count is not None:
            _ensure_non_negative(int(token_count), field=f"chunks[{index}].token_count")
        normalized_rows.append(
            {
                "project_id": normalized_project_id,
                "document_id": normalized_document_id,
                "chunk_index": int(chunk_index),
                "content": content,
                "token_count": int(token_count) if token_count is not None else None,
                "path": (chunk.get("path") or "").strip() or None,
                "heading": (chunk.get("heading") or "").strip() or None,
                "metadata": chunk.get("metadata") or {},
            }
        )

    try:
        client.table("rag_chunks").delete().eq("document_id", normalized_document_id).execute()
        if not normalized_rows:
            return []
        response = client.table("rag_chunks").insert(normalized_rows).execute()
    except Exception as exc:
        raise RuntimeError(f"Supabase connection error: failed to replace rag_chunks: {exc}") from exc
    return response.data or []


def start_rag_ingestion_run(
    *,
    project_id: str,
    source_type: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return record_rag_ingestion_run(
        project_id=project_id,
        source_type=source_type,
        status="running",
        metadata=metadata,
    )


def finish_rag_ingestion_run(
    *,
    ingestion_run_id: str,
    status: str,
    documents_seen: int,
    chunks_written: int,
    error_message: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    client = _require_supabase_client()
    normalized_ingestion_run_id = (ingestion_run_id or "").strip()
    if not normalized_ingestion_run_id:
        raise ValueError("ingestion_run_id is required")
    normalized_status = _validate_enum(status, allowed=VALID_INGESTION_STATUSES, field="status")
    _ensure_non_negative(documents_seen, field="documents_seen")
    _ensure_non_negative(chunks_written, field="chunks_written")
    payload = {
        "status": normalized_status,
        "documents_seen": documents_seen,
        "chunks_written": chunks_written,
        "completed_at": _utc_now(),
        "error_message": error_message,
        "metadata": metadata or {},
    }
    try:
        response = (
            client.table("rag_ingestion_runs")
            .update(payload)
            .eq("ingestion_run_id", normalized_ingestion_run_id)
            .execute()
        )
    except Exception as exc:
        raise RuntimeError(
            f"Supabase connection error: failed to update rag_ingestion_runs: {exc}"
        ) from exc
    return response.data[0] if response.data else payload


def record_rag_query_audit(
    *,
    project_id: str,
    query_text: str,
    top_k: int,
    backend_mode: str,
    result_count: int,
    path_prefix: Optional[str] = None,
    source_type: Optional[str] = None,
    tag_filters: Optional[List[str]] = None,
    latency_ms: Optional[int] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    client = _require_supabase_client()
    normalized_query_text = (query_text or "").strip()
    if not normalized_query_text:
        raise ValueError("query_text is required")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    _ensure_non_negative(result_count, field="result_count")
    if latency_ms is not None:
        _ensure_non_negative(latency_ms, field="latency_ms")
    payload = {
        "project_id": _ensure_project_id(project_id),
        "query_text": normalized_query_text,
        "top_k": top_k,
        "path_prefix": (path_prefix or "").strip() or None,
        "source_type": (source_type or "").strip() or None,
        "tag_filters": tag_filters or [],
        "result_count": result_count,
        "backend_mode": _validate_enum(
            backend_mode,
            allowed=VALID_BACKEND_MODES,
            field="backend_mode",
        ),
        "latency_ms": latency_ms,
        "metadata": metadata or {},
    }
    try:
        response = client.table("rag_query_audit").insert(payload).execute()
    except Exception as exc:
        raise RuntimeError(f"Supabase connection error: failed to insert rag_query_audit: {exc}") from exc
    return response.data[0] if response.data else payload


def summarize_rag_project(project_id: str) -> Dict[str, Any]:
    client = _require_supabase_client()
    normalized_project_id = _ensure_project_id(project_id)
    try:
        documents_response = (
            client.table("rag_documents")
            .select("document_id, updated_at", count="exact")
            .eq("project_id", normalized_project_id)
            .execute()
        )
        chunks_response = (
            client.table("rag_chunks")
            .select("chunk_id, updated_at", count="exact")
            .eq("project_id", normalized_project_id)
            .execute()
        )
    except Exception as exc:
        raise RuntimeError(f"Supabase connection error: failed to summarize RAG project: {exc}") from exc
    last_indexed_candidates = [
        row.get("updated_at")
        for row in (documents_response.data or []) + (chunks_response.data or [])
        if row.get("updated_at")
    ]
    last_indexed_at = max(last_indexed_candidates) if last_indexed_candidates else None
    return {
        "project_id": normalized_project_id,
        "document_count": documents_response.count or 0,
        "chunk_count": chunks_response.count or 0,
        "last_indexed_at": last_indexed_at,
    }


def refresh_rag_project_status(
    *,
    project_id: str,
    freshness_window_hours: int = DEFAULT_RAG_FRESHNESS_WINDOW_HOURS,
    blocked_reason: Optional[str] = None,
) -> Dict[str, Any]:
    summary = summarize_rag_project(project_id)
    last_indexed_at = _ensure_iso8601(summary["last_indexed_at"], field="last_indexed_at")

    readiness_status = "ready"
    freshness_status = "fresh"
    effective_blocked_reason = blocked_reason
    if summary["document_count"] <= 0 or summary["chunk_count"] <= 0 or not last_indexed_at:
        readiness_status = "blocked"
        freshness_status = "unknown"
        effective_blocked_reason = effective_blocked_reason or "No indexed RAG corpus is available."
    else:
        last_indexed_dt = datetime.fromisoformat(last_indexed_at.replace("Z", "+00:00"))
        freshness_deadline = datetime.now(timezone.utc) - timedelta(hours=freshness_window_hours)
        if last_indexed_dt < freshness_deadline:
            freshness_status = "stale"
            readiness_status = "degraded"
            effective_blocked_reason = effective_blocked_reason or (
                f"RAG corpus is older than {freshness_window_hours} hours."
            )

    metadata = {
        "document_count": summary["document_count"],
        "chunk_count": summary["chunk_count"],
        "freshness_window_hours": freshness_window_hours,
    }
    return record_rag_backend_readiness(
        project_id=project_id,
        backend_mode="supabase",
        readiness_status=readiness_status,
        freshness_status=freshness_status,
        blocked_reason=effective_blocked_reason,
        source_count=summary["document_count"],
        last_indexed_at=last_indexed_at,
        metadata=metadata,
    )
