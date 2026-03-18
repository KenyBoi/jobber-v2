#!/usr/bin/env python3
"""
Repo-owned RAG ingestion bookkeeping helpers.

These helpers intentionally manage canonical Supabase metadata only. They do not
perform embedding generation or external runtime mutations.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional

from workflows.rag_coordination_store import (
    finish_rag_ingestion_run,
    refresh_rag_project_status,
    start_rag_ingestion_run,
    upsert_rag_document,
    replace_rag_document_chunks,
)


def _content_checksum(chunks: List[Dict[str, Any]]) -> str:
    hasher = hashlib.sha256()
    for chunk in chunks:
        hasher.update((chunk.get("content") or "").encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def ingest_rag_document(
    *,
    project_id: str,
    source_uri: str,
    source_type: str,
    chunks: List[Dict[str, Any]],
    path: Optional[str] = None,
    tag_set: Optional[List[str]] = None,
    source_snapshot: Optional[Dict[str, Any]] = None,
    document_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not chunks:
        raise ValueError("chunks is required")

    run = start_rag_ingestion_run(
        project_id=project_id,
        source_type=source_type,
        metadata={"source_uri": source_uri, "source_snapshot": source_snapshot or {}},
    )
    try:
        checksum = _content_checksum(chunks)
        document = upsert_rag_document(
            project_id=project_id,
            source_uri=source_uri,
            source_type=source_type,
            path=path,
            checksum=checksum,
            tag_set=tag_set,
            metadata={
                **(document_metadata or {}),
                "source_snapshot": source_snapshot or {},
                "chunk_count": len(chunks),
            },
        )
        stored_chunks = replace_rag_document_chunks(
            project_id=project_id,
            document_id=document["document_id"],
            chunks=chunks,
        )
        readiness = refresh_rag_project_status(project_id=project_id)
        completed_run = finish_rag_ingestion_run(
            ingestion_run_id=run["ingestion_run_id"],
            status="completed",
            documents_seen=1,
            chunks_written=len(stored_chunks),
            metadata={
                "source_uri": source_uri,
                "checksum": checksum,
                "source_snapshot": source_snapshot or {},
            },
        )
        return {
            "document": document,
            "chunks": stored_chunks,
            "ingestion_run": completed_run,
            "readiness": readiness,
        }
    except Exception as exc:
        finish_rag_ingestion_run(
            ingestion_run_id=run["ingestion_run_id"],
            status="failed",
            documents_seen=0,
            chunks_written=0,
            error_message=str(exc),
            metadata={"source_uri": source_uri},
        )
        raise
