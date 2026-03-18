#!/usr/bin/env python3
"""
Canonical repo-owned RAG backend adapter.

This adapter reads retrieval data from the canonical Supabase-backed RAG store
and refuses to serve queries when readiness/freshness requirements are not met.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from typing import Any, Dict, List, Optional

from workflows.rag_coordination_store import (
    get_rag_backend_readiness,
    list_rag_chunks,
    list_rag_documents,
    record_rag_query_audit,
)

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]{3,}")


def _tokenize(text: str) -> Counter[str]:
    return Counter(token.lower() for token in TOKEN_PATTERN.findall(text or ""))


class RagBackendAdapter:
    def __init__(self, *, project_id: str, freshness_statuses: Optional[set[str]] = None) -> None:
        normalized_project_id = (project_id or "").strip()
        if not normalized_project_id:
            raise ValueError("project_id is required")
        self.project_id = normalized_project_id
        self.allowed_freshness_statuses = freshness_statuses or {"fresh"}

    def _require_ready(self) -> Dict[str, Any]:
        readiness = get_rag_backend_readiness(self.project_id)
        if not readiness:
            raise RuntimeError(
                f"Supabase connection error: no RAG readiness metadata found for project '{self.project_id}'."
            )
        if readiness.get("backend_mode") != "supabase":
            raise RuntimeError(
                f"Supabase connection error: project '{self.project_id}' is not configured for the supabase RAG backend."
            )
        if readiness.get("readiness_status") != "ready":
            raise RuntimeError(
                f"Supabase connection error: project '{self.project_id}' readiness is {readiness.get('readiness_status')}."
            )
        freshness_status = readiness.get("freshness_status")
        if freshness_status not in self.allowed_freshness_statuses:
            raise RuntimeError(
                f"Supabase connection error: project '{self.project_id}' freshness is {freshness_status}."
            )
        return readiness

    def query(
        self,
        question: str,
        *,
        top_k: int = 5,
        path_prefix: Optional[str] = None,
        source_type: Optional[str] = None,
        tag_filters: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        normalized_question = (question or "").strip()
        if not normalized_question:
            raise ValueError("question is required")
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        readiness = self._require_ready()
        documents = {
            row["document_id"]: row
            for row in list_rag_documents(project_id=self.project_id)
        }
        chunks = list_rag_chunks(project_id=self.project_id, path_prefix=path_prefix, limit=max(200, top_k * 20))

        query_tokens = _tokenize(normalized_question)
        normalized_tag_filters = {tag.strip() for tag in (tag_filters or []) if tag and tag.strip()}
        scored: List[tuple[float, Dict[str, Any]]] = []
        started = time.perf_counter()

        for chunk in chunks:
            document = documents.get(chunk["document_id"])
            if not document:
                continue
            if source_type and document.get("source_type") != source_type:
                continue
            if normalized_tag_filters:
                document_tags = set(document.get("tag_set") or [])
                if not normalized_tag_filters.issubset(document_tags):
                    continue
            haystack = " ".join(
                [
                    chunk.get("heading") or "",
                    chunk.get("path") or "",
                    chunk.get("content") or "",
                ]
            )
            chunk_tokens = _tokenize(haystack)
            overlap = sum(min(query_tokens[token], chunk_tokens[token]) for token in query_tokens)
            if overlap <= 0:
                continue
            scored.append(
                (
                    float(overlap),
                    {
                        "chunk_id": chunk["chunk_id"],
                        "document_id": chunk["document_id"],
                        "content": chunk["content"],
                        "heading": chunk.get("heading"),
                        "path": chunk.get("path"),
                        "source_uri": document.get("source_uri"),
                        "source_type": document.get("source_type"),
                        "score": float(overlap),
                        "metadata": {
                            "chunk_metadata": chunk.get("metadata") or {},
                            "document_metadata": document.get("metadata") or {},
                            "backend_mode": readiness["backend_mode"],
                        },
                    },
                )
            )

        scored.sort(key=lambda item: item[0], reverse=True)
        results = [row for _, row in scored[:top_k]]
        latency_ms = int((time.perf_counter() - started) * 1000)
        record_rag_query_audit(
            project_id=self.project_id,
            query_text=normalized_question,
            top_k=top_k,
            backend_mode=readiness["backend_mode"],
            result_count=len(results),
            path_prefix=path_prefix,
            source_type=source_type,
            tag_filters=tag_filters,
            latency_ms=latency_ms,
            metadata={"freshness_status": readiness["freshness_status"]},
        )
        return results
