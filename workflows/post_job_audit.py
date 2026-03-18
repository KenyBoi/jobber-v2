#!/usr/bin/env python3
"""Pure post-job audit helpers for PR-backed completion."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional


AUDIT_MIN_OUTPUT_LENGTH = int(os.getenv("AUDIT_MIN_OUTPUT_LENGTH", "200"))
AUDIT_GHOST_MARKERS = [
    "Untitled",
    "Task not found",
    "task_id required",
    "no inline data, no local file",
    "claude CLI not found",
]
AUDIT_NO_CHANGE_MARKERS = [
    "no code changes were needed",
    "no changes were needed",
    "already present in the codebase",
    "already resolved",
    "already fixed",
]


def audit_result_payload(result: Dict[str, Any]) -> tuple[bool, str]:
    """Validate a task result is genuine work, not a ghost completion."""
    status = result.get("status", "")
    output = result.get("output", "")
    error = result.get("error", "")
    task_title = result.get("task_title", "")

    if status == "failed":
        return True, "failed-task"
    if status != "completed":
        return False, f"unexpected-status:{status}"

    check_text = f"{output} {task_title} {error}".lower()
    for marker in AUDIT_GHOST_MARKERS:
        if marker.lower() in check_text:
            return False, f"ghost-marker:{marker}"

    if len(output.strip()) < AUDIT_MIN_OUTPUT_LENGTH:
        return False, f"output-too-short:{len(output.strip())}chars"

    return True, "valid"


def audit_changed_files_against_scope(
    changed_files: List[str],
    file_scope: List[str],
) -> tuple[bool, str]:
    if not file_scope:
        return True, "no-file-scope"

    normalized_changes = {path.replace("\\", "/") for path in changed_files}
    normalized_scope = [path.replace("\\", "/") for path in file_scope if path]
    if not normalized_changes:
        return False, "no-changed-files"

    for changed in normalized_changes:
        for scope in normalized_scope:
            if changed == scope or changed.endswith(f"/{scope}") or scope in changed:
                return True, "scope-match"
    return False, "changed-files-outside-scope"


def run_post_job_audit(
    *,
    task_id: str,
    task: Dict[str, Any],
    output: str,
    pr_metadata: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Audit a completed build before allowing terminal completion."""
    metadata = task.get("metadata", {}) if isinstance(task.get("metadata"), dict) else {}
    file_scope = task.get("fileScope") or metadata.get("fileScope", [])
    changed_files = list((pr_metadata or {}).get("changed_files") or [])
    pr_url = (pr_metadata or {}).get("pr_url")
    commit_sha = (pr_metadata or {}).get("commit_sha")

    if not pr_url or not commit_sha:
        return {
            "status": "audit_failed",
            "reason": "missing-pr-metadata",
            "summary": "Build succeeded but did not produce required PR metadata.",
        }

    audit_ok, audit_reason = audit_result_payload(
        {
            "status": "completed",
            "task_id": task_id,
            "task_title": task.get("title", ""),
            "output": output,
        }
    )
    if not audit_ok:
        return {
            "status": "audit_failed",
            "reason": audit_reason,
            "summary": "Completion output failed the ghost-completion audit.",
        }

    lowered_output = output.lower()
    if any(marker in lowered_output for marker in AUDIT_NO_CHANGE_MARKERS):
        return {
            "status": "needs_review",
            "reason": "summary-claims-no-change",
            "summary": "Worker reported no-change or already-fixed language; human review required.",
        }

    scope_ok, scope_reason = audit_changed_files_against_scope(changed_files, file_scope)
    if not scope_ok:
        return {
            "status": "audit_failed",
            "reason": scope_reason,
            "summary": "Changed files do not satisfy the declared task file scope.",
        }

    acceptance_criteria = metadata.get("acceptanceCriteria", [])
    return {
        "status": "completed",
        "reason": "audit-passed",
        "summary": "PR metadata, output, and changed files passed post-job audit.",
        "checked": {
            "pr_url": pr_url,
            "commit_sha": commit_sha,
            "changed_files": changed_files,
            "file_scope": file_scope,
            "acceptance_criteria_count": len(acceptance_criteria),
        },
    }
