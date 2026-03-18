#!/usr/bin/env python3
"""
A→H Sync Data Models

Core data structures for syncing A2A pool tasks to Hatchet jobs.
Handles serialization of task metadata and Hatchet job IDs.

Classes:
    - HatchetJobMetadata: Metadata stored in A2A task to track Hatchet job creation
    - SyncResult: Result of a single A→H sync operation
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional
from datetime import datetime


@dataclass
class HatchetJobMetadata:
    """Metadata tracking the Hatchet job created for an A2A task.

    Stored in task.metadata['hatchet'] as JSON dict.
    Allows duplicate detection: if hatchetJobId is present, job already created.
    """

    hatchet_job_id: str
    """Unique ID of the Hatchet job (run ID from hatchet.runs.create())."""

    created_at: str
    """ISO timestamp when the job was created."""

    workflow_name: str = "execute_pool_task"
    """Name of the Hatchet workflow to run (default: execute_pool_task)."""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-safe dict for storage in task metadata."""
        return {
            "hatchet_job_id": self.hatchet_job_id,
            "created_at": self.created_at,
            "workflow_name": self.workflow_name,
        }

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "HatchetJobMetadata":
        """Load from JSON dict stored in task metadata."""
        return HatchetJobMetadata(
            hatchet_job_id=data.get("hatchet_job_id", ""),
            created_at=data.get("created_at", ""),
            workflow_name=data.get("workflow_name", "execute_pool_task"),
        )


@dataclass
class SyncResult:
    """Result of a single A2A task → Hatchet job sync operation.

    Tracks whether a job was created, already existed, or failed.
    """

    task_id: str
    """ID of the A2A pool task."""

    task_title: str
    """Human-readable title of the task."""

    success: bool
    """True if sync completed (created or duplicate detected)."""

    hatchet_job_id: Optional[str] = None
    """Job ID if newly created; None if already existed or failed."""

    is_duplicate: bool = False
    """True if job already existed (hatchetJobId was present)."""

    error: Optional[str] = None
    """Error message if sync failed; None if successful."""

    duration_ms: int = 0
    """Time taken to sync (in milliseconds)."""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-safe dict for reporting."""
        return {
            "task_id": self.task_id,
            "task_title": self.task_title,
            "success": self.success,
            "hatchet_job_id": self.hatchet_job_id,
            "is_duplicate": self.is_duplicate,
            "error": self.error,
            "duration_ms": self.duration_ms,
        }

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "SyncResult":
        """Load from JSON dict."""
        return SyncResult(
            task_id=data.get("task_id", ""),
            task_title=data.get("task_title", ""),
            success=data.get("success", False),
            hatchet_job_id=data.get("hatchet_job_id"),
            is_duplicate=data.get("is_duplicate", False),
            error=data.get("error"),
            duration_ms=data.get("duration_ms", 0),
        )


@dataclass
class PoolTaskSnapshot:
    """In-memory snapshot of an A2A pool task for processing.

    Minimal fields extracted from task JSON to avoid repeated disk reads.
    """

    task_id: str
    """ID of the task."""

    sprint_id: str
    """ID of the sprint containing this task."""

    title: str
    """Human-readable title."""

    status: str
    """Current status: ready, claimed, working, completed, failed."""

    agent_name: str
    """Agent assigned to this task."""

    description: str
    """Detailed description of the task."""

    input_data: Dict[str, Any] = field(default_factory=dict)
    """Input parameters for the task."""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """Custom metadata dict (may contain hatchet info)."""

    priority: int = 5
    """Priority level (lower number = higher priority)."""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-safe dict."""
        return {
            "id": self.task_id,
            "sprintId": self.sprint_id,
            "title": self.title,
            "status": self.status,
            "agentName": self.agent_name,
            "description": self.description,
            "input": self.input_data,
            "metadata": self.metadata,
            "priority": self.priority,
        }

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "PoolTaskSnapshot":
        """Load from task JSON dict."""
        return PoolTaskSnapshot(
            task_id=data.get("id") or data.get("taskId", ""),
            sprint_id=data.get("sprintId", ""),
            title=data.get("title", ""),
            status=data.get("status", "ready"),
            agent_name=data.get("agentName", ""),
            description=data.get("description", ""),
            input_data=data.get("input", {}),
            metadata=data.get("metadata", {}),
            priority=data.get("priority", 5),
        )
