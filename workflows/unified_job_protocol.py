from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class JobPriority(str, Enum):
    S = "S"
    A = "A"
    B = "B"
    C = "C"


class JobComplexity(str, Enum):
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


class JobStatus(str, Enum):
    """
    Canonical job lifecycle states.

    Execution lane (happy path):
      draft -> designed -> ready_for_collect -> ready -> queued -> claimed
      -> in_progress -> pr_open -> awaiting_audit -> completed

    Failure / terminal side paths:
      draft|designed|ready_for_collect|ready|queued|claimed|in_progress
        |awaiting_audit -> failed
      queued|claimed|in_progress -> cancelled
      pr_open|awaiting_audit -> audit_failed | needs_review

    Dependency gate:
      Any status -> blocked (while dependencies unresolved)
      blocked -> ready (once all dependencies satisfy the resolution policy)

    Terminal states (no outgoing transitions):
      completed, failed, cancelled, audit_failed, needs_review
    """

    # Pre-execution planning states
    DRAFT = "draft"
    DESIGNED = "designed"
    READY_FOR_COLLECT = "ready_for_collect"

    # Execution lane
    READY = "ready"
    QUEUED = "queued"
    CLAIMED = "claimed"
    IN_PROGRESS = "in_progress"

    # Post-build audit states
    PR_OPEN = "pr_open"
    AWAITING_AUDIT = "awaiting_audit"

    # Blocking gate (dependency-driven, not execution phase)
    BLOCKED = "blocked"

    # Terminal states — no outgoing transitions
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    AUDIT_FAILED = "audit_failed"
    NEEDS_REVIEW = "needs_review"


# ---------------------------------------------------------------------------
# Terminal states — these have no outgoing edges.  Any caller that tries to
# transition *from* one of these will get a ValueError from UnifiedJob.transition().
# ---------------------------------------------------------------------------
TERMINAL_STATUSES: frozenset[JobStatus] = frozenset(
    {
        JobStatus.COMPLETED,
        JobStatus.FAILED,
        JobStatus.CANCELLED,
        JobStatus.AUDIT_FAILED,
        JobStatus.NEEDS_REVIEW,
    }
)

# Standard failure side-path: most active states can go to failed/cancelled.
_CANCELLABLE: set[JobStatus] = {JobStatus.QUEUED, JobStatus.CLAIMED, JobStatus.IN_PROGRESS}
_FAILABLE: set[JobStatus] = {
    JobStatus.DRAFT,
    JobStatus.DESIGNED,
    JobStatus.READY_FOR_COLLECT,
    JobStatus.READY,
    JobStatus.QUEUED,
    JobStatus.CLAIMED,
    JobStatus.IN_PROGRESS,
    JobStatus.AWAITING_AUDIT,
}

ALLOWED_TRANSITIONS: dict[JobStatus, set[JobStatus]] = {
    # ── Pre-execution planning ──────────────────────────────────────────────
    JobStatus.DRAFT: {
        JobStatus.DESIGNED,
        JobStatus.FAILED,
        JobStatus.CANCELLED,
    },
    JobStatus.DESIGNED: {
        JobStatus.READY_FOR_COLLECT,
        JobStatus.FAILED,
        JobStatus.CANCELLED,
    },
    JobStatus.READY_FOR_COLLECT: {
        JobStatus.READY,
        JobStatus.FAILED,
        JobStatus.CANCELLED,
    },
    # ── Active execution ────────────────────────────────────────────────────
    JobStatus.READY: {
        JobStatus.QUEUED,
        JobStatus.BLOCKED,
        JobStatus.FAILED,
        JobStatus.CANCELLED,
    },
    JobStatus.QUEUED: {
        JobStatus.CLAIMED,
        JobStatus.BLOCKED,
        JobStatus.FAILED,
        JobStatus.CANCELLED,
    },
    JobStatus.CLAIMED: {
        JobStatus.IN_PROGRESS,
        JobStatus.BLOCKED,
        JobStatus.FAILED,
        JobStatus.CANCELLED,
    },
    JobStatus.IN_PROGRESS: {
        JobStatus.PR_OPEN,
        JobStatus.BLOCKED,
        JobStatus.FAILED,
        JobStatus.CANCELLED,
    },
    # ── Post-build audit ────────────────────────────────────────────────────
    JobStatus.PR_OPEN: {
        JobStatus.AWAITING_AUDIT,
        JobStatus.AUDIT_FAILED,   # terminal retirement
        JobStatus.NEEDS_REVIEW,   # terminal retirement
        JobStatus.FAILED,
    },
    JobStatus.AWAITING_AUDIT: {
        JobStatus.COMPLETED,
        JobStatus.AUDIT_FAILED,   # terminal retirement
        JobStatus.NEEDS_REVIEW,   # terminal retirement
        JobStatus.FAILED,
    },
    # ── Dependency gate ─────────────────────────────────────────────────────
    JobStatus.BLOCKED: {
        JobStatus.READY,
        JobStatus.FAILED,
        JobStatus.CANCELLED,
    },
    # ── Terminal states — empty sets enforce finality ───────────────────────
    JobStatus.COMPLETED: set(),
    JobStatus.FAILED: set(),
    JobStatus.CANCELLED: set(),
    JobStatus.AUDIT_FAILED: set(),
    JobStatus.NEEDS_REVIEW: set(),
}


# ---------------------------------------------------------------------------
# Retirement semantics
# ---------------------------------------------------------------------------

class RetirementReason(str, Enum):
    """
    Explicit typed reasons for terminal retirement into AUDIT_FAILED or NEEDS_REVIEW.

    These replace the previous ambiguous "needs_review" churn where a job could
    cycle through review states without a typed cause or definite resolution.
    Every retirement must carry one of these reasons so operators can triage
    the backlog by class rather than by text inspection.
    """

    # Audit-specific failures (land in AUDIT_FAILED)
    QUALITY_GATE_FAILED = "quality_gate_failed"         # acceptance criteria not met
    BUILD_INCOMPLETE = "build_incomplete"               # agent returned partial work
    TEST_FAILURES = "test_failures"                     # CI tests failed on PR
    SCOPE_EXCEEDED = "scope_exceeded"                   # PR touched out-of-scope files
    SECURITY_VIOLATION = "security_violation"           # security gate rejected the PR
    MERGE_CONFLICT = "merge_conflict"                   # unresolvable conflict with base branch

    # Human-review escalations (land in NEEDS_REVIEW)
    AMBIGUOUS_OUTCOME = "ambiguous_outcome"             # audit could not determine pass/fail
    REQUIRES_DOMAIN_EXPERT = "requires_domain_expert"  # output needs human subject-matter review
    POLICY_EXCEPTION_NEEDED = "policy_exception_needed" # result acceptable only with waiver
    DEPENDENCY_SUPERSEDED = "dependency_superseded"    # upstream work invalidated this job
    MANUALLY_ESCALATED = "manually_escalated"           # operator explicitly escalated


# Mapping: retirement reason → canonical terminal status
RETIREMENT_REASON_TO_STATUS: dict[RetirementReason, JobStatus] = {
    RetirementReason.QUALITY_GATE_FAILED:      JobStatus.AUDIT_FAILED,
    RetirementReason.BUILD_INCOMPLETE:         JobStatus.AUDIT_FAILED,
    RetirementReason.TEST_FAILURES:            JobStatus.AUDIT_FAILED,
    RetirementReason.SCOPE_EXCEEDED:           JobStatus.AUDIT_FAILED,
    RetirementReason.SECURITY_VIOLATION:       JobStatus.AUDIT_FAILED,
    RetirementReason.MERGE_CONFLICT:           JobStatus.AUDIT_FAILED,
    RetirementReason.AMBIGUOUS_OUTCOME:        JobStatus.NEEDS_REVIEW,
    RetirementReason.REQUIRES_DOMAIN_EXPERT:   JobStatus.NEEDS_REVIEW,
    RetirementReason.POLICY_EXCEPTION_NEEDED:  JobStatus.NEEDS_REVIEW,
    RetirementReason.DEPENDENCY_SUPERSEDED:    JobStatus.NEEDS_REVIEW,
    RetirementReason.MANUALLY_ESCALATED:       JobStatus.NEEDS_REVIEW,
}


@dataclass(frozen=True, slots=True)
class JobRetirementRecord:
    """
    Immutable record attached when a job transitions to a terminal retirement state
    (AUDIT_FAILED or NEEDS_REVIEW).

    Replaces free-text "needs_review" annotations with a typed, auditable record
    so operators can filter/triage retirement backlog by reason class.
    """

    reason: RetirementReason
    retired_from: JobStatus       # the status the job held before retirement
    retired_to: JobStatus         # the terminal status assigned
    actor: str                    # who or what triggered the retirement
    evidence: str                 # human-readable description of what caused retirement
    context: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.retired_to not in TERMINAL_STATUSES:
            raise ValueError(
                f"retired_to must be a terminal status, got {self.retired_to.value!r}"
            )
        expected_terminal = RETIREMENT_REASON_TO_STATUS[self.reason]
        if self.retired_to != expected_terminal:
            raise ValueError(
                f"reason {self.reason.value!r} maps to {expected_terminal.value!r}, "
                f"but retired_to is {self.retired_to.value!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "reason": self.reason.value,
            "retired_from": self.retired_from.value,
            "retired_to": self.retired_to.value,
            "actor": self.actor,
            "evidence": self.evidence,
            "context": self.context,
        }


# ---------------------------------------------------------------------------
# Core data model
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class JobSource:
    system: str
    ref: str
    label: str | None = None


@dataclass(slots=True)
class JobArtifact:
    kind: str
    uri: str
    label: str | None = None


@dataclass(slots=True)
class UnifiedJob:
    job_id: str
    title: str
    priority: JobPriority
    status: JobStatus
    description: str = ""
    sprint_id: str | None = None
    required_skills: list[str] = field(default_factory=list)
    preferred_domain: str | None = None
    estimated_complexity: str | None = None
    dependencies: list[str] = field(default_factory=list)
    owner: str | None = None
    evidence_refs: list[str] = field(default_factory=list)
    artifacts: list[JobArtifact] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    retirement: JobRetirementRecord | None = None

    def validate(self) -> None:
        if not self.job_id:
            raise ValueError("job_id is required")
        if not self.title:
            raise ValueError("title is required")
        if self.estimated_complexity not in (None, "small", "medium", "large"):
            raise ValueError("estimated_complexity must be one of: small, medium, large")

    def can_transition_to(self, new_status: JobStatus) -> bool:
        return new_status in ALLOWED_TRANSITIONS[self.status]

    def transition(self, new_status: JobStatus) -> None:
        if not self.can_transition_to(new_status):
            raise ValueError(f"invalid transition: {self.status.value} -> {new_status.value}")
        self.status = new_status

    def retire(
        self,
        reason: RetirementReason,
        *,
        actor: str,
        evidence: str,
        context: Optional[dict[str, Any]] = None,
    ) -> None:
        """
        Transition to the terminal retirement state dictated by `reason`.

        Raises ValueError if the current status does not allow retirement to the
        target terminal, or if this job is already retired.
        """
        if self.status in TERMINAL_STATUSES:
            raise ValueError(
                f"job {self.job_id!r} is already in terminal state {self.status.value!r}; "
                "cannot retire again"
            )
        pre_status = self.status
        target = RETIREMENT_REASON_TO_STATUS[reason]
        self.transition(target)
        self.retirement = JobRetirementRecord(
            reason=reason,
            retired_from=pre_status,
            retired_to=target,
            actor=actor,
            evidence=evidence,
            context=context or {},
        )

    def to_record(self) -> dict[str, Any]:
        self.validate()
        record: dict[str, Any] = {
            "job_id": self.job_id,
            "sprint_id": self.sprint_id,
            "title": self.title,
            "description": self.description,
            "priority": self.priority.value,
            "status": self.status.value,
            "required_skills": self.required_skills,
            "preferred_domain": self.preferred_domain,
            "estimated_complexity": self.estimated_complexity,
            "dependencies": self.dependencies,
            "owner": self.owner,
            "evidence_refs": self.evidence_refs,
            "artifacts": [
                {"kind": artifact.kind, "uri": artifact.uri, "label": artifact.label}
                for artifact in self.artifacts
            ],
            "metadata": self.metadata,
        }
        if self.retirement is not None:
            record["retirement"] = self.retirement.to_dict()
        return record

    def to_a2a_task_record(
        self,
        source: "JobSource",
        input_text: str = "",
        file_scope: list[str] | None = None,
        tags: list[str] | None = None,
        suggested_agent: str | None = None,
        created_by: str = "unified-job-protocol",
    ) -> dict[str, Any]:
        """Return a pool task dict compatible with the A2A pool task format."""
        self.validate()
        complexity = self.estimated_complexity
        if hasattr(complexity, "value"):
            complexity = complexity.value
        return {
            "title": self.title,
            "description": self.description,
            "status": self.status.value,
            "priority": self.priority.value,
            "sprintId": self.sprint_id,
            "input": input_text,
            "fileScope": file_scope or [],
            "tags": [t for t in (tags or []) if t],
            "suggestedAgent": suggested_agent,
            "createdBy": created_by,
            "source": {"system": source.system, "ref": source.ref, "label": source.label},
            "dependencies": self.dependencies,
            "metadata": {
                **self.metadata,
                "estimatedComplexity": complexity,
                "requiredSkills": self.required_skills,
                "preferredDomain": self.preferred_domain,
                "evidenceRefs": self.evidence_refs,
            },
        }


# ---------------------------------------------------------------------------
# Dependency helpers
# ---------------------------------------------------------------------------

def dependencies_resolved(job: UnifiedJob, completed_job_ids: set[str]) -> bool:
    return all(dep in completed_job_ids for dep in job.dependencies)


def next_status_for_dependencies(job: UnifiedJob, completed_job_ids: set[str]) -> JobStatus:
    if dependencies_resolved(job, completed_job_ids):
        return JobStatus.READY
    return JobStatus.BLOCKED


# ---------------------------------------------------------------------------
# Retirement convenience helper
# ---------------------------------------------------------------------------

def classify_audit_outcome(
    job: UnifiedJob,
    *,
    reason: RetirementReason,
    actor: str,
    evidence: str,
    context: Optional[dict[str, Any]] = None,
) -> JobRetirementRecord:
    """
    Retire a job to its canonical terminal state for the given audit reason and
    return the retirement record.

    Raises ValueError if the transition is illegal (e.g., job is not in an
    audit-eligible state or is already terminal).
    """
    if job.status not in {JobStatus.PR_OPEN, JobStatus.AWAITING_AUDIT}:
        raise ValueError(
            f"classify_audit_outcome requires job to be in pr_open or awaiting_audit; "
            f"job {job.job_id!r} is {job.status.value!r}"
        )
    pre_status = job.status
    target = RETIREMENT_REASON_TO_STATUS[reason]
    job.transition(target)
    record = JobRetirementRecord(
        reason=reason,
        retired_from=pre_status,
        retired_to=target,
        actor=actor,
        evidence=evidence,
        context=context or {},
    )
    # Attach to job metadata so callers can inspect it without re-constructing
    job.metadata["retirement"] = record.to_dict()
    return record
