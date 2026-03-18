"""
Shared Agent Execution Models

Common data structures used across Temporal workflows for agent execution.
These models are shared between:
- AgentExecutionWorkflow (individual agent invocation)
- A2ASprintWorkflow (sprint pool orchestration)
- ML Training workflows (model training tasks)

All models are dataclasses with JSON serialization support.
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


# =============================================================================
# CONSTANTS
# =============================================================================

# Task queue for agent execution workflows
AGENT_TASK_QUEUE = "agent-execution"

# Default timeouts
DEFAULT_AGENT_TIMEOUT_MINUTES = 30
DEFAULT_ACTIVITY_TIMEOUT_MINUTES = 25


# =============================================================================
# ENUMS
# =============================================================================


class AgentExecutionStatus(str, Enum):
    """Status of agent execution"""
    PENDING = "pending"           # Not yet started
    RUNNING = "running"           # Currently executing
    COMPLETED = "completed"       # Successfully completed
    FAILED = "failed"             # Failed after retries
    TIMEOUT = "timeout"           # Execution timeout
    CANCELLED = "cancelled"       # Manually cancelled


# =============================================================================
# DATA CLASSES
# =============================================================================


@dataclass
class AgentExecutionConfig:
    """
    Configuration for executing an agent via Temporal.

    This is the input to AgentExecutionWorkflow and execute_agent_task activity.
    """
    # Required fields
    task_id: str                                    # Unique task identifier
    agent_name: str                                 # Agent to invoke (e.g., "spec-impl")
    instructions: str                               # Task instructions/description

    # Optional fields
    parameters: Dict[str, Any] = field(default_factory=dict)    # Agent-specific parameters
    file_scope: List[str] = field(default_factory=list)        # Files this task will modify
    dependencies: List[str] = field(default_factory=list)      # Task IDs this depends on
    metadata: Dict[str, Any] = field(default_factory=dict)     # Additional metadata

    # Temporal configuration
    timeout_minutes: int = DEFAULT_AGENT_TIMEOUT_MINUTES
    retry_max_attempts: int = 3
    heartbeat_interval_seconds: int = 30

    # Observability
    langfuse_parent_trace_id: Optional[str] = None
    langfuse_trace_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dict"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentExecutionConfig":
        """Create from dictionary"""
        return cls(**data)


@dataclass
class AgentExecutionResult:
    """
    Result of agent execution.

    Returned by AgentExecutionWorkflow and execute_agent_task activity.
    """
    # Execution metadata
    task_id: str
    agent_name: str
    status: AgentExecutionStatus

    # Timing
    started_at: str                    # ISO 8601 timestamp
    completed_at: str                  # ISO 8601 timestamp
    duration_seconds: float

    # Output
    output: Dict[str, Any] = field(default_factory=dict)       # Structured output
    logs: str = ""                                              # Execution logs
    modified_files: List[str] = field(default_factory=list)    # Files modified by agent

    # Error handling
    error_message: Optional[str] = None
    error_type: Optional[str] = None
    retry_count: int = 0

    # Observability
    langfuse_trace_id: Optional[str] = None
    temporal_workflow_id: Optional[str] = None
    temporal_run_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dict"""
        return {
            "task_id": self.task_id,
            "agent_name": self.agent_name,
            "status": self.status.value if isinstance(self.status, AgentExecutionStatus) else self.status,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "duration_seconds": self.duration_seconds,
            "output": self.output,
            "logs": self.logs,
            "modified_files": self.modified_files,
            "error_message": self.error_message,
            "error_type": self.error_type,
            "retry_count": self.retry_count,
            "langfuse_trace_id": self.langfuse_trace_id,
            "temporal_workflow_id": self.temporal_workflow_id,
            "temporal_run_id": self.temporal_run_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentExecutionResult":
        """Create from dictionary"""
        # Convert status string to enum if needed
        if "status" in data and isinstance(data["status"], str):
            data["status"] = AgentExecutionStatus(data["status"])
        return cls(**data)


@dataclass
class AgentExecutionHeartbeat:
    """
    Heartbeat data sent during agent execution.

    Used for liveness monitoring in long-running tasks.
    """
    task_id: str
    agent_name: str
    elapsed_seconds: float
    progress_message: str
    status: str = "running"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dict"""
        return asdict(self)


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


def create_agent_execution_config(
    task_id: str,
    agent_name: str,
    instructions: str,
    **kwargs
) -> AgentExecutionConfig:
    """
    Helper to create AgentExecutionConfig with defaults.

    Args:
        task_id: Unique task identifier
        agent_name: Agent to invoke
        instructions: Task instructions
        **kwargs: Additional config options

    Returns:
        AgentExecutionConfig
    """
    return AgentExecutionConfig(
        task_id=task_id,
        agent_name=agent_name,
        instructions=instructions,
        parameters=kwargs.get("parameters", {}),
        file_scope=kwargs.get("file_scope", []),
        dependencies=kwargs.get("dependencies", []),
        metadata=kwargs.get("metadata", {}),
        timeout_minutes=kwargs.get("timeout_minutes", DEFAULT_AGENT_TIMEOUT_MINUTES),
        retry_max_attempts=kwargs.get("retry_max_attempts", 3),
        heartbeat_interval_seconds=kwargs.get("heartbeat_interval_seconds", 30),
        langfuse_parent_trace_id=kwargs.get("langfuse_parent_trace_id"),
        langfuse_trace_metadata=kwargs.get("langfuse_trace_metadata", {}),
    )


def create_success_result(
    config: AgentExecutionConfig,
    output: Dict[str, Any],
    started_at: datetime,
    completed_at: datetime,
    **kwargs
) -> AgentExecutionResult:
    """
    Helper to create successful AgentExecutionResult.

    Args:
        config: Original execution config
        output: Structured output from agent
        started_at: Start timestamp
        completed_at: Completion timestamp
        **kwargs: Additional result fields

    Returns:
        AgentExecutionResult
    """
    duration = (completed_at - started_at).total_seconds()

    return AgentExecutionResult(
        task_id=config.task_id,
        agent_name=config.agent_name,
        status=AgentExecutionStatus.COMPLETED,
        started_at=started_at.isoformat(),
        completed_at=completed_at.isoformat(),
        duration_seconds=duration,
        output=output,
        logs=kwargs.get("logs", ""),
        modified_files=kwargs.get("modified_files", []),
        langfuse_trace_id=kwargs.get("langfuse_trace_id"),
        temporal_workflow_id=kwargs.get("temporal_workflow_id"),
        temporal_run_id=kwargs.get("temporal_run_id"),
    )


def create_failure_result(
    config: AgentExecutionConfig,
    error: Exception,
    started_at: datetime,
    completed_at: datetime,
    **kwargs
) -> AgentExecutionResult:
    """
    Helper to create failed AgentExecutionResult.

    Args:
        config: Original execution config
        error: Exception that caused failure
        started_at: Start timestamp
        completed_at: Completion timestamp
        **kwargs: Additional result fields

    Returns:
        AgentExecutionResult
    """
    duration = (completed_at - started_at).total_seconds()

    return AgentExecutionResult(
        task_id=config.task_id,
        agent_name=config.agent_name,
        status=AgentExecutionStatus.FAILED,
        started_at=started_at.isoformat(),
        completed_at=completed_at.isoformat(),
        duration_seconds=duration,
        output=kwargs.get("output", {}),
        logs=kwargs.get("logs", ""),
        modified_files=kwargs.get("modified_files", []),
        error_message=str(error),
        error_type=type(error).__name__,
        retry_count=kwargs.get("retry_count", 0),
        langfuse_trace_id=kwargs.get("langfuse_trace_id"),
        temporal_workflow_id=kwargs.get("temporal_workflow_id"),
        temporal_run_id=kwargs.get("temporal_run_id"),
    )
