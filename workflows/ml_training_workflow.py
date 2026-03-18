"""
ML Training Workflow

Temporal workflow for ML model training with fault tolerance, durable execution, and progress tracking.

This workflow provides:
1. Durable execution that survives crashes and restarts
2. Automatic retries with exponential backoff
3. Heartbeat monitoring for long-running training tasks
4. Progress tracking and cancellation support
5. Checkpoint-based resumability

Usage:
    from temporalio.client import Client
    from workflows.ml_training_workflow import MLTrainingWorkflow

    client = await Client.connect("localhost:7233")

    result = await client.execute_workflow(
        MLTrainingWorkflow.run,
        args=["mem-confidence-trainer", {
            "epochs": 300,
            "learning_rate": 0.01,
            "detect_drift": True
        }],
        id="ml-training-confidence-2024-02-09",
        task_queue="ml-training",
    )
"""

import logging
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, Dict, Optional

from temporalio import workflow
from temporalio.common import RetryPolicy

# Import activity inside unsafe block to bypass sandbox restrictions
with workflow.unsafe.imports_passed_through():
    from .ml_training_activities import train_model_activity

logger = logging.getLogger(__name__)


# =============================================================================
# DATA CLASSES
# =============================================================================


@dataclass
class TrainingProgress:
    """Training progress state stored in workflow."""

    current_epoch: int = 0
    total_epochs: int = 0
    current_loss: float = 0.0
    best_loss: float = float("inf")
    metrics: Dict[str, float] = field(default_factory=dict)
    checkpoint_path: Optional[str] = None
    last_heartbeat: Optional[str] = None
    status: str = "initializing"  # initializing, training, paused, completed, failed


@dataclass
class TrainingConfig:
    """Configuration for ML training."""

    epochs: int = 300
    learning_rate: float = 0.01
    batch_size: int = 32
    checkpoint_frequency: int = 50  # Save checkpoint every N epochs
    detect_drift: bool = False
    alert_on_degradation: bool = False
    validation_split: float = 0.2
    early_stopping_patience: int = 20
    model_type: str = "catboost"  # catboost, gradient_boosting, etc.

    @classmethod
    def from_dict(cls, config: Dict[str, Any]) -> "TrainingConfig":
        """Create config from dictionary."""
        return cls(**{k: v for k, v in config.items() if k in cls.__annotations__})


# =============================================================================
# TEMPORAL WORKFLOW
# =============================================================================


def _describe_workflow_error(error: BaseException) -> str:
    """Preserve the underlying activity failure message instead of only the Temporal wrapper."""
    parts: list[str] = []
    current: BaseException | None = error
    seen: set[int] = set()

    while current is not None and id(current) not in seen:
        seen.add(id(current))
        message = str(current).strip()
        if message and message not in parts:
            parts.append(message)
        next_error = getattr(current, "cause", None) or current.__cause__
        current = next_error if isinstance(next_error, BaseException) else None

    return ": ".join(parts) if parts else type(error).__name__


@workflow.defn
class MLTrainingWorkflow:
    """
    Temporal workflow for ML model training with fault tolerance.

    Features:
    - Durable execution: Training survives worker crashes
    - Auto-retry: Failed training steps retry with exponential backoff
    - Heartbeats: Training activity reports progress every epoch
    - Checkpointing: Resume training from last checkpoint on failure
    - Cancellation: Graceful cancellation with final checkpoint save
    - Progress tracking: Real-time visibility into training state

    Retry Policy:
    - Max attempts: 3
    - Initial interval: 1 second
    - Backoff coefficient: 2.0 (exponential backoff)
    - Maximum interval: 60 seconds

    Timeouts:
    - Heartbeat timeout: 5 minutes (activity must report progress)
    - Start-to-close timeout: 2 hours (max training duration)
    - Schedule-to-close timeout: 2 hours 5 minutes (with buffer)
    """

    def __init__(self) -> None:
        """Initialize workflow state."""
        self.progress = TrainingProgress()
        self.cancelled = False

    @workflow.run
    async def run(self, agent_name: str, training_config: dict) -> dict:
        """
        Execute ML training as a durable workflow.

        Args:
            agent_name: Name of training agent (e.g., "mem-confidence-trainer")
            training_config: Training parameters (epochs, learning_rate, etc.)

        Returns:
            Training results with metrics and model checkpoint path:
            {
                "success": True/False,
                "agent_name": str,
                "model_path": str,
                "checkpoint_path": str,
                "artifact_contract_path": str,
                "combo_runtime_preview_path": Optional[str],
                "combo_runtime_preview_manifest_path": Optional[str],
                "model_family": str,
                "live_runtime_family": str,
                "live_runtime_compatible": bool,
                "live_runtime_compatibility_reason": str,
                "metrics": {
                    "brier_score": float,
                    "roc_auc": float,
                    "final_loss": float
                },
                "training_time": float,
                "epochs_completed": int,
                "status": str,
                "error": Optional[str]
            }
        """
        # Parse training config
        config = TrainingConfig.from_dict(training_config)
        self.progress.total_epochs = config.epochs
        self.progress.status = "initializing"

        logger.info(
            f"Starting ML training workflow for {agent_name} "
            f"with {config.epochs} epochs"
        )

        # Define retry policy for training activity
        retry_policy = RetryPolicy(
            initial_interval=timedelta(seconds=1),
            maximum_interval=timedelta(seconds=60),
            backoff_coefficient=2.0,
            maximum_attempts=3,
        )

        try:
            # Update status to training
            self.progress.status = "training"

            # Execute training activity with durable execution
            result = await workflow.execute_activity(
                train_model_activity,
                args=[agent_name, training_config, self.progress.checkpoint_path],
                start_to_close_timeout=timedelta(hours=2),
                heartbeat_timeout=timedelta(minutes=5),
                retry_policy=retry_policy,
            )

            # Update progress from activity result
            self.progress.current_epoch = result.get("epochs_completed", 0)
            self.progress.current_loss = result.get("metrics", {}).get("final_loss", 0.0)
            self.progress.metrics = result.get("metrics", {})
            self.progress.checkpoint_path = result.get("checkpoint_path")
            self.progress.status = "completed"

            logger.info(
                f"Training completed for {agent_name}: "
                f"{result.get('epochs_completed')} epochs, "
                f"Brier={result.get('metrics', {}).get('brier_score', 'N/A')}"
            )

            return {
                "success": True,
                "agent_name": agent_name,
                "model_path": result.get("model_path"),
                "checkpoint_path": result.get("checkpoint_path"),
                "artifact_contract_path": result.get("artifact_contract_path"),
                "combo_runtime_preview_path": result.get("combo_runtime_preview_path"),
                "combo_runtime_preview_manifest_path": result.get(
                    "combo_runtime_preview_manifest_path"
                ),
                "model_family": result.get("model_family"),
                "live_runtime_family": result.get("live_runtime_family"),
                "live_runtime_compatible": result.get("live_runtime_compatible"),
                "live_runtime_compatibility_reason": result.get(
                    "live_runtime_compatibility_reason"
                ),
                "metrics": result.get("metrics", {}),
                "training_time": result.get("training_time", 0.0),
                "epochs_completed": result.get("epochs_completed", 0),
                "status": "completed",
                "error": None,
            }

        except Exception as e:
            # Handle training failure
            self.progress.status = "failed"
            error_msg = (
                f"Training failed for {agent_name}: {_describe_workflow_error(e)}"
            )
            logger.error(error_msg, exc_info=True)

            return {
                "success": False,
                "agent_name": agent_name,
                "model_path": None,
                "checkpoint_path": self.progress.checkpoint_path,
                "artifact_contract_path": None,
                "combo_runtime_preview_path": None,
                "combo_runtime_preview_manifest_path": None,
                "model_family": None,
                "live_runtime_family": None,
                "live_runtime_compatible": False,
                "live_runtime_compatibility_reason": None,
                "metrics": self.progress.metrics,
                "training_time": 0.0,
                "epochs_completed": self.progress.current_epoch,
                "status": "failed",
                "error": error_msg,
            }

    @workflow.signal
    async def pause(self) -> None:
        """
        Signal to pause training.

        The workflow will save a checkpoint and pause execution.
        Training can be resumed later from the checkpoint.
        """
        logger.info("Pause signal received")
        self.progress.status = "paused"
        # Activity will check workflow status and pause gracefully

    @workflow.signal
    async def resume(self) -> None:
        """
        Signal to resume paused training.

        Training will continue from the last checkpoint.
        """
        logger.info("Resume signal received")
        if self.progress.status == "paused":
            self.progress.status = "training"
        # Activity will check workflow status and resume

    @workflow.signal
    async def cancel(self) -> None:
        """
        Signal to cancel training.

        The workflow will save a final checkpoint and terminate gracefully.
        """
        logger.info("Cancel signal received")
        self.cancelled = True
        self.progress.status = "cancelled"
        # Activity will check workflow status and terminate gracefully

    @workflow.query
    def get_progress(self) -> dict:
        """
        Query current training progress.

        Returns:
            Progress dictionary with current state:
            {
                "current_epoch": int,
                "total_epochs": int,
                "current_loss": float,
                "best_loss": float,
                "metrics": dict,
                "checkpoint_path": str,
                "status": str,
                "progress_percent": float
            }
        """
        progress_percent = 0.0
        if self.progress.total_epochs > 0:
            progress_percent = (
                self.progress.current_epoch / self.progress.total_epochs
            ) * 100.0

        return {
            "current_epoch": self.progress.current_epoch,
            "total_epochs": self.progress.total_epochs,
            "current_loss": self.progress.current_loss,
            "best_loss": self.progress.best_loss,
            "metrics": self.progress.metrics,
            "checkpoint_path": self.progress.checkpoint_path,
            "status": self.progress.status,
            "progress_percent": round(progress_percent, 2),
        }

    @workflow.query
    def is_cancelled(self) -> bool:
        """Check if workflow has been cancelled."""
        return self.cancelled


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


def create_training_workflow_id(agent_name: str, timestamp: Optional[str] = None) -> str:
    """
    Create a unique workflow ID for training.

    Args:
        agent_name: Name of training agent
        timestamp: Optional timestamp (ISO format), defaults to current time

    Returns:
        Workflow ID in format: ml-training-{agent_name}-{timestamp}
    """
    from datetime import datetime, timezone

    if timestamp is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")

    return f"ml-training-{agent_name}-{timestamp}"


def parse_workflow_id(workflow_id: str) -> Optional[Dict[str, str]]:
    """
    Parse a training workflow ID.

    Args:
        workflow_id: Workflow ID to parse

    Returns:
        Dictionary with agent_name and timestamp, or None if invalid format
    """
    import re

    match = re.match(r"ml-training-(.+)-(\d{8}-\d{6})", workflow_id)
    if match:
        return {"agent_name": match.group(1), "timestamp": match.group(2)}
    return None


# =============================================================================
# EXAMPLE USAGE
# =============================================================================


async def example_start_training():
    """Example: Start a training workflow."""
    from temporalio.client import Client

    client = await Client.connect("localhost:7233")

    workflow_id = create_training_workflow_id("mem-confidence-trainer")

    result = await client.execute_workflow(
        MLTrainingWorkflow.run,
        args=[
            "mem-confidence-trainer",
            {
                "epochs": 300,
                "learning_rate": 0.01,
                "detect_drift": True,
                "alert_on_degradation": True,
            },
        ],
        id=workflow_id,
        task_queue="ml-training",
    )

    print(f"Training completed: {result}")
    return result


async def example_monitor_progress():
    """Example: Monitor training progress."""
    from temporalio.client import Client

    client = await Client.connect("localhost:7233")
    workflow_id = "ml-training-mem-confidence-trainer-20240209-120000"

    handle = client.get_workflow_handle(workflow_id)

    # Query progress
    progress = await handle.query(MLTrainingWorkflow.get_progress)
    print(f"Progress: {progress}")


async def example_cancel_training():
    """Example: Cancel a running training workflow."""
    from temporalio.client import Client

    client = await Client.connect("localhost:7233")
    workflow_id = "ml-training-mem-confidence-trainer-20240209-120000"

    handle = client.get_workflow_handle(workflow_id)

    # Send cancel signal
    await handle.signal(MLTrainingWorkflow.cancel)
    print("Cancel signal sent")


if __name__ == "__main__":
    # Example: Run a training workflow
    import asyncio

    asyncio.run(example_start_training())
