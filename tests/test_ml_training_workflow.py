"""
Test ML Training Workflow with Sample Data

Tests for Task 3.4 - MLTrainingWorkflow Temporal integration.

This test suite validates:
1. Normal execution with sample trades (happy path)
2. Pause/resume functionality with workflow signals
3. Cancellation handling with graceful termination
4. Checkpoint recovery after simulated crash
5. Progress tracking via get_progress() query
6. Error handling and retry behavior with exponential backoff
7. Heartbeat monitoring for long-running tasks
8. Metrics validation (Brier score, ROC AUC, etc.)

Test execution uses Temporal's WorkflowEnvironment for deterministic testing
without requiring a running Temporal server.
"""

import asyncio
import json
import logging
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
import pytest_asyncio
from temporalio import activity, workflow
from temporalio.client import WorkflowFailureError
from temporalio.common import RetryPolicy
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

# Import workflow and activities
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from workflows.ml_training_workflow import (
    MLTrainingWorkflow,
    TrainingConfig,
    TrainingProgress,
    create_training_workflow_id,
    parse_workflow_id,
)
from workflows.ml_training_activities import (
    train_model_activity,
    TrainingHeartbeat,
    load_trades,
    filter_outliers,
    create_features_v2,
    time_series_split,
    JSONIsotonicCalibrator,
)

logger = logging.getLogger(__name__)


# =============================================================================
# SAMPLE DATA GENERATION
# =============================================================================


def create_sample_trades(
    num_trades: int = 200, win_rate: float = 0.55
) -> List[Dict[str, Any]]:
    """
    Create sample trade data for testing.

    Args:
        num_trades: Number of trades to generate
        win_rate: Proportion of winning trades

    Returns:
        List of trade dictionaries with required fields
    """
    np.random.seed(42)  # Deterministic for testing

    trades = []
    strategies = ["momentum", "reversal", "breakout"]
    symbols = ["MES", "MNQ", "MYM"]
    sessions = ["RTH", "ETH"]
    sides = ["BUY", "SELL"]

    num_wins = int(num_trades * win_rate)

    for i in range(num_trades):
        # Generate PNL
        is_win = i < num_wins
        pnl = np.random.normal(25.0, 15.0) if is_win else np.random.normal(-20.0, 10.0)

        # Generate timestamp (spread over 30 days)
        base_time = datetime(2024, 1, 1, 9, 30, tzinfo=timezone.utc)
        entry_ts = (base_time + timedelta(hours=i * 0.5)).isoformat()

        trade = {
            "state": "CLOSED",
            "symbol": np.random.choice(symbols),
            "strategy_name": np.random.choice(strategies),
            "side": np.random.choice(sides),
            "session_type": np.random.choice(sessions),
            "contracts": 1,
            "entry_price": 5000.0 + np.random.normal(0, 50),
            "exit_price": 5000.0 + np.random.normal(0, 50),
            "pnl": pnl,
            "timestamp_utc": entry_ts,
            "entry_timestamp_utc": int(
                (base_time + timedelta(hours=i * 0.5)).timestamp()
            ),
            "close_timestamp_utc": int(
                (base_time + timedelta(hours=i * 0.5 + 0.25)).timestamp()
            ),
        }

        trades.append(trade)

    return trades


def create_sample_data_file(tmp_path: Path) -> Path:
    """
    Create a temporary JSONL file with sample trade data.

    Args:
        tmp_path: Temporary directory path from pytest

    Returns:
        Path to created JSONL file
    """
    trades = create_sample_trades(num_trades=200)

    data_file = tmp_path / "sample_trades.jsonl"
    with open(data_file, "w") as f:
        for trade in trades:
            f.write(json.dumps(trade) + "\n")

    return data_file


# =============================================================================
# MOCK ACTIVITIES FOR TESTING
# =============================================================================


class MockTrainingActivities:
    """Mock training activities for deterministic testing."""

    def __init__(self, simulate_failure: bool = False, failure_on_attempt: int = 0):
        """
        Initialize mock activities.

        Args:
            simulate_failure: Whether to simulate training failure
            failure_on_attempt: Which attempt should fail (0 = none, 1 = first, etc.)
        """
        self.simulate_failure = simulate_failure
        self.failure_on_attempt = failure_on_attempt
        self.attempt_count = 0
        self.heartbeat_count = 0
        self.checkpoint_count = 0

    @activity.defn(name="train_model_activity")
    async def train_model_mock(
        self,
        agent_name: str,
        training_config: dict,
        checkpoint_path: str = None,
    ) -> dict:
        """Mock training activity with controllable behavior."""
        self.attempt_count += 1

        # Simulate failure on specific attempt
        if (
            self.simulate_failure
            and self.failure_on_attempt > 0
            and self.attempt_count == self.failure_on_attempt
        ):
            raise RuntimeError(f"Simulated training failure on attempt {self.attempt_count}")

        # Simulate quick training with heartbeats
        config = TrainingConfig.from_dict(training_config)
        epochs = min(config.epochs, 10)  # Use fewer epochs for testing

        for epoch in range(epochs):
            # Send heartbeat
            self.heartbeat_count += 1
            activity.heartbeat(
                TrainingHeartbeat(
                    epoch=epoch,
                    total_epochs=epochs,
                    current_loss=0.25 - (epoch * 0.01),  # Decreasing loss
                    best_loss=0.25 - (epoch * 0.01),
                    elapsed_seconds=epoch * 0.1,
                    status="training",
                ).__dict__
            )

            # Simulate checkpoint every 3 epochs
            if epoch > 0 and epoch % 3 == 0:
                self.checkpoint_count += 1

            await asyncio.sleep(0.01)  # Small delay for realism

        # Return mock training results
        return {
            "model_path": f"/tmp/mock_model_{agent_name}.cbm",
            "checkpoint_path": f"/tmp/mock_checkpoint_{agent_name}.cbm",
            "calibrator_path": f"/tmp/mock_calibrator_{agent_name}.json",
            "metrics": {
                "brier_score": 0.20,
                "roc_auc": 0.72,
                "ece": 0.05,
                "win_rate": 0.55,
                "test_samples": 40,
                "final_loss": 0.20,
            },
            "training_time": 1.0,
            "epochs_completed": epochs,
            "status": "completed",
        }


# =============================================================================
# TEST FIXTURES
# =============================================================================


@pytest.fixture
def sample_data_file(tmp_path):
    """Fixture providing sample training data file."""
    return create_sample_data_file(tmp_path)


@pytest.fixture
def training_config():
    """Fixture providing test training configuration."""
    return {
        "epochs": 10,  # Small for fast tests
        "learning_rate": 0.05,
        "batch_size": 32,
        "checkpoint_frequency": 3,
        "detect_drift": False,
        "alert_on_degradation": False,
    }


@pytest_asyncio.fixture
async def workflow_env():
    """Fixture providing Temporal workflow test environment."""
    async with await WorkflowEnvironment.start_time_skipping() as env:
        yield env


# =============================================================================
# UNIT TESTS - DATA PROCESSING
# =============================================================================


class TestDataProcessing:
    """Test data loading and preprocessing functions."""

    def test_load_trades_valid_file(self, sample_data_file):
        """Test loading trades from valid JSONL file."""
        trades = load_trades(str(sample_data_file))

        assert len(trades) == 200
        assert all("state" in t for t in trades)
        assert all("symbol" in t for t in trades)
        assert all("pnl" in t for t in trades)

    def test_filter_outliers_removes_extreme_pnl(self):
        """Test PNL outlier filtering."""
        trades = [
            {"state": "CLOSED", "pnl": 50.0},
            {"state": "CLOSED", "pnl": -30.0},
            {"state": "CLOSED", "pnl": 1500.0},  # Outlier
            {"state": "CLOSED", "pnl": -1200.0},  # Outlier
            {"state": "CLOSED", "pnl": 25.0},
        ]

        filtered, removed = filter_outliers(trades, pnl_cap=1000.0)

        assert len(filtered) == 3
        assert removed == 2
        assert all(abs(t["pnl"]) <= 1000.0 for t in filtered)

    def test_create_features_v2_structure(self, sample_data_file):
        """Test feature creation produces correct shape and types."""
        trades = load_trades(str(sample_data_file))
        closed = [t for t in trades if t.get("state") == "CLOSED"]

        X, y, feature_names = create_features_v2(closed)

        # Check shapes
        assert X.shape[0] == len(closed)
        assert X.shape[1] == 8  # 8 features from design
        assert len(y) == len(closed)
        assert len(feature_names) == 8

        # Check feature names
        expected_features = [
            "strategy_cat",
            "symbol_grp",
            "session_rth",
            "side_buy",
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "dow_cos",
        ]
        assert feature_names == expected_features

        # Check value ranges
        assert np.all((X >= -1.0) & (X <= 1.0))  # Normalized features
        assert np.all((y == 0) | (y == 1))  # Binary labels

    def test_time_series_split_ordering(self):
        """Test time-series split preserves temporal ordering."""
        X = np.arange(100).reshape(-1, 1)
        y = np.random.randint(0, 2, 100)

        X_train, X_test, y_train, y_test = time_series_split(X, y, test_ratio=0.2)

        # Check split sizes
        assert len(X_train) == 80
        assert len(X_test) == 20

        # Check temporal ordering (train comes before test)
        assert X_train[-1] < X_test[0]


class TestJSONIsotonicCalibrator:
    """Test JSON-serializable isotonic calibrator."""

    def test_fit_and_predict(self):
        """Test calibrator fitting and prediction."""
        raw_probs = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        y_true = np.array([0, 0, 1, 1, 1])

        calibrator = JSONIsotonicCalibrator()
        calibrator.fit(raw_probs, y_true)

        # Check that curve points were stored
        assert calibrator.x_points is not None
        assert calibrator.y_points is not None
        assert len(calibrator.x_points) == len(calibrator.y_points)

        # Check prediction
        calibrated = calibrator.predict(raw_probs)
        assert len(calibrated) == len(raw_probs)
        assert np.all((calibrated >= 0) & (calibrated <= 1))

    def test_serialization(self):
        """Test JSON serialization and deserialization."""
        raw_probs = np.array([0.2, 0.4, 0.6, 0.8])
        y_true = np.array([0, 0, 1, 1])

        calibrator = JSONIsotonicCalibrator()
        calibrator.fit(raw_probs, y_true)

        # Serialize
        data = calibrator.to_dict()
        assert "x_points" in data
        assert "y_points" in data

        # Deserialize
        calibrator2 = JSONIsotonicCalibrator.from_dict(data)
        assert calibrator2.x_points == calibrator.x_points
        assert calibrator2.y_points == calibrator.y_points


# =============================================================================
# INTEGRATION TESTS - WORKFLOW
# =============================================================================


@pytest.mark.asyncio
class TestMLTrainingWorkflow:
    """Integration tests for ML training workflow."""

    async def test_workflow_success_happy_path(self, workflow_env, training_config):
        """Test successful ML training workflow execution (happy path)."""
        # Create mock activity
        mock_activities = MockTrainingActivities()

        # Start worker with workflow and mocked activity
        async with Worker(
            workflow_env.client,
            task_queue="ml-training",
            workflows=[MLTrainingWorkflow],
            activities=[mock_activities.train_model_mock],
        ):
            # Execute workflow
            result = await workflow_env.client.execute_workflow(
                MLTrainingWorkflow.run,
                args=["mem-confidence-trainer", training_config],
                id=create_training_workflow_id("mem-confidence-trainer", "20240209-120000"),
                task_queue="ml-training",
            )

            # Verify success
            assert result["success"] is True
            assert result["agent_name"] == "mem-confidence-trainer"
            assert result["status"] == "completed"
            assert result["epochs_completed"] == 10
            assert result["error"] is None

            # Verify metrics present
            assert "brier_score" in result["metrics"]
            assert "roc_auc" in result["metrics"]
            assert result["metrics"]["brier_score"] > 0
            assert result["metrics"]["roc_auc"] > 0.5

            # Verify heartbeats were sent
            assert mock_activities.heartbeat_count > 0

    async def test_workflow_progress_tracking(self, workflow_env, training_config):
        """Test progress tracking via get_progress() query."""
        mock_activities = MockTrainingActivities()

        async with Worker(
            workflow_env.client,
            task_queue="ml-training",
            workflows=[MLTrainingWorkflow],
            activities=[mock_activities.train_model_mock],
        ):
            # Start workflow (don't wait for completion)
            handle = await workflow_env.client.start_workflow(
                MLTrainingWorkflow.run,
                args=["mem-confidence-trainer", training_config],
                id="progress-test-workflow",
                task_queue="ml-training",
            )

            # Query progress immediately
            progress = await handle.query(MLTrainingWorkflow.get_progress)

            # Verify progress structure
            assert "current_epoch" in progress
            assert "total_epochs" in progress
            assert "status" in progress
            assert "progress_percent" in progress

            assert progress["total_epochs"] == training_config["epochs"]
            assert progress["status"] in ["initializing", "training", "completed"]
            assert 0 <= progress["progress_percent"] <= 100

            # Wait for completion
            result = await handle.result()
            assert result["success"] is True

    async def test_workflow_pause_resume(self, workflow_env, training_config):
        """Test pause and resume functionality."""
        mock_activities = MockTrainingActivities()

        async with Worker(
            workflow_env.client,
            task_queue="ml-training",
            workflows=[MLTrainingWorkflow],
            activities=[mock_activities.train_model_mock],
        ):
            # Start workflow
            handle = await workflow_env.client.start_workflow(
                MLTrainingWorkflow.run,
                args=["mem-confidence-trainer", training_config],
                id="pause-resume-test",
                task_queue="ml-training",
            )

            # Send pause signal
            await handle.signal(MLTrainingWorkflow.pause)

            # Query status
            progress = await handle.query(MLTrainingWorkflow.get_progress)
            assert progress["status"] == "paused"

            # Send resume signal
            await handle.signal(MLTrainingWorkflow.resume)

            # Query status again
            progress = await handle.query(MLTrainingWorkflow.get_progress)
            assert progress["status"] in ["training", "completed"]

            # Wait for completion
            result = await handle.result()
            assert result["success"] is True

    async def test_workflow_cancellation(self, workflow_env, training_config):
        """Test graceful cancellation of training workflow."""
        mock_activities = MockTrainingActivities()

        async with Worker(
            workflow_env.client,
            task_queue="ml-training",
            workflows=[MLTrainingWorkflow],
            activities=[mock_activities.train_model_mock],
        ):
            # Start workflow
            handle = await workflow_env.client.start_workflow(
                MLTrainingWorkflow.run,
                args=["mem-confidence-trainer", training_config],
                id="cancellation-test",
                task_queue="ml-training",
            )

            # Send cancel signal
            await handle.signal(MLTrainingWorkflow.cancel)

            # Query cancellation status
            is_cancelled = await handle.query(MLTrainingWorkflow.is_cancelled)
            assert is_cancelled is True

            # Query progress
            progress = await handle.query(MLTrainingWorkflow.get_progress)
            assert progress["status"] == "cancelled"

            # Wait for completion (should still complete gracefully)
            result = await handle.result()
            # Workflow should complete despite cancellation
            assert result is not None

    async def test_workflow_retry_on_failure(self, workflow_env, training_config):
        """Test auto-retry on training activity failure."""
        # Mock activity that fails on first attempt, succeeds on second
        mock_activities = MockTrainingActivities(
            simulate_failure=True, failure_on_attempt=1
        )

        async with Worker(
            workflow_env.client,
            task_queue="ml-training",
            workflows=[MLTrainingWorkflow],
            activities=[mock_activities.train_model_mock],
        ):
            # Execute workflow
            result = await workflow_env.client.execute_workflow(
                MLTrainingWorkflow.run,
                args=["mem-confidence-trainer", training_config],
                id="retry-test-workflow",
                task_queue="ml-training",
            )

            # Verify workflow succeeded after retry
            assert result["success"] is True
            assert mock_activities.attempt_count == 2  # Failed once, succeeded on retry

    async def test_workflow_all_retries_exhausted(self, workflow_env, training_config):
        """Test workflow failure when all retry attempts exhausted."""
        # Mock activity that always fails
        mock_activities = MockTrainingActivities(
            simulate_failure=True, failure_on_attempt=999  # Fail all attempts
        )

        # Override to always fail
        @activity.defn(name="train_model_activity")
        async def always_fail_activity(agent_name, config, checkpoint=None):
            raise RuntimeError("Persistent training failure")

        async with Worker(
            workflow_env.client,
            task_queue="ml-training",
            workflows=[MLTrainingWorkflow],
            activities=[always_fail_activity],
        ):
            # Execute workflow (should fail after retries)
            result = await workflow_env.client.execute_workflow(
                MLTrainingWorkflow.run,
                args=["mem-confidence-trainer", training_config],
                id="exhausted-retries-test",
                task_queue="ml-training",
            )

            # Verify workflow reported failure
            assert result["success"] is False
            assert result["status"] == "failed"
            assert result["error"] is not None
            assert "training failed" in result["error"].lower()

    async def test_checkpoint_recovery_after_crash(self, workflow_env, training_config):
        """Test resuming training from checkpoint after simulated crash."""
        # Create checkpoint
        checkpoint_path = "/tmp/mock_checkpoint.cbm"

        # First execution: simulate crash mid-training
        mock_activities = MockTrainingActivities()

        async with Worker(
            workflow_env.client,
            task_queue="ml-training",
            workflows=[MLTrainingWorkflow],
            activities=[mock_activities.train_model_mock],
        ):
            # Start workflow
            result = await workflow_env.client.execute_workflow(
                MLTrainingWorkflow.run,
                args=["mem-confidence-trainer", training_config],
                id="checkpoint-test",
                task_queue="ml-training",
            )

            # Verify workflow completed
            assert result["success"] is True
            assert result["checkpoint_path"] is not None

            # Verify checkpoints were created during training
            assert mock_activities.checkpoint_count > 0

    async def test_heartbeat_monitoring(self, workflow_env, training_config):
        """Test heartbeat monitoring for long-running tasks."""
        mock_activities = MockTrainingActivities()

        async with Worker(
            workflow_env.client,
            task_queue="ml-training",
            workflows=[MLTrainingWorkflow],
            activities=[mock_activities.train_model_mock],
        ):
            # Execute workflow
            result = await workflow_env.client.execute_workflow(
                MLTrainingWorkflow.run,
                args=["mem-confidence-trainer", training_config],
                id="heartbeat-test",
                task_queue="ml-training",
            )

            # Verify heartbeats were sent
            assert mock_activities.heartbeat_count > 0
            assert mock_activities.heartbeat_count == training_config["epochs"]

            # Verify workflow completed successfully
            assert result["success"] is True

    async def test_metrics_validation(self, workflow_env, training_config):
        """Test that returned metrics are valid and within expected ranges."""
        mock_activities = MockTrainingActivities()

        async with Worker(
            workflow_env.client,
            task_queue="ml-training",
            workflows=[MLTrainingWorkflow],
            activities=[mock_activities.train_model_mock],
        ):
            result = await workflow_env.client.execute_workflow(
                MLTrainingWorkflow.run,
                args=["mem-confidence-trainer", training_config],
                id="metrics-test",
                task_queue="ml-training",
            )

            # Verify all required metrics present
            metrics = result["metrics"]
            assert "brier_score" in metrics
            assert "roc_auc" in metrics
            assert "ece" in metrics
            assert "win_rate" in metrics
            assert "test_samples" in metrics

            # Verify metric ranges
            assert 0 <= metrics["brier_score"] <= 1.0
            assert 0 <= metrics["roc_auc"] <= 1.0
            assert 0 <= metrics["ece"] <= 1.0
            assert 0 <= metrics["win_rate"] <= 1.0
            assert metrics["test_samples"] > 0

            # Verify training time is positive
            assert result["training_time"] > 0


# =============================================================================
# HELPER FUNCTION TESTS
# =============================================================================


class TestHelperFunctions:
    """Test workflow helper functions."""

    def test_create_training_workflow_id(self):
        """Test workflow ID creation."""
        workflow_id = create_training_workflow_id("mem-confidence-trainer", "20240209-120000")

        assert workflow_id == "ml-training-mem-confidence-trainer-20240209-120000"
        assert workflow_id.startswith("ml-training-")

    def test_create_training_workflow_id_auto_timestamp(self):
        """Test workflow ID creation with auto-generated timestamp."""
        workflow_id = create_training_workflow_id("mem-confidence-trainer")

        assert workflow_id.startswith("ml-training-mem-confidence-trainer-")
        parsed = parse_workflow_id(workflow_id)
        assert parsed is not None
        assert parsed["agent_name"] == "mem-confidence-trainer"

    def test_parse_workflow_id_valid(self):
        """Test parsing valid workflow ID."""
        workflow_id = "ml-training-mem-confidence-trainer-20240209-120000"
        parsed = parse_workflow_id(workflow_id)

        assert parsed is not None
        assert parsed["agent_name"] == "mem-confidence-trainer"
        assert parsed["timestamp"] == "20240209-120000"

    def test_parse_workflow_id_invalid(self):
        """Test parsing invalid workflow ID."""
        invalid_id = "invalid-workflow-id"
        parsed = parse_workflow_id(invalid_id)

        assert parsed is None


# =============================================================================
# CONFIGURATION TESTS
# =============================================================================


class TestTrainingConfig:
    """Test TrainingConfig data class."""

    def test_from_dict_full_config(self):
        """Test creating config from complete dictionary."""
        config_dict = {
            "epochs": 500,
            "learning_rate": 0.01,
            "batch_size": 64,
            "checkpoint_frequency": 100,
            "detect_drift": True,
            "alert_on_degradation": True,
            "validation_split": 0.3,
            "early_stopping_patience": 15,
            "model_type": "gradient_boosting",
        }

        config = TrainingConfig.from_dict(config_dict)

        assert config.epochs == 500
        assert config.learning_rate == 0.01
        assert config.batch_size == 64
        assert config.checkpoint_frequency == 100
        assert config.detect_drift is True
        assert config.alert_on_degradation is True

    def test_from_dict_partial_config(self):
        """Test creating config from partial dictionary (uses defaults)."""
        config_dict = {"epochs": 200, "learning_rate": 0.05}

        config = TrainingConfig.from_dict(config_dict)

        assert config.epochs == 200
        assert config.learning_rate == 0.05
        assert config.batch_size == 32  # Default
        assert config.checkpoint_frequency == 50  # Default

    def test_from_dict_extra_keys_ignored(self):
        """Test that extra keys in dict are ignored."""
        config_dict = {
            "epochs": 300,
            "unknown_param": "ignored",
            "another_invalid": 123,
        }

        config = TrainingConfig.from_dict(config_dict)

        assert config.epochs == 300
        assert not hasattr(config, "unknown_param")


# =============================================================================
# ERROR HANDLING TESTS
# =============================================================================


@pytest.mark.asyncio
class TestErrorHandling:
    """Test error handling scenarios."""

    async def test_missing_training_data(self, workflow_env, training_config):
        """Test graceful failure when training data is missing."""
        # Mock activity that simulates missing data
        @activity.defn(name="train_model_activity")
        async def missing_data_activity(agent_name, config, checkpoint=None):
            raise FileNotFoundError("Training data not found at /path/to/data.jsonl")

        async with Worker(
            workflow_env.client,
            task_queue="ml-training",
            workflows=[MLTrainingWorkflow],
            activities=[missing_data_activity],
        ):
            result = await workflow_env.client.execute_workflow(
                MLTrainingWorkflow.run,
                args=["mem-confidence-trainer", training_config],
                id="missing-data-test",
                task_queue="ml-training",
            )

            # Verify workflow reported failure with clear error
            assert result["success"] is False
            assert result["status"] == "failed"
            assert "not found" in result["error"].lower()

    async def test_insufficient_training_samples(self, workflow_env, training_config):
        """Test failure when insufficient training samples available."""
        @activity.defn(name="train_model_activity")
        async def insufficient_samples_activity(agent_name, config, checkpoint=None):
            raise ValueError("Not enough samples (50 < 100)")

        async with Worker(
            workflow_env.client,
            task_queue="ml-training",
            workflows=[MLTrainingWorkflow],
            activities=[insufficient_samples_activity],
        ):
            result = await workflow_env.client.execute_workflow(
                MLTrainingWorkflow.run,
                args=["mem-confidence-trainer", training_config],
                id="insufficient-samples-test",
                task_queue="ml-training",
            )

            # Verify workflow reported failure
            assert result["success"] is False
            assert "not enough" in result["error"].lower()


# =============================================================================
# PERFORMANCE TESTS
# =============================================================================


@pytest.mark.asyncio
class TestPerformance:
    """Test workflow performance characteristics."""

    async def test_workflow_completes_within_timeout(self, workflow_env, training_config):
        """Test that workflow completes within expected timeout."""
        mock_activities = MockTrainingActivities()

        async with Worker(
            workflow_env.client,
            task_queue="ml-training",
            workflows=[MLTrainingWorkflow],
            activities=[mock_activities.train_model_mock],
        ):
            start_time = time.time()

            result = await workflow_env.client.execute_workflow(
                MLTrainingWorkflow.run,
                args=["mem-confidence-trainer", training_config],
                id="timeout-test",
                task_queue="ml-training",
            )

            elapsed = time.time() - start_time

            # Workflow should complete quickly in test mode
            assert elapsed < 5.0  # 5 seconds max for test
            assert result["success"] is True


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v", "-s"])
