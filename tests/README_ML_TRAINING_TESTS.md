# ML Training Workflow Tests

## Overview

Comprehensive test suite for Task 3.4 - MLTrainingWorkflow Temporal integration.

**Test File**: `test_ml_training_workflow.py`

**Test Coverage**: 19 test cases across 7 test classes

## Test Categories

### 1. Unit Tests - Data Processing (3 tests)
- `test_load_trades_valid_file` - Validate JSONL trade loading
- `test_filter_outliers_removes_extreme_pnl` - PNL outlier filtering
- `test_create_features_v2_structure` - Feature matrix creation (8 features)
- `test_time_series_split_ordering` - Temporal ordering in train/test split

### 2. Unit Tests - Calibrator (2 tests)
- `test_fit_and_predict` - Isotonic calibrator fitting and prediction
- `test_serialization` - JSON serialization/deserialization

### 3. Unit Tests - Helper Functions (4 tests)
- `test_create_training_workflow_id` - Workflow ID creation
- `test_create_training_workflow_id_auto_timestamp` - Auto timestamp generation
- `test_parse_workflow_id_valid` - Valid workflow ID parsing
- `test_parse_workflow_id_invalid` - Invalid workflow ID handling

### 4. Unit Tests - Configuration (3 tests)
- `test_from_dict_full_config` - Complete config from dict
- `test_from_dict_partial_config` - Partial config with defaults
- `test_from_dict_extra_keys_ignored` - Extra keys ignored

### 5. Integration Tests - Workflow (8 tests)
- `test_workflow_success_happy_path` - Normal execution with sample trades
- `test_workflow_progress_tracking` - get_progress() query validation
- `test_workflow_pause_resume` - Pause/resume signals
- `test_workflow_cancellation` - Graceful cancellation
- `test_workflow_retry_on_failure` - Auto-retry on activity failure
- `test_workflow_all_retries_exhausted` - Retry exhaustion handling
- `test_checkpoint_recovery_after_crash` - Checkpoint resumability
- `test_heartbeat_monitoring` - Heartbeat reporting validation
- `test_metrics_validation` - Metrics range validation

### 6. Integration Tests - Error Handling (2 tests)
- `test_missing_training_data` - FileNotFoundError handling
- `test_insufficient_training_samples` - ValueError handling

### 7. Integration Tests - Performance (1 test)
- `test_workflow_completes_within_timeout` - Performance validation (<5s)

## Running Tests

### Prerequisites

Install required dependencies:

```bash
pip install pytest pytest-asyncio temporalio catboost scikit-learn numpy
```

### Run All Tests

```bash
# From project root
cd C:\Users\kenne\algotrendy\algotrendy-v6

# Run all ML training tests
pytest tests/test_ml_training_workflow.py -v

# Run with output
pytest tests/test_ml_training_workflow.py -v -s
```

### Run Specific Test Categories

```bash
# Run only unit tests
pytest tests/test_ml_training_workflow.py::TestDataProcessing -v
pytest tests/test_ml_training_workflow.py::TestJSONIsotonicCalibrator -v

# Run only integration tests
pytest tests/test_ml_training_workflow.py::TestMLTrainingWorkflow -v
pytest tests/test_ml_training_workflow.py::TestErrorHandling -v

# Run specific test
pytest tests/test_ml_training_workflow.py::TestMLTrainingWorkflow::test_workflow_success_happy_path -v
```

## Test Architecture

### Mock Activities

Tests use `MockTrainingActivities` class for deterministic testing:

```python
class MockTrainingActivities:
    """Mock training activities for deterministic testing."""

    def __init__(self, simulate_failure: bool = False, failure_on_attempt: int = 0):
        self.simulate_failure = simulate_failure
        self.failure_on_attempt = failure_on_attempt
        self.attempt_count = 0
        self.heartbeat_count = 0
        self.checkpoint_count = 0
```

**Features**:
- Controllable failure simulation (fail on specific attempt)
- Heartbeat counting for validation
- Checkpoint tracking
- Fast execution (10 epochs max, 0.01s per epoch)

### Sample Data Generation

Tests use `create_sample_trades()` for deterministic sample data:

```python
trades = create_sample_trades(num_trades=200, win_rate=0.55)
```

**Generated fields**:
- `symbol`: MES, MNQ, MYM (random)
- `strategy_name`: momentum, reversal, breakout (random)
- `side`: BUY, SELL (random)
- `session_type`: RTH, ETH (random)
- `pnl`: Normally distributed based on win_rate
- `timestamp_utc`: ISO format, spread over 30 days
- `entry_timestamp_utc`: Unix timestamp

### Temporal Test Environment

Tests use `WorkflowEnvironment.start_time_skipping()` for fast, deterministic execution:

```python
@pytest.fixture
async def workflow_env():
    """Fixture providing Temporal workflow test environment."""
    async with await WorkflowEnvironment.start_time_skipping() as env:
        yield env
```

**Benefits**:
- No Temporal server required
- Time-skipping for instant execution
- Deterministic workflow behavior
- Fast test execution (<5s total)

## Expected Test Output

### Successful Run

```
tests/test_ml_training_workflow.py::TestDataProcessing::test_load_trades_valid_file PASSED
tests/test_ml_training_workflow.py::TestDataProcessing::test_filter_outliers_removes_extreme_pnl PASSED
tests/test_ml_training_workflow.py::TestDataProcessing::test_create_features_v2_structure PASSED
tests/test_ml_training_workflow.py::TestDataProcessing::test_time_series_split_ordering PASSED
tests/test_ml_training_workflow.py::TestJSONIsotonicCalibrator::test_fit_and_predict PASSED
tests/test_ml_training_workflow.py::TestJSONIsotonicCalibrator::test_serialization PASSED
tests/test_ml_training_workflow.py::TestMLTrainingWorkflow::test_workflow_success_happy_path PASSED
tests/test_ml_training_workflow.py::TestMLTrainingWorkflow::test_workflow_progress_tracking PASSED
tests/test_ml_training_workflow.py::TestMLTrainingWorkflow::test_workflow_pause_resume PASSED
tests/test_ml_training_workflow.py::TestMLTrainingWorkflow::test_workflow_cancellation PASSED
tests/test_ml_training_workflow.py::TestMLTrainingWorkflow::test_workflow_retry_on_failure PASSED
tests/test_ml_training_workflow.py::TestMLTrainingWorkflow::test_workflow_all_retries_exhausted PASSED
tests/test_ml_training_workflow.py::TestMLTrainingWorkflow::test_checkpoint_recovery_after_crash PASSED
tests/test_ml_training_workflow.py::TestMLTrainingWorkflow::test_heartbeat_monitoring PASSED
tests/test_ml_training_workflow.py::TestMLTrainingWorkflow::test_metrics_validation PASSED
tests/test_ml_training_workflow.py::TestErrorHandling::test_missing_training_data PASSED
tests/test_ml_training_workflow.py::TestErrorHandling::test_insufficient_training_samples PASSED
tests/test_ml_training_workflow.py::TestPerformance::test_workflow_completes_within_timeout PASSED
tests/test_ml_training_workflow.py::TestHelperFunctions::test_create_training_workflow_id PASSED

========================== 19 passed in 4.82s ==========================
```

## Test Data

### Sample Trade Structure

```json
{
  "state": "CLOSED",
  "symbol": "MES",
  "strategy_name": "momentum",
  "side": "BUY",
  "session_type": "RTH",
  "contracts": 1,
  "entry_price": 5023.45,
  "exit_price": 5048.75,
  "pnl": 31.50,
  "timestamp_utc": "2024-01-01T10:30:00+00:00",
  "entry_timestamp_utc": 1704104400,
  "close_timestamp_utc": 1704105300
}
```

### Feature Matrix (8 features)

1. `strategy_cat` - Normalized strategy index [0, 1]
2. `symbol_grp` - Normalized symbol index [0, 1]
3. `session_rth` - Binary: 1.0 if RTH, 0.0 if ETH
4. `side_buy` - Binary: 1.0 if BUY, 0.0 if SELL
5. `hour_sin` - Sin encoding of entry hour [-1, 1]
6. `hour_cos` - Cos encoding of entry hour [-1, 1]
7. `dow_sin` - Sin encoding of day of week [-1, 1]
8. `dow_cos` - Cos encoding of day of week [-1, 1]

## Metrics Validation

Tests validate all metrics are within expected ranges:

```python
# Expected metric ranges
assert 0 <= metrics["brier_score"] <= 1.0
assert 0 <= metrics["roc_auc"] <= 1.0
assert 0 <= metrics["ece"] <= 1.0
assert 0 <= metrics["win_rate"] <= 1.0
assert metrics["test_samples"] > 0
```

## Acceptance Criteria

✅ **All 4 core tests pass** (plus 15 additional test cases)
- Happy path: successful training completion
- Failure path: activity crash with auto-retry
- Cancellation: workflow cancelled mid-training
- Checkpoint resume: restart from checkpoint

✅ **Extended validation**:
- Progress tracking via get_progress() query
- Heartbeat monitoring for long-running tasks
- Metrics validation (Brier, AUC, ECE, win rate)
- Error handling (missing data, insufficient samples)
- Performance validation (<5s execution)

## Troubleshooting

### Import Errors

If you encounter import errors:

```bash
# Ensure project root is in PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:C:\Users\kenne\algotrendy\algotrendy-v6"
```

### Missing Dependencies

```bash
# Install all test dependencies
pip install pytest pytest-asyncio temporalio catboost scikit-learn numpy
```

### Temporal Version Conflicts

Ensure Temporal SDK version is compatible:

```bash
pip install temporalio>=1.5.0
```

## CI/CD Integration

Add to GitHub Actions or CI pipeline:

```yaml
- name: Run ML Training Workflow Tests
  run: |
    cd algotrendy-v6
    pytest tests/test_ml_training_workflow.py -v --tb=short
```

## Next Steps

After Task 3.4 completion:
- **Task 3.5**: Document Workflow Retry Policies and Timeouts
- **Task 4.1**: Create AgentExecutionWorkflow for Scheduled Agents
- **Task 5.1**: Design A2ASprintWorkflow Architecture

## Related Files

- **Workflow**: `workflows/ml_training_workflow.py`
- **Activities**: `workflows/ml_training_activities.py`
- **Agent Profile**: `agents/profiles/ops/mem-confidence-trainer.md`
- **Tasks**: `TEMPORAL_INTEGRATION_TASKS.md`
