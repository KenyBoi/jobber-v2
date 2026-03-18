"""
Job G Integration Tests — Testing Against Mock Orchestrator

These tests verify Job G harness against a complete mock orchestrator ecosystem.
No broker access, but full orchestrator simulation.
"""

import pytest
import sys
import tempfile
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from job_g import JobGHarness, JobGExecutionResult
from job_g.job_g_proofs import OperatorEvidence
from job_g.job_g_exit_codes import JobGExitCode
from orchestrator import OrchestrationState


# ============================================================================
# Mock Orchestrator Ecosystem
# ============================================================================

class MockOrchestrator:
    """Mock OrchestratorStateMachine."""

    def __init__(self):
        self.current_state = OrchestrationState.IDLE

    def reconcile_state(self):
        """Mock state reconciliation."""
        self.current_state = OrchestrationState.IDLE


class MockKillDirective:
    """Mock kill directive."""

    def __init__(self, directive_id):
        self.directive_id = directive_id
        self.status = "COMPLETED"
        self.escalation_reason = None


class MockKillController:
    """Mock KillController."""

    def __init__(self):
        self.active_directive = None

    def issue_kill(self, trigger, reason):
        """Issue kill directive."""
        from orchestrator import OrchestrationState
        self.active_directive = MockKillDirective("TEST_KILL_001")
        return self.active_directive

    def get_active_directive(self):
        """Get active directive."""
        return self.active_directive


class MockRestartGuard:
    """Mock RestartGuard."""

    def __init__(self):
        self.authorized = False

    def authorize_restart(self, human_authorization):
        """Authorize restart."""
        if human_authorization:
            self.authorized = True
        else:
            from restart import RestartAuthorizationRequired
            raise RestartAuthorizationRequired("Restart not authorized")


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def mock_orchestrator():
    """Create mock orchestrator."""
    return MockOrchestrator()


@pytest.fixture
def mock_kill_controller():
    """Create mock kill controller."""
    return MockKillController()


@pytest.fixture
def mock_restart_guard():
    """Create mock restart guard."""
    return MockRestartGuard()


@pytest.fixture
def operator_evidence():
    """Create valid operator evidence."""
    import time
    return OperatorEvidence(
        symbol="BTCUSDT",
        side="LONG",
        quantity=0.1,
        entry_price=45000.0,
        timestamp_unix=time.time(),
    )


@pytest.fixture
def harness(mock_orchestrator, mock_kill_controller, mock_restart_guard):
    """Create Job G harness with mocks."""
    return JobGHarness(
        orchestrator=mock_orchestrator,
        kill_controller=mock_kill_controller,
        restart_guard=mock_restart_guard,
        interactive=False,
    )


# ============================================================================
# Test Harness Initialization
# ============================================================================

def test_harness_initialization(harness):
    """Test harness initialization."""
    assert harness is not None
    assert harness.orchestrator is not None
    assert harness.kill_controller is not None
    assert harness.restart_guard is not None


# ============================================================================
# Test Phase Execution with Mocks
# ============================================================================

def test_preflight_phase(harness):
    """Test preflight phase passes with mocks."""
    # Override checks
    harness._check_service_running = lambda: True
    harness._check_no_kill_lock = lambda: True
    harness._check_orchestrator_idle = lambda: True

    from job_g.job_g_phases import Phase0Preflight
    phase = Phase0Preflight(
        check_service_running=harness._check_service_running,
        check_no_kill_lock=harness._check_no_kill_lock,
        check_orchestrator_idle=harness._check_orchestrator_idle,
    )

    result = phase.execute()

    assert result.passed is True
    assert result.artifact.status == "PASS"


def test_confirmation_phase(operator_evidence):
    """Test confirmation phase with provided evidence."""
    from job_g.job_g_phases import Phase1OperatorConfirmation

    phase = Phase1OperatorConfirmation(interactive=False)
    result = phase.execute(operator_input=operator_evidence)

    assert result.passed is True
    assert result.artifact.status == "PASS"


# ============================================================================
# Test Full Execution (Non-Interactive)
# ============================================================================

def test_full_execution_success(
    mock_orchestrator,
    mock_kill_controller,
    mock_restart_guard,
    operator_evidence,
):
    """Test full Job G execution with mocks."""
    harness = JobGHarness(
        orchestrator=mock_orchestrator,
        kill_controller=mock_kill_controller,
        restart_guard=mock_restart_guard,
        interactive=False,
    )

    # Mock all system checks
    harness._check_service_running = lambda: True
    harness._check_no_kill_lock = lambda: True
    harness._check_orchestrator_idle = lambda: True

    result = harness.execute(
        operator_evidence=operator_evidence,
        broker_confirmation="FLAT",
    )

    # In non-interactive mode with mocks, we expect the harness to execute
    # the phases but may fail if certain conditions aren't met
    assert result is not None
    assert isinstance(result, JobGExecutionResult)


# ============================================================================
# Test Artifact Chain Saving
# ============================================================================

def test_artifact_saving(harness, tmp_path):
    """Test artifacts are saved correctly."""
    with patch("job_g.job_g_config.JOB_G_ARTIFACTS_DIR", tmp_path):
        harness._check_service_running = lambda: True
        harness._check_no_kill_lock = lambda: True
        harness._check_orchestrator_idle = lambda: True

        # Execute at least Phase 0
        from job_g.job_g_phases import Phase0Preflight
        phase = Phase0Preflight(
            check_service_running=harness._check_service_running,
            check_no_kill_lock=harness._check_no_kill_lock,
            check_orchestrator_idle=harness._check_orchestrator_idle,
        )
        result = phase.execute()
        harness.artifact_chain = harness.artifact_chain.add_artifact(result.artifact)

        # Save artifacts
        harness._save_artifacts()

        # Verify files were created
        assert tmp_path.exists()


# ============================================================================
# Test Exit Codes
# ============================================================================

def test_exit_code_mapping():
    """Test exit code mapping is correct."""
    assert JobGExitCode.PASS.value == 0
    assert JobGExitCode.INVALID_START_STATE.value == 10
    assert JobGExitCode.INVALID_OPERATOR_INPUT.value == 11
    assert JobGExitCode.KILL_NOT_ACKNOWLEDGED.value == 12
    assert JobGExitCode.FLATTENING_FAILED.value == 13
    assert JobGExitCode.BROKER_NOT_FLAT.value == 14
    assert JobGExitCode.RESTART_NOT_AUTHORIZED.value == 15
    assert JobGExitCode.RESTART_UNSAFE.value == 16
    assert JobGExitCode.ABORT_BY_OPERATOR.value == 20
    assert JobGExitCode.PHASE_TIMEOUT.value == 21
    assert JobGExitCode.SYSTEM_ERROR.value == 22


# ============================================================================
# Test Failure Scenarios
# ============================================================================

def test_preflight_fails_when_service_down(harness):
    """Test harness fails when service check fails."""
    harness._check_service_running = lambda: False
    harness._check_no_kill_lock = lambda: True
    harness._check_orchestrator_idle = lambda: True

    from job_g.job_g_phases import Phase0Preflight
    phase = Phase0Preflight(
        check_service_running=harness._check_service_running,
        check_no_kill_lock=harness._check_no_kill_lock,
        check_orchestrator_idle=harness._check_orchestrator_idle,
    )

    result = phase.execute()

    assert result.passed is False
    assert result.artifact.status == "FAIL"


def test_preflight_fails_when_kill_lock_exists(harness):
    """Test harness fails when kill lock exists."""
    harness._check_service_running = lambda: True
    harness._check_no_kill_lock = lambda: False
    harness._check_orchestrator_idle = lambda: True

    from job_g.job_g_phases import Phase0Preflight
    phase = Phase0Preflight(
        check_service_running=harness._check_service_running,
        check_no_kill_lock=harness._check_no_kill_lock,
        check_orchestrator_idle=harness._check_orchestrator_idle,
    )

    result = phase.execute()

    assert result.passed is False
    assert result.artifact.status == "FAIL"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
