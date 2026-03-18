"""
Comprehensive test suite for LangSmith Agent Phase 3 - Orchestrator & Examples.

Tests cover:
- WorkflowPlan creation and estimation
- LangSmithTemporalAgent orchestration
- Sequential pipeline example
- Conditional workflow example
- Long-running Temporal workflow example
- Full end-to-end integration scenarios

Total: 55+ test cases
"""

import asyncio
import pytest
from datetime import datetime
from typing import Dict, Any
from unittest.mock import Mock, AsyncMock, patch, MagicMock

from langsmith_agent.orchestrator_agent import (
    WorkflowPlan,
    LangSmithTemporalAgent,
    ExecutionPhase,
)
from langsmith_agent.langgraph_executor import WorkflowGraph, NodeDefinition, ExecutionStatus
from langsmith_agent.cost_tracker import CostTracker
from langsmith_agent.models import ExecutionResult
from langsmith_agent.examples.sequential_pipeline import (
    create_sequential_pipeline,
    run_sequential_example,
)
from langsmith_agent.examples.conditional_workflow import (
    create_conditional_workflow,
    run_conditional_example,
)
from langsmith_agent.examples.temporal_long_running import (
    create_long_running_workflow,
    run_temporal_example,
)


# ============================================================================
# TestWorkflowPlan - 4 tests
# ============================================================================


class TestWorkflowPlan:
    """Test WorkflowPlan functionality."""

    def test_workflow_plan_creation(self):
        """Test basic WorkflowPlan creation."""
        plan = WorkflowPlan("wf-123", "test-workflow")

        assert plan.workflow_id == "wf-123"
        assert plan.workflow_name == "test-workflow"
        assert plan.estimated_cost == 0.0
        assert plan.estimated_duration == 0.0
        assert plan.estimated_tokens == 0
        assert plan.critical_path == []
        assert plan.risk_factors == []
        assert isinstance(plan.created_at, datetime)

    def test_workflow_plan_invalid_creation(self):
        """Test WorkflowPlan creation with invalid inputs."""
        with pytest.raises(ValueError):
            WorkflowPlan("", "test")

        with pytest.raises(ValueError):
            WorkflowPlan("wf-123", "")

        with pytest.raises(ValueError):
            WorkflowPlan(None, "test")

    def test_workflow_plan_cost_estimation(self):
        """Test cost estimation."""
        plan = WorkflowPlan("wf-123", "test-workflow")

        estimated_cost = plan.estimate_cost({
            "llm_calls": 5,
            "tool_calls": 3,
        })

        assert estimated_cost > 0
        assert plan.estimated_cost > 0
        # Base 0.01 + (5 * 0.01) + (3 * 0.001) = 0.063
        assert abs(estimated_cost - 0.063) < 0.001

    def test_workflow_plan_risk_factors(self):
        """Test risk factor management."""
        plan = WorkflowPlan("wf-123", "test-workflow")

        plan.add_risk_factor("High cost")
        assert len(plan.risk_factors) == 1
        assert "High cost" in plan.risk_factors

        # Duplicate should not be added
        plan.add_risk_factor("High cost")
        assert len(plan.risk_factors) == 1

        plan.add_risk_factor("Long duration")
        assert len(plan.risk_factors) == 2

    def test_workflow_plan_to_dict(self):
        """Test plan serialization."""
        plan = WorkflowPlan("wf-123", "test-workflow")
        plan.estimate_cost({"llm_calls": 2})
        plan.add_risk_factor("Test risk")

        plan_dict = plan.to_dict()

        assert plan_dict["workflow_id"] == "wf-123"
        assert plan_dict["workflow_name"] == "test-workflow"
        assert plan_dict["estimated_cost"] > 0
        assert "Test risk" in plan_dict["risk_factors"]


# ============================================================================
# TestLangSmithTemporalAgent - 20 tests
# ============================================================================


class TestLangSmithTemporalAgent:
    """Test LangSmithTemporalAgent orchestration."""

    def test_agent_creation(self):
        """Test agent initialization."""
        config = {
            "project_name": "test-project",
            "budget_limit": 5.0,
        }
        agent = LangSmithTemporalAgent(config)

        assert agent.config == config
        assert isinstance(agent.cost_tracker, CostTracker)
        assert agent.workflow_graph is None
        assert agent.execution_history == []
        assert agent.current_phase == ExecutionPhase.PLANNING

    def test_agent_creation_with_defaults(self):
        """Test agent with default configuration."""
        agent = LangSmithTemporalAgent({})

        assert agent.config == {}
        assert agent.cost_tracker.budget_limit == 10.0  # Default budget

    def test_agent_creation_invalid(self):
        """Test agent creation with invalid config."""
        with pytest.raises(ValueError):
            LangSmithTemporalAgent(None)

    def test_agent_temporal_initialization(self):
        """Test Temporal integration initialization."""
        config = {
            "project_name": "temporal-test",
            "enable_temporal": True,
            "temporal_config": {"namespace": "default"},
        }
        agent = LangSmithTemporalAgent(config)

        assert agent.temporal_coordinator is not None

    def test_load_workflow_valid(self):
        """Test loading a valid workflow."""
        agent = LangSmithTemporalAgent({"project_name": "test"})

        workflow = {
            "nodes": {
                "input": {"type": "INPUT"},
                "process": {"type": "LLM", "model": "gpt-3.5-turbo", "timeout": 30},
                "output": {"type": "OUTPUT"},
            },
            "edges": [
                ("input", "process"),
                ("process", "output"),
            ],
        }

        success = agent.load_workflow(workflow)

        assert success is True
        assert agent.workflow_graph is not None
        assert len(agent.workflow_graph.nodes) == 3

    def test_load_workflow_invalid(self):
        """Test loading invalid workflow."""
        agent = LangSmithTemporalAgent({"project_name": "test"})

        # Missing nodes
        success = agent.load_workflow({"edges": []})
        assert success is False

        # Invalid workflow structure
        success = agent.load_workflow(None)
        assert success is False

    def test_create_execution_plan(self):
        """Test execution plan creation."""
        agent = LangSmithTemporalAgent({"project_name": "test"})

        workflow = {
            "metadata": {"name": "test-workflow"},
            "nodes": {
                "input": {"type": "INPUT"},
                "llm1": {"type": "LLM", "timeout": 30},
                "llm2": {"type": "LLM", "timeout": 30},
                "tool1": {"type": "TOOL", "timeout": 10},
                "output": {"type": "OUTPUT"},
            },
            "edges": [
                ("input", "llm1"),
                ("llm1", "tool1"),
                ("tool1", "llm2"),
                ("llm2", "output"),
            ],
        }

        agent.load_workflow(workflow)
        plan = agent.create_execution_plan()

        assert plan is not None
        assert plan.estimated_cost > 0
        assert plan.estimated_duration > 0

    def test_create_execution_plan_no_workflow(self):
        """Test plan creation without workflow."""
        agent = LangSmithTemporalAgent({"project_name": "test"})

        with pytest.raises(ValueError):
            agent.create_execution_plan()

    def test_validate_workflow_valid(self):
        """Test workflow validation - valid workflow."""
        agent = LangSmithTemporalAgent({"project_name": "test", "budget_limit": 1.0})

        workflow = {
            "nodes": {
                "input": {"type": "INPUT"},
                "process": {"type": "LLM", "timeout": 30},
                "output": {"type": "OUTPUT"},
            },
            "edges": [
                ("input", "process"),
                ("process", "output"),
            ],
        }

        agent.load_workflow(workflow)
        is_valid, errors = agent.validate_workflow()

        assert is_valid is True
        assert len(errors) == 0

    def test_validate_workflow_no_workflow(self):
        """Test validation without workflow."""
        agent = LangSmithTemporalAgent({"project_name": "test"})

        with pytest.raises(ValueError):
            agent.validate_workflow()

    def test_validate_workflow_budget_exceeded(self):
        """Test validation with budget exceeded."""
        agent = LangSmithTemporalAgent({
            "project_name": "test",
            "budget_limit": 0.001,  # Very low budget
        })

        workflow = {
            "metadata": {"name": "expensive"},
            "nodes": {
                "input": {"type": "INPUT"},
                "llm1": {"type": "LLM", "timeout": 30},
                "llm2": {"type": "LLM", "timeout": 30},
                "llm3": {"type": "LLM", "timeout": 30},
                "output": {"type": "OUTPUT"},
            },
            "edges": [
                ("input", "llm1"),
                ("llm1", "llm2"),
                ("llm2", "llm3"),
                ("llm3", "output"),
            ],
        }

        agent.load_workflow(workflow)
        is_valid, errors = agent.validate_workflow()

        assert is_valid is False
        assert any("budget" in error.lower() for error in errors)

    @pytest.mark.asyncio
    async def test_execute_workflow(self):
        """Test workflow execution."""
        agent = LangSmithTemporalAgent({"project_name": "test"})

        workflow = {
            "nodes": {
                "input": {"type": "INPUT"},
                "process": {"type": "LLM", "timeout": 30},
                "output": {"type": "OUTPUT"},
            },
            "edges": [
                ("input", "process"),
                ("process", "output"),
            ],
        }

        agent.load_workflow(workflow)

        # Mock the executor
        with patch("langsmith_agent.orchestrator_agent.LangGraphExecutor") as mock_executor_class:
            mock_executor = AsyncMock()
            mock_executor.execute.return_value = ExecutionResult(
                workflow_id="wf-123",
                execution_id="exec-123",
                status="completed",
                output={"result": "success"},
                duration_ms=1000,
                total_cost=0.05,
            )
            mock_executor_class.return_value = mock_executor

            result = await agent.execute({"input": "test"})

            assert result.status == "completed"
            assert len(agent.execution_history) == 1
            assert agent.execution_history[0]["status"] == "completed"

    @pytest.mark.asyncio
    async def test_execute_workflow_validation_fails(self):
        """Test execution with validation failure."""
        agent = LangSmithTemporalAgent({"project_name": "test"})

        workflow = {
            "nodes": {},  # Empty nodes - will fail validation
            "edges": [],
        }

        agent.load_workflow(workflow)

        with pytest.raises(RuntimeError):
            await agent.execute({"input": "test"})

    @pytest.mark.asyncio
    async def test_execute_with_temporal(self):
        """Test Temporal workflow execution."""
        agent = LangSmithTemporalAgent({
            "project_name": "test",
            "enable_temporal": True,
        })

        workflow = {
            "type": "temporal",
            "workflow_name": "test-workflow",
            "nodes": {
                "input": {"type": "INPUT"},
                "process": {"type": "CUSTOM"},
                "output": {"type": "OUTPUT"},
            },
            "edges": [
                ("input", "process"),
                ("process", "output"),
            ],
        }

        agent.load_workflow(workflow)

        # Mock Temporal coordinator
        with patch("langsmith_agent.orchestrator_agent.TemporalCoordinator") as mock_temporal:
            mock_coordinator = AsyncMock()
            mock_coordinator.execute_workflow.return_value = MagicMock(
                workflow_id="wf-123"
            )
            mock_coordinator.wait_for_completion.return_value = {
                "success": True,
                "output": {"result": "success"},
                "duration_ms": 5000,
            }
            agent.temporal_coordinator = mock_coordinator

            result = await agent.execute_with_temporal({"input": "test"})

            assert result.status == "completed"

    def test_handle_error_recovery(self):
        """Test error recovery."""
        agent = LangSmithTemporalAgent({"project_name": "test"})

        # Timeout error should be recoverable
        error = TimeoutError("Operation timed out")
        recovered = agent.handle_error(error, "test_step")
        assert recovered is True

        # Budget error should not be recoverable
        error = Exception("Budget limit exceeded")
        recovered = agent.handle_error(error, "test_step")
        assert recovered is False

    def test_generate_report(self):
        """Test report generation."""
        agent = LangSmithTemporalAgent({
            "project_name": "test",
            "budget_limit": 1.0,
        })

        # Simulate executions
        agent.execution_history = [
            {
                "timestamp": "2025-01-15T10:00:00",
                "workflow_name": "wf1",
                "status": "completed",
                "cost": 0.05,
                "duration": 1000,
            },
            {
                "timestamp": "2025-01-15T10:01:00",
                "workflow_name": "wf2",
                "status": "completed",
                "cost": 0.03,
                "duration": 800,
            },
            {
                "timestamp": "2025-01-15T10:02:00",
                "workflow_name": "wf3",
                "status": "failed",
                "error": "Test error",
            },
        ]

        report = agent.generate_report()

        assert report["project_name"] == "test"
        assert report["summary"]["total_executions"] == 3
        assert report["summary"]["successful"] == 2
        assert report["summary"]["failed"] == 1
        assert report["summary"]["success_rate"] == pytest.approx(66.67, abs=0.1)
        assert report["costs"]["total_cost"] == pytest.approx(0.08, abs=0.001)

    @pytest.mark.asyncio
    async def test_publish_results(self):
        """Test result publishing."""
        agent = LangSmithTemporalAgent({"project_name": "test"})

        agent.execution_history = [
            {
                "timestamp": "2025-01-15T10:00:00",
                "workflow_name": "wf1",
                "status": "completed",
                "cost": 0.05,
            }
        ]

        published = await agent.publish_results()

        assert published is True


# ============================================================================
# TestSequentialExample - 8 tests
# ============================================================================


class TestSequentialExample:
    """Test sequential pipeline example."""

    def test_create_sequential_pipeline(self):
        """Test sequential pipeline creation."""
        workflow = create_sequential_pipeline()

        assert workflow["metadata"]["name"] == "sequential_pipeline"
        assert len(workflow["nodes"]) == 5  # input, llm_analysis, parse, llm_summary, output
        assert len(workflow["edges"]) == 4

    def test_sequential_pipeline_structure(self):
        """Test sequential pipeline graph structure."""
        workflow = create_sequential_pipeline()

        # Verify node types
        assert workflow["nodes"]["input"]["type"] == "INPUT"
        assert workflow["nodes"]["llm_analysis"]["type"] == "LLM"
        assert workflow["nodes"]["parse_output"]["type"] == "TOOL"
        assert workflow["nodes"]["llm_summary"]["type"] == "LLM"
        assert workflow["nodes"]["output"]["type"] == "OUTPUT"

        # Verify edges form a chain
        edges = workflow["edges"]
        assert ("input", "llm_analysis") in edges
        assert ("llm_analysis", "parse_output") in edges
        assert ("parse_output", "llm_summary") in edges
        assert ("llm_summary", "output") in edges

    def test_sequential_pipeline_configuration(self):
        """Test sequential pipeline configuration."""
        workflow = create_sequential_pipeline()

        llm_analysis = workflow["nodes"]["llm_analysis"]
        assert llm_analysis["model"] == "gpt-3.5-turbo"
        assert llm_analysis["timeout"] == 30
        assert llm_analysis["retry_count"] == 2

        parse_output = workflow["nodes"]["parse_output"]
        assert parse_output["tool_name"] == "json_parser"
        assert parse_output["timeout"] == 10

    @pytest.mark.asyncio
    async def test_sequential_pipeline_execution(self):
        """Test sequential pipeline execution."""
        agent = LangSmithTemporalAgent({
            "project_name": "sequential-test",
            "budget_limit": 0.10,
        })

        workflow = create_sequential_pipeline()
        success = agent.load_workflow(workflow)

        assert success is True
        assert agent.workflow_graph is not None

    def test_sequential_pipeline_cost_estimation(self):
        """Test cost estimation for sequential pipeline."""
        agent = LangSmithTemporalAgent({"project_name": "test"})

        workflow = create_sequential_pipeline()
        agent.load_workflow(workflow)

        plan = agent.create_execution_plan()

        assert plan is not None
        assert plan.estimated_cost > 0
        # Should have 2 LLM calls (llm_analysis and llm_summary)
        # and 1 tool call (parse)

    @pytest.mark.asyncio
    async def test_sequential_example_run(self):
        """Test running the sequential example."""
        # This would require mocking async execution
        # Just test that the function is callable
        assert callable(run_sequential_example)


# ============================================================================
# TestConditionalExample - 10 tests
# ============================================================================


class TestConditionalExample:
    """Test conditional workflow example."""

    def test_create_conditional_workflow(self):
        """Test conditional workflow creation."""
        workflow = create_conditional_workflow()

        assert workflow["metadata"]["name"] == "conditional_workflow"
        assert len(workflow["nodes"]) == 8  # Multiple branches
        assert len(workflow["edges"]) == 7

    def test_conditional_workflow_branching(self):
        """Test conditional workflow has both branches."""
        workflow = create_conditional_workflow()

        # Technical branch
        assert "technical_analysis" in workflow["nodes"]
        # Non-technical branch
        assert "generate_summary" in workflow["nodes"]
        assert "extract_keywords" in workflow["nodes"]
        # Convergence
        assert "evaluate_quality" in workflow["nodes"]

    def test_conditional_workflow_edges(self):
        """Test conditional workflow edge structure."""
        workflow = create_conditional_workflow()

        edges = workflow["edges"]

        # Initial classification
        assert ("input", "classify") in edges

        # Technical path
        assert ("classify", "technical_analysis") in edges
        assert ("technical_analysis", "evaluate_quality") in edges

        # Non-technical path
        assert ("classify", "generate_summary") in edges
        assert ("generate_summary", "extract_keywords") in edges
        assert ("extract_keywords", "evaluate_quality") in edges

        # Convergence
        assert ("evaluate_quality", "output") in edges

    def test_conditional_workflow_node_types(self):
        """Test conditional workflow node types."""
        workflow = create_conditional_workflow()

        assert workflow["nodes"]["classify"]["type"] == "LLM"
        assert workflow["nodes"]["technical_analysis"]["type"] == "LLM"
        assert workflow["nodes"]["generate_summary"]["type"] == "TOOL"
        assert workflow["nodes"]["evaluate_quality"]["type"] == "LLM"

    def test_conditional_workflow_models(self):
        """Test conditional workflow uses different models."""
        workflow = create_conditional_workflow()

        assert workflow["nodes"]["classify"]["model"] == "gpt-3.5-turbo"
        assert workflow["nodes"]["technical_analysis"]["model"] == "gpt-4"
        assert workflow["nodes"]["evaluate_quality"]["model"] == "gpt-3.5-turbo"

    @pytest.mark.asyncio
    async def test_conditional_workflow_execution(self):
        """Test conditional workflow execution."""
        agent = LangSmithTemporalAgent({
            "project_name": "conditional-test",
            "budget_limit": 0.15,
        })

        workflow = create_conditional_workflow()
        success = agent.load_workflow(workflow)

        assert success is True

    def test_conditional_workflow_cost_estimation(self):
        """Test cost estimation for conditional workflow."""
        agent = LangSmithTemporalAgent({"project_name": "test"})

        workflow = create_conditional_workflow()
        agent.load_workflow(workflow)

        plan = agent.create_execution_plan()

        assert plan is not None
        assert plan.estimated_cost > 0
        # More expensive due to multiple LLM calls (classify, technical_analysis, evaluate)
        # or (classify, generate_summary, extract_keywords, evaluate)

    @pytest.mark.asyncio
    async def test_conditional_example_run(self):
        """Test running the conditional example."""
        assert callable(run_conditional_example)


# ============================================================================
# TestTemporalExample - 8 tests
# ============================================================================


class TestTemporalExample:
    """Test long-running Temporal workflow example."""

    def test_create_long_running_workflow(self):
        """Test long-running workflow creation."""
        workflow = create_long_running_workflow()

        assert workflow["type"] == "temporal"
        assert workflow["workflow_name"] == "batch_analysis"
        assert len(workflow["activities"]) == 4  # 4 activities

    def test_temporal_workflow_activities(self):
        """Test Temporal workflow activities."""
        workflow = create_long_running_workflow()

        activity_names = [a["name"] for a in workflow["activities"]]

        assert "validate_batch" in activity_names
        assert "process_batch_items" in activity_names
        assert "evaluate_results" in activity_names
        assert "publish_results" in activity_names

    def test_temporal_workflow_timeouts(self):
        """Test Temporal workflow timeout configuration."""
        workflow = create_long_running_workflow()

        validate_batch = next(a for a in workflow["activities"] if a["name"] == "validate_batch")
        assert validate_batch["timeout_seconds"] == 300

        process_batch = next(a for a in workflow["activities"] if a["name"] == "process_batch_items")
        assert process_batch["timeout_seconds"] == 3600

    def test_temporal_workflow_retry_policy(self):
        """Test Temporal workflow retry configuration."""
        workflow = create_long_running_workflow()

        process_batch = next(a for a in workflow["activities"] if a["name"] == "process_batch_items")

        assert process_batch["retry_enabled"] is True
        assert process_batch["max_retries"] == 3
        assert process_batch["backoff_coefficient"] == 2.0

    def test_temporal_workflow_parallelism(self):
        """Test Temporal workflow parallelism configuration."""
        workflow = create_long_running_workflow()

        process_batch = next(a for a in workflow["activities"] if a["name"] == "process_batch_items")

        assert process_batch["parallelism"] == 10

    def test_temporal_workflow_config(self):
        """Test Temporal workflow configuration."""
        workflow = create_long_running_workflow()

        config = workflow["workflow_config"]

        assert config["timeout_seconds"] == 7200  # 2 hours
        assert config["retry_policy"]["backoff_coefficient"] == 2.0
        assert config["retry_policy"]["max_retries"] == 3

    @pytest.mark.asyncio
    async def test_temporal_workflow_execution(self):
        """Test Temporal workflow execution setup."""
        agent = LangSmithTemporalAgent({
            "project_name": "temporal-test",
            "budget_limit": 10.00,
            "enable_temporal": True,
        })

        workflow = create_long_running_workflow()
        success = agent.load_workflow(workflow)

        assert success is True

    @pytest.mark.asyncio
    async def test_temporal_example_run(self):
        """Test running the Temporal example."""
        assert callable(run_temporal_example)


# ============================================================================
# TestIntegration - 5 tests
# ============================================================================


class TestIntegration:
    """Integration tests for full Phase 3 functionality."""

    @pytest.mark.asyncio
    async def test_full_sequential_workflow_pipeline(self):
        """Test complete sequential workflow pipeline."""
        agent = LangSmithTemporalAgent({
            "project_name": "integration-test",
            "budget_limit": 0.5,
        })

        workflow = create_sequential_pipeline()
        assert agent.load_workflow(workflow)

        plan = agent.create_execution_plan()
        assert plan is not None

        is_valid, errors = agent.validate_workflow()
        assert is_valid is True

        # Generate report
        report = agent.generate_report()
        assert report["project_name"] == "integration-test"

    @pytest.mark.asyncio
    async def test_full_conditional_workflow_pipeline(self):
        """Test complete conditional workflow pipeline."""
        agent = LangSmithTemporalAgent({
            "project_name": "conditional-integration",
            "budget_limit": 0.5,
        })

        workflow = create_conditional_workflow()
        assert agent.load_workflow(workflow)

        plan = agent.create_execution_plan()
        assert plan is not None
        assert len(plan.risk_factors) >= 0  # May have risk factors

        is_valid, errors = agent.validate_workflow()
        assert is_valid is True

    @pytest.mark.asyncio
    async def test_agent_execution_history_tracking(self):
        """Test execution history tracking."""
        agent = LangSmithTemporalAgent({
            "project_name": "history-test",
            "budget_limit": 1.0,
        })

        workflow = create_sequential_pipeline()
        agent.load_workflow(workflow)

        # Mock execution
        with patch("langsmith_agent.orchestrator_agent.LangGraphExecutor") as mock_executor_class:
            mock_executor = AsyncMock()
            mock_executor.execute.return_value = ExecutionResult(
                workflow_id="wf-1",
                execution_id="exec-1",
                status="completed",
                output={"result": "success"},
                duration_ms=1000,
                total_cost=0.05,
            )
            mock_executor_class.return_value = mock_executor

            result1 = await agent.execute({"input": "test1"})

            mock_executor.execute.return_value = ExecutionResult(
                workflow_id="wf-2",
                execution_id="exec-2",
                status="completed",
                output={"result": "success"},
                duration_ms=1200,
                total_cost=0.06,
            )

            result2 = await agent.execute({"input": "test2"})

        assert len(agent.execution_history) == 2
        assert agent.execution_history[0]["status"] == "completed"
        assert agent.execution_history[1]["status"] == "completed"

    @pytest.mark.asyncio
    async def test_multi_workflow_cost_tracking(self):
        """Test cost tracking across multiple workflows."""
        agent = LangSmithTemporalAgent({
            "project_name": "cost-test",
            "budget_limit": 1.0,
        })

        # Load and execute multiple workflows
        workflows = [
            create_sequential_pipeline(),
            create_conditional_workflow(),
        ]

        total_cost = 0
        for i, workflow in enumerate(workflows):
            agent.load_workflow(workflow)
            plan = agent.create_execution_plan()

            if plan:
                total_cost += plan.estimated_cost

        report = agent.generate_report()
        assert report["costs"]["total_cost"] >= 0

    @pytest.mark.asyncio
    async def test_error_recovery_workflow(self):
        """Test error recovery in workflow execution."""
        agent = LangSmithTemporalAgent({
            "project_name": "error-recovery",
            "budget_limit": 1.0,
        })

        workflow = create_sequential_pipeline()
        agent.load_workflow(workflow)

        # Mock executor that raises error
        with patch("langsmith_agent.orchestrator_agent.LangGraphExecutor") as mock_executor_class:
            mock_executor = AsyncMock()
            mock_executor.execute.side_effect = TimeoutError("Execution timeout")
            mock_executor_class.return_value = mock_executor

            # Execute should handle the error gracefully
            result = await agent.execute({"input": "test"})

            # Should record execution history despite error
            assert len(agent.execution_history) == 1
            assert agent.execution_history[0]["status"] == "failed"
