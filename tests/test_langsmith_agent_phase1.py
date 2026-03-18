"""Comprehensive test suite for LangSmith Agent Phase 1 - Core Foundation.

Tests all three modules: models, cost_tracker, and langsmith_tracer.
Total: 50 tests covering all functionality.
"""

import pytest
from datetime import datetime
from typing import Dict, Any

from langsmith_agent.models import (
    WorkflowDefinition,
    ExecutionContext,
    ExecutionResult,
    CostBreakdown,
    TraceMetadata,
)
from langsmith_agent.cost_tracker import (
    TokenCounter,
    CostCalculator,
    CostTracker,
)
from langsmith_agent.langsmith_tracer import (
    TraceConfig,
    TraceSpan,
    LangSmithTracer,
)


# ============================================================================
# TestModels (8 tests)
# ============================================================================


class TestModels:
    """Tests for data models in models.py."""

    def test_workflow_definition_creation(self):
        """Test creating a WorkflowDefinition."""
        wf = WorkflowDefinition(
            id="wf-001",
            name="Test Workflow",
            nodes={"node1": {"type": "input"}},
            edges=[],
            entry_point="node1",
        )
        assert wf.id == "wf-001"
        assert wf.name == "Test Workflow"
        assert "node1" in wf.nodes
        assert wf.entry_point == "node1"

    def test_workflow_definition_with_metadata(self):
        """Test WorkflowDefinition with metadata."""
        wf = WorkflowDefinition(
            id="wf-002",
            name="Complex Workflow",
            nodes={"a": {}, "b": {}},
            edges=[("a", "b")],
            entry_point="a",
            metadata={"version": "1.0", "author": "test"},
        )
        assert wf.metadata["version"] == "1.0"
        assert wf.metadata["author"] == "test"

    def test_workflow_definition_immutable(self):
        """Test that WorkflowDefinition is immutable (frozen)."""
        wf = WorkflowDefinition(
            id="wf-003",
            name="Test",
            nodes={},
            edges=[],
            entry_point="node1",
        )
        with pytest.raises(AttributeError):
            wf.id = "wf-004"

    def test_execution_context_creation(self):
        """Test creating an ExecutionContext."""
        start = datetime.utcnow()
        ctx = ExecutionContext(
            workflow_id="wf-001",
            execution_id="exec-001",
            trace_id="trace-001",
            start_time=start,
        )
        assert ctx.workflow_id == "wf-001"
        assert ctx.execution_id == "exec-001"
        assert ctx.state == {}
        assert ctx.cost_so_far == 0.0

    def test_execution_context_with_state(self):
        """Test ExecutionContext with state tracking."""
        ctx = ExecutionContext(
            workflow_id="wf-001",
            execution_id="exec-001",
            trace_id="trace-001",
            start_time=datetime.utcnow(),
            state={"current_node": "node2", "data": "test"},
            cost_so_far=0.005,
            tokens_used=100,
        )
        assert ctx.state["current_node"] == "node2"
        assert ctx.cost_so_far == 0.005
        assert ctx.tokens_used == 100

    def test_execution_result_immutable(self):
        """Test that ExecutionResult is immutable."""
        result = ExecutionResult(
            success=True,
            output={"answer": 42},
            execution_duration=1.5,
            total_cost=0.01,
            total_tokens=100,
            trace_url="https://example.com",
        )
        with pytest.raises(AttributeError):
            result.success = False

    def test_execution_result_with_errors(self):
        """Test ExecutionResult with errors."""
        result = ExecutionResult(
            success=False,
            output=None,
            execution_duration=0.5,
            total_cost=0.002,
            total_tokens=50,
            trace_url="https://example.com",
            errors=["Model timeout", "Retry failed"],
        )
        assert len(result.errors) == 2
        assert "Model timeout" in result.errors

    def test_trace_metadata_creation(self):
        """Test creating TraceMetadata."""
        meta = TraceMetadata(
            trace_id="trace-001",
            project_name="production",
            execution_id="exec-001",
            workflow_name="Classifier",
            start_time=datetime.utcnow(),
            end_time=None,
            status="running",
        )
        assert meta.trace_id == "trace-001"
        assert meta.status == "running"
        assert meta.end_time is None


# ============================================================================
# TestTokenCounter (6 tests)
# ============================================================================


class TestTokenCounter:
    """Tests for TokenCounter class."""

    def test_token_counter_creation(self):
        """Test creating a TokenCounter."""
        counter = TokenCounter()
        assert counter.get_total_tokens() == 0
        assert counter.by_model == {}

    def test_add_tokens_single_model(self):
        """Test adding tokens for a single model."""
        counter = TokenCounter()
        counter.add_tokens("gpt-4", 100, 150)
        assert counter.get_total_tokens() == 250
        tokens = counter.get_tokens("gpt-4")
        assert tokens["prompt"] == 100
        assert tokens["completion"] == 150

    def test_add_tokens_multiple_calls(self):
        """Test adding tokens across multiple calls."""
        counter = TokenCounter()
        counter.add_tokens("gpt-4", 100, 150)
        counter.add_tokens("gpt-4", 50, 75)
        assert counter.get_total_tokens() == 375
        tokens = counter.get_tokens("gpt-4")
        assert tokens["prompt"] == 150
        assert tokens["completion"] == 225

    def test_add_tokens_multiple_models(self):
        """Test adding tokens for multiple models."""
        counter = TokenCounter()
        counter.add_tokens("gpt-4", 100, 150)
        counter.add_tokens("gpt-3.5-turbo", 50, 75)
        assert counter.get_total_tokens() == 375

    def test_get_tokens_unknown_model(self):
        """Test getting tokens for unknown model."""
        counter = TokenCounter()
        counter.add_tokens("gpt-4", 100, 150)
        tokens = counter.get_tokens("claude-3")
        assert tokens["prompt"] == 0
        assert tokens["completion"] == 0

    def test_add_negative_tokens_raises_error(self):
        """Test that negative tokens raise ValueError."""
        counter = TokenCounter()
        with pytest.raises(ValueError):
            counter.add_tokens("gpt-4", -10, 100)
        with pytest.raises(ValueError):
            counter.add_tokens("gpt-4", 100, -10)


# ============================================================================
# TestCostCalculator (8 tests)
# ============================================================================


class TestCostCalculator:
    """Tests for CostCalculator class."""

    def test_calculator_creation(self):
        """Test creating a CostCalculator."""
        calc = CostCalculator()
        assert "gpt-4" in calc.MODEL_PRICES
        assert "gpt-3.5-turbo" in calc.MODEL_PRICES

    def test_calculate_cost_gpt4(self):
        """Test calculating cost for GPT-4."""
        calc = CostCalculator()
        # GPT-4: prompt $0.03/1K, completion $0.06/1K
        cost = calc.calculate_cost("gpt-4", 1000, 1000)
        assert abs(cost - 0.09) < 0.0001  # $0.03 + $0.06

    def test_calculate_cost_gpt35(self):
        """Test calculating cost for GPT-3.5-turbo."""
        calc = CostCalculator()
        # GPT-3.5: prompt $0.0005/1K, completion $0.0015/1K
        cost = calc.calculate_cost("gpt-3.5-turbo", 1000, 1000)
        assert abs(cost - 0.002) < 0.0001

    def test_calculate_cost_partial_tokens(self):
        """Test cost calculation with partial token counts."""
        calc = CostCalculator()
        cost = calc.calculate_cost("gpt-4", 100, 150)
        expected = (100 / 1000 * 0.03) + (150 / 1000 * 0.06)
        assert abs(cost - expected) < 0.0001

    def test_get_model_price(self):
        """Test retrieving model pricing."""
        calc = CostCalculator()
        price = calc.get_model_price("gpt-4")
        assert price["prompt"] == 0.03
        assert price["completion"] == 0.06

    def test_get_price_unknown_model_raises_error(self):
        """Test that unknown model raises KeyError."""
        calc = CostCalculator()
        with pytest.raises(KeyError):
            calc.get_model_price("unknown-model-xyz")

    def test_add_custom_pricing(self):
        """Test adding custom pricing."""
        calc = CostCalculator()
        calc.add_custom_pricing("my-model", 0.001, 0.002)
        price = calc.get_model_price("my-model")
        assert price["prompt"] == 0.001
        assert price["completion"] == 0.002

    def test_add_negative_pricing_raises_error(self):
        """Test that negative pricing raises ValueError."""
        calc = CostCalculator()
        with pytest.raises(ValueError):
            calc.add_custom_pricing("model", -0.001, 0.002)


# ============================================================================
# TestCostTracker (10 tests)
# ============================================================================


class TestCostTracker:
    """Tests for CostTracker class."""

    def test_cost_tracker_creation(self):
        """Test creating a CostTracker."""
        tracker = CostTracker()
        assert tracker.get_total_cost() == 0.0
        assert tracker.get_total_tokens() == 0

    def test_record_single_llm_call(self):
        """Test recording a single LLM call."""
        tracker = CostTracker()
        breakdown = tracker.record_llm_call("gpt-4", 100, 150)
        assert breakdown.model_name == "gpt-4"
        assert breakdown.input_tokens == 100
        assert breakdown.output_tokens == 150
        assert tracker.get_total_cost() > 0

    def test_record_multiple_calls(self):
        """Test recording multiple LLM calls."""
        tracker = CostTracker()
        tracker.record_llm_call("gpt-4", 100, 150)
        tracker.record_llm_call("gpt-4", 50, 75)
        assert tracker.get_total_tokens() == 375
        assert len(tracker.calls) == 2

    def test_record_multiple_models(self):
        """Test recording calls from multiple models."""
        tracker = CostTracker()
        tracker.record_llm_call("gpt-4", 100, 150)
        tracker.record_llm_call("gpt-3.5-turbo", 200, 300)
        assert tracker.get_total_tokens() == 750

    def test_budget_enforcement(self):
        """Test that budget enforcement works."""
        tracker = CostTracker(budget_limit=0.001)
        with pytest.raises(ValueError):
            # This will exceed budget
            tracker.record_llm_call("gpt-4", 10000, 10000)

    def test_check_budget_exceeded(self):
        """Test budget exceeded check."""
        tracker = CostTracker(budget_limit=0.005)
        tracker.record_llm_call("gpt-4", 100, 150)
        assert not tracker.check_budget_exceeded()

    def test_get_cost_breakdown(self):
        """Test getting cost breakdown by model."""
        tracker = CostTracker()
        tracker.record_llm_call("gpt-4", 100, 150)
        tracker.record_llm_call("gpt-4", 50, 75)
        breakdown = tracker.get_cost_breakdown()
        assert "gpt-4" in breakdown
        assert breakdown["gpt-4"]["calls"] == 2
        assert breakdown["gpt-4"]["prompt_tokens"] == 150

    def test_get_cost_estimate(self):
        """Test cost estimation."""
        tracker = CostTracker()
        tracker.record_llm_call("gpt-4", 100, 150)
        estimate = tracker.get_cost_estimate(10)
        # Should estimate avg cost times remaining steps
        assert estimate > tracker.get_total_cost()

    def test_cost_report_generation(self):
        """Test cost report generation."""
        tracker = CostTracker()
        tracker.record_llm_call("gpt-4", 100, 150)
        report = tracker.get_cost_report()
        assert "LLM COST REPORT" in report
        assert "gpt-4" in report
        assert "Total Cost" in report

    def test_budget_percentage_in_report(self):
        """Test budget percentage in report."""
        tracker = CostTracker(budget_limit=1.0)
        tracker.record_llm_call("gpt-4", 100, 150)
        report = tracker.get_cost_report()
        assert "Budget" in report


# ============================================================================
# TestTraceConfig (4 tests)
# ============================================================================


class TestTraceConfig:
    """Tests for TraceConfig class."""

    def test_trace_config_creation(self):
        """Test creating TraceConfig."""
        config = TraceConfig(project_name="my-project")
        assert config.project_name == "my-project"
        assert config.enabled is True
        assert config.sample_rate == 1.0

    def test_trace_config_custom_values(self):
        """Test TraceConfig with custom values."""
        config = TraceConfig(
            project_name="test",
            enabled=False,
            capture_inputs=False,
            sample_rate=0.5,
        )
        assert config.enabled is False
        assert config.sample_rate == 0.5

    def test_invalid_sample_rate_raises_error(self):
        """Test that invalid sample rate raises ValueError."""
        with pytest.raises(ValueError):
            TraceConfig(project_name="test", sample_rate=1.5)

    def test_empty_project_name_raises_error(self):
        """Test that empty project name raises ValueError."""
        with pytest.raises(ValueError):
            TraceConfig(project_name="")


# ============================================================================
# TestTraceSpan (6 tests)
# ============================================================================


class TestTraceSpan:
    """Tests for TraceSpan class."""

    def test_trace_span_creation(self):
        """Test creating a TraceSpan."""
        span = TraceSpan("test_operation", "chain")
        assert span.name == "test_operation"
        assert span.span_type == "chain"
        assert span.end_time is None

    def test_set_input_output(self):
        """Test setting span inputs and outputs."""
        span = TraceSpan("op", "chain")
        span.set_input("text", "hello")
        span.set_output("result", "world")
        assert span.inputs["text"] == "hello"
        assert span.outputs["result"] == "world"

    def test_set_metadata(self):
        """Test setting span metadata."""
        span = TraceSpan("op", "chain")
        span.set_metadata("tokens", 100)
        span.set_metadata("model", "gpt-4")
        assert span.metadata["tokens"] == 100
        assert span.metadata["model"] == "gpt-4"

    def test_set_error(self):
        """Test setting error on span."""
        span = TraceSpan("op", "chain")
        error = ValueError("Test error")
        span.set_error(error)
        assert span.error == error

    def test_finish_span(self):
        """Test finishing a span."""
        span = TraceSpan("op", "chain")
        assert span.end_time is None
        span.finish()
        assert span.end_time is not None

    def test_duration_calculation(self):
        """Test duration calculation."""
        span = TraceSpan("op", "chain")
        span.finish()
        duration = span.duration_ms()
        assert duration is not None
        assert duration >= 0


# ============================================================================
# TestLangSmithTracer (12 tests)
# ============================================================================


class TestLangSmithTracer:
    """Tests for LangSmithTracer class."""

    def test_tracer_creation(self):
        """Test creating a LangSmithTracer."""
        config = TraceConfig("my-project")
        tracer = LangSmithTracer(config)
        assert tracer.trace_id is None
        assert tracer.root_span is None

    def test_start_trace(self):
        """Test starting a trace."""
        config = TraceConfig("my-project")
        tracer = LangSmithTracer(config)
        trace_id = tracer.start_trace("exec-001", "TestWorkflow")
        assert tracer.trace_id == trace_id
        assert tracer.root_span is not None
        assert tracer.root_span.name == "TestWorkflow"

    def test_cannot_start_trace_twice(self):
        """Test that starting trace twice raises error."""
        config = TraceConfig("my-project")
        tracer = LangSmithTracer(config)
        tracer.start_trace("exec-001", "TestWorkflow")
        with pytest.raises(ValueError):
            tracer.start_trace("exec-002", "OtherWorkflow")

    def test_create_span(self):
        """Test creating a span."""
        config = TraceConfig("my-project")
        tracer = LangSmithTracer(config)
        tracer.start_trace("exec-001", "TestWorkflow")
        span = tracer.create_span("step1", "chain")
        assert span.name == "step1"
        assert span in tracer.spans

    def test_log_llm_call(self):
        """Test logging an LLM call."""
        config = TraceConfig("my-project")
        tracer = LangSmithTracer(config)
        tracer.start_trace("exec-001", "TestWorkflow")
        span = tracer.log_llm_call(
            "gpt-4", 100, 150, "input text", "output text"
        )
        assert span.span_type == "llm"
        assert span.end_time is not None

    def test_log_step(self):
        """Test logging a processing step."""
        config = TraceConfig("my-project")
        tracer = LangSmithTracer(config)
        tracer.start_trace("exec-001", "TestWorkflow")
        span = tracer.log_step(
            "parse", {"raw": "data"}, {"parsed": "data"}
        )
        assert span.span_type == "chain"
        assert "raw" in span.inputs

    def test_log_error(self):
        """Test logging an error."""
        config = TraceConfig("my-project")
        tracer = LangSmithTracer(config)
        tracer.start_trace("exec-001", "TestWorkflow")
        error = ValueError("Test error")
        tracer.log_error(error, "root")
        assert tracer.root_span.error == error

    def test_end_trace(self):
        """Test ending a trace."""
        config = TraceConfig("my-project")
        tracer = LangSmithTracer(config)
        tracer.start_trace("exec-001", "TestWorkflow")
        tracer.log_llm_call("gpt-4", 100, 150)
        result = tracer.end_trace()
        assert result["status"] == "completed"
        assert tracer.trace_id is None  # Reset after end

    def test_get_trace_url(self):
        """Test getting trace URL."""
        config = TraceConfig("my-project")
        tracer = LangSmithTracer(config)
        tracer.start_trace("exec-001", "TestWorkflow")
        url = tracer.get_trace_url()
        assert "smith.langchain.com" in url
        assert tracer.trace_id in url

    def test_get_trace_summary(self):
        """Test getting trace summary."""
        config = TraceConfig("my-project")
        tracer = LangSmithTracer(config)
        tracer.start_trace("exec-001", "TestWorkflow")
        tracer.log_llm_call("gpt-4", 100, 150)
        summary = tracer.get_trace_summary()
        assert summary["execution_id"] == "exec-001"
        assert summary["workflow_name"] == "TestWorkflow"
        assert summary["total_tokens"] > 0
        assert summary["status"] == "completed"

    def test_trace_with_error_status(self):
        """Test that trace shows 'failed' status when error occurs."""
        config = TraceConfig("my-project")
        tracer = LangSmithTracer(config)
        tracer.start_trace("exec-001", "TestWorkflow")
        tracer.log_error(ValueError("Test error"))
        result = tracer.end_trace()
        assert result["status"] == "failed"
        assert len(result["errors"]) > 0


# ============================================================================
# Integration Tests (1 test)
# ============================================================================


class TestIntegration:
    """Integration tests combining multiple components."""

    def test_full_workflow_execution_simulation(self):
        """Test a complete workflow execution simulation."""
        # Create workflow definition
        workflow = WorkflowDefinition(
            id="wf-001",
            name="Classification Workflow",
            nodes={
                "input": {"type": "input"},
                "classify": {"type": "llm"},
                "output": {"type": "output"},
            },
            edges=[("input", "classify"), ("classify", "output")],
            entry_point="input",
            metadata={"version": "1.0"},
        )

        # Create execution context
        ctx = ExecutionContext(
            workflow_id=workflow.id,
            execution_id="exec-001",
            trace_id="trace-001",
            start_time=datetime.utcnow(),
            state={"current_node": "input"},
        )

        # Create tracer
        config = TraceConfig("integration-test")
        tracer = LangSmithTracer(config)
        trace_id = tracer.start_trace(ctx.execution_id, workflow.name)

        # Simulate workflow execution
        tracer.log_step("load_input", {"raw_input": "test"}, {"processed": "test"})
        tracer.log_llm_call("gpt-4", 100, 150, "Classify: test", "output: test")

        # End trace
        summary = tracer.end_trace()

        # Verify results
        assert summary["workflow_name"] == workflow.name
        assert summary["total_tokens"] == 250
        assert summary["status"] == "completed"
        assert summary["total_cost"] > 0

        # Create final result
        result = ExecutionResult(
            success=True,
            output={"classification": "test"},
            execution_duration=0.5,
            total_cost=summary["total_cost"],
            total_tokens=summary["total_tokens"],
            trace_url=summary["trace_url"],
            errors=[],
            warnings=[],
        )

        assert result.success is True
        assert result.output["classification"] == "test"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
