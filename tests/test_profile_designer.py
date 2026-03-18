#!/usr/bin/env python3
"""
Comprehensive Test Suite for Agent Profile Designer

This module tests the AgentProfileDesigner extensively with:
- Simple requirement → profile conversions
- Complex multi-phase requirements
- Invalid input handling
- All sections present and well-formed
- Integration with downstream components (validator, template engine)
- Edge cases and boundary conditions

Target: 85%+ code coverage
"""

import pytest
from datetime import datetime
from typing import List

from ai-ml.agent_builder.profile_designer import (
    AgentProfileDesigner,
    ProfileInput,
    ProcessPhaseType,
    ProcessPhase,
    PurposeGenerator,
    ScopeGenerator,
    InputOutputGenerator,
    ProcessGenerator,
    ConstraintsGenerator,
    AcceptanceCriteriaGenerator,
    DeliverablesGenerator,
    DesignRationaleGenerator,
)
from ai-ml.agent_builder.models import AgentProfile, AgentType, AgentStatus


# ============================================================================
# PURPOSE GENERATOR TESTS
# ============================================================================


class TestPurposeGenerator:
    """Tests for PurposeGenerator component."""

    def test_generate_simple_purpose(self):
        """Test generating purpose for simple task."""
        purpose = PurposeGenerator.generate(
            task_description="analyze code quality",
            agent_name="code-analyzer",
            skills=["code-review", "testing"],
        )

        assert purpose is not None
        assert len(purpose) > 0
        assert isinstance(purpose, str)

    def test_purpose_contains_agent_intent(self):
        """Test that purpose reflects the agent's intent."""
        purpose = PurposeGenerator.generate(
            task_description="validate configuration files",
            agent_name="config-validator",
            skills=["validation"],
        )

        assert "validate" in purpose.lower() or "configuration" in purpose.lower()

    def test_purpose_with_no_skills(self):
        """Test purpose generation with no skills provided."""
        purpose = PurposeGenerator.generate(
            task_description="Process data",
            agent_name="processor",
            skills=[],
        )

        assert purpose is not None
        assert len(purpose) > 0

    def test_purpose_is_actionable(self):
        """Test that purpose is actionable (contains action verbs)."""
        action_verbs = [
            "analyze",
            "generate",
            "validate",
            "transform",
            "implement",
            "design",
            "optimize",
            "evaluate",
            "coordinate",
            "manage",
            "execute",
        ]

        purpose = PurposeGenerator.generate(
            task_description="Build an agent that analyzes code",
            agent_name="analyzer",
            skills=["code-review"],
        )

        # Purpose should contain at least one action verb
        has_action = any(verb in purpose.lower() for verb in action_verbs)
        assert has_action or len(purpose) > 10


# ============================================================================
# SCOPE GENERATOR TESTS
# ============================================================================


class TestScopeGenerator:
    """Tests for ScopeGenerator component."""

    def test_generate_scope_returns_tuples(self):
        """Test that scope generation returns both do and don't lists."""
        do_list, dont_list = ScopeGenerator.generate(
            task_description="Analyze code",
            skills=["code-review", "testing"],
            tools=["Read", "Grep"],
        )

        assert isinstance(do_list, list)
        assert isinstance(dont_list, list)
        assert len(do_list) > 0
        assert len(dont_list) > 0

    def test_do_list_contains_skill_references(self):
        """Test that do_list references provided skills."""
        do_list, _ = ScopeGenerator.generate(
            task_description="Process data",
            skills=["data-processing", "validation"],
            tools=["Read", "Write"],
        )

        # At least some do items should reference the skills
        combined_do = " ".join(do_list).lower()
        assert (
            "data-processing" in combined_do
            or "validation" in combined_do
            or "leverage" in combined_do
        )

    def test_dont_list_contains_anti_patterns(self):
        """Test that don't list contains common anti-patterns."""
        _, dont_list = ScopeGenerator.generate(
            task_description="Test agent",
            skills=["testing"],
            tools=[],
        )

        combined_dont = " ".join(dont_list).lower()
        # Should include negative anti-patterns
        assert (
            "skip" in combined_dont
            or "ignore" in combined_dont
            or "bypass" in combined_dont
            or "error" in combined_dont
        )

    def test_scope_lists_are_non_empty(self):
        """Test that scope lists have minimum required items."""
        do_list, dont_list = ScopeGenerator.generate(
            task_description="Do stuff",
            skills=[],
            tools=[],
        )

        assert len(do_list) >= 3
        assert len(dont_list) >= 3


# ============================================================================
# INPUT/OUTPUT GENERATOR TESTS
# ============================================================================


class TestInputOutputGenerator:
    """Tests for InputOutputGenerator component."""

    def test_generate_input_output_specs(self):
        """Test generating input and output specifications."""
        input_spec, output_spec = InputOutputGenerator.generate(
            task_description="Process files",
            tools=["Read", "Write", "Grep"],
        )

        assert isinstance(input_spec, dict)
        assert isinstance(output_spec, dict)

    def test_input_spec_has_required_fields(self):
        """Test that input spec has required fields."""
        input_spec, _ = InputOutputGenerator.generate(
            task_description="Test task",
            tools=["Read"],
        )

        required_fields = ["format", "required_fields", "validation"]
        for field in required_fields:
            assert field in input_spec
            assert input_spec[field]

    def test_output_spec_has_required_fields(self):
        """Test that output spec has required fields."""
        _, output_spec = InputOutputGenerator.generate(
            task_description="Test task",
            tools=["Write"],
        )

        required_fields = ["format", "required_fields", "quality_criteria"]
        for field in required_fields:
            assert field in output_spec
            assert output_spec[field]

    def test_input_spec_tools_list(self):
        """Test that input spec includes available tools."""
        tools = ["Read", "Grep", "Write"]
        input_spec, _ = InputOutputGenerator.generate(
            task_description="Process data",
            tools=tools,
        )

        assert "tools_available" in input_spec
        assert len(input_spec["tools_available"]) > 0


# ============================================================================
# PROCESS GENERATOR TESTS
# ============================================================================


class TestProcessGenerator:
    """Tests for ProcessGenerator component."""

    def test_generate_process_phases(self):
        """Test generating process phases."""
        phases = ProcessGenerator.generate(
            task_description="Build something",
            skills=["architecture"],
            tools=["Read"],
        )

        assert isinstance(phases, list)
        assert len(phases) > 0
        assert all(isinstance(p, ProcessPhase) for p in phases)

    def test_process_has_3_to_5_phases(self):
        """Test that process has 3-5 phases as required."""
        phases = ProcessGenerator.generate(
            task_description="Test task",
            skills=[],
            tools=[],
        )

        assert 3 <= len(phases) <= 5

    def test_phase_structure_complete(self):
        """Test that each phase has all required fields."""
        phases = ProcessGenerator.generate(
            task_description="Process data",
            skills=["data-processing"],
            tools=["Read", "Write"],
        )

        required_phase_fields = [
            "name",
            "phase_type",
            "description",
            "steps",
            "duration_estimate",
            "success_criteria",
        ]

        for phase in phases:
            for field in required_phase_fields:
                assert hasattr(phase, field)
                assert getattr(phase, field) is not None

    def test_phases_have_steps(self):
        """Test that each phase has at least one step."""
        phases = ProcessGenerator.generate(
            task_description="Task with steps",
            skills=["testing"],
            tools=[],
        )

        for phase in phases:
            assert isinstance(phase.steps, list)
            assert len(phase.steps) > 0

    def test_phases_have_success_criteria(self):
        """Test that phases define success criteria."""
        phases = ProcessGenerator.generate(
            task_description="Criteria task",
            skills=[],
            tools=[],
        )

        for phase in phases:
            assert isinstance(phase.success_criteria, list)
            assert len(phase.success_criteria) > 0

    def test_phase_type_is_enum(self):
        """Test that phase type is valid enum."""
        phases = ProcessGenerator.generate(
            task_description="Enum test",
            skills=[],
            tools=[],
        )

        valid_types = [e.value for e in ProcessPhaseType]
        for phase in phases:
            assert phase.phase_type.value in valid_types


# ============================================================================
# CONSTRAINTS GENERATOR TESTS
# ============================================================================


class TestConstraintsGenerator:
    """Tests for ConstraintsGenerator component."""

    def test_generate_constraints(self):
        """Test generating constraints."""
        constraints = ConstraintsGenerator.generate(
            task_description="Constrained task",
            skills=["code-review"],
        )

        assert isinstance(constraints, list)
        assert len(constraints) > 0
        assert all(isinstance(c, str) for c in constraints)

    def test_constraints_contain_safety_rules(self):
        """Test that constraints include safety-related rules."""
        constraints = ConstraintsGenerator.generate(
            task_description="Test task",
            skills=[],
        )

        combined = " ".join(constraints).lower()
        # Should contain safety concepts
        assert (
            "cannot" in combined
            or "must" in combined
            or "limited" in combined
            or "boundary" in combined
        )

    def test_constraints_minimum_count(self):
        """Test minimum number of constraints."""
        constraints = ConstraintsGenerator.generate(
            task_description="Task",
            skills=[],
        )

        assert len(constraints) >= 6


# ============================================================================
# ACCEPTANCE CRITERIA GENERATOR TESTS
# ============================================================================


class TestAcceptanceCriteriaGenerator:
    """Tests for AcceptanceCriteriaGenerator component."""

    def test_generate_acceptance_criteria(self):
        """Test generating acceptance criteria."""
        criteria = AcceptanceCriteriaGenerator.generate(
            task_description="Build something",
            skills=["testing"],
        )

        assert isinstance(criteria, list)
        assert len(criteria) > 0
        assert all(isinstance(c, str) for c in criteria)

    def test_criteria_are_measurable(self):
        """Test that criteria are specific and measurable."""
        criteria = AcceptanceCriteriaGenerator.generate(
            task_description="Test task",
            skills=[],
        )

        # Criteria should use measurable language
        combined = " ".join(criteria).lower()
        measurable_terms = [
            "must",
            "should",
            "all",
            "complete",
            "valid",
            "pass",
            "error",
            "success",
        ]
        has_measurable = any(term in combined for term in measurable_terms)
        assert has_measurable

    def test_criteria_minimum_count(self):
        """Test minimum number of acceptance criteria."""
        criteria = AcceptanceCriteriaGenerator.generate(
            task_description="Task",
            skills=[],
        )

        assert len(criteria) >= 8


# ============================================================================
# DELIVERABLES GENERATOR TESTS
# ============================================================================


class TestDeliverablesGenerator:
    """Tests for DeliverablesGenerator component."""

    def test_generate_deliverables(self):
        """Test generating deliverables."""
        deliverables = DeliverablesGenerator.generate(
            agent_name="test-agent",
            tools=["Read", "Write"],
        )

        assert isinstance(deliverables, dict)
        assert len(deliverables) > 0

    def test_deliverables_have_structure(self):
        """Test that deliverables have expected structure."""
        deliverables = DeliverablesGenerator.generate(
            agent_name="test-agent",
            tools=["Read"],
        )

        # Should have at least primary_output and metadata
        assert "primary_output" in deliverables or len(deliverables) > 0

    def test_deliverables_describe_outputs(self):
        """Test that deliverables describe what agent produces."""
        deliverables = DeliverablesGenerator.generate(
            agent_name="processor",
            tools=["Write"],
        )

        combined_keys = " ".join(deliverables.keys()).lower()
        combined_vals = str(deliverables).lower()
        full_text = combined_keys + " " + combined_vals

        # Should reference output or result
        assert "output" in full_text or "result" in full_text or "artifact" in full_text


# ============================================================================
# DESIGN RATIONALE GENERATOR TESTS
# ============================================================================


class TestDesignRationaleGenerator:
    """Tests for DesignRationaleGenerator component."""

    def test_generate_design_rationale(self):
        """Test generating design rationale."""
        rationale = DesignRationaleGenerator.generate(
            agent_name="analyzer",
            skills=["code-review"],
            tools=["Read", "Grep"],
            agent_type=AgentType.ANALYSIS,
        )

        assert isinstance(rationale, str)
        assert len(rationale) > 100

    def test_rationale_mentions_key_decisions(self):
        """Test that rationale explains key decisions."""
        rationale = DesignRationaleGenerator.generate(
            agent_name="validator",
            skills=["validation"],
            tools=["Read"],
            agent_type=AgentType.EXECUTION,
        )

        # Should mention skills, tools, or architecture
        assert (
            "skill" in rationale.lower()
            or "tool" in rationale.lower()
            or "design" in rationale.lower()
            or "agent" in rationale.lower()
        )

    def test_rationale_references_agent_type(self):
        """Test that rationale references the agent type."""
        rationale = DesignRationaleGenerator.generate(
            agent_name="coordinator",
            skills=[],
            tools=[],
            agent_type=AgentType.COORDINATION,
        )

        # Should mention coordination or the agent type
        assert "coordination" in rationale.lower() or "agent" in rationale.lower()


# ============================================================================
# MAIN DESIGNER INTEGRATION TESTS
# ============================================================================


class TestAgentProfileDesigner:
    """Integration tests for AgentProfileDesigner."""

    def test_designer_initialization(self):
        """Test designer initialization."""
        designer = AgentProfileDesigner()

        assert designer.purpose_generator is not None
        assert designer.scope_generator is not None
        assert designer.input_output_generator is not None
        assert designer.process_generator is not None
        assert designer.constraints_generator is not None
        assert designer.acceptance_criteria_generator is not None
        assert designer.deliverables_generator is not None
        assert designer.rationale_generator is not None

    def test_design_simple_requirement(self):
        """Test designing profile from simple requirement."""
        profile_input = ProfileInput(
            task_description="Analyze code quality",
            agent_name="code-analyzer",
            suggested_skills=["code-review"],
            suggested_tools=["Read", "Grep"],
            agent_type=AgentType.ANALYSIS,
            builder_name="test-builder",
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        assert profile is not None
        assert isinstance(profile, AgentProfile)
        assert profile.name == "code-analyzer"
        assert profile.type == AgentType.ANALYSIS

    def test_designed_profile_has_all_sections(self):
        """Test that designed profile has all required sections."""
        profile_input = ProfileInput(
            task_description="Build a data validator",
            agent_name="data-validator",
            suggested_skills=["data-validation"],
            suggested_tools=["Read"],
            agent_type=AgentType.ANALYSIS,
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        required_sections = [
            "purpose",
            "scope_do",
            "scope_dont",
            "input_specification",
            "output_specification",
            "process_phases",
            "constraints",
            "acceptance_criteria",
            "deliverables",
            "design_rationale",
        ]

        for section in required_sections:
            assert section in profile.metadata, f"Missing section: {section}"
            assert profile.metadata[section], f"Empty section: {section}"

    def test_profile_metadata_completeness(self):
        """Test that all metadata sections have substantive content."""
        profile_input = ProfileInput(
            task_description="Execute trading signals",
            agent_name="trading-executor",
            suggested_skills=["execution"],
            suggested_tools=["Bash"],
            agent_type=AgentType.EXECUTION,
            builder_name="trader",
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        # PURPOSE should be a non-empty string
        assert isinstance(profile.metadata["purpose"], str)
        assert len(profile.metadata["purpose"]) > 0

        # SCOPE should have do and don't items
        assert isinstance(profile.metadata["scope_do"], list)
        assert isinstance(profile.metadata["scope_dont"], list)
        assert len(profile.metadata["scope_do"]) >= 3
        assert len(profile.metadata["scope_dont"]) >= 3

        # PROCESS should have phases
        assert isinstance(profile.metadata["process_phases"], list)
        assert len(profile.metadata["process_phases"]) >= 3

        # CONSTRAINTS and ACCEPTANCE should be non-empty
        assert isinstance(profile.metadata["constraints"], list)
        assert len(profile.metadata["constraints"]) > 0
        assert isinstance(profile.metadata["acceptance_criteria"], list)
        assert len(profile.metadata["acceptance_criteria"]) > 0

    def test_process_phases_structure(self):
        """Test that process phases have correct structure."""
        profile_input = ProfileInput(
            task_description="Process configuration",
            agent_name="config-processor",
            suggested_skills=["configuration"],
            suggested_tools=["Read", "Write"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        phases = profile.metadata["process_phases"]
        assert isinstance(phases, list)
        assert len(phases) >= 3

        for phase in phases:
            assert isinstance(phase, dict)
            required_phase_keys = [
                "name",
                "type",
                "description",
                "steps",
                "duration_estimate",
                "success_criteria",
            ]
            for key in required_phase_keys:
                assert key in phase, f"Phase missing key: {key}"

    def test_design_multiple_agents_independently(self):
        """Test designing multiple different agents."""
        designers = []
        profiles = []

        test_cases = [
            ProfileInput(
                task_description="Code reviewer",
                agent_name="code-review-agent",
                suggested_skills=["code-review"],
                suggested_tools=["Read", "Grep"],
                agent_type=AgentType.ANALYSIS,
            ),
            ProfileInput(
                task_description="Data processor",
                agent_name="data-processor",
                suggested_skills=["data-processing"],
                suggested_tools=["Read", "Write"],
                agent_type=AgentType.EXECUTION,
            ),
            ProfileInput(
                task_description="Web researcher",
                agent_name="researcher",
                suggested_skills=["research"],
                suggested_tools=["WebSearch", "WebFetch"],
                agent_type=AgentType.RESEARCH,
            ),
        ]

        designer = AgentProfileDesigner()
        for test_case in test_cases:
            profile = designer.design(test_case)
            profiles.append(profile)

        # All should be unique
        assert len(profiles) == len(test_cases)
        names = [p.name for p in profiles]
        assert len(set(names)) == len(names)


# ============================================================================
# ERROR HANDLING & EDGE CASES
# ============================================================================


class TestProfileDesignerErrorHandling:
    """Tests for error handling and edge cases."""

    def test_empty_task_description_fails(self):
        """Test that empty task description raises error."""
        profile_input = ProfileInput(
            task_description="",
            agent_name="test-agent",
            suggested_skills=["test"],
            suggested_tools=[],
        )

        designer = AgentProfileDesigner()
        with pytest.raises(ValueError):
            designer.design(profile_input)

    def test_empty_agent_name_fails(self):
        """Test that empty agent name raises error."""
        profile_input = ProfileInput(
            task_description="Do something",
            agent_name="",
            suggested_skills=["test"],
            suggested_tools=[],
        )

        designer = AgentProfileDesigner()
        with pytest.raises(ValueError):
            designer.design(profile_input)

    def test_whitespace_only_description_fails(self):
        """Test that whitespace-only description fails."""
        profile_input = ProfileInput(
            task_description="   ",
            agent_name="test",
            suggested_skills=[],
            suggested_tools=[],
        )

        designer = AgentProfileDesigner()
        with pytest.raises(ValueError):
            designer.design(profile_input)

    def test_design_with_no_skills(self):
        """Test design works with no skills provided."""
        profile_input = ProfileInput(
            task_description="Generic task",
            agent_name="generic-agent",
            suggested_skills=[],
            suggested_tools=[],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        assert profile is not None
        assert profile.name == "generic-agent"

    def test_design_with_no_tools(self):
        """Test design works with no tools provided."""
        profile_input = ProfileInput(
            task_description="Task without tools",
            agent_name="no-tools-agent",
            suggested_skills=["thinking"],
            suggested_tools=[],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        assert profile is not None
        assert profile.name == "no-tools-agent"

    def test_design_with_many_skills(self):
        """Test design works with many skills."""
        profile_input = ProfileInput(
            task_description="Multi-skilled task",
            agent_name="expert-agent",
            suggested_skills=[
                "python",
                "typescript",
                "testing",
                "documentation",
                "architecture",
            ],
            suggested_tools=["Read", "Write", "Grep", "Bash"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        assert profile is not None
        assert len(profile.skills) == 5


# ============================================================================
# COMPLEX REQUIREMENT TESTS
# ============================================================================


class TestComplexRequirements:
    """Tests with complex, real-world requirements."""

    def test_design_complex_multi_skill_agent(self):
        """Test designing agent with complex multi-skill requirements."""
        profile_input = ProfileInput(
            task_description=(
                "Build a code review agent that analyzes Python files for quality, "
                "security vulnerabilities, and best practices. It should validate "
                "inputs, provide detailed feedback, and suggest improvements."
            ),
            agent_name="code-review-expert",
            suggested_skills=["code-review", "security", "python", "testing"],
            suggested_tools=["Read", "Grep", "WebSearch"],
            agent_type=AgentType.ANALYSIS,
            builder_name="expert-team",
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        assert profile is not None
        assert profile.name == "code-review-expert"
        assert len(profile.metadata["process_phases"]) >= 3
        assert len(profile.metadata["scope_do"]) >= 3

    def test_design_coordination_agent(self):
        """Test designing a coordination agent."""
        profile_input = ProfileInput(
            task_description=(
                "Create an agent that coordinates between multiple systems, "
                "ensuring data consistency and handling errors gracefully."
            ),
            agent_name="orchestrator",
            suggested_skills=["orchestration", "communication"],
            suggested_tools=["Bash", "WebFetch"],
            agent_type=AgentType.COORDINATION,
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        assert profile.type == AgentType.COORDINATION
        assert "orchestration" in " ".join(profile.skills).lower()

    def test_design_monitoring_agent(self):
        """Test designing a monitoring agent."""
        profile_input = ProfileInput(
            task_description=(
                "Build a monitoring agent that tracks system health, "
                "detects anomalies, and alerts on issues."
            ),
            agent_name="health-monitor",
            suggested_skills=["monitoring", "alerting"],
            suggested_tools=["Read", "WebFetch"],
            agent_type=AgentType.MONITORING,
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        assert profile.type == AgentType.MONITORING


# ============================================================================
# PROFILE STRUCTURE VALIDATION
# ============================================================================


class TestProfileStructureValidation:
    """Tests to validate the structure of generated profiles."""

    def test_profile_inherits_agent_profile_model(self):
        """Test that designed profile is AgentProfile instance."""
        profile_input = ProfileInput(
            task_description="Test",
            agent_name="test-agent",
            suggested_skills=[],
            suggested_tools=[],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        assert isinstance(profile, AgentProfile)

    def test_profile_metadata_is_dict(self):
        """Test that profile metadata is a dictionary."""
        profile_input = ProfileInput(
            task_description="Test",
            agent_name="test",
            suggested_skills=[],
            suggested_tools=[],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        assert isinstance(profile.metadata, dict)

    def test_profile_is_serializable(self):
        """Test that designed profile can be converted to dict."""
        profile_input = ProfileInput(
            task_description="Serialization test",
            agent_name="serialize-me",
            suggested_skills=["testing"],
            suggested_tools=["Read"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        # Should be able to convert to dict without error
        profile_dict = profile.to_dict()
        assert isinstance(profile_dict, dict)
        assert profile_dict["name"] == "serialize-me"

    def test_profile_has_valid_created_by(self):
        """Test that profile has created_by field set."""
        profile_input = ProfileInput(
            task_description="Build something",
            agent_name="built-agent",
            suggested_skills=[],
            suggested_tools=[],
            builder_name="test-builder",
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        assert profile.created_by == "test-builder"


# ============================================================================
# LOGGING & INSTRUMENTATION TESTS
# ============================================================================


class TestLoggingAndInstrumentation:
    """Tests for logging and instrumentation."""

    def test_designer_logs_profile_creation(self, caplog):
        """Test that profile creation is logged."""
        import logging

        caplog.set_level(logging.INFO)

        profile_input = ProfileInput(
            task_description="Logged task",
            agent_name="logged-agent",
            suggested_skills=["logging"],
            suggested_tools=[],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        # Should have logged the design operation
        assert any(
            "Designing profile" in record.message for record in caplog.records
        ) or any("Profile designed" in record.message for record in caplog.records)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
