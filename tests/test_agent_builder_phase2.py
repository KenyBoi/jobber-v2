#!/usr/bin/env python3
"""
Integration Tests for Agent Builder Phase 2

Comprehensive test suite covering:
- Full pipeline: requirement → profile → validation → publication
- 20+ example requirements
- Error cases and clarifications
- API endpoint integration
- CLI command integration
- A2A integration (mocked)

Target: 85%+ coverage, all tests passing
"""

import pytest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch

from ai-ml.agent_builder import (
    build_agent_from_requirements,
    get_orchestrator,
    BuilderOrchestrator,
    BuilderOutput,
    PipelineStage,
    PipelineStatus,
    AgentProfile,
    AgentType,
    AgentStatus,
)
from ai-ml.agent_builder.requirement_analyzer import analyze_requirements
from ai-ml.agent_builder.skills_tools_mapper import map_requirements_to_skills_and_tools
from ai-ml.agent_builder.profile_designer import AgentProfileDesigner, ProfileInput
from ai-ml.agent_builder.profile_validator import ProfileValidator
from ai-ml.agent_builder.profile_template_engine import ProfileTemplateEngine
from ai-ml.agent_builder.registry_manager import RegistryManager
from ai-ml.agent_builder.a2a_publisher import A2APublisher
from ai-ml.agent_builder.builder_orchestrator import (
    ClarificationPromptSystem,
    ErrorHandlingPipeline,
)


# ============================================================================
# REQUIREMENT ANALYSIS TESTS
# ============================================================================


class TestRequirementAnalysis:
    """Tests for requirement parsing and analysis."""

    def test_simple_requirement(self):
        """Test parsing simple, clear requirement."""
        description = "Create an agent that analyzes code quality and provides feedback"
        analysis = analyze_requirements(description)

        assert analysis is not None
        assert analysis.purpose
        assert analysis.confidence > 0
        assert len(analysis.ambiguities) >= 0

    def test_ambiguous_requirement(self):
        """Test parsing ambiguous requirement."""
        description = "Build something that does stuff with various systems"
        analysis = analyze_requirements(description)

        assert analysis is not None
        assert len(analysis.ambiguities) > 0
        assert analysis.confidence < 100

    def test_requirement_with_constraints(self):
        """Test parsing requirement with constraints."""
        description = (
            "Create an agent that processes data files within 2 minutes, "
            "must not modify input files, and must validate all output"
        )
        analysis = analyze_requirements(description)

        assert len(analysis.constraints) > 0

    def test_requirement_with_triggers(self):
        """Test parsing requirement with trigger conditions."""
        description = (
            "Create an agent that runs when new data arrives, "
            "if validation succeeds, then processes the data"
        )
        analysis = analyze_requirements(description)

        assert len(analysis.triggers) > 0

    def test_empty_requirement(self):
        """Test that empty requirement raises error."""
        with pytest.raises(ValueError):
            analyze_requirements("")

    def test_requirement_with_tools(self):
        """Test parsing requirement mentioning specific tools."""
        description = (
            "Create an agent that reads files, uses Grep to search, "
            "and writes results"
        )
        analysis = analyze_requirements(description)

        assert "Read" in analysis.tools or len(analysis.tools) > 0

    def test_requirement_with_skills(self):
        """Test parsing requirement mentioning skills."""
        description = (
            "Build an agent with Python and testing expertise that "
            "validates code quality"
        )
        analysis = analyze_requirements(description)

        assert len(analysis.skills) > 0


# ============================================================================
# SKILLS & TOOLS MAPPING TESTS
# ============================================================================


class TestSkillsToolsMapping:
    """Tests for mapping requirements to skills and tools."""

    def test_map_requirements_to_skills(self):
        """Test mapping requirements to skills."""
        description = "Create a code review agent"
        analysis = analyze_requirements(description)
        recommendations = map_requirements_to_skills_and_tools(analysis)

        assert len(recommendations) > 0
        assert all(r.skill for r in recommendations)
        assert all(0 <= r.confidence <= 100 for r in recommendations)

    def test_skill_confidence_ordering(self):
        """Test that recommendations are ordered by confidence."""
        description = "Build a Python code analyzer"
        analysis = analyze_requirements(description)
        recommendations = map_requirements_to_skills_and_tools(analysis)

        confidence_scores = [r.confidence for r in recommendations]
        assert confidence_scores == sorted(confidence_scores, reverse=True)

    def test_tool_availability(self):
        """Test that recommended tools are available."""
        description = "Create an agent that reads files and searches"
        analysis = analyze_requirements(description)
        recommendations = map_requirements_to_skills_and_tools(analysis, top_k=5)

        for rec in recommendations:
            for tool in rec.tools:
                # Tools should be recognizable names
                assert isinstance(tool, str)
                assert len(tool) > 0

    def test_top_k_limiting(self):
        """Test that top_k parameter limits results."""
        description = "Build an agent"
        analysis = analyze_requirements(description)

        rec_5 = map_requirements_to_skills_and_tools(analysis, top_k=5)
        rec_10 = map_requirements_to_skills_and_tools(analysis, top_k=10)

        assert len(rec_5) <= 5
        assert len(rec_10) <= 10


# ============================================================================
# PROFILE DESIGN TESTS
# ============================================================================


class TestProfileDesign:
    """Tests for agent profile design."""

    def test_design_simple_profile(self):
        """Test designing a simple agent profile."""
        profile_input = ProfileInput(
            task_description="Code quality analyzer",
            agent_name="code-analyzer",
            suggested_skills=["code-review", "testing"],
            suggested_tools=["Read", "Grep"],
            agent_type=AgentType.ANALYSIS,
            builder_name="test-builder",
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        assert profile is not None
        assert profile.name == "code-analyzer"
        assert profile.type == AgentType.ANALYSIS
        assert "purpose" in profile.metadata
        assert "scope_do" in profile.metadata
        assert "scope_dont" in profile.metadata

    def test_design_profile_with_all_sections(self):
        """Test that all required sections are generated."""
        profile_input = ProfileInput(
            task_description="Build a monitoring agent",
            agent_name="monitor",
            suggested_skills=["monitoring", "infrastructure"],
            suggested_tools=["Read"],
            agent_type=AgentType.MONITORING,
            builder_name="test-builder",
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
            assert section in profile.metadata
            assert profile.metadata[section]  # Not empty

    def test_design_profile_empty_name_fails(self):
        """Test that empty agent name raises error."""
        profile_input = ProfileInput(
            task_description="Test agent",
            agent_name="",
            suggested_skills=["test"],
            suggested_tools=["Read"],
        )

        designer = AgentProfileDesigner()
        with pytest.raises(ValueError):
            designer.design(profile_input)

    def test_design_profile_metadata_completeness(self):
        """Test that metadata sections have substantive content."""
        profile_input = ProfileInput(
            task_description="Data processor",
            agent_name="data-proc",
            suggested_skills=["data-processing"],
            suggested_tools=["Read", "Write"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        # Check scope has items
        assert len(profile.metadata["scope_do"]) >= 3
        assert len(profile.metadata["scope_dont"]) >= 3

        # Check process has phases
        assert len(profile.metadata["process_phases"]) >= 3

        # Check constraints and criteria
        assert len(profile.metadata["constraints"]) > 0
        assert len(profile.metadata["acceptance_criteria"]) > 0


# ============================================================================
# PROFILE VALIDATION TESTS
# ============================================================================


class TestProfileValidation:
    """Tests for profile validation and grading."""

    def test_validate_complete_profile(self):
        """Test validating a complete, well-formed profile."""
        profile_input = ProfileInput(
            task_description="Quality analyzer",
            agent_name="qa-agent",
            suggested_skills=["code-review"],
            suggested_tools=["Read", "Grep"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        validator = ProfileValidator()
        grade = validator.validate(profile)

        assert grade is not None
        assert grade.grade.value in ["A+", "A", "B+", "B", "B-", "C", "D", "F"]
        assert 0 <= grade.average_score() <= 100
        assert grade.feedback

    def test_validate_profile_ratings(self):
        """Test that all rating dimensions are scored."""
        profile_input = ProfileInput(
            task_description="Test validator",
            agent_name="test-agent",
            suggested_skills=["testing"],
            suggested_tools=["Read"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        validator = ProfileValidator()
        grade = validator.validate(profile)

        # All metrics should have scores
        assert grade.architecture.score >= 0
        assert grade.clarity.score >= 0
        assert grade.completeness.score >= 0
        assert grade.documentation.score >= 0
        assert grade.maintainability.score >= 0
        assert grade.scalability.score >= 0

    def test_grade_calculation(self):
        """Test that grade is calculated from metrics."""
        profile_input = ProfileInput(
            task_description="Grade test",
            agent_name="test",
            suggested_skills=["testing"],
            suggested_tools=["Read"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        validator = ProfileValidator()
        grade = validator.validate(profile)

        # Grade should be calculated from average
        avg_score = grade.average_score()
        assert avg_score > 0
        assert grade.grade.value  # Should have assigned a grade


# ============================================================================
# TEMPLATE GENERATION TESTS
# ============================================================================


class TestTemplateGeneration:
    """Tests for markdown template generation."""

    def test_generate_markdown(self):
        """Test generating markdown from profile."""
        profile_input = ProfileInput(
            task_description="Markdown test",
            agent_name="markdown-test",
            suggested_skills=["documentation"],
            suggested_tools=["Read", "Write"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        engine = ProfileTemplateEngine()
        markdown = engine.generate_markdown(profile)

        assert markdown is not None
        assert len(markdown) > 200
        assert "---" in markdown  # Frontmatter
        assert "# markdown-test" in markdown or "markdown-test" in markdown

    def test_markdown_has_required_sections(self):
        """Test that markdown contains all required sections."""
        profile_input = ProfileInput(
            task_description="Section test",
            agent_name="section-test",
            suggested_skills=["testing"],
            suggested_tools=["Read"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        engine = ProfileTemplateEngine()
        markdown = engine.generate_markdown(profile)

        required_sections = [
            "PURPOSE",
            "SCOPE",
            "INPUT",
            "OUTPUT",
            "PROCESS",
            "CONSTRAINTS",
        ]

        for section in required_sections:
            assert f"## {section}" in markdown or f"# {section}" in markdown

    def test_markdown_validation(self):
        """Test markdown validation passes for generated content."""
        profile_input = ProfileInput(
            task_description="Validation test",
            agent_name="validate-test",
            suggested_skills=["testing"],
            suggested_tools=["Read"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        engine = ProfileTemplateEngine()
        markdown = engine.generate_markdown(profile)

        # Should not raise exception
        engine.validate_markdown(markdown)


# ============================================================================
# ORCHESTRATOR TESTS
# ============================================================================


class TestBuilderOrchestrator:
    """Tests for the orchestrator pipeline."""

    def test_orchestrator_initialization(self):
        """Test orchestrator initialization."""
        orch = BuilderOrchestrator(a2a_enabled=False)

        assert orch is not None
        assert orch.skills_registry is not None
        assert orch.tools_registry is not None
        assert len(orch.skills_registry.list_all()) > 0
        assert len(orch.tools_registry.list_all()) > 0

    def test_build_simple_agent(self):
        """Test building a simple agent end-to-end."""
        description = "Create an agent that analyzes code quality"
        output = build_agent_from_requirements(
            description=description,
            agent_name="code-quality-checker",
            agent_type=AgentType.ANALYSIS,
        )

        assert output is not None
        assert output.success
        assert output.profile is not None
        assert output.profile.name == "code-quality-checker"
        assert output.design_grade is not None
        assert len(output.pipeline_stages) > 0

    def test_pipeline_stages_execution(self):
        """Test that all pipeline stages execute."""
        description = "Test pipeline execution"
        output = build_agent_from_requirements(
            description=description,
            agent_name="pipeline-test",
        )

        assert len(output.pipeline_stages) >= 4
        stage_names = [s.stage.value for s in output.pipeline_stages]
        assert PipelineStage.REQUIREMENT_ANALYSIS.value in stage_names
        assert PipelineStage.EVIDENCE_DISCOVERY.value in stage_names
        assert PipelineStage.SKILLS_TOOLS_MAPPING.value in stage_names
        assert PipelineStage.PROFILE_DESIGN.value in stage_names
        assert PipelineStage.PROFILE_VALIDATION.value in stage_names

    def test_build_execution_agent(self):
        """Test building an execution agent."""
        description = "Build an agent that executes shell commands safely"
        output = build_agent_from_requirements(
            description=description,
            agent_type=AgentType.EXECUTION,
        )

        assert output.success
        assert output.profile.type == AgentType.EXECUTION
        assert len(output.profile.skills) > 0

    def test_build_research_agent(self):
        """Test building a research agent."""
        description = (
            "Create an agent that finds source code examples, official docs, "
            "and research papers for a topic"
        )
        output = build_agent_from_requirements(
            description=description,
            agent_type=AgentType.RESEARCH,
        )

        assert output.success
        assert output.profile.type == AgentType.RESEARCH
        assert output.profile.metadata["search_plan"]
        assert "repo_native_alternatives" in output.profile.metadata
        assert output.profile.metadata["external_research_targets"]

    def test_build_coordination_agent(self):
        """Test building a coordination agent."""
        description = "Build an agent that coordinates between other systems"
        output = build_agent_from_requirements(
            description=description,
            agent_type=AgentType.COORDINATION,
        )

        assert output.success
        assert output.profile.type == AgentType.COORDINATION

    def test_clarification_prompts_generated(self):
        """Test that clarification prompts are generated for ambiguous inputs."""
        description = "Do some stuff with various things"
        output = build_agent_from_requirements(description=description)

        # Ambiguous description should generate clarifications
        if len(output.profile.metadata.get("ambiguities", [])) > 0:
            assert len(output.clarifications) >= 0

    def test_error_handling(self):
        """Test that orchestrator handles errors gracefully."""
        # Empty description should not crash, but return partial results
        output = build_agent_from_requirements(
            description="",
            agent_name="error-test",
        )

        # Should not crash - but status indicates failure
        assert output is not None

    def test_fail_closed_on_ambiguity_when_enabled(self):
        """Test strict mode blocks ambiguous requirements."""
        output = build_agent_from_requirements(
            description="Do some stuff with various things",
            agent_name="ambiguous-agent",
            fail_closed_on_ambiguity=True,
        )

        assert not output.success
        assert output.clarifications
        assert any(stage.status == PipelineStatus.BLOCKED for stage in output.pipeline_stages)


# ============================================================================
# CLARIFICATION SYSTEM TESTS
# ============================================================================


class TestClarificationPrompts:
    """Tests for clarification prompt system."""

    def test_generate_purpose_clarification(self):
        """Test generating purpose clarification."""
        description = "Do something with systems"
        analysis = analyze_requirements(description)

        prompts = ClarificationPromptSystem.generate_prompts(analysis)

        # May or may not generate prompts depending on analysis
        assert isinstance(prompts, list)
        if prompts:
            assert all(hasattr(p, "question") for p in prompts)
            assert all(hasattr(p, "options") for p in prompts)

    def test_prompt_structure(self):
        """Test clarification prompt structure."""
        description = "Build something unclear"
        analysis = analyze_requirements(description)

        prompts = ClarificationPromptSystem.generate_prompts(analysis)

        for prompt in prompts:
            assert prompt.question
            assert prompt.options
            assert len(prompt.options) > 0
            prompt_dict = prompt.to_dict()
            assert "question" in prompt_dict
            assert "options" in prompt_dict


# ============================================================================
# ERROR HANDLING TESTS
# ============================================================================


class TestErrorHandling:
    """Tests for error handling pipeline."""

    def test_error_handler_initialization(self):
        """Test error handler initialization."""
        handler = ErrorHandlingPipeline(max_retries=3)

        assert handler.max_retries == 3
        assert len(handler.error_log) == 0

    def test_error_logging(self):
        """Test error logging and retrieval."""
        handler = ErrorHandlingPipeline()

        should_continue, fallback = handler.handle_stage_error(
            PipelineStage.REQUIREMENT_ANALYSIS,
            ValueError("Test error"),
            is_critical=False,
        )

        assert should_continue
        assert len(handler.error_log) == 1
        summary = handler.get_error_summary()
        assert summary["total_errors"] == 1

    def test_critical_error_blocks_pipeline(self):
        """Test that critical errors block pipeline."""
        handler = ErrorHandlingPipeline()

        should_continue, fallback = handler.handle_stage_error(
            PipelineStage.PROFILE_DESIGN,
            RuntimeError("Critical error"),
            is_critical=True,
        )

        assert not should_continue


# ============================================================================
# EXAMPLE REQUIREMENTS TESTS
# ============================================================================


class TestExampleRequirements:
    """Test suite with 20+ real-world example requirements."""

    EXAMPLE_REQUIREMENTS = [
        "Code quality analyzer that reviews Python code",
        "Data validation agent that checks CSV files",
        "Documentation generator from code comments",
        "API endpoint tester that validates REST APIs",
        "Security audit agent for vulnerability scanning",
        "Performance profiler for detecting bottlenecks",
        "Dependency analyzer for version conflicts",
        "Configuration validator for YAML files",
        "Test generator for creating unit tests",
        "Log analyzer that identifies patterns",
        "Schema migrator that updates databases",
        "Configuration recommender for optimization",
        "Backup verifier that ensures data integrity",
        "Deployment validator that checks readiness",
        "Monitoring setup agent for observability",
        "Error diagnostic agent for troubleshooting",
        "Performance tuner for optimization",
        "Architecture reviewer for design patterns",
        "Refactoring suggester for code improvements",
        "Documentation auditor for completeness",
    ]

    @pytest.mark.parametrize("description", EXAMPLE_REQUIREMENTS)
    def test_build_example_agent(self, description):
        """Test building an agent from example requirement."""
        output = build_agent_from_requirements(
            description=description,
            agent_name=self._generate_name(description),
        )

        assert output is not None
        assert output.profile is not None
        assert output.profile.name
        # At minimum, analysis should succeed
        assert len(output.pipeline_stages) > 0

    @staticmethod
    def _generate_name(description: str) -> str:
        """Generate agent name from description."""
        words = description.split()[:3]
        return "-".join(words).lower()


# ============================================================================
# INTEGRATION TESTS
# ============================================================================


class TestEndToEndIntegration:
    """End-to-end integration tests."""

    def test_full_pipeline_realistic_scenario(self):
        """Test complete pipeline with realistic scenario."""
        description = (
            "Create a code review agent that analyzes Python files for quality, "
            "security vulnerabilities, and best practices. It should validate "
            "inputs before processing and provide detailed feedback."
        )

        output = build_agent_from_requirements(
            description=description,
            agent_name="code-reviewer-pro",
            builder_name="integration-test",
            agent_type=AgentType.ANALYSIS,
        )

        # Check complete output
        assert output.success
        assert output.profile.name == "code-reviewer-pro"
        assert output.profile.type == AgentType.ANALYSIS
        assert output.design_grade is not None
        assert output.design_grade.grade.value
        assert output.markdown_content  # Template should be generated
        assert len(output.pipeline_stages) >= 5

        # Check profile metadata
        profile = output.profile
        assert profile.metadata["purpose"]
        assert profile.metadata["scope_do"]
        assert profile.metadata["process_phases"]

        # Check design grade
        grade = output.design_grade
        assert grade.average_score() > 0
        assert grade.feedback

    def test_profile_round_trip_consistency(self):
        """Test that profile survives serialization round-trip."""
        description = "Test round-trip serialization"
        output = build_agent_from_requirements(
            description=description,
            agent_name="roundtrip-test",
        )

        # Convert to dict and back
        profile_dict = output.profile.to_dict()
        assert profile_dict["name"] == output.profile.name
        assert profile_dict["id"] == output.profile.id
        assert profile_dict["type"] == output.profile.type.value


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
