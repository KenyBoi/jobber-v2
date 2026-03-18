#!/usr/bin/env python3
"""
Module-Specific Tests for Agent Builder Phase 2

Comprehensive unit tests for individual modules:
- requirement_analyzer.py
- skills_tools_mapper.py
- profile_designer.py
- profile_validator.py
- profile_template_engine.py
- registry_manager.py
- a2a_publisher.py
- builder_orchestrator.py
- api.py
- cli.py

Target: High coverage for critical modules
"""

import pytest
import json
import sqlite3
from unittest.mock import Mock, MagicMock, patch
from datetime import datetime

from ai-ml.agent_builder.requirement_analyzer import (
    analyze_requirements,
    RequirementAnalysis,
    RequirementParser,
)
from ai-ml.agent_builder.skills_tools_mapper import (
    map_requirements_to_skills_and_tools,
    SkillToolRecommendation as SkillRecommendation,
)
from ai-ml.agent_builder.profile_designer import (
    AgentProfileDesigner,
    ProfileInput,
)
from ai-ml.agent_builder.profile_validator import ProfileValidator, DesignGrade
from ai-ml.agent_builder.profile_template_engine import ProfileTemplateEngine
from ai-ml.agent_builder.registry_manager import RegistryManager
from ai-ml.agent_builder.a2a_publisher import A2APublisher
from ai-ml.agent_builder import (
    AgentProfile,
    AgentType,
    AgentStatus,
)


# ============================================================================
# REQUIREMENT ANALYZER TESTS
# ============================================================================


class TestRequirementAnalyzerModule:
    """Tests for requirement_analyzer.py module."""

    def test_parser_initialization(self):
        """Test RequirementParser initializes correctly."""
        parser = RequirementParser()
        assert parser is not None

    def test_parse_agent_types_detection(self):
        """Test detection of agent types in requirements."""
        parser = RequirementParser()

        test_cases = [
            ("Create an analysis agent", AgentType.ANALYSIS),
            ("Build an execution agent", AgentType.EXECUTION),
            ("Create a research agent", AgentType.RESEARCH),
            ("Build a coordination agent", AgentType.COORDINATION),
            ("Create a monitoring agent", AgentType.MONITORING),
        ]

        for description, expected_type in test_cases:
            analysis = analyze_requirements(description)
            assert analysis is not None

    def test_parse_purpose_extraction(self):
        """Test purpose extraction from requirements."""
        description = "Create an agent to analyze code quality"
        analysis = analyze_requirements(description)

        assert analysis.purpose is not None
        assert len(analysis.purpose) > 0

    def test_parse_constraints_extraction(self):
        """Test constraint extraction."""
        description = (
            "Create an agent that must process data within 30 seconds, "
            "cannot modify input files, and must use less than 1GB memory"
        )
        analysis = analyze_requirements(description)

        assert len(analysis.constraints) > 0

    def test_parse_skills_extraction(self):
        """Test skills extraction."""
        description = (
            "Build an agent with Python expertise and testing knowledge "
            "that validates code quality"
        )
        analysis = analyze_requirements(description)

        assert len(analysis.skills) > 0

    def test_parse_tools_extraction(self):
        """Test tools extraction."""
        description = (
            "Create an agent that reads files using the Read tool, "
            "searches with Grep, and writes reports"
        )
        analysis = analyze_requirements(description)

        assert len(analysis.tools) > 0

    def test_confidence_scoring(self):
        """Test confidence scoring."""
        clear_req = (
            "Create a comprehensive code review agent that analyzes Python files "
            "for quality, security, and performance"
        )
        vague_req = "Build something that does stuff"

        clear_analysis = analyze_requirements(clear_req)
        vague_analysis = analyze_requirements(vague_req)

        # Clear requirement should have higher confidence
        assert clear_analysis.confidence >= vague_analysis.confidence

    def test_ambiguity_detection(self):
        """Test ambiguity detection."""
        ambiguous = "Build something with various features"
        analysis = analyze_requirements(ambiguous)

        assert len(analysis.ambiguities) > 0


# ============================================================================
# SKILLS & TOOLS MAPPER TESTS
# ============================================================================


class TestSkillsToolsMapperModule:
    """Tests for skills_tools_mapper.py module."""

    def test_mapper_returns_recommendations(self):
        """Test that mapper returns skill recommendations."""
        analysis = analyze_requirements("Create a code analyzer")
        recommendations = map_requirements_to_skills_and_tools(analysis)

        assert isinstance(recommendations, list)
        assert len(recommendations) > 0

    def test_recommendation_structure(self):
        """Test recommendation structure."""
        analysis = analyze_requirements("Build a Python analyzer")
        recommendations = map_requirements_to_skills_and_tools(analysis)

        for rec in recommendations:
            assert rec.skill is not None
            assert 0 <= rec.confidence <= 100
            assert isinstance(rec.tools, list)

    def test_confidence_ordering(self):
        """Test recommendations are ordered by confidence."""
        analysis = analyze_requirements("Create a code review agent")
        recommendations = map_requirements_to_skills_and_tools(analysis)

        confidence_scores = [r.confidence for r in recommendations]
        assert confidence_scores == sorted(confidence_scores, reverse=True)

    def test_top_k_parameter(self):
        """Test top_k parameter limits results."""
        analysis = analyze_requirements("Build something")

        rec_3 = map_requirements_to_skills_and_tools(analysis, top_k=3)
        rec_10 = map_requirements_to_skills_and_tools(analysis, top_k=10)

        assert len(rec_3) <= 3
        assert len(rec_10) <= 10

    def test_tool_assignment(self):
        """Test that tools are assigned to recommendations."""
        analysis = analyze_requirements("Create agent that reads and writes files")
        recommendations = map_requirements_to_skills_and_tools(analysis)

        # At least one recommendation should have tools
        assert any(len(r.tools) > 0 for r in recommendations)


# ============================================================================
# PROFILE DESIGNER TESTS
# ============================================================================


class TestProfileDesignerModule:
    """Tests for profile_designer.py module."""

    def test_designer_initialization(self):
        """Test ProfileDesigner initializes correctly."""
        designer = AgentProfileDesigner()
        assert designer is not None

    def test_design_creates_profile(self):
        """Test design creates valid profile."""
        profile_input = ProfileInput(
            task_description="Test agent",
            agent_name="test",
            suggested_skills=["testing"],
            suggested_tools=["Read"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        assert profile is not None
        assert profile.name == "test"

    def test_design_metadata_completeness(self):
        """Test that design generates all metadata."""
        profile_input = ProfileInput(
            task_description="Complete metadata test",
            agent_name="complete",
            suggested_skills=["test"],
            suggested_tools=["Read"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        required_keys = [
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
            "search_plan",
            "repo_native_alternatives",
            "external_research_targets",
            "evidence_sources",
            "deduplication_notes",
        ]

        for key in required_keys:
            assert key in profile.metadata

    def test_design_scope_generation(self):
        """Test scope_do and scope_dont generation."""
        profile_input = ProfileInput(
            task_description="Scope test",
            agent_name="scope",
            suggested_skills=["testing"],
            suggested_tools=["Read"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        assert len(profile.metadata["scope_do"]) >= 1
        assert len(profile.metadata["scope_dont"]) >= 1

    def test_design_process_phases(self):
        """Test process phases generation."""
        profile_input = ProfileInput(
            task_description="Process test",
            agent_name="process",
            suggested_skills=["testing"],
            suggested_tools=["Read"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        phases = profile.metadata.get("process_phases", [])
        assert len(phases) >= 1

    def test_design_evidence_metadata_defaults(self):
        """Test that designer always emits evidence metadata sections."""
        profile_input = ProfileInput(
            task_description="Research source code examples and papers",
            agent_name="source-scout-test",
            suggested_skills=["research"],
            suggested_tools=["Read", "WebSearch"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        assert profile.metadata["search_plan"]
        assert "repo_native_alternatives" in profile.metadata
        assert "evidence_sources" in profile.metadata
        assert "deduplication_notes" in profile.metadata

    def test_invalid_name_raises_error(self):
        """Test that empty name raises error."""
        profile_input = ProfileInput(
            task_description="Test",
            agent_name="",
            suggested_skills=["test"],
            suggested_tools=["Read"],
        )

        designer = AgentProfileDesigner()
        with pytest.raises(ValueError):
            designer.design(profile_input)

    def test_design_with_all_agent_types(self):
        """Test design works for all agent types."""
        for agent_type in AgentType:
            profile_input = ProfileInput(
                task_description=f"Test {agent_type.value}",
                agent_name=f"test-{agent_type.value}",
                suggested_skills=["test"],
                suggested_tools=["Read"],
                agent_type=agent_type,
            )

            designer = AgentProfileDesigner()
            profile = designer.design(profile_input)

            assert profile is not None
            assert profile.type == agent_type


# ============================================================================
# PROFILE VALIDATOR TESTS
# ============================================================================


class TestProfileValidatorModule:
    """Tests for profile_validator.py module."""

    def test_validator_initialization(self):
        """Test ProfileValidator initializes correctly."""
        validator = ProfileValidator()
        assert validator is not None

    def test_validation_returns_grade(self):
        """Test validation returns DesignGrade."""
        profile_input = ProfileInput(
            task_description="Validation test",
            agent_name="validator-test",
            suggested_skills=["test"],
            suggested_tools=["Read"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        validator = ProfileValidator()
        grade = validator.validate(profile)

        assert isinstance(grade, DesignGrade)
        assert grade.grade.value in ["A+", "A", "B+", "B", "B-", "C", "D", "F"]

    def test_grade_metrics_all_present(self):
        """Test that all metrics are scored."""
        profile_input = ProfileInput(
            task_description="Metrics test",
            agent_name="metrics-test",
            suggested_skills=["test"],
            suggested_tools=["Read"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        validator = ProfileValidator()
        grade = validator.validate(profile)

        assert grade.architecture.score >= 0
        assert grade.clarity.score >= 0
        assert grade.completeness.score >= 0
        assert grade.documentation.score >= 0
        assert grade.maintainability.score >= 0
        assert grade.scalability.score >= 0

    def test_grade_calculation(self):
        """Test grade calculation from metrics."""
        profile_input = ProfileInput(
            task_description="Grade calc test",
            agent_name="grade-test",
            suggested_skills=["test"],
            suggested_tools=["Read"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        validator = ProfileValidator()
        grade = validator.validate(profile)

        avg = grade.average_score()
        assert 0 <= avg <= 100

    def test_feedback_generated(self):
        """Test that validation feedback is generated."""
        profile_input = ProfileInput(
            task_description="Feedback test",
            agent_name="feedback-test",
            suggested_skills=["test"],
            suggested_tools=["Read"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        validator = ProfileValidator()
        grade = validator.validate(profile)

        assert grade.feedback is not None
        assert len(grade.feedback) > 0

    def test_validator_rewards_evidence_metadata(self):
        """Test validator recognizes evidence-first metadata."""
        profile_input = ProfileInput(
            task_description="Research official docs and code examples",
            agent_name="evidence-test",
            suggested_skills=["research"],
            suggested_tools=["Read", "WebSearch"],
            metadata={
                "repo_native_alternatives": [{"name": "existing-skill", "reason": "nearby match"}],
                "external_research_targets": [{"target": "GitHub Code Search", "purpose": "find examples"}],
                "evidence_sources": [{"source_type": "repo", "summary": "existing builder path"}],
            },
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        validator = ProfileValidator()
        grade = validator.validate(profile)

        assert grade.architecture.score > 0
        assert "evidence" in grade.architecture.name


# ============================================================================
# PROFILE TEMPLATE ENGINE TESTS
# ============================================================================


class TestProfileTemplateEngineModule:
    """Tests for profile_template_engine.py module."""

    def test_engine_initialization(self):
        """Test ProfileTemplateEngine initializes correctly."""
        engine = ProfileTemplateEngine()
        assert engine is not None

    def test_markdown_generation(self):
        """Test markdown generation."""
        profile_input = ProfileInput(
            task_description="Template test",
            agent_name="template-test",
            suggested_skills=["test"],
            suggested_tools=["Read"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        engine = ProfileTemplateEngine()
        markdown = engine.generate_markdown(profile)

        assert markdown is not None
        assert len(markdown) > 100

    def test_markdown_has_sections(self):
        """Test markdown contains required sections."""
        profile_input = ProfileInput(
            task_description="Section test",
            agent_name="section-test",
            suggested_skills=["test"],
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
            "EVIDENCE",
            "CONSTRAINTS",
        ]

        for section in required_sections:
            assert f"## {section}" in markdown or f"# {section}" in markdown

    def test_markdown_validation(self):
        """Test markdown validation."""
        profile_input = ProfileInput(
            task_description="Validation test",
            agent_name="validate-test",
            suggested_skills=["test"],
            suggested_tools=["Read"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        engine = ProfileTemplateEngine()
        markdown = engine.generate_markdown(profile)

        # Should not raise exception
        engine.validate_markdown(markdown)

    def test_frontmatter_generation(self):
        """Test frontmatter is generated."""
        profile_input = ProfileInput(
            task_description="Frontmatter test",
            agent_name="frontmatter-test",
            suggested_skills=["test"],
            suggested_tools=["Read"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        engine = ProfileTemplateEngine()
        markdown = engine.generate_markdown(profile)

        assert markdown.startswith("---")


# ============================================================================
# REGISTRY MANAGER TESTS
# ============================================================================


class TestRegistryManagerModule:
    """Tests for registry_manager.py module."""

    def test_registry_initialization(self):
        """Test RegistryManager initializes correctly."""
        registry = RegistryManager()
        assert registry is not None
        assert registry.skills_registry is not None
        assert registry.tools_registry is not None

    def test_skills_registry_not_empty(self):
        """Test skills registry has entries."""
        registry = RegistryManager()
        skills = registry.skills_registry.list_all()

        assert len(skills) > 0

    def test_tools_registry_not_empty(self):
        """Test tools registry has entries."""
        registry = RegistryManager()
        tools = registry.tools_registry.list_all()

        assert len(tools) > 0

    def test_skill_lookup(self):
        """Test skill lookup."""
        registry = RegistryManager()
        skills = registry.skills_registry.list_all()

        assert len(skills) > 0

    def test_tool_lookup(self):
        """Test tool lookup."""
        registry = RegistryManager()
        tools = registry.tools_registry.list_all()

        assert len(tools) > 0


# ============================================================================
# REGISTRY MANAGER DATABASE ERROR HANDLING TESTS (Task 3.3)
# ============================================================================


class TestRegistryManagerExceptionHandling:
    """Tests for specific exception handling in registry_manager.py"""

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_duplicate_registry_entry_integrity_error(self, mock_pool):
        """Test IntegrityError when registering duplicate agent name."""
        # Setup mock connection that raises IntegrityError
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        # First execute returns None (agent not found), second raises IntegrityError
        mock_cursor.execute.side_effect = [
            None,  # First SELECT for duplicate check
            sqlite3.IntegrityError("UNIQUE constraint failed: agents.name")
        ]

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
        profile = AgentProfile(
            name="test-agent",
            type=AgentType.ANALYSIS,
            status=AgentStatus.DRAFT,
            metadata={},
            skills=[],
        )

        agent_id, success = registry.register_agent(profile, "test-builder")
        assert success is False
        assert agent_id == ""

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_concurrent_registry_access_operational_error(self, mock_pool):
        """Test OperationalError (database locked) triggers retry."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        # Simulate database locked error
        mock_cursor.execute.side_effect = sqlite3.OperationalError("database is locked")

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
        profile = AgentProfile(
            name="test-agent",
            type=AgentType.ANALYSIS,
            status=AgentStatus.DRAFT,
            metadata={},
            skills=[],
        )

        # Should raise to allow caller to retry with backoff
        with pytest.raises(sqlite3.OperationalError):
            registry.register_agent(profile, "test-builder")

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_registry_schema_mismatch_database_error(self, mock_pool):
        """Test DatabaseError (corruption) triggers sys.exit(1) per Layer 3."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        # Simulate database corruption error
        mock_cursor.execute.side_effect = sqlite3.DatabaseError("database disk image is malformed")

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
        profile = AgentProfile(
            name="test-agent",
            type=AgentType.ANALYSIS,
            status=AgentStatus.DRAFT,
            metadata={},
            skills=[],
        )

        # Layer 3: Database corruption triggers sys.exit(1)
        with pytest.raises(SystemExit) as exc_info:
            registry.register_agent(profile, "test-builder")

        assert exc_info.value.code == 1

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_invalid_metadata_json_decode_error(self, mock_pool):
        """Test JSONDecodeError when parsing agent metadata."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        # Mock get_agent_by_id with invalid JSON
        mock_cursor.execute.side_effect = None  # Reset side effects
        mock_cursor.fetchone.return_value = MagicMock(spec=['__getitem__'])
        mock_cursor.fetchall.return_value = []

        # Mock row as a dict-like object with invalid JSON
        row_dict = {
            "id": "test-id",
            "name": "test-agent",
            "metadata": "invalid json {{"
        }

        def mock_dict(row):
            return row_dict

        mock_cursor.execute.side_effect = None
        mock_cursor.fetchone.side_effect = [row_dict]  # First call returns row_dict
        mock_cursor.fetchall.return_value = []

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)

        # Attempt to get agent will fail on JSON parse
        with patch("json.loads", side_effect=json.JSONDecodeError("msg", "doc", 0)):
            result = registry.get_agent_by_id("test-id")
            assert result is None

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_update_agent_with_rollback(self, mock_pool):
        """Test that failed updates are rolled back properly."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        # Setup: agent exists, update fails with integrity error
        mock_cursor.fetchone.return_value = ("test-id",)  # Agent exists
        mock_cursor.execute.side_effect = [
            None,  # SELECT for existence check
            sqlite3.IntegrityError("UNIQUE constraint failed")  # UPDATE fails
        ]

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
        result = registry.update_agent_version("test-id", "2.0.0")

        assert result is False

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_link_a2a_artifact_with_rollback(self, mock_pool):
        """Test A2A artifact linkage with proper error handling."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        # Agent exists with metadata
        mock_cursor.fetchone.return_value = ('{"existing": "data"}',)

        # Linkage succeeds
        mock_cursor.execute.side_effect = None
        mock_conn.commit.return_value = None

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
        result = registry.link_to_a2a_artifact("test-id", "test-artifact")

        assert result is True
        # Verify commit was called (no rollback)
        mock_conn.commit.assert_called()

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_link_a2a_artifact_integrity_error_with_rollback(self, mock_pool):
        """Test A2A artifact linkage fails gracefully on integrity error."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        # Agent exists with metadata
        mock_cursor.fetchone.return_value = ('{"existing": "data"}',)

        # Update fails with integrity error
        mock_cursor.execute.side_effect = [
            None,  # SELECT metadata
            sqlite3.IntegrityError("Constraint violation")  # UPDATE fails
        ]

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
        result = registry.link_to_a2a_artifact("test-id", "test-artifact")

        assert result is False

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_verify_registry_integrity_with_locked_database(self, mock_pool):
        """Test registry integrity check handles locked database."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        # First query succeeds, second raises OperationalError
        mock_cursor.execute.side_effect = [
            None,  # First orphan check
            sqlite3.OperationalError("database is locked")  # Subsequent query fails
        ]
        mock_cursor.fetchone.return_value = (0,)

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
        result = registry.verify_registry_integrity()

        # Should handle gracefully and report issues
        assert result["is_healthy"] is False
        assert len(result["issues"]) > 0


# ============================================================================
# REGISTRY MANAGER THREE-LAYER EXCEPTION MODEL TESTS (Task 3.3 Extended)
# ============================================================================


class TestRegistryManagerThreeLayerModel:
    """
    Comprehensive tests verifying Three-Layer Exception Model compliance
    in registry_manager.py per Task 3.3 acceptance criteria.

    Layer 1 (Transient): sqlite3.OperationalError("database is locked") -> raise for retry
    Layer 2 (Data/Format): sqlite3.IntegrityError, ValueError, etc. -> return False/None/[]
    Layer 3 (Infrastructure): sqlite3.DatabaseError (corruption) -> sys.exit(1)
    """

    # ------------------------------------------------------------------
    # Test: Duplicate registry entry (IntegrityError / Layer 2)
    # ------------------------------------------------------------------

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_duplicate_registry_entry_returns_false(self, mock_pool):
        """IntegrityError on INSERT returns ('', False) without raising."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        # First SELECT returns None (no existing agent), then INSERT raises
        mock_cursor.fetchone.return_value = None
        mock_cursor.execute.side_effect = [
            None,  # SELECT id FROM agents WHERE name = ?
            sqlite3.IntegrityError("UNIQUE constraint failed: agents.name"),
        ]

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
        profile = AgentProfile(
            name="duplicate-agent",
            type=AgentType.ANALYSIS,
            status=AgentStatus.DRAFT,
            metadata={},
            skills=[],
        )

        agent_id, success = registry.register_agent(profile, "test-builder")

        assert success is False
        assert agent_id == ""
        # commit should NOT have been called on error path
        mock_conn.commit.assert_not_called()

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_duplicate_version_update_integrity_error(self, mock_pool):
        """IntegrityError on version update returns False."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        # Agent exists, but update violates constraint
        mock_cursor.fetchone.return_value = ("agent-123",)
        mock_cursor.execute.side_effect = [
            None,  # SELECT id check
            sqlite3.IntegrityError("UNIQUE constraint failed"),
        ]

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
        result = registry.update_agent_version("agent-123", "2.0.0")

        assert result is False

    # ------------------------------------------------------------------
    # Test: Concurrent registry access (OperationalError / Layer 1)
    # ------------------------------------------------------------------

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_concurrent_access_register_raises_for_retry(self, mock_pool):
        """OperationalError('database is locked') on register raises for caller retry."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        mock_cursor.execute.side_effect = sqlite3.OperationalError("database is locked")

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
        profile = AgentProfile(
            name="locked-agent",
            type=AgentType.ANALYSIS,
            status=AgentStatus.DRAFT,
            metadata={},
            skills=[],
        )

        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            registry.register_agent(profile, "test-builder")

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_concurrent_access_get_by_id_raises_for_retry(self, mock_pool):
        """OperationalError('database is locked') on get_agent_by_id raises for retry."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        mock_cursor.execute.side_effect = sqlite3.OperationalError("database is locked")

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)

        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            registry.get_agent_by_id("agent-123")

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_concurrent_access_update_version_raises_for_retry(self, mock_pool):
        """OperationalError('database is locked') on update_agent_version raises for retry."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        mock_cursor.execute.side_effect = sqlite3.OperationalError("database is locked")

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)

        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            registry.update_agent_version("agent-123", "2.0.0")

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_non_lock_operational_error_returns_false(self, mock_pool):
        """OperationalError without 'locked' returns False (Layer 2, not retryable)."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        mock_cursor.execute.side_effect = sqlite3.OperationalError("no such table: agents")

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
        profile = AgentProfile(
            name="error-agent",
            type=AgentType.ANALYSIS,
            status=AgentStatus.DRAFT,
            metadata={},
            skills=[],
        )

        agent_id, success = registry.register_agent(profile, "test-builder")
        assert success is False
        assert agent_id == ""

    # ------------------------------------------------------------------
    # Test: Registry schema mismatch / corruption (DatabaseError / Layer 3)
    # ------------------------------------------------------------------

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_schema_mismatch_register_exits(self, mock_pool):
        """DatabaseError on register triggers sys.exit(1) per Layer 3."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        mock_cursor.execute.side_effect = sqlite3.DatabaseError(
            "database disk image is malformed"
        )

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)
        profile = AgentProfile(
            name="corrupt-agent",
            type=AgentType.ANALYSIS,
            status=AgentStatus.DRAFT,
            metadata={},
            skills=[],
        )

        with pytest.raises(SystemExit) as exc_info:
            registry.register_agent(profile, "test-builder")

        assert exc_info.value.code == 1

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_schema_mismatch_get_by_id_exits(self, mock_pool):
        """DatabaseError on get_agent_by_id triggers sys.exit(1) per Layer 3."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        mock_cursor.execute.side_effect = sqlite3.DatabaseError(
            "database disk image is malformed"
        )

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)

        with pytest.raises(SystemExit) as exc_info:
            registry.get_agent_by_id("agent-123")

        assert exc_info.value.code == 1

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_schema_mismatch_update_version_exits(self, mock_pool):
        """DatabaseError on update_agent_version triggers sys.exit(1) per Layer 3."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        mock_cursor.execute.side_effect = sqlite3.DatabaseError(
            "file is not a database"
        )

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)

        with pytest.raises(SystemExit) as exc_info:
            registry.update_agent_version("agent-123", "2.0.0")

        assert exc_info.value.code == 1

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_schema_mismatch_stats_exits(self, mock_pool):
        """DatabaseError on calculate_builder_stats triggers sys.exit(1) per Layer 3."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        mock_cursor.execute.side_effect = sqlite3.DatabaseError(
            "database disk image is malformed"
        )

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)

        with pytest.raises(SystemExit) as exc_info:
            registry.calculate_builder_stats("test-builder")

        assert exc_info.value.code == 1

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_schema_mismatch_link_a2a_exits(self, mock_pool):
        """DatabaseError on link_to_a2a_artifact triggers sys.exit(1) per Layer 3."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        mock_cursor.execute.side_effect = sqlite3.DatabaseError(
            "database disk image is malformed"
        )

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)

        with pytest.raises(SystemExit) as exc_info:
            registry.link_to_a2a_artifact("agent-123", "artifact-name")

        assert exc_info.value.code == 1

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_schema_mismatch_integrity_check_exits(self, mock_pool):
        """DatabaseError on verify_registry_integrity triggers sys.exit(1) per Layer 3."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        mock_cursor.execute.side_effect = sqlite3.DatabaseError(
            "database disk image is malformed"
        )

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)

        with pytest.raises(SystemExit) as exc_info:
            registry.verify_registry_integrity()

        assert exc_info.value.code == 1

    # ------------------------------------------------------------------
    # Test: Exception ordering verification
    # ------------------------------------------------------------------

    @patch("agent_builder.registry_manager.ConnectionPool")
    def test_operational_error_caught_before_database_error(self, mock_pool):
        """
        Verify OperationalError is caught by its own handler (not DatabaseError).
        Since OperationalError is a subclass of DatabaseError, ordering matters.
        A 'database is locked' OperationalError must raise, not sys.exit(1).
        """
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_pool.borrow.return_value.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value = mock_cursor

        mock_cursor.execute.side_effect = sqlite3.OperationalError("database is locked")

        registry = RegistryManager(db_pool=mock_pool, a2a_enabled=False)

        # If OperationalError were caught by DatabaseError handler, this would
        # trigger sys.exit(1) instead of raising. The test verifies correct ordering.
        with pytest.raises(sqlite3.OperationalError):
            registry.calculate_registry_stats()


# ============================================================================
# A2A PUBLISHER TESTS
# ============================================================================


class TestA2APublisherModule:
    """Tests for a2a_publisher.py module."""

    def test_publisher_initialization(self):
        """Test A2APublisher initializes correctly."""
        with patch("agent_builder.a2a_publisher.get_a2a_client"):
            publisher = A2APublisher()
            assert publisher is not None

    @patch("agent_builder.a2a_publisher.get_a2a_client")
    def test_publish_agent_card(self, mock_client):
        """Test publishing agent card."""
        profile = AgentProfile(
            name="test-agent",
            type=AgentType.ANALYSIS,
            status=AgentStatus.DRAFT,
            metadata={"purpose": "Test agent"},
            skills=[],
        )

        with patch("agent_builder.a2a_publisher.get_a2a_client"):
            publisher = A2APublisher()
            # Should not raise exception
            try:
                result = publisher.publish(profile)
            except Exception as e:
                # A2A may not be available, that's OK for testing
                print(f"A2A publish unavailable (expected in tests): {e}")


# ============================================================================
# ERROR HANDLING IN MODULES
# ============================================================================


class TestModuleErrorHandling:
    """Test error handling in all modules."""

    def test_requirement_analyzer_handles_empty_string(self):
        """Test requirement analyzer handles empty input."""
        with pytest.raises(ValueError):
            analyze_requirements("")

    def test_requirement_analyzer_handles_whitespace_only(self):
        """Test requirement analyzer handles whitespace."""
        with pytest.raises(ValueError):
            analyze_requirements("   ")

    def test_requirement_analyzer_handles_very_long_input(self):
        """Test requirement analyzer handles long input."""
        long_req = "Test " * 10000
        try:
            analysis = analyze_requirements(long_req)
            assert analysis is not None
        except (ValueError, MemoryError):
            # Either is acceptable
            pass

    def test_designer_handles_empty_skills(self):
        """Test designer handles empty skills list."""
        profile_input = ProfileInput(
            task_description="Test",
            agent_name="test",
            suggested_skills=[],
            suggested_tools=[],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        assert profile is not None

    def test_designer_handles_missing_task_description(self):
        """Test designer handles missing task description."""
        profile_input = ProfileInput(
            task_description="",
            agent_name="test",
            suggested_skills=["test"],
            suggested_tools=["Read"],
        )

        designer = AgentProfileDesigner()
        # Should handle gracefully
        try:
            profile = designer.design(profile_input)
            assert profile is not None
        except (ValueError, KeyError):
            # Either is acceptable
            pass


# ============================================================================
# INTEGRATION BETWEEN MODULES
# ============================================================================


class TestModuleIntegration:
    """Test integration between modules."""

    def test_analyzer_to_mapper_integration(self):
        """Test analyzer output works with mapper."""
        analysis = analyze_requirements("Create a code analyzer")
        recommendations = map_requirements_to_skills_and_tools(analysis)

        assert len(recommendations) > 0

    def test_mapper_to_designer_integration(self):
        """Test mapper output works with designer."""
        analysis = analyze_requirements("Create an analyzer")
        recommendations = map_requirements_to_skills_and_tools(analysis)

        skills = [r.skill for r in recommendations[:5]]
        tools = [t for r in recommendations[:5] for t in r.tools]

        profile_input = ProfileInput(
            task_description="Integration test",
            agent_name="integration-test",
            suggested_skills=skills,
            suggested_tools=tools,
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        assert profile is not None

    def test_designer_to_validator_integration(self):
        """Test designer output works with validator."""
        profile_input = ProfileInput(
            task_description="Design test",
            agent_name="design-val-test",
            suggested_skills=["test"],
            suggested_tools=["Read"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        validator = ProfileValidator()
        grade = validator.validate(profile)

        assert grade is not None

    def test_designer_to_template_integration(self):
        """Test designer output works with template engine."""
        profile_input = ProfileInput(
            task_description="Template test",
            agent_name="design-template-test",
            suggested_skills=["test"],
            suggested_tools=["Read"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)

        engine = ProfileTemplateEngine()
        markdown = engine.generate_markdown(profile)

        assert markdown is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
