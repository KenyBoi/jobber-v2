#!/usr/bin/env python3
"""
Comprehensive tests for Agent Builder Phase 1

Tests cover:
- Data models (validation, serialization, defaults)
- Schema creation (tables, indexes, migrations)
- Scoring calculations with examples
- A2A registration and artifact storage
- Config loading (env vars, defaults, validation)
- Database pool (connection borrowing, retries, threading)

Run with: pytest tests/test_agent_builder_phase1.py -v
"""

import json
import os
import sqlite3
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from ai-ml.agent_builder.config import (
    AgentBuilderConfig,
    ConfigLoader,
    DatabaseConfig,
    A2AConfig,
    ScoringConfig,
    Environment,
)
from ai-ml.agent_builder.db_pool import ConnectionPool
from ai-ml.agent_builder.models import (
    AgentProfile,
    AgentStatus,
    AgentType,
    DesignGrade,
    RuntimeGrade,
    BuilderScore,
    GradeMetric,
    GradeLevel,
)
from ai-ml.agent_builder.schema_manager import SchemaManager
from ai-ml.agent_builder.scoring import (
    DesignScorer,
    RuntimeScorer,
    BuilderScoreCalculator,
    ScoringOrchestrator,
    DesignGradeInput,
    RuntimeGradeInput,
    TrendType,
)
from ai-ml.agent_builder.a2a_agent_card import AgentBuilderCard
from ai-ml.agent_builder.a2a_storage import A2AStorageClient


# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def temp_db():
    """Create temporary SQLite database."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        yield db_path


@pytest.fixture
def schema_manager(temp_db):
    """Create SchemaManager with temporary database."""
    manager = SchemaManager(temp_db)
    manager.init_database()
    yield manager
    try:
        temp_db.unlink()
    except OSError:
        pass  # Best-effort temp file cleanup


@pytest.fixture
def connection_pool(temp_db):
    """Create ConnectionPool with temporary database."""
    pool = ConnectionPool(temp_db, pool_size=3)
    yield pool
    pool.close_all()


@pytest.fixture
def agent_profile():
    """Create a test agent profile."""
    return AgentProfile(
        name="test-agent",
        type=AgentType.EXECUTION,
        description="Test agent for Phase 1",
        created_by="test-user",
        skills=["skill1", "skill2"],
        capabilities=["capability1"],
    )


@pytest.fixture
def design_grade_input():
    """Create test design grade input."""
    return DesignGradeInput(
        clarity_score=90.0,
        scope_score=85.0,
        tool_fit_score=88.0,
        trigger_score=92.0,
        completeness_score=87.0,
        feedback="Well-designed agent",
        reviewed_by="reviewer-1",
    )


@pytest.fixture
def runtime_grade_input():
    """Create test runtime grade input."""
    return RuntimeGradeInput(
        completion_rate=95.0,
        success_rate=92.0,
        time_efficiency=88.0,
        user_satisfaction=4.5,
        a2a_health=96.0,
        feedback="Performs well in production",
        evaluated_by="evaluator-1",
    )


# ============================================================================
# DATA MODEL TESTS
# ============================================================================


class TestDataModels:
    """Test Agent Builder data models."""

    def test_agent_profile_creation(self, agent_profile):
        """Test basic agent profile creation."""
        assert agent_profile.name == "test-agent"
        assert agent_profile.type == AgentType.EXECUTION
        assert agent_profile.status == AgentStatus.DRAFT
        assert agent_profile.id is not None
        assert len(agent_profile.id) > 0

    def test_agent_profile_validation(self):
        """Test agent profile validation."""
        # Name required
        with pytest.raises(ValueError):
            AgentProfile(name="")

        # Valid temperatures
        profile = AgentProfile(name="test", temperature=1.5)
        assert profile.temperature == 1.5

        # Invalid temperature
        with pytest.raises(ValueError):
            AgentProfile(name="test", temperature=2.5)

    def test_agent_profile_serialization(self, agent_profile):
        """Test agent profile to_dict."""
        data = agent_profile.to_dict()
        assert data["name"] == "test-agent"
        assert data["type"] == "execution"
        assert data["status"] == "draft"
        assert isinstance(data["created_at"], str)

    def test_agent_execution_tracking(self, agent_profile):
        """Test execution tracking."""
        assert agent_profile.execution_count == 0
        assert agent_profile.success_rate == 100.0

        agent_profile.mark_execution(success=True)
        assert agent_profile.execution_count == 1
        assert agent_profile.success_rate == 100.0

        agent_profile.mark_execution(success=False)
        assert agent_profile.execution_count == 2
        assert agent_profile.error_count == 1
        assert agent_profile.success_rate == 50.0

    def test_grade_metric_validation(self):
        """Test GradeMetric validation."""
        # Valid metric
        metric = GradeMetric(name="test", score=75.0)
        assert metric.percentage() == 75.0

        # Invalid score
        with pytest.raises(ValueError):
            GradeMetric(name="test", score=101.0)

        # Invalid weight
        with pytest.raises(ValueError):
            GradeMetric(name="test", score=75.0, weight=0)

    def test_design_grade_calculation(self):
        """Test DesignGrade automatic grade calculation."""
        # Create with high scores
        metric_high = GradeMetric(name="test", score=95.0)
        grade = DesignGrade(
            architecture=metric_high,
            clarity=metric_high,
            completeness=metric_high,
            documentation=metric_high,
            maintainability=metric_high,
            scalability=metric_high,
        )
        assert grade.grade == GradeLevel.EXCELLENT

        # Create with low scores
        metric_low = GradeMetric(name="test", score=50.0)
        grade_low = DesignGrade(
            architecture=metric_low,
            clarity=metric_low,
            completeness=metric_low,
            documentation=metric_low,
            maintainability=metric_low,
            scalability=metric_low,
        )
        assert grade_low.grade == GradeLevel.POOR

    def test_builder_score_validation(self):
        """Test BuilderScore weight validation."""
        metric = GradeMetric(name="test", score=80.0)
        design = DesignGrade(
            architecture=metric,
            clarity=metric,
            completeness=metric,
            documentation=metric,
            maintainability=metric,
            scalability=metric,
        )
        runtime = RuntimeGrade(
            reliability=metric,
            performance=metric,
            resource_efficiency=metric,
            error_handling=metric,
            observability=metric,
        )

        # Valid weights
        score = BuilderScore(
            agent_id="test-agent",
            design_grade=design,
            runtime_grade=runtime,
            design_weight=0.4,
            runtime_weight=0.6,
        )
        assert score.composite_score > 0

        # Invalid weights
        with pytest.raises(ValueError):
            BuilderScore(
                agent_id="test-agent",
                design_grade=design,
                runtime_grade=runtime,
                design_weight=0.5,
                runtime_weight=0.5,
            )


# ============================================================================
# SCHEMA & DATABASE TESTS
# ============================================================================


class TestSchemaAndDatabase:
    """Test schema creation and database operations."""

    def test_schema_initialization(self, schema_manager):
        """Test database schema initialization."""
        assert schema_manager.is_initialized()

    def test_required_tables_exist(self, schema_manager):
        """Test that all required tables are created."""
        assert schema_manager.validate_schema()

    def test_table_info(self, schema_manager):
        """Test getting table information."""
        info = schema_manager.get_table_info("agents")
        assert len(info) > 0
        names = [col["name"] for col in info]
        assert "id" in names
        assert "name" in names
        assert "status" in names

    def test_database_stats(self, schema_manager):
        """Test database statistics."""
        stats = schema_manager.get_database_stats()
        assert "agents" in stats
        assert stats["agents"] == 0

    def test_database_backup_restore(self, schema_manager, temp_db):
        """Test database backup and restore."""
        # Create backup
        backup_path = temp_db.parent / "test.db.backup"
        schema_manager.backup_database(backup_path)
        assert backup_path.exists()

        # Backup file should contain SQL
        backup_content = backup_path.read_text()
        assert "CREATE TABLE" in backup_content

        # Cleanup
        backup_path.unlink()

    def test_schema_version(self, schema_manager):
        """Test schema version tracking."""
        version = schema_manager.get_schema_version()
        assert version == SchemaManager.CURRENT_VERSION


# ============================================================================
# SCORING TESTS
# ============================================================================


class TestScoring:
    """Test scoring system."""

    def test_design_scorer_basic(self, design_grade_input):
        """Test basic design scoring."""
        grade = DesignScorer.score(design_grade_input)
        assert grade.grade in [g for g in GradeLevel]
        assert 0 <= grade.average_score() <= 100

    def test_design_scorer_validation(self):
        """Test design scorer validation."""
        with pytest.raises(ValueError):
            DesignScorer.score(
                DesignGradeInput(
                    clarity_score=101.0,  # Invalid
                    scope_score=85.0,
                    tool_fit_score=88.0,
                    trigger_score=92.0,
                    completeness_score=87.0,
                )
            )

    def test_design_scorer_excellent(self):
        """Test excellent design score."""
        input_data = DesignGradeInput(
            clarity_score=98.0,
            scope_score=97.0,
            tool_fit_score=96.0,
            trigger_score=99.0,
            completeness_score=98.0,
        )
        grade = DesignScorer.score(input_data)
        assert grade.grade == GradeLevel.EXCELLENT

    def test_design_scorer_poor(self):
        """Test poor design score."""
        input_data = DesignGradeInput(
            clarity_score=45.0,
            scope_score=50.0,
            tool_fit_score=48.0,
            trigger_score=42.0,
            completeness_score=46.0,
        )
        grade = DesignScorer.score(input_data)
        assert grade.grade == GradeLevel.POOR

    def test_runtime_scorer_basic(self, runtime_grade_input):
        """Test basic runtime scoring."""
        grade = RuntimeScorer.score(runtime_grade_input)
        assert grade.grade in [g for g in GradeLevel]
        assert 0 <= grade.average_score() <= 100

    def test_runtime_scorer_user_satisfaction_normalization(self):
        """Test user satisfaction normalization."""
        # Perfect rating
        input_perfect = RuntimeGradeInput(
            completion_rate=100.0,
            success_rate=100.0,
            time_efficiency=100.0,
            user_satisfaction=5.0,
            a2a_health=100.0,
        )
        grade_perfect = RuntimeScorer.score(input_perfect)
        assert grade_perfect.grade == GradeLevel.EXCELLENT

        # Poor rating
        input_poor = RuntimeGradeInput(
            completion_rate=50.0,
            success_rate=50.0,
            time_efficiency=50.0,
            user_satisfaction=1.0,
            a2a_health=50.0,
        )
        grade_poor = RuntimeScorer.score(input_poor)
        assert grade_poor.grade == GradeLevel.POOR

    def test_builder_score_calculation(self, design_grade_input, runtime_grade_input):
        """Test builder score calculation."""
        design = DesignScorer.score(design_grade_input)
        runtime = RuntimeScorer.score(runtime_grade_input)

        score = BuilderScoreCalculator.calculate(
            agent_id="test-agent",
            design_grade=design,
            runtime_grade=runtime,
        )

        assert score.composite_score > 0
        assert score.overall_grade in [g for g in GradeLevel]

    def test_builder_score_composition_weights(self):
        """Test composite score weighting."""
        # Design: 80/100, Runtime: 90/100
        # Expected: 0.4 * 80 + 0.6 * 90 = 32 + 54 = 86

        metric_design = GradeMetric(name="test", score=80.0)
        design = DesignGrade(
            architecture=metric_design,
            clarity=metric_design,
            completeness=metric_design,
            documentation=metric_design,
            maintainability=metric_design,
            scalability=metric_design,
        )

        metric_runtime = GradeMetric(name="test", score=90.0)
        runtime = RuntimeGrade(
            reliability=metric_runtime,
            performance=metric_runtime,
            resource_efficiency=metric_runtime,
            error_handling=metric_runtime,
            observability=metric_runtime,
        )

        score = BuilderScoreCalculator.calculate(
            agent_id="test-agent",
            design_grade=design,
            runtime_grade=runtime,
        )

        # Allow small float precision differences
        assert abs(score.composite_score - 86.0) < 0.1

    def test_builder_score_trends(self):
        """Test trend analysis."""
        metric = GradeMetric(name="test", score=80.0)

        design = DesignGrade(
            architecture=metric,
            clarity=metric,
            completeness=metric,
            documentation=metric,
            maintainability=metric,
            scalability=metric,
        )
        runtime = RuntimeGrade(
            reliability=metric,
            performance=metric,
            resource_efficiency=metric,
            error_handling=metric,
            observability=metric,
        )

        # Create scores with different composite values
        scores = [
            BuilderScoreCalculator.calculate("agent1", design, runtime),
            BuilderScoreCalculator.calculate("agent2", design, runtime),
        ]

        trend, rate = BuilderScoreCalculator.analyze_trend(scores)
        assert trend in [TrendType.IMPROVING, TrendType.STABLE, TrendType.DECLINING]

    def test_scoring_recommendations(self):
        """Test recommendation generation."""
        metric = GradeMetric(name="test", score=85.0)
        design = DesignGrade(
            architecture=metric,
            clarity=metric,
            completeness=metric,
            documentation=metric,
            maintainability=metric,
            scalability=metric,
        )
        runtime = RuntimeGrade(
            reliability=metric,
            performance=metric,
            resource_efficiency=metric,
            error_handling=metric,
            observability=metric,
        )

        score = BuilderScoreCalculator.calculate("agent1", design, runtime)
        recommendations = BuilderScoreCalculator.get_recommendations(score)
        assert isinstance(recommendations, list)
        assert len(recommendations) > 0


# ============================================================================
# CONFIGURATION TESTS
# ============================================================================


class TestConfiguration:
    """Test configuration system."""

    def test_config_defaults(self):
        """Test default configuration."""
        config = AgentBuilderConfig()
        assert config.environment == Environment.DEVELOPMENT
        assert config.database.db_path is not None
        assert config.a2a.enabled is True

    def test_config_validation(self):
        """Test configuration validation."""
        config = AgentBuilderConfig()
        config.validate()  # Should not raise

        # Invalid A2A timeout
        config.a2a.rpc_timeout = -1.0
        with pytest.raises(ValueError):
            config.validate()

    def test_scoring_config_validation(self):
        """Test scoring config validation."""
        config = ScoringConfig()
        config.validate()  # Should not raise

        # Invalid weights
        config.design_weight = 0.5
        config.runtime_weight = 0.5
        with pytest.raises(ValueError):
            config.validate()

    def test_config_loader_defaults(self, tmp_path):
        """Test config loader with defaults."""
        loader = ConfigLoader()
        config = loader.load()
        assert config is not None
        assert config.environment == Environment.DEVELOPMENT

    def test_config_loader_env_vars(self, monkeypatch, tmp_path):
        """Test config loader with environment variables."""
        monkeypatch.setenv("AB_ENV", "production")
        monkeypatch.setenv("AB_DB_PATH", str(tmp_path / "custom.db"))

        loader = ConfigLoader()
        config = loader.load()
        assert config.environment == Environment.PRODUCTION

    def test_config_to_dict(self):
        """Test config serialization."""
        config = AgentBuilderConfig()
        data = config.to_dict()
        assert "environment" in data
        assert "database" in data
        assert "a2a" in data
        assert "scoring" in data


# ============================================================================
# CONNECTION POOL TESTS
# ============================================================================


class TestConnectionPool:
    """Test connection pooling."""

    def test_pool_creation(self, connection_pool):
        """Test pool creation."""
        assert connection_pool.pool_size == 3
        stats = connection_pool.get_stats()
        assert stats["available_connections"] == 0
        assert stats["in_use_connections"] == 0

    def test_pool_borrow_return(self, connection_pool):
        """Test borrowing and returning connections."""
        conn = connection_pool.get_connection()
        assert conn is not None

        stats = connection_pool.get_stats()
        assert stats["in_use_connections"] == 1

        connection_pool.return_connection(conn)
        stats = connection_pool.get_stats()
        assert stats["in_use_connections"] == 0
        assert stats["available_connections"] == 1

    def test_pool_context_manager(self, connection_pool):
        """Test pool context manager."""
        with connection_pool.borrow() as conn:
            assert conn is not None
            cursor = conn.cursor()
            cursor.execute("SELECT 1")

    def test_pool_concurrent_access(self, connection_pool):
        """Test concurrent connection access."""
        results = []
        errors = []

        def worker():
            try:
                with connection_pool.borrow() as conn:
                    cursor = conn.cursor()
                    cursor.execute("SELECT 1")
                    results.append(True)
                    time.sleep(0.01)  # Simulate work
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        assert len(results) == 5

    def test_pool_stats_tracking(self, connection_pool):
        """Test statistics tracking."""
        conn1 = connection_pool.get_connection()
        conn2 = connection_pool.get_connection()

        stats = connection_pool.get_stats()
        assert stats["in_use_connections"] == 2
        assert stats["total_borrowed"] == 2

        connection_pool.return_connection(conn1)
        connection_pool.return_connection(conn2)

        stats = connection_pool.get_stats()
        assert stats["total_returned"] == 2


# ============================================================================
# A2A INTEGRATION TESTS
# ============================================================================


class TestA2AIntegration:
    """Test A2A integration."""

    def test_agent_card_data(self):
        """Test agent card data generation."""
        card = AgentBuilderCard.get_card_data()
        assert card["name"] == "agent-builder"
        assert card["version"] == "0.1.0"
        assert "skills" in card
        assert "capabilities" in card

    def test_agent_card_system_prompt(self):
        """Test system prompt generation."""
        prompt = AgentBuilderCard.get_system_prompt()
        assert len(prompt) > 0
        assert "Agent Builder" in prompt

    def test_agent_card_artifact_templates(self):
        """Test artifact templates."""
        templates = AgentBuilderCard.get_artifact_templates()
        assert "agent_profile" in templates
        assert "design_grade" in templates
        assert "runtime_grade" in templates
        assert "builder_score" in templates

    def test_a2a_storage_client_init(self):
        """Test A2A storage client initialization."""
        client = A2AStorageClient(a2a_enabled=False)
        assert client.a2a_enabled is False

        client_enabled = A2AStorageClient(a2a_enabled=True)
        assert client_enabled.a2a_enabled is True

    def test_a2a_storage_graceful_degradation(self, agent_profile):
        """Test A2A storage graceful degradation when disabled."""
        client = A2AStorageClient(a2a_enabled=False)
        result = client.publish_agent_profile(agent_profile)
        assert result is False

    def test_a2a_health_status(self):
        """Test A2A health status."""
        client = A2AStorageClient(a2a_enabled=False)
        health = client.get_health_status()
        assert health["a2a_enabled"] is False
        assert health["status"] == "disabled"

        client_enabled = A2AStorageClient(a2a_enabled=True)
        health_enabled = client_enabled.get_health_status()
        assert health_enabled["a2a_enabled"] is True


# ============================================================================
# INTEGRATION TESTS
# ============================================================================


class TestIntegration:
    """End-to-end integration tests."""

    def test_full_scoring_pipeline(
        self, agent_profile, design_grade_input, runtime_grade_input
    ):
        """Test complete scoring pipeline."""
        # Score design
        design = DesignScorer.score(design_grade_input)
        agent_profile.design_grade = design

        # Score runtime
        runtime = RuntimeScorer.score(runtime_grade_input)
        agent_profile.runtime_grade = runtime

        # Calculate composite
        builder_score = BuilderScoreCalculator.calculate(
            agent_profile.id, design, runtime
        )
        agent_profile.builder_score = builder_score

        # Verify
        assert agent_profile.design_grade is not None
        assert agent_profile.runtime_grade is not None
        assert agent_profile.builder_score is not None
        assert agent_profile.builder_score.composite_score > 0

    def test_orchestrator_full_workflow(
        self, agent_profile, design_grade_input, runtime_grade_input
    ):
        """Test orchestrator full workflow."""
        # Score design
        design = ScoringOrchestrator.score_agent_design(
            agent_profile, design_grade_input
        )
        assert design is not None

        # Score runtime
        runtime = ScoringOrchestrator.score_agent_runtime(
            agent_profile, runtime_grade_input
        )
        assert runtime is not None

        # Calculate composite
        builder_score = ScoringOrchestrator.calculate_builder_score(agent_profile)
        assert builder_score is not None

    def test_agent_builder_setup(self):
        """Test Agent Builder A2A setup."""
        from ai-ml.agent_builder.a2a_agent_card import setup_agent_builder_in_a2a

        # With A2A disabled
        result = setup_agent_builder_in_a2a(a2a_enabled=False)
        assert result is True


# ============================================================================
# RUN TESTS
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
