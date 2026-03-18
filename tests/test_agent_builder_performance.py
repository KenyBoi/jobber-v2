#!/usr/bin/env python3
"""
Performance and Load Tests for Agent Builder Phase 2

Tests to measure:
- End-to-end build time (target: <5 seconds per agent)
- Memory usage during builds
- Registry performance (skill/tool lookups)
- Template generation speed
- Validation performance

Target: All builds complete in <5 seconds
"""

import pytest
import time
import sys
from unittest.mock import patch

from ai-ml.agent_builder import (
    build_agent_from_requirements,
    AgentType,
)
from ai-ml.agent_builder.requirement_analyzer import analyze_requirements
from ai-ml.agent_builder.skills_tools_mapper import map_requirements_to_skills_and_tools
from ai-ml.agent_builder.profile_designer import AgentProfileDesigner, ProfileInput
from ai-ml.agent_builder.profile_validator import ProfileValidator
from ai-ml.agent_builder.profile_template_engine import ProfileTemplateEngine
from ai-ml.agent_builder.registry_manager import RegistryManager


# ============================================================================
# PERFORMANCE TIMING TESTS
# ============================================================================


class TestPerformanceTiming:
    """Test performance and timing of agent builder components."""

    def test_requirement_analysis_performance(self):
        """Test requirement analysis completes in reasonable time."""
        description = (
            "Build a code review agent that analyzes Python files for quality, "
            "security issues, and best practices. Should validate inputs, "
            "provide detailed feedback, and maintain performance metrics."
        )

        start = time.time()
        analysis = analyze_requirements(description)
        elapsed = time.time() - start

        assert analysis is not None
        assert elapsed < 2.0, f"Requirement analysis took {elapsed:.2f}s, expected <2.0s"

    def test_skills_tools_mapping_performance(self):
        """Test skills/tools mapping performance."""
        description = "Create a code analyzer"
        analysis = analyze_requirements(description)

        start = time.time()
        recommendations = map_requirements_to_skills_and_tools(analysis, top_k=10)
        elapsed = time.time() - start

        assert len(recommendations) > 0
        assert elapsed < 1.0, f"Skills mapping took {elapsed:.2f}s, expected <1.0s"

    def test_profile_design_performance(self):
        """Test profile design completes quickly."""
        profile_input = ProfileInput(
            task_description="Performance test agent",
            agent_name="perf-test",
            suggested_skills=["test", "performance"],
            suggested_tools=["Read", "Write"],
        )

        designer = AgentProfileDesigner()
        start = time.time()
        profile = designer.design(profile_input)
        elapsed = time.time() - start

        assert profile is not None
        assert elapsed < 1.5, f"Profile design took {elapsed:.2f}s, expected <1.5s"

    def test_profile_validation_performance(self):
        """Test profile validation performance."""
        profile_input = ProfileInput(
            task_description="Validation test",
            agent_name="val-perf-test",
            suggested_skills=["test"],
            suggested_tools=["Read"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)
        validator = ProfileValidator()

        start = time.time()
        grade = validator.validate(profile)
        elapsed = time.time() - start

        assert grade is not None
        assert elapsed < 1.0, f"Validation took {elapsed:.2f}s, expected <1.0s"

    def test_template_generation_performance(self):
        """Test markdown template generation performance."""
        profile_input = ProfileInput(
            task_description="Template test",
            agent_name="template-perf",
            suggested_skills=["testing"],
            suggested_tools=["Read"],
        )

        designer = AgentProfileDesigner()
        profile = designer.design(profile_input)
        engine = ProfileTemplateEngine()

        start = time.time()
        markdown = engine.generate_markdown(profile)
        elapsed = time.time() - start

        assert markdown is not None
        assert elapsed < 1.0, f"Template generation took {elapsed:.2f}s, expected <1.0s"

    def test_end_to_end_build_performance(self):
        """Test full end-to-end build completes in acceptable time."""
        description = "Create a code quality analyzer"

        start = time.time()
        output = build_agent_from_requirements(
            description=description,
            agent_name="e2e-perf-test",
            agent_type=AgentType.ANALYSIS,
        )
        elapsed = time.time() - start

        assert output.success
        assert elapsed < 5.0, f"E2E build took {elapsed:.2f}s, expected <5.0s"

    def test_concurrent_analysis_performance(self):
        """Test multiple requirement analyses."""
        descriptions = [
            "Code reviewer",
            "Data processor",
            "Security scanner",
            "Performance profiler",
            "Test generator",
        ]

        start = time.time()
        analyses = []
        for desc in descriptions:
            analysis = analyze_requirements(desc)
            analyses.append(analysis)
        elapsed = time.time() - start

        assert len(analyses) == 5
        assert elapsed < 5.0, f"5 analyses took {elapsed:.2f}s, expected <5.0s"


# ============================================================================
# REGISTRY PERFORMANCE TESTS
# ============================================================================


class TestRegistryPerformance:
    """Test registry performance for skill and tool lookups."""

    def test_registry_initialization_performance(self):
        """Test registry initialization doesn't take too long."""
        start = time.time()
        registry = RegistryManager()
        elapsed = time.time() - start

        assert registry is not None
        assert elapsed < 2.0, f"Registry init took {elapsed:.2f}s, expected <2.0s"

    def test_skill_lookup_performance(self):
        """Test skill lookup performance."""
        registry = RegistryManager()

        start = time.time()
        for _ in range(100):
            skills = registry.skills_registry.list_all()
        elapsed = time.time() - start

        assert len(skills) > 0
        # 100 lookups should be fast
        assert elapsed < 1.0, f"100 skill lookups took {elapsed:.2f}s, expected <1.0s"

    def test_tool_lookup_performance(self):
        """Test tool lookup performance."""
        registry = RegistryManager()

        start = time.time()
        for _ in range(100):
            tools = registry.tools_registry.list_all()
        elapsed = time.time() - start

        assert len(tools) > 0
        # 100 lookups should be fast
        assert elapsed < 1.0, f"100 tool lookups took {elapsed:.2f}s, expected <1.0s"


# ============================================================================
# MEMORY USAGE TESTS
# ============================================================================


class TestMemoryUsage:
    """Test that memory usage stays reasonable."""

    def test_no_memory_leaks_in_multiple_builds(self):
        """Test multiple builds don't leak memory."""
        import gc

        gc.collect()
        initial_object_count = len(gc.get_objects())

        for i in range(5):
            output = build_agent_from_requirements(
                description=f"Test agent {i}",
                agent_name=f"memory-test-{i}",
            )
            assert output is not None

        gc.collect()
        final_object_count = len(gc.get_objects())

        # Allow for some growth, but not excessive
        growth = final_object_count - initial_object_count
        assert growth < 10000, f"Object count grew by {growth}, possible memory leak"

    def test_large_requirement_handling(self):
        """Test handling of large requirements doesn't crash."""
        # Generate a large requirement
        large_requirement = "Create an agent " * 500  # ~7KB

        try:
            output = build_agent_from_requirements(
                description=large_requirement,
                agent_name="large-req-test",
            )
            # Should complete without crashing
            assert output is not None
        except MemoryError:
            pytest.skip("System out of memory")


# ============================================================================
# THROUGHPUT TESTS
# ============================================================================


class TestThroughput:
    """Test throughput under load."""

    def test_sequential_builds_throughput(self):
        """Test throughput of sequential agent builds."""
        num_builds = 3
        descriptions = [
            "Code analyzer",
            "Data processor",
            "Security scanner",
        ]

        start = time.time()
        for i, desc in enumerate(descriptions):
            output = build_agent_from_requirements(
                description=desc,
                agent_name=f"throughput-test-{i}",
            )
            assert output.success

        elapsed = time.time() - start
        throughput = num_builds / elapsed

        assert throughput > 0.2, f"Throughput only {throughput:.2f} builds/sec, expected >0.2"

    def test_quick_profile_design_throughput(self):
        """Test throughput of profile design."""
        designer = AgentProfileDesigner()

        start = time.time()
        for i in range(10):
            profile_input = ProfileInput(
                task_description=f"Agent {i}",
                agent_name=f"design-throughput-{i}",
                suggested_skills=["test"],
                suggested_tools=["Read"],
            )
            profile = designer.design(profile_input)
            assert profile is not None

        elapsed = time.time() - start
        throughput = 10 / elapsed

        assert throughput > 5, f"Design throughput only {throughput:.2f}/sec, expected >5/sec"


# ============================================================================
# SCALABILITY TESTS
# ============================================================================


class TestScalability:
    """Test scalability with increasing input complexity."""

    def test_scalability_with_skill_count(self):
        """Test design scalability with many skills."""
        designer = AgentProfileDesigner()

        for skill_count in [10, 50, 100]:
            profile_input = ProfileInput(
                task_description="Scalability test",
                agent_name=f"scale-skills-{skill_count}",
                suggested_skills=[f"skill-{i}" for i in range(skill_count)],
                suggested_tools=["Read"],
            )

            start = time.time()
            profile = designer.design(profile_input)
            elapsed = time.time() - start

            assert profile is not None
            # Should handle 100 skills in reasonable time
            assert elapsed < 2.0, (
                f"Design with {skill_count} skills took {elapsed:.2f}s, "
                "expected <2.0s"
            )

    def test_scalability_with_requirement_size(self):
        """Test analysis scalability with requirement size."""
        for size_multiplier in [1, 2, 4]:
            base_req = (
                "Create an agent that analyzes code for quality, security, "
                "performance, and maintainability. "
            )
            requirement = base_req * size_multiplier

            start = time.time()
            analysis = analyze_requirements(requirement)
            elapsed = time.time() - start

            assert analysis is not None
            # Larger requirements should still analyze quickly
            assert elapsed < 3.0, (
                f"Analysis of {size_multiplier}x requirement took {elapsed:.2f}s, "
                "expected <3.0s"
            )


# ============================================================================
# BATCH OPERATION TESTS
# ============================================================================


class TestBatchOperations:
    """Test performance of batch operations."""

    @pytest.mark.slow
    def test_batch_analysis_10_agents(self):
        """Test analyzing requirements for 10 agents."""
        descriptions = [
            "Code quality analyzer",
            "Data pipeline orchestrator",
            "Security vulnerability scanner",
            "Documentation generator",
            "System monitoring agent",
            "Database optimizer",
            "Research assistant",
            "Test case generator",
            "Log analyzer",
            "Configuration validator",
        ]

        start = time.time()
        for desc in descriptions:
            analysis = analyze_requirements(desc)
            assert analysis is not None

        elapsed = time.time() - start
        avg_time = elapsed / len(descriptions)

        assert avg_time < 0.5, f"Average analysis time {avg_time:.2f}s, expected <0.5s"
        assert elapsed < 5.0, f"Batch analysis took {elapsed:.2f}s, expected <5.0s"

    @pytest.mark.slow
    def test_batch_design_5_agents(self):
        """Test designing 5 agent profiles."""
        designer = AgentProfileDesigner()

        inputs = [
            ProfileInput(
                task_description="Code analyzer",
                agent_name="batch-analyzer",
                suggested_skills=["code-review"],
                suggested_tools=["Read", "Grep"],
            ),
            ProfileInput(
                task_description="Data processor",
                agent_name="batch-processor",
                suggested_skills=["data-processing"],
                suggested_tools=["Read", "Write"],
            ),
            ProfileInput(
                task_description="Security scanner",
                agent_name="batch-security",
                suggested_skills=["security"],
                suggested_tools=["Grep"],
            ),
            ProfileInput(
                task_description="Monitor",
                agent_name="batch-monitor",
                suggested_skills=["monitoring"],
                suggested_tools=["Read"],
            ),
            ProfileInput(
                task_description="Researcher",
                agent_name="batch-researcher",
                suggested_skills=["research"],
                suggested_tools=["Read", "Write"],
            ),
        ]

        start = time.time()
        for profile_input in inputs:
            profile = designer.design(profile_input)
            assert profile is not None

        elapsed = time.time() - start
        avg_time = elapsed / len(inputs)

        assert avg_time < 1.0, f"Average design time {avg_time:.2f}s, expected <1.0s"
        assert elapsed < 5.0, f"Batch design took {elapsed:.2f}s, expected <5.0s"


# ============================================================================
# STRESS TESTS
# ============================================================================


class TestStress:
    """Stress tests for agent builder."""

    def test_stress_requirement_analysis(self):
        """Stress test requirement analysis."""
        # Generate random requirements
        requirements = [
            "Build agent for " + " ".join([f"task{i}" for i in range(10)])
            for _ in range(20)
        ]

        start = time.time()
        for req in requirements:
            analysis = analyze_requirements(req)
            assert analysis is not None

        elapsed = time.time() - start

        # 20 analyses should complete in <10 seconds
        assert elapsed < 10.0, f"20 analyses took {elapsed:.2f}s, expected <10.0s"

    def test_stress_validation(self):
        """Stress test profile validation."""
        validator = ProfileValidator()

        start = time.time()
        for i in range(20):
            profile_input = ProfileInput(
                task_description=f"Stress test {i}",
                agent_name=f"stress-val-{i}",
                suggested_skills=["test"],
                suggested_tools=["Read"],
            )
            designer = AgentProfileDesigner()
            profile = designer.design(profile_input)
            grade = validator.validate(profile)
            assert grade is not None

        elapsed = time.time() - start

        # 20 validations should complete in <20 seconds
        assert elapsed < 20.0, f"20 validations took {elapsed:.2f}s, expected <20.0s"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-m", "not slow"])
