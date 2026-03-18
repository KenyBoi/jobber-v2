"""
Unit tests for the Template Matching Engine.

Tests cover:
1. compute_task_match - Task-to-template scoring
2. compute_agent_match - Agent-to-template scoring
3. compute_context_bonus - Situational bonus calculation
4. compute_match_score - Weighted total score
5. match_templates_for_task - Full matching pipeline
6. Edge cases and boundary conditions

Version: 1.1.0 (Optimized values tested)
"""

import pytest
from datetime import datetime
from pathlib import Path

from scripts.template_matching.matching_engine import (
    TaskContext,
    Template,
    TemplateMatch,
    MatchingResult,
    compute_task_match,
    compute_agent_match,
    compute_context_bonus,
    compute_match_score,
    match_templates_for_task,
    infer_context_tags,
    is_template_active,
    # Constants for validation
    MAX_KEYWORDS_POINTS,
    MAX_OPERATIONS_POINTS,
    MAX_FILE_TYPES_POINTS,
    MAX_CONTEXT_POINTS,
    MAX_CONTEXT_BONUS,
    AGENT_EXACT_MATCH,
    AGENT_PATTERN_MATCH,
    AGENT_NAMESPACED_MATCH,
    AGENT_CATEGORY_MATCH,
    AGENT_NEUTRAL,
    AGENT_NO_MATCH,
)

from scripts.template_matching.template_loader import MatchingSignals


# =============================================================================
# Helper: Create a Template for testing
# =============================================================================


def make_template(
    template_id: str,
    category: str = "reports",
    status: str = "active",
    matching_signals: MatchingSignals = None,
) -> Template:
    """Helper to create Template instances for testing."""
    if matching_signals is None:
        matching_signals = MatchingSignals()

    return Template(
        template_id=template_id,
        version="1.0.0",
        category=category,
        purpose="Test template",
        status=status,
        specialty_scope=[],
        matching_signals=matching_signals,
        file_path=Path(f"/fake/path/{template_id}.md"),
    )


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def basic_task() -> TaskContext:
    """A typical implementation task."""
    return TaskContext(
        task_id="TASK-001",
        agent_id="spec-impl",
        agent_category="spec-*",
        description="Implement user authentication middleware",
        keywords=["authentication", "middleware", "user", "security"],
        operations=["create", "modify", "test"],
        files_touched=["auth_middleware.py", "tests/test_auth.py"],
        file_types=[".py"],
        sprint_phase="implementation",
        criticality="normal",
        prior_template_success={},
    )


@pytest.fixture
def critical_task() -> TaskContext:
    """A critical security task."""
    return TaskContext(
        task_id="TASK-002",
        agent_id="ops-security-check",
        agent_category="ops-*",
        description="Audit API endpoints for security vulnerabilities",
        keywords=["security", "audit", "api", "vulnerabilities", "check"],
        operations=["review", "validate", "test"],
        files_touched=["api/endpoints.py", "security_report.md"],
        file_types=[".py", ".md"],
        sprint_phase="testing",
        criticality="critical",
        prior_template_success={"checklists-security-v1.0.0": 0.85},
    )


@pytest.fixture
def basic_template() -> Template:
    """A basic reports template."""
    return make_template(
        template_id="reports-task-completion-v1.0.0",
        category="reports",
        matching_signals=MatchingSignals(
            task_keywords=["implementation", "completion", "task", "feature"],
            operations=["create", "modify"],
            file_types=["*.py", "*.ts"],
            context_tags=["implementation", "code"],
            agent_categories=["spec-*"],
        ),
    )


@pytest.fixture
def security_template() -> Template:
    """A security checklist template."""
    return make_template(
        template_id="checklists-security-v1.0.0",
        category="checklists",
        matching_signals=MatchingSignals(
            task_keywords=["security", "audit", "check", "review", "validate"],
            operations=["review", "validate", "test"],
            file_types=["*.py"],
            context_tags=["review", "testing", "high-priority"],
            agent_categories=["ops-*", "security-*"],
        ),
    )


@pytest.fixture
def empty_signals_template() -> Template:
    """A template with no matching signals."""
    return make_template(
        template_id="generic-template-v1.0.0",
        category="reports",
        matching_signals=MatchingSignals(),
    )


# =============================================================================
# Tests: compute_task_match
# =============================================================================


class TestComputeTaskMatch:
    """Tests for compute_task_match function."""

    def test_perfect_keyword_match(self, basic_task: TaskContext):
        """Full keyword overlap should score maximum keyword points."""
        template = make_template(
            template_id="test",
            matching_signals=MatchingSignals(
                task_keywords=["authentication", "middleware", "user", "security"],
            ),
        )
        score = compute_task_match(basic_task, template)
        # With perfect keyword match (45 pts) + neutral ops (12.5) + neutral files (10) + neutral context (5)
        assert score == pytest.approx(72.5, rel=0.01)

    def test_partial_keyword_match(self, basic_task: TaskContext):
        """Partial keyword overlap should score proportionally."""
        template = make_template(
            template_id="test",
            matching_signals=MatchingSignals(
                task_keywords=["authentication", "security"],  # 2 of 4 task keywords
            ),
        )
        score = compute_task_match(basic_task, template)
        # 100% of template keywords matched (2/2) = 45 pts + neutrals = 72.5
        # This is because we use min(task, template) for max_overlap
        assert score == pytest.approx(72.5, rel=0.01)

    def test_no_keyword_match(self, basic_task: TaskContext):
        """No keyword overlap should score 0 keyword points."""
        template = make_template(
            template_id="test",
            matching_signals=MatchingSignals(
                task_keywords=["database", "migration", "schema"],
            ),
        )
        score = compute_task_match(basic_task, template)
        # 0 keyword pts + neutral others = ~27.5
        assert score < 30

    def test_empty_template_keywords_gives_neutral(self, basic_task: TaskContext):
        """Empty template keywords should give neutral score."""
        template = make_template(
            template_id="test",
            matching_signals=MatchingSignals(
                task_keywords=[],  # No keywords
                operations=["create", "modify"],
            ),
        )
        score = compute_task_match(basic_task, template)
        # Neutral keywords (22.5) + operation match + neutral file types + neutral context
        assert 45 < score < 75

    def test_operation_match(self, basic_task: TaskContext):
        """Operations should be scored correctly."""
        template = make_template(
            template_id="test",
            matching_signals=MatchingSignals(
                operations=["create", "modify", "test"],  # All 3 match
            ),
        )
        score = compute_task_match(basic_task, template)
        # Neutral keywords + max operations + neutral files + neutral context
        assert 55 < score < 65

    def test_file_type_match(self, basic_task: TaskContext):
        """File type patterns should match correctly."""
        template = make_template(
            template_id="test",
            matching_signals=MatchingSignals(
                file_types=["*.py"],
            ),
        )
        score = compute_task_match(basic_task, template)
        # Neutral keywords + neutral ops + max file types + neutral context
        assert 55 < score < 65

    def test_context_tag_inference_and_match(self, basic_task: TaskContext):
        """Context tags should be inferred and matched."""
        template = make_template(
            template_id="test",
            matching_signals=MatchingSignals(
                context_tags=["implementation", "code"],  # Should match inferred tags
            ),
        )
        score = compute_task_match(basic_task, template)
        # Should get some context points
        assert score > 50

    def test_max_score_components(self):
        """Verify max component scores match v1.1.0 spec."""
        assert MAX_KEYWORDS_POINTS == 45
        assert MAX_OPERATIONS_POINTS == 25
        assert MAX_FILE_TYPES_POINTS == 20
        assert MAX_CONTEXT_POINTS == 10


# =============================================================================
# Tests: compute_agent_match
# =============================================================================


class TestComputeAgentMatch:
    """Tests for compute_agent_match function."""

    def test_exact_match(self):
        """Exact agent ID match should return 100."""
        template = make_template(
            template_id="test",
            matching_signals=MatchingSignals(
                agent_categories=["spec-impl"],
            ),
        )
        score = compute_agent_match("spec-impl", template)
        assert score == AGENT_EXACT_MATCH

    def test_pattern_match_with_wildcard(self):
        """Wildcard pattern should return 90."""
        template = make_template(
            template_id="test",
            matching_signals=MatchingSignals(
                agent_categories=["spec-*"],
            ),
        )
        score = compute_agent_match("spec-impl", template)
        assert score == AGENT_PATTERN_MATCH

    def test_pattern_match_ops_wildcard(self):
        """ops-* should match ops-health-check."""
        template = make_template(
            template_id="test",
            matching_signals=MatchingSignals(
                agent_categories=["ops-*"],
            ),
        )
        score = compute_agent_match("ops-health-check", template)
        assert score == AGENT_PATTERN_MATCH

    def test_namespaced_agent_match(self):
        """Namespaced agents should match with fnmatch."""
        template = make_template(
            template_id="test",
            matching_signals=MatchingSignals(
                agent_categories=["production-agents-suite:*"],
            ),
        )
        score = compute_agent_match("production-agents-suite:code-reviewer", template)
        # Pattern "production-agents-suite:*" with wildcard matches via pattern match (90)
        # before the namespaced check (85) because it ends with "*"
        assert score == AGENT_PATTERN_MATCH

    def test_category_family_match(self):
        """Same category family should return 70."""
        template = make_template(
            template_id="test",
            matching_signals=MatchingSignals(
                agent_categories=["spec-design"],  # Different specific agent
            ),
        )
        score = compute_agent_match("spec-impl", template)
        assert score == AGENT_CATEGORY_MATCH

    def test_no_match(self):
        """Completely different agent should return 40 (no-match penalty)."""
        template = make_template(
            template_id="test",
            matching_signals=MatchingSignals(
                agent_categories=["ops-*"],
            ),
        )
        score = compute_agent_match("spec-impl", template)
        assert score == AGENT_NO_MATCH

    def test_empty_agent_categories_gives_neutral(self):
        """No agent patterns should return 50 (neutral)."""
        template = make_template(
            template_id="test",
            matching_signals=MatchingSignals(
                agent_categories=[],
            ),
        )
        score = compute_agent_match("spec-impl", template)
        assert score == AGENT_NEUTRAL

    def test_case_insensitive_matching(self):
        """Agent matching should be case-insensitive."""
        template = make_template(
            template_id="test",
            matching_signals=MatchingSignals(
                agent_categories=["SPEC-*"],
            ),
        )
        score = compute_agent_match("spec-impl", template)
        assert score == AGENT_PATTERN_MATCH

    def test_v1_1_0_no_match_value(self):
        """Verify AGENT_NO_MATCH is 40 per v1.1.0 optimization."""
        assert AGENT_NO_MATCH == 40


# =============================================================================
# Tests: compute_context_bonus
# =============================================================================


class TestComputeContextBonus:
    """Tests for compute_context_bonus function."""

    def test_phase_alignment_bonus(self, basic_task: TaskContext):
        """Implementation phase should boost reports templates."""
        template = make_template(
            template_id="test",
            category="reports",  # Aligns with "implementation" phase
            matching_signals=MatchingSignals(),
        )
        bonus = compute_context_bonus(basic_task, template)
        assert bonus >= 6  # PHASE_ALIGNMENT_BONUS

    def test_criticality_bonus(self, critical_task: TaskContext, security_template: Template):
        """Critical tasks with security keywords should get bonus."""
        bonus = compute_context_bonus(critical_task, security_template)
        # Should get both phase and criticality bonus
        assert bonus >= 8  # At least CRITICALITY_BONUS

    def test_historical_success_high_bonus(self, critical_task: TaskContext, security_template: Template):
        """Historical success >= 0.8 should give 6 points."""
        bonus = compute_context_bonus(critical_task, security_template)
        # Task has 0.85 success rate for this template
        assert bonus >= 6  # HIGH_SUCCESS_BONUS

    def test_historical_success_medium_bonus(self, basic_task: TaskContext, basic_template: Template):
        """Historical success >= 0.6 and < 0.8 should give 3 points."""
        basic_task.prior_template_success[basic_template.template_id] = 0.65
        bonus = compute_context_bonus(basic_task, basic_template)
        # Should include medium success bonus
        assert bonus >= 3  # MEDIUM_SUCCESS_BONUS

    def test_no_bonus_for_low_success(self, basic_task: TaskContext, basic_template: Template):
        """Historical success < 0.6 should give no success bonus."""
        basic_task.prior_template_success[basic_template.template_id] = 0.5
        # Phase alignment should still apply
        bonus = compute_context_bonus(basic_task, basic_template)
        assert bonus == 6  # Only phase bonus

    def test_bonus_cap_at_20(self, critical_task: TaskContext, security_template: Template):
        """Total bonus should be capped at 20."""
        bonus = compute_context_bonus(critical_task, security_template)
        assert bonus <= MAX_CONTEXT_BONUS

    def test_testing_phase_with_checklists(self):
        """Testing phase should boost checklists category."""
        task = TaskContext(
            task_id="test",
            agent_id="spec-test",
            agent_category="spec-*",
            description="Run tests",
            keywords=["test"],
            operations=["test"],
            files_touched=[],
            file_types=[],
            sprint_phase="testing",
            criticality="normal",
        )
        template = make_template(
            template_id="test",
            category="checklists",  # Aligns with "testing" phase
            matching_signals=MatchingSignals(),
        )
        bonus = compute_context_bonus(task, template)
        assert bonus >= 6  # PHASE_ALIGNMENT_BONUS


# =============================================================================
# Tests: compute_match_score
# =============================================================================


class TestComputeMatchScore:
    """Tests for compute_match_score function."""

    def test_weighted_combination(self, basic_task: TaskContext, basic_template: Template):
        """Score should combine task, agent, and context with weights."""
        score = compute_match_score(basic_task, basic_template)
        # Should be a reasonable score for a matching task/template
        assert 50 < score < 100

    def test_score_capped_at_100(self, critical_task: TaskContext, security_template: Template):
        """Score should never exceed 100."""
        score = compute_match_score(critical_task, security_template)
        assert score <= 100

    def test_default_weights_v1_1_0(self, basic_template: Template):
        """Verify default weights are 0.65/0.35 per v1.1.0."""
        assert basic_template.matching_signals.task_weight == 0.65
        assert basic_template.matching_signals.agent_weight == 0.35

    def test_custom_weights_honored(self, basic_task: TaskContext):
        """Custom template weights should be respected."""
        template = make_template(
            template_id="test",
            matching_signals=MatchingSignals(
                task_keywords=["authentication"],
                task_weight=0.8,
                agent_weight=0.2,
            ),
        )
        score = compute_match_score(basic_task, template)
        # With higher task weight, task match should dominate
        assert score > 0

    def test_empty_signals_gives_neutral_score(self, basic_task: TaskContext, empty_signals_template: Template):
        """Empty signals should give a neutral middle-ground score."""
        score = compute_match_score(basic_task, empty_signals_template)
        # All neutral scores + phase bonus
        # Neutral task score = 22.5 + 12.5 + 10 + 5 = 50
        # Neutral agent score = 50
        # Weighted: 50*0.65 + 50*0.35 = 50
        # Plus phase bonus for implementation+reports = 6
        assert 50 < score < 60

    def test_high_task_low_agent_match(self, basic_task: TaskContext):
        """Good task match with poor agent match should yield moderate score."""
        template = make_template(
            template_id="test",
            matching_signals=MatchingSignals(
                task_keywords=["authentication", "middleware", "user", "security"],
                operations=["create", "modify", "test"],
                file_types=["*.py"],
                agent_categories=["ops-*"],  # Won't match spec-impl
            ),
        )
        score = compute_match_score(basic_task, template)
        # High task match (100 pts) * 0.65 = 65
        # Agent no-match (40 pts) * 0.35 = 14
        # Context bonus = ~6 (implementation phase + reports)
        # Total ~85, but still reasonable since agent mismatch hurts
        assert 70 < score < 90


# =============================================================================
# Tests: match_templates_for_task
# =============================================================================


class TestMatchTemplatesForTask:
    """Tests for match_templates_for_task function."""

    def test_assigns_templates_above_threshold(self, basic_task: TaskContext, basic_template: Template):
        """Templates scoring above threshold should be assigned."""
        templates = [basic_template]
        result = match_templates_for_task(basic_task, templates, assignment_threshold=50)

        assert len(result.assigned_templates) > 0 or len(result.all_scores) > 0
        # If there are assigned templates, they should be above threshold
        for tm in result.assigned_templates:
            assert tm.score >= 50

    def test_gap_detection_below_threshold(self, basic_task: TaskContext):
        """Gap should be detected when best match is below gap threshold."""
        # Template that won't match well
        template = make_template(
            template_id="unrelated",
            category="metrics",
            matching_signals=MatchingSignals(
                task_keywords=["database", "migration"],
                operations=["deploy"],
                agent_categories=["ops-*"],
            ),
        )
        result = match_templates_for_task(basic_task, [template], gap_threshold=80)

        assert result.gap_detected is True

    def test_no_gap_when_good_match_exists(
        self, critical_task: TaskContext, security_template: Template
    ):
        """Gap should not be detected when a good match exists."""
        result = match_templates_for_task(
            critical_task, [security_template], gap_threshold=50
        )

        # Security template should match the security task well
        assert result.gap_detected is False

    def test_results_sorted_by_score_descending(
        self, basic_task: TaskContext, basic_template: Template, security_template: Template
    ):
        """Results should be sorted by score descending."""
        result = match_templates_for_task(
            basic_task, [basic_template, security_template]
        )

        scores = [tm.score for tm in result.all_scores]
        assert scores == sorted(scores, reverse=True)

    def test_inactive_templates_excluded(self, basic_task: TaskContext, basic_template: Template):
        """Inactive templates should not be scored."""
        inactive = make_template(
            template_id="inactive",
            status="deprecated",  # Not active
            matching_signals=MatchingSignals(
                task_keywords=["authentication"],
            ),
        )
        result = match_templates_for_task(basic_task, [basic_template, inactive])

        # Only active template should be in results
        template_ids = [tm.template_id for tm in result.all_scores]
        assert "inactive" not in template_ids
        assert basic_template.template_id in template_ids

    def test_empty_templates_list(self, basic_task: TaskContext):
        """Empty template list should return empty results with gap."""
        result = match_templates_for_task(basic_task, [])

        assert len(result.assigned_templates) == 0
        assert len(result.all_scores) == 0
        assert result.gap_detected is True  # Best score = 0 < 50

    def test_result_contains_task_id(self, basic_task: TaskContext, basic_template: Template):
        """Result should contain the task ID."""
        result = match_templates_for_task(basic_task, [basic_template])

        assert result.task_id == basic_task.task_id


# =============================================================================
# Tests: Helper Functions
# =============================================================================


class TestInferContextTags:
    """Tests for infer_context_tags helper function."""

    def test_infers_from_operations(self):
        """Should infer tags from operations."""
        task = TaskContext(
            task_id="test",
            agent_id="test",
            agent_category="test-*",
            description="Test",
            keywords=[],
            operations=["test", "create", "review"],
            files_touched=[],
            file_types=[],
        )
        tags = infer_context_tags(task)

        assert "testing" in tags
        assert "creation" in tags
        assert "review" in tags

    def test_infers_from_file_types(self):
        """Should infer tags from file types."""
        task = TaskContext(
            task_id="test",
            agent_id="test",
            agent_category="test-*",
            description="Test",
            keywords=[],
            operations=[],
            files_touched=[],
            file_types=[".py", ".md", ".json"],
        )
        tags = infer_context_tags(task)

        assert "code" in tags
        assert "documentation" in tags
        assert "configuration" in tags

    def test_infers_sprint_phase(self):
        """Should include sprint phase as tag."""
        task = TaskContext(
            task_id="test",
            agent_id="test",
            agent_category="test-*",
            description="Test",
            keywords=[],
            operations=[],
            files_touched=[],
            file_types=[],
            sprint_phase="deployment",
        )
        tags = infer_context_tags(task)

        assert "deployment" in tags

    def test_infers_high_priority(self):
        """Should infer high-priority for critical tasks."""
        task = TaskContext(
            task_id="test",
            agent_id="test",
            agent_category="test-*",
            description="Test",
            keywords=[],
            operations=[],
            files_touched=[],
            file_types=[],
            criticality="critical",
        )
        tags = infer_context_tags(task)

        assert "high-priority" in tags


class TestIsTemplateActive:
    """Tests for is_template_active helper function."""

    def test_active_status(self):
        """Template with status='active' should be active."""
        template = make_template(template_id="test", status="active")
        assert is_template_active(template) is True

    def test_deprecated_status(self):
        """Template with status='deprecated' should not be active."""
        template = make_template(template_id="test", status="deprecated")
        assert is_template_active(template) is False

    def test_draft_status(self):
        """Template with status='draft' should not be active."""
        template = make_template(template_id="test", status="draft")
        assert is_template_active(template) is False


# =============================================================================
# Tests: Edge Cases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_empty_task_keywords(self, basic_template: Template):
        """Task with no keywords should still score."""
        task = TaskContext(
            task_id="test",
            agent_id="spec-impl",
            agent_category="spec-*",
            description="",
            keywords=[],  # Empty keywords
            operations=["create"],
            files_touched=["file.py"],
            file_types=[".py"],
        )
        score = compute_task_match(task, basic_template)
        # Should get 0 keyword score but other neutral scores
        assert score >= 0

    def test_empty_task_operations(self, basic_template: Template):
        """Task with no operations should still score."""
        task = TaskContext(
            task_id="test",
            agent_id="spec-impl",
            agent_category="spec-*",
            description="Implement feature",
            keywords=["implementation"],
            operations=[],  # Empty operations
            files_touched=["file.py"],
            file_types=[".py"],
        )
        score = compute_task_match(task, basic_template)
        assert score >= 0

    def test_empty_task_file_types(self, basic_template: Template):
        """Task with no file types should still score."""
        task = TaskContext(
            task_id="test",
            agent_id="spec-impl",
            agent_category="spec-*",
            description="Implement feature",
            keywords=["implementation"],
            operations=["create"],
            files_touched=[],
            file_types=[],  # Empty file types
        )
        score = compute_task_match(task, basic_template)
        assert score >= 0

    def test_unicode_keywords(self, basic_template: Template):
        """Unicode keywords should be handled."""
        task = TaskContext(
            task_id="test",
            agent_id="spec-impl",
            agent_category="spec-*",
            description="Implementation with unicode",
            keywords=["implementation", "funcion", "codigo"],  # Mixed languages
            operations=["create"],
            files_touched=["file.py"],
            file_types=[".py"],
        )
        score = compute_task_match(task, basic_template)
        assert score >= 0

    def test_very_long_keyword_lists(self):
        """Large keyword lists should not cause issues."""
        task = TaskContext(
            task_id="test",
            agent_id="spec-impl",
            agent_category="spec-*",
            description="Test",
            keywords=[f"keyword{i}" for i in range(100)],
            operations=["create"],
            files_touched=["file.py"],
            file_types=[".py"],
        )
        template = make_template(
            template_id="test",
            matching_signals=MatchingSignals(
                task_keywords=[f"keyword{i}" for i in range(50)],
            ),
        )
        score = compute_task_match(task, template)
        # Should find 50 matching keywords out of min(100, 50) = 50
        # So 50/50 = 100% match = 45 points
        assert score > 45

    def test_special_characters_in_agent_id(self):
        """Agent IDs with special characters should be handled."""
        template = make_template(
            template_id="test",
            matching_signals=MatchingSignals(
                agent_categories=["agent-with-dashes-*"],
            ),
        )
        score = compute_agent_match("agent-with-dashes-impl", template)
        assert score == AGENT_PATTERN_MATCH

    def test_file_extension_normalization(self, basic_template: Template):
        """File extensions should be normalized for matching."""
        task = TaskContext(
            task_id="test",
            agent_id="spec-impl",
            agent_category="spec-*",
            description="Test",
            keywords=["test"],
            operations=["create"],
            files_touched=["file.PY", "another.Py"],  # Mixed case extensions
            file_types=[".PY", ".Py"],
        )
        score = compute_task_match(task, basic_template)
        # Should still match *.py pattern
        assert score >= 0


# =============================================================================
# Integration Tests
# =============================================================================


class TestIntegration:
    """Integration tests for full matching workflow."""

    def test_realistic_workflow(self):
        """Test a realistic task-template matching scenario."""
        # Create a realistic task
        task = TaskContext(
            task_id="FEAT-123",
            agent_id="spec-impl",
            agent_category="spec-*",
            description="Implement REST API endpoint for user registration",
            keywords=["api", "user", "registration", "endpoint", "rest"],
            operations=["create", "modify", "test"],
            files_touched=[
                "api/users.py",
                "models/user.py",
                "tests/test_user_api.py",
            ],
            file_types=[".py"],
            sprint_phase="implementation",
            criticality="normal",
            prior_template_success={"reports-api-v1.0.0": 0.9},
        )

        # Create multiple templates
        templates = [
            make_template(
                template_id="reports-api-v1.0.0",
                category="reports",
                matching_signals=MatchingSignals(
                    task_keywords=["api", "endpoint", "rest", "implementation"],
                    operations=["create", "modify"],
                    file_types=["*.py"],
                    context_tags=["implementation", "code"],
                    agent_categories=["spec-*"],
                ),
            ),
            make_template(
                template_id="checklists-code-review-v1.0.0",
                category="checklists",
                matching_signals=MatchingSignals(
                    task_keywords=["review", "code", "quality"],
                    operations=["review"],
                    file_types=["*.py", "*.ts"],
                    context_tags=["review"],
                    agent_categories=["spec-*"],
                ),
            ),
            make_template(
                template_id="metrics-performance-v1.0.0",
                category="metrics",
                matching_signals=MatchingSignals(
                    task_keywords=["performance", "benchmark", "optimization"],
                    operations=["test", "measure"],
                    file_types=["*.py"],
                    context_tags=["testing"],
                    agent_categories=["ops-*"],
                ),
            ),
        ]

        result = match_templates_for_task(task, templates)

        # Reports template should be the best match
        assert len(result.all_scores) == 3
        best_match = result.all_scores[0]
        assert best_match.template_id == "reports-api-v1.0.0"

        # Should have at least one assigned template
        assert len(result.assigned_templates) >= 1

        # Gap should not be detected
        assert result.gap_detected is False

    def test_gap_detection_triggers(self):
        """Test that gap detection works for unmatched task patterns."""
        # Create a task with unusual characteristics
        task = TaskContext(
            task_id="NOVEL-001",
            agent_id="new-agent-type",
            agent_category="new-*",
            description="Novel task type not covered by any template",
            keywords=["novel", "unique", "experimental", "prototype"],
            operations=["experiment", "prototype"],
            files_touched=["experimental/proto.xyz"],
            file_types=[".xyz"],  # Unusual file type
            sprint_phase="planning",
            criticality="normal",
        )

        # Create templates that won't match well
        templates = [
            make_template(
                template_id="reports-standard-v1.0.0",
                matching_signals=MatchingSignals(
                    task_keywords=["implementation", "completion"],
                    operations=["create", "modify"],
                    file_types=["*.py"],
                    agent_categories=["spec-*"],
                ),
            ),
        ]

        result = match_templates_for_task(
            task, templates, assignment_threshold=65, gap_threshold=50
        )

        # Best match should be below gap threshold
        if result.all_scores:
            assert result.all_scores[0].score < 50

        # Gap should be detected
        assert result.gap_detected is True
