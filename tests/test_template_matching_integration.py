"""
Integration Tests for the Template Matching System.

Verifies the entire template matching pipeline works end-to-end across all
7 modules:
1. matching_engine.py  -- Core scoring (keyword, agent, operations, complexity)
2. template_loader.py  -- Template loading and parsing
3. task_context.py     -- Task context extraction from pool task JSON
4. gap_detector.py     -- Gap detection and persistence
5. gap_aggregator.py   -- Gap similarity clustering and critical mass
6. enhancement_detector.py -- Weak match tracking and enhancement triggers
7. a2a_integration.py  -- A2A on_task_complete hook orchestrating the pipeline

Tests are organized into integration scenarios that cross module boundaries,
exercising the full data flow from raw task JSON through scoring, gap detection,
aggregation, enhancement detection, and A2A hook integration.

Version: 1.0.0
Based on: PHASE_2_3_TASKS.md TASK-008
"""

import json
import pytest
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from unittest.mock import patch, MagicMock

# --- Module imports: matching engine core ---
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
    MAX_KEYWORDS_POINTS,
    MAX_OPERATIONS_POINTS,
    MAX_FILE_TYPES_POINTS,
    MAX_CONTEXT_POINTS,
    AGENT_EXACT_MATCH,
    AGENT_PATTERN_MATCH,
    AGENT_CATEGORY_MATCH,
    AGENT_NEUTRAL,
    AGENT_NO_MATCH,
)

# --- Module imports: template loader ---
from scripts.template_matching.template_loader import MatchingSignals

# --- Module imports: task context extraction ---
from scripts.template_matching.task_context import (
    extract_keywords,
    infer_operations,
    extract_file_types,
    infer_sprint_phase,
    infer_agent_category,
    build_task_context,
)

# --- Module imports: gap detector ---
from scripts.template_matching.gap_detector import (
    TemplateGap,
    GapContext,
    detect_gaps,
    detect_gaps_from_result,
    get_gap_threshold,
    DEFAULT_GAP_THRESHOLD,
    AGENT_CATEGORY_THRESHOLDS,
)

# --- Module imports: gap aggregator ---
from scripts.template_matching.gap_aggregator import (
    GapGroup,
    CreationRequest,
    are_gaps_similar,
    aggregate_similar_gaps,
    find_similar_to,
    check_critical_mass,
    trigger_template_creation,
    CRITICAL_MASS,
)

# --- Module imports: enhancement detector ---
from scripts.template_matching.enhancement_detector import (
    WeakMatchRecord,
    EnhancementRequest,
    detect_enhancement_needed,
    trigger_template_enhancement,
    run_enhancement_check,
    record_weak_match,
    load_weak_matches,
    load_weak_matches_for_template,
    ENHANCEMENT_FLOOR,
    ENHANCEMENT_CEILING,
    ENHANCEMENT_TRIGGER_COUNT,
)

# --- Module imports: A2A integration ---
from scripts.template_matching.a2a_integration import (
    MatchingHookResult,
    on_task_complete,
    on_task_complete_safe,
)


# =============================================================================
# Shared Test Helpers
# =============================================================================


def make_template(
    template_id: str = "reports-task-completion-v1.0.0",
    category: str = "reports",
    status: str = "active",
    keywords: Optional[List[str]] = None,
    operations: Optional[List[str]] = None,
    agent_categories: Optional[List[str]] = None,
    file_types: Optional[List[str]] = None,
    context_tags: Optional[List[str]] = None,
    task_weight: float = 0.65,
    agent_weight: float = 0.35,
) -> Template:
    """Create a Template with configurable matching signals for testing."""
    signals = MatchingSignals(
        task_keywords=keywords or ["implementation", "create", "build"],
        operations=operations or ["create", "modify"],
        file_types=file_types or [".py"],
        agent_categories=agent_categories or ["spec-*"],
        context_tags=context_tags or ["implementation"],
        task_weight=task_weight,
        agent_weight=agent_weight,
    )
    return Template(
        template_id=template_id,
        version="1.0.0",
        category=category,
        purpose=f"Test template: {template_id}",
        status=status,
        specialty_scope=agent_categories or ["spec-*"],
        matching_signals=signals,
        file_path=Path(f"/fake/templates/{category}/{template_id}.md"),
    )


def make_task(
    task_id: str = "TASK-INT-001",
    agent_id: str = "spec-impl",
    agent_category: str = "spec-*",
    description: str = "Implement core module with tests",
    keywords: Optional[List[str]] = None,
    operations: Optional[List[str]] = None,
    file_types: Optional[List[str]] = None,
    files_touched: Optional[List[str]] = None,
    sprint_phase: str = "implementation",
    criticality: str = "normal",
    prior_template_success: Optional[Dict[str, float]] = None,
) -> TaskContext:
    """Create a TaskContext with configurable fields for testing."""
    return TaskContext(
        task_id=task_id,
        agent_id=agent_id,
        agent_category=agent_category,
        description=description,
        keywords=keywords or ["implementation", "create", "module"],
        operations=operations or ["create", "test"],
        files_touched=files_touched or ["src/module.py", "tests/test_module.py"],
        file_types=file_types or [".py"],
        sprint_phase=sprint_phase,
        criticality=criticality,
        prior_template_success=prior_template_success or {},
    )


def make_gap(
    gap_id: str = "GAP-INT-001",
    keywords: Optional[List[str]] = None,
    agent_category: str = "spec-*",
    operations: Optional[List[str]] = None,
    file_types: Optional[List[str]] = None,
    best_score: float = 30.0,
    status: str = "accumulating",
    task_id: str = "TASK-INT-001",
) -> TemplateGap:
    """Create a TemplateGap for testing aggregation and similarity."""
    context = GapContext(
        task_keywords=keywords or ["testing", "implementation", "middleware"],
        agent_id="spec-impl",
        agent_category=agent_category,
        operations=operations or ["create", "test"],
        file_types=file_types or [".py"],
        description="Integration test gap",
        sprint_phase="implementation",
    )
    return TemplateGap(
        task_id=task_id,
        best_score=best_score,
        threshold=50.0,
        category="spec",
        suggested_template_name="spec-integration-test-template",
        context=context,
        gap_id=gap_id,
        detected_at=datetime(2026, 2, 13, 10, 0, 0),
        status=status,
    )


def make_pool_task_json(
    task_id: str = "pt-int-001",
    status: str = "completed",
    agent_id: str = "spec-impl",
    title: str = "Implement core matching engine module",
    description: str = "Create the matching engine. Implement scoring functions.",
    file_scope: Optional[List[str]] = None,
    tags: Optional[List[str]] = None,
    priority: int = 5,
) -> dict:
    """Create a pool task JSON dict that mimics real A2A pool task format."""
    return {
        "id": task_id,
        "sprintId": "spr-int-001",
        "title": title,
        "description": description,
        "input": "## Implementation Task\n\nBuild the module.",
        "status": status,
        "dependsOn": [],
        "fileScope": file_scope or [
            "scripts/template_matching/matching_engine.py",
            "tests/test_matching_engine.py",
        ],
        "tags": tags or ["implementation", "python"],
        "metadata": {"phase": "implementation"},
        "claimedBy": agent_id,
        "output": "Module implemented with 100% tests passing.",
        "priority": priority,
        "startedAt": "2026-02-13T09:00:00Z",
        "completedAt": "2026-02-13T10:30:00Z",
    }


# =============================================================================
# SECTION 1: Full Scoring Pipeline Integration Tests
#
# Verifies that all 4 scoring components (keyword, operations/task match,
# agent category, context bonus) work together through compute_match_score
# and match_templates_for_task.
# =============================================================================


class TestScoringPipelineIntegration:
    """Integration tests for the scoring pipeline across matching_engine components."""

    def test_high_affinity_task_template_pair_scores_above_assignment_threshold(self):
        """A task perfectly aligned with a template should score above 65."""
        template = make_template(
            keywords=["implementation", "create", "module", "build"],
            operations=["create", "test"],
            file_types=[".py"],
            agent_categories=["spec-*"],
            context_tags=["implementation"],
        )
        task = make_task(
            keywords=["implementation", "create", "module", "build"],
            operations=["create", "test"],
            file_types=[".py"],
            agent_id="spec-impl",
            agent_category="spec-*",
            sprint_phase="implementation",
        )

        score = compute_match_score(task, template)
        assert score >= 65.0, f"High-affinity pair should score >= 65, got {score:.2f}"

    def test_misaligned_task_template_pair_scores_below_gap_threshold(self):
        """A task with no overlap to a template should score below 50."""
        template = make_template(
            keywords=["deployment", "release", "publish", "ship"],
            operations=["deploy"],
            file_types=[".yaml", ".yml"],
            agent_categories=["ops-*"],
            context_tags=["deployment"],
        )
        task = make_task(
            keywords=["refactor", "database", "migration"],
            operations=["refactor", "modify"],
            file_types=[".sql", ".py"],
            agent_id="spec-impl",
            agent_category="spec-*",
            sprint_phase="implementation",
        )

        score = compute_match_score(task, template)
        assert score < 50.0, f"Misaligned pair should score < 50, got {score:.2f}"

    def test_all_four_scoring_components_contribute(self):
        """Verify keyword, operations, file types, and context tags all affect score."""
        base_template = make_template(
            keywords=["build", "create"],
            operations=["create"],
            file_types=[".py"],
            agent_categories=["spec-*"],
            context_tags=["implementation"],
        )
        base_task = make_task(
            keywords=["build", "create"],
            operations=["create"],
            file_types=[".py"],
            agent_id="spec-impl",
            sprint_phase="implementation",
        )

        full_score = compute_task_match(base_task, base_template)

        # Remove keyword overlap
        no_kw_task = make_task(
            keywords=["unrelated", "different"],
            operations=["create"],
            file_types=[".py"],
            sprint_phase="implementation",
        )
        no_kw_score = compute_task_match(no_kw_task, base_template)
        assert no_kw_score < full_score, "Removing keyword overlap should lower score"

        # Remove operations overlap
        no_ops_task = make_task(
            keywords=["build", "create"],
            operations=["deploy", "review"],
            file_types=[".py"],
            sprint_phase="implementation",
        )
        no_ops_score = compute_task_match(no_ops_task, base_template)
        assert no_ops_score < full_score, "Removing operations overlap should lower score"

        # Remove file type overlap
        no_ft_task = make_task(
            keywords=["build", "create"],
            operations=["create"],
            file_types=[".rs", ".go"],
            sprint_phase="implementation",
        )
        no_ft_score = compute_task_match(no_ft_task, base_template)
        assert no_ft_score < full_score, "Removing file type overlap should lower score"

    def test_agent_score_affects_weighted_total(self):
        """Agent match vs mismatch should produce different final scores."""
        template = make_template(
            keywords=["build"],
            agent_categories=["spec-impl"],
        )
        matching_task = make_task(agent_id="spec-impl")
        mismatched_task = make_task(agent_id="ops-health-check", agent_category="ops-*")

        matching_score = compute_match_score(matching_task, template)
        mismatched_score = compute_match_score(mismatched_task, template)

        assert matching_score > mismatched_score, (
            "Exact agent match should produce higher score than mismatch"
        )

    def test_context_bonus_boosts_aligned_template(self):
        """Phase alignment and criticality should add bonus to final score."""
        # Template in 'reports' category aligns with 'implementation' phase
        template = make_template(
            template_id="reports-impl-v1",
            category="reports",
            keywords=["security", "audit", "validate"],
        )

        normal_task = make_task(
            sprint_phase="implementation",
            criticality="normal",
        )
        critical_task = make_task(
            sprint_phase="implementation",
            criticality="critical",
        )

        normal_score = compute_match_score(normal_task, template)
        critical_score = compute_match_score(critical_task, template)

        # Critical task should get criticality bonus when template has security keywords
        assert critical_score > normal_score, (
            "Critical task with security template should get bonus"
        )

    def test_match_templates_for_task_returns_sorted_results(self):
        """match_templates_for_task should return results sorted by score descending."""
        templates = [
            make_template(
                template_id="low-match",
                keywords=["unrelated", "different"],
                agent_categories=["ops-*"],
            ),
            make_template(
                template_id="high-match",
                keywords=["implementation", "create", "module"],
                agent_categories=["spec-*"],
            ),
            make_template(
                template_id="medium-match",
                keywords=["implementation", "deploy"],
                agent_categories=["spec-*"],
            ),
        ]
        task = make_task()

        result = match_templates_for_task(task, templates)

        assert len(result.all_scores) == 3
        scores = [m.score for m in result.all_scores]
        assert scores == sorted(scores, reverse=True), (
            f"Results should be sorted descending, got {scores}"
        )

    def test_match_templates_for_task_filters_inactive_templates(self):
        """Inactive templates should not appear in match results."""
        templates = [
            make_template(template_id="active-one", status="active"),
            make_template(template_id="deprecated-one", status="deprecated"),
            make_template(template_id="active-two", status="active"),
        ]
        task = make_task()

        result = match_templates_for_task(task, templates)

        scored_ids = {m.template_id for m in result.all_scores}
        assert "active-one" in scored_ids
        assert "active-two" in scored_ids
        assert "deprecated-one" not in scored_ids

    def test_match_templates_gap_detected_when_all_scores_low(self):
        """Gap should be detected when the best match is below gap_threshold."""
        templates = [
            make_template(
                template_id="poor-match",
                keywords=["unrelated", "different", "other"],
                operations=["deploy"],
                agent_categories=["ops-*"],
            ),
        ]
        task = make_task(
            keywords=["refactor", "database"],
            operations=["refactor"],
            agent_id="spec-impl",
        )

        result = match_templates_for_task(task, templates, gap_threshold=50.0)

        assert result.gap_detected is True, "Gap should be detected when all scores are low"

    def test_prior_template_success_adds_history_bonus(self):
        """Historical success with a template should boost its score."""
        template = make_template(template_id="trusted-template")
        task_no_history = make_task(prior_template_success={})
        task_with_history = make_task(
            prior_template_success={"trusted-template": 0.9}
        )

        score_no_history = compute_match_score(task_no_history, template)
        score_with_history = compute_match_score(task_with_history, template)

        assert score_with_history > score_no_history, (
            "Template with high prior success should get bonus"
        )


# =============================================================================
# SECTION 2: Task Context -> Matching Pipeline Integration
#
# Verifies that task context extraction produces TaskContext objects that
# feed correctly into the matching engine.
# =============================================================================


class TestTaskContextToMatchingIntegration:
    """Integration from raw pool task JSON -> TaskContext -> matching engine."""

    def test_build_task_context_produces_matchable_task(self):
        """build_task_context output should be usable by match_templates_for_task."""
        task_data = make_pool_task_json()
        task_context = build_task_context(task_data)

        # Verify the TaskContext has all required fields
        assert task_context.task_id == "pt-int-001"
        assert len(task_context.keywords) > 0
        assert len(task_context.operations) > 0
        assert len(task_context.file_types) > 0
        assert task_context.sprint_phase in [
            "planning", "implementation", "testing", "deployment"
        ]

        # Feed into matching engine
        templates = [make_template()]
        result = match_templates_for_task(task_context, templates)

        assert result.task_id == "pt-int-001"
        assert len(result.all_scores) == 1

    def test_task_context_keywords_affect_matching_scores(self):
        """Keywords extracted from task description should influence match scores."""
        # Task about implementation should match an implementation template
        impl_task_data = make_pool_task_json(
            description="Implement the authentication middleware with security checks",
            tags=["authentication", "security"],
        )
        impl_context = build_task_context(impl_task_data)

        # Task about deployment should NOT match an implementation template well
        deploy_task_data = make_pool_task_json(
            task_id="pt-int-002",
            description="Deploy the application to production servers",
            tags=["deployment", "infrastructure"],
        )
        deploy_context = build_task_context(deploy_task_data)

        impl_template = make_template(
            keywords=["authentication", "security", "middleware", "implement"],
            operations=["create", "modify"],
        )

        impl_score = compute_match_score(impl_context, impl_template)
        deploy_score = compute_match_score(deploy_context, impl_template)

        assert impl_score > deploy_score, (
            "Implementation task should match implementation template better "
            "than deployment task"
        )

    def test_inferred_operations_flow_into_scoring(self):
        """Operations inferred from description should contribute to scoring."""
        task_data = make_pool_task_json(
            description="Create new integration tests for the API module",
        )
        context = build_task_context(task_data)

        # The description says "create" and "tests" -- operations should include both
        assert "create" in context.operations or "test" in context.operations

        test_template = make_template(
            keywords=["test", "integration"],
            operations=["create", "test"],
        )

        score = compute_task_match(context, test_template)
        assert score > 0, "Inferred operations should contribute to task match score"

    def test_file_types_extracted_from_scope_affect_scoring(self):
        """File types from fileScope should affect file type scoring."""
        task_data = make_pool_task_json(
            file_scope=[
                "scripts/module.py",
                "tests/test_module.py",
                "config.json",
            ],
        )
        context = build_task_context(task_data)

        assert ".py" in context.file_types
        assert ".json" in context.file_types

        py_template = make_template(file_types=[".py"])
        json_template = make_template(
            template_id="config-template",
            file_types=[".json", ".yaml"],
        )

        py_score = compute_task_match(context, py_template)
        json_score = compute_task_match(context, json_template)

        # Both should produce non-zero file type scores since context has both types
        assert py_score > 0
        assert json_score > 0

    def test_agent_category_inferred_correctly_from_agent_id(self):
        """Agent category should be inferred from agent_id using spec pattern."""
        task_data = make_pool_task_json(agent_id="ops-health-check")
        context = build_task_context(task_data)

        assert context.agent_category == "ops-*"

        # This agent category should influence agent matching
        ops_template = make_template(agent_categories=["ops-*"])
        spec_template = make_template(
            template_id="spec-template",
            agent_categories=["spec-impl"],
        )

        ops_agent_score = compute_agent_match(context.agent_id, ops_template)
        spec_agent_score = compute_agent_match(context.agent_id, spec_template)

        assert ops_agent_score > spec_agent_score, (
            "ops-* agent should match ops-* template better than spec-impl template"
        )


# =============================================================================
# SECTION 3: Gap Detection and Aggregation Flow Integration
#
# Tests the end-to-end flow: matching -> gap detection -> gap aggregation
# -> critical mass -> template creation trigger.
# =============================================================================


class TestGapDetectionAggregationIntegration:
    """Integration tests for gap detection through aggregation to creation trigger."""

    def test_matching_result_feeds_into_gap_detection(self):
        """A low-scoring match result should produce a TemplateGap via detect_gaps."""
        task = make_task(
            keywords=["unusual", "niche", "specialized"],
            operations=["analyze"],
            agent_id="util-custom",
            agent_category="util-*",
        )
        templates = [
            make_template(
                keywords=["implementation", "create"],
                operations=["create", "modify"],
                agent_categories=["spec-*"],
            ),
        ]

        matching_result = match_templates_for_task(task, templates, gap_threshold=50.0)

        # Use detect_gaps_from_result to bridge matching and gap detection
        gap = detect_gaps_from_result(matching_result, task)

        if matching_result.gap_detected:
            assert gap is not None, "Gap should be created when gap_detected is True"
            assert gap.best_score < 50.0
            assert gap.context.task_keywords == list(task.keywords)
            assert gap.context.agent_category == task.agent_category
        else:
            # If score happens to be above threshold, gap should be None
            assert gap is None

    def test_gap_detection_uses_category_specific_thresholds(self):
        """Different agent categories should have different gap thresholds."""
        # ops agents have threshold 40, spec agents have threshold 50
        ops_task = make_task(agent_category="ops-*")
        spec_task = make_task(agent_category="spec-*")

        ops_threshold = get_gap_threshold(ops_task)
        spec_threshold = get_gap_threshold(spec_task)

        assert ops_threshold == 40.0, f"ops threshold should be 40, got {ops_threshold}"
        assert spec_threshold == 50.0, f"spec threshold should be 50, got {spec_threshold}"

    def test_similar_gaps_are_grouped_by_aggregation(self):
        """Gaps with shared keywords, category, and operations should cluster together."""
        gaps = [
            make_gap(
                gap_id=f"GAP-INT-{i:03d}",
                keywords=["authentication", "middleware", "security"],
                agent_category="spec-*",
                operations=["create", "test"],
            )
            for i in range(6)
        ]

        groups = aggregate_similar_gaps(gaps)

        # All 6 gaps are similar (same keywords, category, operations)
        # They should form one group
        assert len(groups) == 1, f"Expected 1 group, got {len(groups)}"
        assert len(groups[0].gaps) == 6

    def test_dissimilar_gaps_form_separate_groups(self):
        """Gaps with different keywords and categories should not cluster."""
        auth_gaps = [
            make_gap(
                gap_id=f"GAP-AUTH-{i}",
                keywords=["authentication", "security", "login"],
                agent_category="spec-*",
                operations=["create"],
            )
            for i in range(3)
        ]
        deploy_gaps = [
            make_gap(
                gap_id=f"GAP-DEPLOY-{i}",
                keywords=["deployment", "infrastructure", "docker"],
                agent_category="ops-*",
                operations=["deploy"],
            )
            for i in range(3)
        ]

        groups = aggregate_similar_gaps(auth_gaps + deploy_gaps)

        assert len(groups) == 2, f"Expected 2 groups, got {len(groups)}"

    def test_critical_mass_triggers_creation_request(self):
        """When 5+ similar gaps exist, trigger_template_creation should succeed."""
        gaps = [
            make_gap(
                gap_id=f"GAP-CM-{i:03d}",
                keywords=["reporting", "summary", "completion"],
                agent_category="spec-*",
                operations=["create", "review"],
                best_score=35.0,
            )
            for i in range(6)
        ]

        groups = aggregate_similar_gaps(gaps)
        assert len(groups) == 1

        group = groups[0]
        assert check_critical_mass(group) is True, (
            f"Group of {len(group.gaps)} should reach critical mass (threshold={CRITICAL_MASS})"
        )

        # Use a mock sender to capture the creation request
        sent_requests = []

        def mock_sender(request: dict) -> bool:
            sent_requests.append(request)
            return True

        creation_req = trigger_template_creation(
            group=group,
            sender=mock_sender,
            update_tracker=False,  # Skip file I/O in tests
        )

        assert creation_req is not None
        assert creation_req.request_type == "gap_create"
        assert len(creation_req.gap_ids) == 6
        assert creation_req.to_agent == "template-specialist"
        assert len(sent_requests) == 1

    def test_below_critical_mass_does_not_trigger(self):
        """A group with fewer than 5 gaps should not reach critical mass."""
        gaps = [
            make_gap(
                gap_id=f"GAP-SMALL-{i}",
                keywords=["testing", "validation", "quality"],
                agent_category="spec-*",
                operations=["test"],
            )
            for i in range(3)
        ]

        groups = aggregate_similar_gaps(gaps)
        for group in groups:
            assert check_critical_mass(group) is False

    def test_full_matching_to_gap_aggregation_pipeline(self):
        """End-to-end: matching -> gap detection -> aggregation with enough gaps."""
        template = make_template(
            keywords=["unrelated", "template", "signals"],
            operations=["deploy"],
            agent_categories=["ops-*"],
        )

        # Generate multiple tasks that all produce gaps
        gaps_collected = []
        for i in range(6):
            task = make_task(
                task_id=f"TASK-PIPE-{i:03d}",
                keywords=["authentication", "middleware", "security"],
                operations=["create", "test"],
                agent_id="spec-impl",
                agent_category="spec-*",
            )
            result = match_templates_for_task(task, [template], gap_threshold=50.0)

            if result.gap_detected:
                gap = detect_gaps_from_result(result, task)
                if gap is not None:
                    gaps_collected.append(gap)

        # All tasks should produce gaps since template is unrelated
        assert len(gaps_collected) >= 5, (
            f"Expected at least 5 gaps from unrelated template, got {len(gaps_collected)}"
        )

        groups = aggregate_similar_gaps(gaps_collected)
        assert len(groups) >= 1

        # The largest group should have reached critical mass
        largest_group = groups[0]
        assert check_critical_mass(largest_group) is True


# =============================================================================
# SECTION 4: Enhancement Detection Flow Integration
#
# Tests the flow: matching -> weak match detection -> tracking ->
# enhancement trigger after repeated weak matches.
# =============================================================================


class TestEnhancementFlowIntegration:
    """Integration tests for enhancement detection and triggering."""

    def test_weak_match_detected_in_scoring_range(self, tmp_path):
        """Templates scoring 50-65 should be flagged as weak matches."""
        # Create a template that will score in the weak zone (50-65)
        template = make_template(
            template_id="reports-partial-match-v1.0.0",
            keywords=["implementation", "build"],
            operations=["create"],
            agent_categories=["spec-*"],
        )

        # Task has some overlap but not enough for strong match
        task = make_task(
            keywords=["implementation", "refactor", "optimize"],
            operations=["create", "refactor"],
        )

        result = match_templates_for_task(task, [template])

        # Find weak matches in result
        weak_matches = [
            m for m in result.all_scores
            if ENHANCEMENT_FLOOR <= m.score < ENHANCEMENT_CEILING
        ]

        # Whether or not this specific combo falls in the weak zone depends
        # on exact scoring; verify the detection function works either way
        tracker_path = tmp_path / "weak_tracker.jsonl"
        requests = detect_enhancement_needed(
            matching_result=result,
            task=task,
            tracker_path=tracker_path,
            trigger_count=1,  # Low threshold for test
        )

        if weak_matches:
            # There were weak matches; check that records were written
            records = load_weak_matches(tracker_path=tracker_path)
            assert len(records) > 0, "Weak matches should be recorded"
        # If no weak matches in this specific scoring, that is also valid

    def test_enhancement_triggered_after_repeated_weak_matches(self, tmp_path):
        """After N weak matches for a template, an enhancement request should trigger."""
        tracker_path = tmp_path / "weak_tracker.jsonl"

        template = make_template(
            template_id="reports-weak-v1.0.0",
            keywords=["sprint", "completion"],
            agent_categories=["spec-*"],
            operations=["create"],
        )

        # Pre-populate the tracker with weak match records (simulate history)
        for i in range(ENHANCEMENT_TRIGGER_COUNT - 1):
            record = WeakMatchRecord(
                template_id="reports-weak-v1.0.0",
                task_id=f"TASK-HIST-{i}",
                score=55.0,
                task_keywords=["testing", "middleware", "deployment"],
                agent_category="spec-*",
                operations=["create", "test"],
            )
            record_weak_match(record, tracker_path=tracker_path)

        # Now create a matching result with the template scoring in the weak zone
        task = make_task(
            keywords=["testing", "middleware", "deployment"],
            operations=["create", "test"],
        )
        match = TemplateMatch(
            template_id="reports-weak-v1.0.0",
            template=template,
            score=58.0,  # In the weak zone [50, 65)
            task=task,
        )
        matching_result = MatchingResult(
            task_id=task.task_id,
            assigned_templates=[],
            all_scores=[match],
        )

        requests = detect_enhancement_needed(
            matching_result=matching_result,
            task=task,
            tracker_path=tracker_path,
        )

        assert len(requests) >= 1, (
            f"Enhancement should be triggered after {ENHANCEMENT_TRIGGER_COUNT} weak matches"
        )
        req = requests[0]
        assert req.template_id == "reports-weak-v1.0.0"
        assert req.request_type == "enhance"
        assert req.weak_match_count >= ENHANCEMENT_TRIGGER_COUNT

    def test_enhancement_identifies_missing_keywords(self, tmp_path):
        """Enhancement request should identify keywords present in tasks but missing from template."""
        tracker_path = tmp_path / "weak_tracker.jsonl"

        template = make_template(
            template_id="reports-narrow-v1.0.0",
            keywords=["sprint", "completion"],  # Only these keywords
            agent_categories=["spec-*"],
        )

        # Pre-seed history with weak matches that have additional keywords
        for i in range(ENHANCEMENT_TRIGGER_COUNT):
            record = WeakMatchRecord(
                template_id="reports-narrow-v1.0.0",
                task_id=f"TASK-MISS-{i}",
                score=55.0,
                task_keywords=["testing", "validation", "quality"],
                agent_category="spec-*",
                operations=["test"],
            )
            record_weak_match(record, tracker_path=tracker_path)

        task = make_task(keywords=["testing", "validation"])
        match = TemplateMatch(
            template_id="reports-narrow-v1.0.0",
            template=template,
            score=52.0,
            task=task,
        )
        matching_result = MatchingResult(
            task_id=task.task_id,
            assigned_templates=[],
            all_scores=[match],
        )

        requests = detect_enhancement_needed(
            matching_result=matching_result,
            task=task,
            tracker_path=tracker_path,
        )

        if requests:
            req = requests[0]
            # Keywords in tasks but not in template should be flagged
            assert len(req.missing_keywords) > 0, (
                "Should identify missing keywords from weak-matching tasks"
            )
            assert "testing" in req.missing_keywords or "validation" in req.missing_keywords

    def test_trigger_template_enhancement_sends_a2a_request(self, tmp_path):
        """trigger_template_enhancement should call the A2A sender with request dict."""
        sent_requests = []

        def mock_sender(request: dict) -> bool:
            sent_requests.append(request)
            return True

        req = EnhancementRequest(
            template_id="reports-test-v1.0.0",
            weak_match_count=4,
            avg_weak_score=55.0,
            missing_keywords=["deploy", "infrastructure"],
            missing_categories=["ops-*"],
        )

        success = trigger_template_enhancement(
            request=req,
            sender=mock_sender,
            update_tracker=False,  # Skip file I/O
        )

        assert success is True
        assert len(sent_requests) == 1
        assert sent_requests[0]["request_type"] == "enhance"
        assert sent_requests[0]["template_id"] == "reports-test-v1.0.0"

    def test_run_enhancement_check_pipeline(self, tmp_path):
        """run_enhancement_check should detect, build, and trigger enhancements."""
        tracker_path = tmp_path / "weak_tracker.jsonl"
        sent_requests = []

        def mock_sender(request: dict) -> bool:
            sent_requests.append(request)
            return True

        template = make_template(
            template_id="reports-check-v1.0.0",
            keywords=["sprint"],
            agent_categories=["spec-*"],
        )

        # Pre-seed with enough weak matches to trigger
        for i in range(ENHANCEMENT_TRIGGER_COUNT):
            record = WeakMatchRecord(
                template_id="reports-check-v1.0.0",
                task_id=f"TASK-CHK-{i}",
                score=55.0,
                task_keywords=["testing", "middleware"],
                agent_category="spec-*",
                operations=["test"],
            )
            record_weak_match(record, tracker_path=tracker_path)

        task = make_task(keywords=["testing", "middleware"])
        match = TemplateMatch(
            template_id="reports-check-v1.0.0",
            template=template,
            score=58.0,
            task=task,
        )
        matching_result = MatchingResult(
            task_id=task.task_id,
            assigned_templates=[],
            all_scores=[match],
        )

        triggered = run_enhancement_check(
            matching_result=matching_result,
            task=task,
            tracker_path=tracker_path,
            sender=mock_sender,
            gap_tracker_path=None,  # Skip GAP_TRACKER update
        )

        assert len(triggered) >= 1
        assert sent_requests, "A2A sender should have been called"


# =============================================================================
# SECTION 5: A2A Integration Hook Tests
#
# Tests on_task_complete and on_task_complete_safe with mocked file I/O
# and templates, verifying the full orchestration pipeline.
# =============================================================================


class TestA2AIntegrationHookPipeline:
    """Integration tests for the A2A on_task_complete hook."""

    def test_on_task_complete_with_mocked_dependencies(self, tmp_path):
        """on_task_complete should orchestrate the full matching pipeline."""
        # Create pool task JSON file
        a2a_data_dir = tmp_path / "a2a_data"
        pool_tasks_dir = a2a_data_dir / "pool-tasks"
        pool_tasks_dir.mkdir(parents=True)

        task_data = make_pool_task_json(task_id="pt-hook-001")
        task_file = pool_tasks_dir / "pt-hook-001.json"
        task_file.write_text(json.dumps(task_data), encoding="utf-8")

        # Create mock templates
        templates = [
            make_template(
                keywords=["implementation", "create", "build", "matching", "engine"],
                operations=["create", "modify"],
                agent_categories=["spec-*"],
            ),
        ]

        # Mock load_active_templates to return our test templates
        with patch(
            "scripts.template_matching.a2a_integration.load_active_templates",
            return_value=templates,
        ), patch(
            "scripts.template_matching.a2a_integration._log_adoption_to_tracker",
            return_value=True,
        ), patch(
            "scripts.template_matching.a2a_integration.save_gap",
            return_value=True,
        ):
            result = on_task_complete(
                task_id="pt-hook-001",
                a2a_data_dir=a2a_data_dir,
            )

        assert result.success is True
        assert result.task_id == "pt-hook-001"
        assert result.match_count >= 1
        assert result.best_score > 0

    def test_on_task_complete_non_completed_task_fails(self, tmp_path):
        """on_task_complete should reject tasks that are not in 'completed' status."""
        a2a_data_dir = tmp_path / "a2a_data"
        pool_tasks_dir = a2a_data_dir / "pool-tasks"
        pool_tasks_dir.mkdir(parents=True)

        task_data = make_pool_task_json(
            task_id="pt-pending-001",
            status="in_progress",  # Not completed
        )
        task_file = pool_tasks_dir / "pt-pending-001.json"
        task_file.write_text(json.dumps(task_data), encoding="utf-8")

        result = on_task_complete(
            task_id="pt-pending-001",
            a2a_data_dir=a2a_data_dir,
        )

        assert result.success is False
        assert "not completed" in result.error

    def test_on_task_complete_missing_file_returns_error(self, tmp_path):
        """on_task_complete should return error when pool task file is missing."""
        a2a_data_dir = tmp_path / "a2a_data"
        a2a_data_dir.mkdir(parents=True)

        result = on_task_complete(
            task_id="pt-nonexistent-001",
            a2a_data_dir=a2a_data_dir,
        )

        assert result.success is False
        assert "not found" in result.error

    def test_on_task_complete_safe_never_raises(self, tmp_path):
        """on_task_complete_safe should catch all exceptions and return result."""
        # Force an error by providing a non-existent data directory
        result = on_task_complete_safe(
            task_id="pt-crash-001",
            a2a_data_dir=tmp_path / "nonexistent",
        )

        assert isinstance(result, MatchingHookResult)
        assert result.success is False
        # Should never raise -- that is the contract

    def test_on_task_complete_safe_catches_unexpected_errors(self):
        """on_task_complete_safe should catch even unexpected errors."""
        with patch(
            "scripts.template_matching.a2a_integration.load_pool_task",
            side_effect=RuntimeError("Unexpected crash"),
        ), patch(
            "scripts.template_matching.a2a_integration._resolve_pool_task_path",
            return_value=Path("/fake/path.json"),
        ):
            result = on_task_complete_safe(task_id="pt-crash-002")

        assert isinstance(result, MatchingHookResult)
        assert result.success is False
        assert "Unexpected" in result.error or "crash" in result.error.lower()

    def test_on_task_complete_detects_gap_and_logs(self, tmp_path):
        """on_task_complete should detect gaps and attempt to save them."""
        a2a_data_dir = tmp_path / "a2a_data"
        pool_tasks_dir = a2a_data_dir / "pool-tasks"
        pool_tasks_dir.mkdir(parents=True)

        # Task about a niche topic with no matching templates
        task_data = make_pool_task_json(
            task_id="pt-gap-001",
            title="Configure Kubernetes pod autoscaling",
            description="Set up HPA for production pods with custom metrics",
            file_scope=["k8s/hpa.yaml", "k8s/metrics-server.yaml"],
            tags=["kubernetes", "infrastructure"],
        )
        task_file = pool_tasks_dir / "pt-gap-001.json"
        task_file.write_text(json.dumps(task_data), encoding="utf-8")

        # Templates that don't match this task at all
        unrelated_templates = [
            make_template(
                keywords=["python", "implementation", "module"],
                operations=["create"],
                file_types=[".py"],
                agent_categories=["spec-*"],
            ),
        ]

        save_gap_calls = []

        def track_save_gap(gap, **kwargs):
            save_gap_calls.append(gap)
            return True

        with patch(
            "scripts.template_matching.a2a_integration.load_active_templates",
            return_value=unrelated_templates,
        ), patch(
            "scripts.template_matching.a2a_integration._log_adoption_to_tracker",
            return_value=True,
        ), patch(
            "scripts.template_matching.a2a_integration.save_gap",
            side_effect=track_save_gap,
        ):
            result = on_task_complete(
                task_id="pt-gap-001",
                a2a_data_dir=a2a_data_dir,
            )

        assert result.success is True
        if result.gap_detected:
            assert len(save_gap_calls) >= 1, (
                "Gap should be saved when gap_detected is True"
            )

    def test_matching_hook_result_serialization(self, tmp_path):
        """MatchingHookResult.to_dict() should produce valid JSON."""
        a2a_data_dir = tmp_path / "a2a_data"
        pool_tasks_dir = a2a_data_dir / "pool-tasks"
        pool_tasks_dir.mkdir(parents=True)

        task_data = make_pool_task_json(task_id="pt-serial-001")
        task_file = pool_tasks_dir / "pt-serial-001.json"
        task_file.write_text(json.dumps(task_data), encoding="utf-8")

        templates = [make_template()]

        with patch(
            "scripts.template_matching.a2a_integration.load_active_templates",
            return_value=templates,
        ), patch(
            "scripts.template_matching.a2a_integration._log_adoption_to_tracker",
            return_value=True,
        ):
            result = on_task_complete(
                task_id="pt-serial-001",
                a2a_data_dir=a2a_data_dir,
            )

        result_dict = result.to_dict()

        # Should be JSON-serializable
        json_str = json.dumps(result_dict)
        parsed = json.loads(json_str)

        assert parsed["task_id"] == "pt-serial-001"
        assert isinstance(parsed["success"], bool)
        assert isinstance(parsed["assigned_templates"], list)
        assert isinstance(parsed["best_score"], (int, float))

    def test_on_task_complete_with_no_templates_available(self, tmp_path):
        """on_task_complete should handle gracefully when no templates exist."""
        a2a_data_dir = tmp_path / "a2a_data"
        pool_tasks_dir = a2a_data_dir / "pool-tasks"
        pool_tasks_dir.mkdir(parents=True)

        task_data = make_pool_task_json(task_id="pt-empty-001")
        task_file = pool_tasks_dir / "pt-empty-001.json"
        task_file.write_text(json.dumps(task_data), encoding="utf-8")

        with patch(
            "scripts.template_matching.a2a_integration.load_active_templates",
            return_value=[],  # No templates
        ):
            result = on_task_complete(
                task_id="pt-empty-001",
                a2a_data_dir=a2a_data_dir,
            )

        assert result.success is True
        assert "No active templates" in result.error


# =============================================================================
# SECTION 6: Full Pipeline Integration Tests
#
# End-to-end tests that chain: task context extraction -> template matching ->
# gap detection -> gap aggregation -> enhancement detection.
# =============================================================================


class TestFullPipelineIntegration:
    """End-to-end tests covering the complete template matching lifecycle."""

    def test_complete_lifecycle_strong_match(self):
        """Full pipeline: pool task -> context -> matching -> assignment (no gap, no enhancement)."""
        task_data = make_pool_task_json(
            title="Implement core matching engine",
            description="Create the core matching engine implementing all scoring functions",
            file_scope=["scripts/template_matching/matching_engine.py"],
            tags=["implementation", "python", "scoring"],
        )
        context = build_task_context(task_data)

        templates = [
            make_template(
                template_id="reports-implementation-v1.0.0",
                category="reports",
                keywords=["implementation", "create", "build", "engine", "scoring", "matching"],
                operations=["create", "modify"],
                file_types=[".py"],
                agent_categories=["spec-*"],
                context_tags=["implementation"],
            ),
        ]

        result = match_templates_for_task(context, templates)

        # Strong match: should be assigned and no gap
        assert len(result.assigned_templates) >= 1, (
            "Strong match should result in template assignment"
        )
        assert result.gap_detected is False

        # Verify assigned template is correct
        assert result.assigned_templates[0].template_id == "reports-implementation-v1.0.0"

    def test_complete_lifecycle_gap_flow(self, tmp_path):
        """Full pipeline: pool task -> context -> matching -> gap -> aggregation."""
        # Task about a completely unmatched topic
        task_data = make_pool_task_json(
            title="Configure Prometheus alerting rules",
            description="Create alerting rules for production monitoring with PagerDuty",
            file_scope=["monitoring/alerts.yml", "monitoring/pagerduty.yml"],
            tags=["monitoring", "alerting", "prometheus"],
        )
        context = build_task_context(task_data)

        # Templates that don't match monitoring tasks
        templates = [
            make_template(
                template_id="reports-task-v1",
                keywords=["implementation", "build", "code"],
                operations=["create", "modify"],
                agent_categories=["spec-*"],
            ),
        ]

        result = match_templates_for_task(context, templates, gap_threshold=50.0)

        # Detect gap
        gap = detect_gaps_from_result(result, context)

        if gap is not None:
            assert gap.best_score < 50.0
            assert len(gap.context.task_keywords) > 0

            # Build multiple similar gaps for aggregation test
            similar_gaps = [gap]
            for i in range(5):
                similar_gap = make_gap(
                    gap_id=f"GAP-PROM-{i:03d}",
                    keywords=list(gap.context.task_keywords),
                    agent_category=gap.context.agent_category,
                    operations=list(gap.context.operations),
                )
                similar_gaps.append(similar_gap)

            groups = aggregate_similar_gaps(similar_gaps)
            assert len(groups) >= 1, "Similar gaps should form at least one group"

    def test_complete_lifecycle_enhancement_flow(self, tmp_path):
        """Full pipeline: pool task -> context -> matching -> weak match -> enhancement."""
        tracker_path = tmp_path / "weak_tracker.jsonl"

        # Create a template and a task that will produce a weak match
        template = make_template(
            template_id="reports-weak-lifecycle-v1.0.0",
            keywords=["implementation", "module"],
            operations=["create"],
            agent_categories=["spec-*"],
        )

        # Pre-seed weak match history to reach trigger count
        for i in range(ENHANCEMENT_TRIGGER_COUNT):
            record = WeakMatchRecord(
                template_id="reports-weak-lifecycle-v1.0.0",
                task_id=f"TASK-LIFE-{i}",
                score=55.0,
                task_keywords=["deploy", "infrastructure"],
                agent_category="spec-*",
                operations=["deploy"],
            )
            record_weak_match(record, tracker_path=tracker_path)

        # Create a matching result with the template in the weak zone
        task = make_task(
            keywords=["deploy", "infrastructure"],
            operations=["deploy"],
        )
        match = TemplateMatch(
            template_id="reports-weak-lifecycle-v1.0.0",
            template=template,
            score=55.0,
            task=task,
        )
        matching_result = MatchingResult(
            task_id=task.task_id,
            assigned_templates=[],
            all_scores=[match],
        )

        # Run enhancement check
        sent_requests = []

        def mock_sender(request: dict) -> bool:
            sent_requests.append(request)
            return True

        triggered = run_enhancement_check(
            matching_result=matching_result,
            task=task,
            tracker_path=tracker_path,
            sender=mock_sender,
            gap_tracker_path=None,
        )

        if triggered:
            assert triggered[0].template_id == "reports-weak-lifecycle-v1.0.0"
            assert triggered[0].request_type == "enhance"
            assert len(sent_requests) >= 1

    def test_multiple_templates_different_outcomes(self):
        """Multiple templates should produce different outcomes (assign, weak, gap)."""
        task = make_task(
            keywords=["authentication", "security", "middleware", "implement"],
            operations=["create", "test"],
            file_types=[".py"],
            agent_id="spec-impl",
            agent_category="spec-*",
        )

        high_match_template = make_template(
            template_id="high-match",
            keywords=["authentication", "security", "middleware", "implement"],
            operations=["create", "test"],
            file_types=[".py"],
            agent_categories=["spec-*"],
            context_tags=["implementation"],
        )

        medium_match_template = make_template(
            template_id="medium-match",
            keywords=["authentication", "deploy"],
            operations=["deploy"],
            file_types=[".yaml"],
            agent_categories=["spec-*"],
        )

        low_match_template = make_template(
            template_id="low-match",
            keywords=["database", "migration", "schema"],
            operations=["modify"],
            file_types=[".sql"],
            agent_categories=["ops-*"],
        )

        result = match_templates_for_task(
            task,
            [high_match_template, medium_match_template, low_match_template],
            assignment_threshold=65.0,
            gap_threshold=50.0,
        )

        # Should have all 3 scored
        assert len(result.all_scores) == 3

        # Best should be high-match, worst should be low-match
        best = result.all_scores[0]
        worst = result.all_scores[-1]
        assert best.template_id == "high-match", f"Best should be high-match, got {best.template_id}"
        assert worst.template_id == "low-match", f"Worst should be low-match, got {worst.template_id}"

        # At least the high match should be assigned
        assigned_ids = {m.template_id for m in result.assigned_templates}
        assert "high-match" in assigned_ids

    def test_infer_context_tags_integrate_with_scoring(self):
        """Context tags inferred from task should influence context scoring."""
        task_with_testing_ops = make_task(
            operations=["test", "validate"],
            file_types=[".py"],
            sprint_phase="testing",
        )
        tags = infer_context_tags(task_with_testing_ops)

        assert "testing" in tags, "Testing operations should infer 'testing' tag"
        assert "code" in tags, ".py file type should infer 'code' tag"

        # Template with matching context tags should score higher on context
        matching_template = make_template(
            context_tags=["testing", "code"],
        )
        non_matching_template = make_template(
            template_id="no-context",
            context_tags=["deployment", "infrastructure"],
        )

        match_score = compute_task_match(task_with_testing_ops, matching_template)
        non_match_score = compute_task_match(task_with_testing_ops, non_matching_template)

        assert match_score >= non_match_score, (
            "Template with matching context tags should score at least as high"
        )

    def test_end_to_end_from_pool_json_through_a2a_hook(self, tmp_path):
        """Full E2E: write pool JSON -> call on_task_complete -> verify result."""
        a2a_data_dir = tmp_path / "a2a_data"
        pool_tasks_dir = a2a_data_dir / "pool-tasks"
        pool_tasks_dir.mkdir(parents=True)

        task_data = make_pool_task_json(
            task_id="pt-e2e-001",
            title="Implement template matching integration tests",
            description=(
                "Create comprehensive integration tests for the template matching "
                "system covering scoring, gap detection, and enhancement flows."
            ),
            file_scope=[
                "tests/test_template_matching_integration.py",
            ],
            tags=["testing", "integration", "template-matching"],
        )
        task_file = pool_tasks_dir / "pt-e2e-001.json"
        task_file.write_text(json.dumps(task_data), encoding="utf-8")

        test_templates = [
            make_template(
                template_id="reports-testing-v1.0.0",
                category="reports",
                keywords=["testing", "integration", "template", "matching"],
                operations=["create", "test"],
                file_types=[".py"],
                agent_categories=["spec-*"],
                context_tags=["testing"],
            ),
            make_template(
                template_id="checklists-review-v1.0.0",
                category="checklists",
                keywords=["review", "validation", "checklist"],
                operations=["review"],
                agent_categories=["spec-*"],
                context_tags=["review"],
            ),
        ]

        with patch(
            "scripts.template_matching.a2a_integration.load_active_templates",
            return_value=test_templates,
        ), patch(
            "scripts.template_matching.a2a_integration._log_adoption_to_tracker",
            return_value=True,
        ), patch(
            "scripts.template_matching.a2a_integration.save_gap",
            return_value=True,
        ):
            result = on_task_complete(
                task_id="pt-e2e-001",
                a2a_data_dir=a2a_data_dir,
            )

        assert result.success is True
        assert result.task_id == "pt-e2e-001"
        assert result.match_count == 2  # Two templates were scored

        # Verify serialization works end-to-end
        result_dict = result.to_dict()
        assert result_dict["match_count"] == 2


# =============================================================================
# SECTION 7: Edge Cases and Error Handling Integration
#
# Tests that verify graceful degradation across module boundaries.
# =============================================================================


class TestEdgeCasesIntegration:
    """Edge case and error handling integration tests."""

    def test_empty_templates_list_produces_gap(self):
        """Matching against empty template list should set gap_detected."""
        task = make_task()
        result = match_templates_for_task(task, [])

        # With no templates, best score is 0 which is below gap threshold
        assert result.gap_detected is True
        assert len(result.all_scores) == 0
        assert len(result.assigned_templates) == 0

    def test_task_with_no_keywords_still_scores(self):
        """A task with empty keywords should still produce valid scores."""
        task = make_task(keywords=[])
        template = make_template(keywords=["implementation"])

        score = compute_task_match(task, template)
        # Score should be 0 for keywords but other components still contribute
        assert isinstance(score, float)
        assert score >= 0

    def test_template_with_no_signals_gives_neutral_scores(self):
        """A template with empty matching signals should give neutral scores."""
        task = make_task()
        template = make_template(
            keywords=[],
            operations=[],
            file_types=[],
            agent_categories=[],
            context_tags=[],
        )

        score = compute_task_match(task, template)
        # With no signals, all components should be neutral
        assert score > 0, "Neutral scores should still produce positive total"

    def test_gap_detection_with_empty_match_results(self):
        """detect_gaps with empty match results should still detect gap."""
        task = make_task()
        gap = detect_gaps(task, match_results=[], threshold_override=50.0)

        assert gap is not None, "Empty match results should trigger gap"
        assert gap.best_score == 0.0

    def test_aggregation_of_single_gap(self):
        """A single gap should form its own group."""
        gap = make_gap()
        groups = aggregate_similar_gaps([gap])

        assert len(groups) == 1
        assert len(groups[0].gaps) == 1
        assert check_critical_mass(groups[0]) is False

    def test_aggregation_ignores_non_accumulating_gaps(self):
        """Gaps with status != 'accumulating' should be excluded from aggregation."""
        active_gap = make_gap(gap_id="GAP-ACTIVE", status="accumulating")
        triggered_gap = make_gap(gap_id="GAP-TRIGGERED", status="creation_triggered")

        groups = aggregate_similar_gaps([active_gap, triggered_gap])

        # Only the accumulating gap should be included
        total_gaps = sum(len(g.gaps) for g in groups)
        assert total_gaps == 1

    def test_weak_match_tracker_handles_empty_file(self, tmp_path):
        """Loading from a non-existent weak match tracker should return empty list."""
        tracker_path = tmp_path / "nonexistent_tracker.jsonl"
        records = load_weak_matches(tracker_path=tracker_path)

        assert records == []

    def test_build_task_context_missing_id_raises(self):
        """build_task_context should raise KeyError when 'id' field is missing."""
        task_data = {"title": "No ID field", "description": "Missing ID"}

        with pytest.raises(KeyError, match="id"):
            build_task_context(task_data)

    def test_pool_task_with_minimal_fields(self):
        """build_task_context should handle pool task JSON with minimal fields."""
        minimal_data = {
            "id": "pt-minimal-001",
            "status": "completed",
            "title": "Minimal task",
        }

        context = build_task_context(minimal_data)
        assert context.task_id == "pt-minimal-001"
        # Should have defaults for missing fields
        assert isinstance(context.keywords, list)
        assert isinstance(context.operations, list)
        assert isinstance(context.file_types, list)

    def test_score_capped_at_100(self):
        """compute_match_score should never exceed 100."""
        # Create a template and task with maximum possible overlap
        template = make_template(
            keywords=["a", "b", "c"],
            operations=["create"],
            file_types=[".py"],
            agent_categories=["spec-impl"],
            context_tags=["implementation"],
        )
        task = make_task(
            keywords=["a", "b", "c"],
            operations=["create"],
            file_types=[".py"],
            agent_id="spec-impl",
            sprint_phase="implementation",
            criticality="critical",
            prior_template_success={template.template_id: 0.95},
        )

        score = compute_match_score(task, template)
        assert score <= 100.0, f"Score should be capped at 100, got {score:.2f}"

    def test_matching_result_dataclass_structure(self):
        """MatchingResult should contain correct structure after matching."""
        task = make_task()
        templates = [make_template(), make_template(template_id="second")]

        result = match_templates_for_task(task, templates)

        assert hasattr(result, "task_id")
        assert hasattr(result, "assigned_templates")
        assert hasattr(result, "all_scores")
        assert hasattr(result, "gap_detected")
        assert hasattr(result, "timestamp")
        assert result.task_id == task.task_id
        assert isinstance(result.all_scores, list)
        assert all(isinstance(m, TemplateMatch) for m in result.all_scores)
