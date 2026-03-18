"""
Unit tests for the Gap Aggregation Module.

Tests cover:
1. are_gaps_similar() — keyword, category, and operation overlap checks
2. aggregate_similar_gaps() — clustering logic
3. find_similar_to() — incremental similarity search
4. check_critical_mass() — threshold detection
5. trigger_template_creation() — A2A message sending and status updates
6. _build_gap_group() — metadata aggregation
7. _infer_category() — keyword-to-category mapping
8. _update_gap_statuses() — GAP_TRACKER.md status rewriting
9. run_aggregation_check() — full pipeline integration
10. Edge cases (empty inputs, single gaps, boundary conditions)

Version: 1.0.0
"""

import json
import pytest
from datetime import datetime
from pathlib import Path
from typing import Dict, List
from unittest.mock import patch, MagicMock

from scripts.template_matching.gap_detector import (
    TemplateGap,
    GapContext,
)
from scripts.template_matching.gap_aggregator import (
    GapGroup,
    CreationRequest,
    are_gaps_similar,
    aggregate_similar_gaps,
    find_similar_to,
    check_critical_mass,
    check_critical_mass_from_list,
    trigger_template_creation,
    run_aggregation_check,
    _build_gap_group,
    _infer_category,
    _update_gap_statuses,
    _default_file_sender,
    SIMILARITY_KEYWORDS_MIN,
    SIMILARITY_OPERATIONS_MIN,
    CRITICAL_MASS,
    CATEGORY_INFERENCE_MAP,
    A2A_OUTBOX_DIR,
)


# =============================================================================
# Helpers
# =============================================================================


def make_gap(
    gap_id: str = "GAP-TEST-001",
    keywords: List[str] = None,
    agent_category: str = "spec-*",
    operations: List[str] = None,
    file_types: List[str] = None,
    best_score: float = 30.0,
    status: str = "accumulating",
    task_id: str = "TASK-001",
) -> TemplateGap:
    """Helper to create TemplateGap instances for testing."""
    if keywords is None:
        keywords = ["testing", "implementation", "middleware"]
    if operations is None:
        operations = ["create", "test"]
    if file_types is None:
        file_types = [".py"]

    context = GapContext(
        task_keywords=keywords,
        agent_id="spec-impl",
        agent_category=agent_category,
        operations=operations,
        file_types=file_types,
        description="Test gap description",
        sprint_phase="implementation",
    )

    return TemplateGap(
        task_id=task_id,
        best_score=best_score,
        threshold=50.0,
        category="spec",
        suggested_template_name="spec-impl-test-template",
        context=context,
        gap_id=gap_id,
        detected_at=datetime(2026, 2, 13, 10, 0, 0),
        status=status,
    )


def make_tracker_content(gaps: List[TemplateGap] = None) -> str:
    """Build a minimal GAP_TRACKER.md content string for testing."""
    header = """# Template Gap Tracker

**Last Updated**: 2026-02-13T00:00:00Z
**Gap Threshold**: < 50

---

## Active Gaps

| Gap ID | Keywords | Agent Category | Operations | File Types | Best Match | Count | First Seen | Status |
|--------|----------|----------------|------------|------------|------------|-------|------------|--------|
"""
    if not gaps:
        header += "| *(no gaps yet)* | - | - | - | - | - | - | - | - |\n"
    else:
        for gap in gaps:
            kw = ", ".join(gap.context.task_keywords[:5])
            ops = ", ".join(gap.context.operations[:4])
            ft = ", ".join(gap.context.file_types[:4])
            date = gap.detected_at.strftime("%Y-%m-%d")
            header += (
                f"| {gap.gap_id} | {kw} | {gap.context.agent_category} "
                f"| {ops} | {ft} | {gap.best_score:.1f} | 1 "
                f"| {date} | {gap.status} |\n"
            )

    header += """
---

## Enhancement Candidates
"""
    return header


# =============================================================================
# Tests: are_gaps_similar()
# =============================================================================


class TestAreGapsSimilar:
    """Tests for the are_gaps_similar() function."""

    def test_identical_gaps_are_similar(self):
        """Two gaps with identical context should be similar."""
        gap1 = make_gap(gap_id="GAP-001")
        gap2 = make_gap(gap_id="GAP-002")
        assert are_gaps_similar(gap1, gap2) is True

    def test_sufficient_keyword_overlap(self):
        """Gaps sharing 2+ keywords should pass the keyword check."""
        gap1 = make_gap(
            gap_id="GAP-001",
            keywords=["testing", "implementation", "auth"],
        )
        gap2 = make_gap(
            gap_id="GAP-002",
            keywords=["testing", "implementation", "logging"],
        )
        assert are_gaps_similar(gap1, gap2) is True

    def test_insufficient_keyword_overlap(self):
        """Gaps sharing < 2 keywords should fail."""
        gap1 = make_gap(
            gap_id="GAP-001",
            keywords=["testing", "auth"],
        )
        gap2 = make_gap(
            gap_id="GAP-002",
            keywords=["testing", "logging"],
        )
        # Only 1 keyword overlap ("testing"), need 2
        assert are_gaps_similar(gap1, gap2) is False

    def test_no_keyword_overlap(self):
        """Gaps with no keyword overlap should not be similar."""
        gap1 = make_gap(
            gap_id="GAP-001",
            keywords=["auth", "middleware"],
        )
        gap2 = make_gap(
            gap_id="GAP-002",
            keywords=["logging", "metrics"],
        )
        assert are_gaps_similar(gap1, gap2) is False

    def test_different_agent_category_not_similar(self):
        """Gaps with different agent categories should not be similar."""
        gap1 = make_gap(gap_id="GAP-001", agent_category="spec-*")
        gap2 = make_gap(gap_id="GAP-002", agent_category="ops-*")
        assert are_gaps_similar(gap1, gap2) is False

    def test_same_agent_category_required(self):
        """Agent category must match exactly (case-insensitive)."""
        gap1 = make_gap(gap_id="GAP-001", agent_category="spec-*")
        gap2 = make_gap(gap_id="GAP-002", agent_category="Spec-*")
        assert are_gaps_similar(gap1, gap2) is True

    def test_insufficient_operation_overlap(self):
        """Gaps with no operation overlap should not be similar."""
        gap1 = make_gap(
            gap_id="GAP-001",
            operations=["create"],
        )
        gap2 = make_gap(
            gap_id="GAP-002",
            operations=["deploy"],
        )
        assert are_gaps_similar(gap1, gap2) is False

    def test_sufficient_operation_overlap(self):
        """Gaps sharing 1+ operations should pass the operation check."""
        gap1 = make_gap(
            gap_id="GAP-001",
            operations=["create", "test"],
        )
        gap2 = make_gap(
            gap_id="GAP-002",
            operations=["test", "deploy"],
        )
        assert are_gaps_similar(gap1, gap2) is True

    def test_keyword_comparison_case_insensitive(self):
        """Keyword comparison should be case-insensitive."""
        gap1 = make_gap(
            gap_id="GAP-001",
            keywords=["Testing", "Implementation"],
        )
        gap2 = make_gap(
            gap_id="GAP-002",
            keywords=["testing", "implementation"],
        )
        assert are_gaps_similar(gap1, gap2) is True

    def test_operation_comparison_case_insensitive(self):
        """Operation comparison should be case-insensitive."""
        gap1 = make_gap(
            gap_id="GAP-001",
            operations=["Create", "Test"],
        )
        gap2 = make_gap(
            gap_id="GAP-002",
            operations=["create", "deploy"],
        )
        assert are_gaps_similar(gap1, gap2) is True

    def test_exactly_two_keyword_overlap_is_sufficient(self):
        """Exactly 2 keywords overlapping meets the minimum."""
        gap1 = make_gap(
            gap_id="GAP-001",
            keywords=["alpha", "beta", "gamma"],
        )
        gap2 = make_gap(
            gap_id="GAP-002",
            keywords=["alpha", "beta", "delta"],
        )
        assert are_gaps_similar(gap1, gap2) is True

    def test_empty_keywords_not_similar(self):
        """Gaps with empty keywords cannot be similar."""
        gap1 = make_gap(gap_id="GAP-001", keywords=[])
        gap2 = make_gap(gap_id="GAP-002", keywords=[])
        assert are_gaps_similar(gap1, gap2) is False

    def test_empty_operations_not_similar(self):
        """Gaps with empty operations on one side cannot be similar."""
        gap1 = make_gap(gap_id="GAP-001", operations=[])
        gap2 = make_gap(gap_id="GAP-002", operations=["create"])
        assert are_gaps_similar(gap1, gap2) is False

    def test_all_criteria_must_pass(self):
        """All three criteria must be met simultaneously."""
        # Good keywords and category, but no operation overlap
        gap1 = make_gap(
            gap_id="GAP-001",
            keywords=["testing", "implementation"],
            agent_category="spec-*",
            operations=["create"],
        )
        gap2 = make_gap(
            gap_id="GAP-002",
            keywords=["testing", "implementation"],
            agent_category="spec-*",
            operations=["deploy"],
        )
        assert are_gaps_similar(gap1, gap2) is False


# =============================================================================
# Tests: aggregate_similar_gaps()
# =============================================================================


class TestAggregateSimilarGaps:
    """Tests for the aggregate_similar_gaps() function."""

    def test_empty_list_returns_empty(self):
        """Empty gap list should return no groups."""
        result = aggregate_similar_gaps([])
        assert result == []

    def test_single_gap_forms_single_group(self):
        """A single gap should form a group of one."""
        gap = make_gap(gap_id="GAP-001")
        result = aggregate_similar_gaps([gap])
        assert len(result) == 1
        assert len(result[0].gaps) == 1
        assert result[0].gaps[0].gap_id == "GAP-001"

    def test_two_similar_gaps_grouped(self):
        """Two similar gaps should be in the same group."""
        gap1 = make_gap(gap_id="GAP-001")
        gap2 = make_gap(gap_id="GAP-002")
        result = aggregate_similar_gaps([gap1, gap2])
        assert len(result) == 1
        assert len(result[0].gaps) == 2

    def test_two_dissimilar_gaps_separate_groups(self):
        """Two dissimilar gaps should be in separate groups."""
        gap1 = make_gap(
            gap_id="GAP-001",
            keywords=["auth", "middleware"],
            agent_category="spec-*",
        )
        gap2 = make_gap(
            gap_id="GAP-002",
            keywords=["logging", "metrics"],
            agent_category="ops-*",
        )
        result = aggregate_similar_gaps([gap1, gap2])
        assert len(result) == 2
        assert len(result[0].gaps) == 1
        assert len(result[1].gaps) == 1

    def test_transitive_grouping(self):
        """If A~B and B~C, all three should be in one group (single-linkage)."""
        gap_a = make_gap(
            gap_id="GAP-A",
            keywords=["alpha", "beta", "gamma"],
            operations=["create", "test"],
        )
        gap_b = make_gap(
            gap_id="GAP-B",
            keywords=["beta", "gamma", "delta"],
            operations=["test", "deploy"],
        )
        gap_c = make_gap(
            gap_id="GAP-C",
            keywords=["gamma", "delta", "epsilon"],
            operations=["deploy", "review"],
        )
        result = aggregate_similar_gaps([gap_a, gap_b, gap_c])
        assert len(result) == 1
        assert len(result[0].gaps) == 3

    def test_non_accumulating_gaps_excluded(self):
        """Gaps not in 'accumulating' status should be excluded."""
        gap1 = make_gap(gap_id="GAP-001", status="accumulating")
        gap2 = make_gap(gap_id="GAP-002", status="creation_triggered")
        gap3 = make_gap(gap_id="GAP-003", status="dismissed")
        result = aggregate_similar_gaps([gap1, gap2, gap3])
        assert len(result) == 1
        assert len(result[0].gaps) == 1
        assert result[0].gaps[0].gap_id == "GAP-001"

    def test_groups_sorted_by_size_descending(self):
        """Groups should be sorted largest first."""
        # Create a group of 3 similar gaps
        big_gaps = [
            make_gap(
                gap_id=f"GAP-BIG-{i}",
                keywords=["testing", "implementation", "auth"],
                agent_category="spec-*",
                operations=["create", "test"],
            )
            for i in range(3)
        ]
        # Create a group of 1 dissimilar gap
        small_gap = make_gap(
            gap_id="GAP-SMALL",
            keywords=["logging", "metrics"],
            agent_category="ops-*",
            operations=["deploy"],
        )
        result = aggregate_similar_gaps(big_gaps + [small_gap])
        assert len(result) == 2
        assert len(result[0].gaps) == 3  # Largest first
        assert len(result[1].gaps) == 1

    def test_group_metadata_populated(self):
        """GapGroup should have computed metadata fields."""
        gaps = [
            make_gap(
                gap_id="GAP-001",
                keywords=["testing", "auth", "middleware"],
                operations=["create", "test"],
                best_score=30.0,
            ),
            make_gap(
                gap_id="GAP-002",
                keywords=["testing", "auth", "logging"],
                operations=["create", "deploy"],
                best_score=40.0,
            ),
        ]
        result = aggregate_similar_gaps(gaps)
        assert len(result) == 1
        group = result[0]

        # Common keywords should be the intersection
        assert "auth" in group.common_keywords
        assert "testing" in group.common_keywords

        # All keywords should include everything
        assert "middleware" in group.all_keywords
        assert "logging" in group.all_keywords

        # Common operations
        assert "create" in group.common_operations

        # Average score
        assert group.avg_best_score == 35.0

    def test_all_gaps_non_accumulating_returns_empty(self):
        """If all gaps are non-accumulating, return empty list."""
        gaps = [
            make_gap(gap_id="GAP-001", status="creation_triggered"),
            make_gap(gap_id="GAP-002", status="dismissed"),
        ]
        result = aggregate_similar_gaps(gaps)
        assert result == []


# =============================================================================
# Tests: find_similar_to()
# =============================================================================


class TestFindSimilarTo:
    """Tests for the find_similar_to() function."""

    def test_no_existing_gaps_returns_self(self):
        """With no existing gaps, result should contain only the new gap."""
        new_gap = make_gap(gap_id="GAP-NEW")
        result = find_similar_to(new_gap, [])
        assert len(result) == 1
        assert result[0].gap_id == "GAP-NEW"

    def test_finds_similar_existing(self):
        """Should find existing gaps that are similar to the new one."""
        new_gap = make_gap(gap_id="GAP-NEW")
        existing = [
            make_gap(gap_id="GAP-001"),  # Similar
            make_gap(gap_id="GAP-002"),  # Similar
        ]
        result = find_similar_to(new_gap, existing)
        assert len(result) == 3

    def test_excludes_non_accumulating(self):
        """Should exclude existing gaps that are not accumulating."""
        new_gap = make_gap(gap_id="GAP-NEW")
        existing = [
            make_gap(gap_id="GAP-001", status="accumulating"),
            make_gap(gap_id="GAP-002", status="creation_triggered"),
        ]
        result = find_similar_to(new_gap, existing)
        assert len(result) == 2  # new + GAP-001

    def test_excludes_dissimilar(self):
        """Should exclude existing gaps that are not similar."""
        new_gap = make_gap(
            gap_id="GAP-NEW",
            keywords=["auth", "middleware"],
            agent_category="spec-*",
        )
        existing = [
            make_gap(
                gap_id="GAP-001",
                keywords=["logging", "metrics"],
                agent_category="ops-*",
            ),
        ]
        result = find_similar_to(new_gap, existing)
        assert len(result) == 1  # Only new gap

    def test_does_not_include_self_if_in_existing(self):
        """If new_gap is also in existing list, should not duplicate."""
        new_gap = make_gap(gap_id="GAP-NEW")
        existing = [
            make_gap(gap_id="GAP-NEW"),  # Same ID
            make_gap(gap_id="GAP-001"),
        ]
        result = find_similar_to(new_gap, existing)
        # Should include new_gap + GAP-001 but not a duplicate of GAP-NEW
        assert len(result) == 2


# =============================================================================
# Tests: check_critical_mass()
# =============================================================================


class TestCheckCriticalMass:
    """Tests for the check_critical_mass() function."""

    def test_below_threshold_returns_false(self):
        """Groups below critical mass should return False."""
        group = GapGroup(gaps=[make_gap(gap_id=f"GAP-{i}") for i in range(4)])
        assert check_critical_mass(group) is False

    def test_at_threshold_returns_true(self):
        """Groups at exactly critical mass should return True."""
        group = GapGroup(gaps=[make_gap(gap_id=f"GAP-{i}") for i in range(5)])
        assert check_critical_mass(group) is True

    def test_above_threshold_returns_true(self):
        """Groups above critical mass should return True."""
        group = GapGroup(gaps=[make_gap(gap_id=f"GAP-{i}") for i in range(8)])
        assert check_critical_mass(group) is True

    def test_empty_group_returns_false(self):
        """Empty group should return False."""
        group = GapGroup(gaps=[])
        assert check_critical_mass(group) is False

    def test_custom_threshold(self):
        """Should respect custom threshold parameter."""
        group = GapGroup(gaps=[make_gap(gap_id=f"GAP-{i}") for i in range(3)])
        assert check_critical_mass(group, threshold=3) is True
        assert check_critical_mass(group, threshold=4) is False

    def test_default_threshold_is_five(self):
        """Default threshold should be 5 as per spec."""
        assert CRITICAL_MASS == 5


class TestCheckCriticalMassFromList:
    """Tests for the check_critical_mass_from_list() convenience function."""

    def test_list_below_threshold(self):
        gaps = [make_gap(gap_id=f"GAP-{i}") for i in range(3)]
        assert check_critical_mass_from_list(gaps) is False

    def test_list_at_threshold(self):
        gaps = [make_gap(gap_id=f"GAP-{i}") for i in range(5)]
        assert check_critical_mass_from_list(gaps) is True

    def test_custom_threshold(self):
        gaps = [make_gap(gap_id=f"GAP-{i}") for i in range(2)]
        assert check_critical_mass_from_list(gaps, threshold=2) is True


# =============================================================================
# Tests: CreationRequest
# =============================================================================


class TestCreationRequest:
    """Tests for the CreationRequest dataclass."""

    def test_default_values(self):
        """Should have sensible defaults."""
        req = CreationRequest()
        assert req.to_agent == "template-specialist"
        assert req.request_type == "gap_create"
        assert req.gap_ids == []
        assert req.created_at  # Should be auto-populated

    def test_to_dict(self):
        """to_dict() should produce JSON-serializable output."""
        req = CreationRequest(
            gap_ids=["GAP-001", "GAP-002"],
            common_keywords=["testing"],
            avg_best_match=35.567,
            inferred_category="reports",
        )
        d = req.to_dict()
        assert d["to_agent"] == "template-specialist"
        assert d["request_type"] == "gap_create"
        assert d["gap_ids"] == ["GAP-001", "GAP-002"]
        assert d["avg_best_match"] == 35.57  # Rounded to 2 decimals
        # Verify JSON serializable
        json.dumps(d)

    def test_created_at_auto_populated(self):
        """created_at should be auto-set if not provided."""
        req = CreationRequest()
        # Should be a valid ISO format timestamp
        datetime.fromisoformat(req.created_at)


# =============================================================================
# Tests: GapGroup
# =============================================================================


class TestGapGroup:
    """Tests for the GapGroup dataclass."""

    def test_default_values(self):
        """Should have empty defaults for all list fields."""
        group = GapGroup(gaps=[])
        assert group.common_keywords == []
        assert group.all_keywords == []
        assert group.common_operations == []
        assert group.all_operations == []
        assert group.agent_categories == []
        assert group.avg_best_score == 0.0
        assert group.inferred_category == "reports"


# =============================================================================
# Tests: _build_gap_group()
# =============================================================================


class TestBuildGapGroup:
    """Tests for the _build_gap_group() helper."""

    def test_empty_list(self):
        """Empty gap list should produce empty group."""
        group = _build_gap_group([])
        assert group.gaps == []
        assert group.common_keywords == []

    def test_single_gap(self):
        """Single gap should have all its keywords as both common and all."""
        gap = make_gap(
            gap_id="GAP-001",
            keywords=["testing", "auth"],
            operations=["create"],
            best_score=30.0,
        )
        group = _build_gap_group([gap])
        assert sorted(group.common_keywords) == ["auth", "testing"]
        assert sorted(group.all_keywords) == ["auth", "testing"]
        assert group.common_operations == ["create"]
        assert group.avg_best_score == 30.0

    def test_two_gaps_intersection(self):
        """Common keywords/ops should be the intersection."""
        gap1 = make_gap(
            gap_id="GAP-001",
            keywords=["testing", "auth", "middleware"],
            operations=["create", "test"],
            best_score=30.0,
        )
        gap2 = make_gap(
            gap_id="GAP-002",
            keywords=["testing", "auth", "logging"],
            operations=["create", "deploy"],
            best_score=40.0,
        )
        group = _build_gap_group([gap1, gap2])
        assert "auth" in group.common_keywords
        assert "testing" in group.common_keywords
        assert "middleware" not in group.common_keywords
        assert "logging" not in group.common_keywords

        # All keywords should contain everything
        assert "middleware" in group.all_keywords
        assert "logging" in group.all_keywords

        # Common operations
        assert "create" in group.common_operations
        assert "test" not in group.common_operations
        assert "deploy" not in group.common_operations

        # Average score
        assert group.avg_best_score == 35.0

    def test_agent_categories_collected(self):
        """Agent categories should be collected and sorted."""
        gap1 = make_gap(gap_id="GAP-001", agent_category="spec-*")
        gap2 = make_gap(gap_id="GAP-002", agent_category="spec-*")
        group = _build_gap_group([gap1, gap2])
        assert group.agent_categories == ["spec-*"]

    def test_inferred_category(self):
        """Category should be inferred from keywords."""
        gap = make_gap(
            gap_id="GAP-001",
            keywords=["report", "summary", "completion"],
        )
        group = _build_gap_group([gap])
        assert group.inferred_category == "reports"


# =============================================================================
# Tests: _infer_category()
# =============================================================================


class TestInferCategory:
    """Tests for the _infer_category() helper."""

    def test_reports_keywords(self):
        assert _infer_category({"report", "summary"}) == "reports"

    def test_checklists_keywords(self):
        assert _infer_category({"checklist", "validation"}) == "checklists"

    def test_metrics_keywords(self):
        assert _infer_category({"metric", "performance"}) == "metrics"

    def test_search_keywords(self):
        assert _infer_category({"search", "discovery"}) == "search"

    def test_rubrics_keywords(self):
        assert _infer_category({"rubric", "evaluation"}) == "rubrics"

    def test_no_match_defaults_to_reports(self):
        assert _infer_category({"unrelated", "random"}) == "reports"

    def test_empty_set_defaults_to_reports(self):
        assert _infer_category(set()) == "reports"

    def test_mixed_categories_picks_highest(self):
        """When multiple categories match, pick the one with most matches."""
        # 2 reports keywords vs 1 metrics keyword
        result = _infer_category({"report", "summary", "metric"})
        assert result == "reports"


# =============================================================================
# Tests: trigger_template_creation()
# =============================================================================


class TestTriggerTemplateCreation:
    """Tests for the trigger_template_creation() function."""

    def test_sends_creation_request(self):
        """Should call the sender with correct request structure."""
        sent_messages = []

        def mock_sender(msg: Dict) -> bool:
            sent_messages.append(msg)
            return True

        group = _build_gap_group([
            make_gap(gap_id=f"GAP-{i}") for i in range(5)
        ])

        result = trigger_template_creation(
            group=group,
            sender=mock_sender,
            update_tracker=False,
        )

        assert result is not None
        assert result.request_type == "gap_create"
        assert result.to_agent == "template-specialist"
        assert len(result.gap_ids) == 5
        assert len(sent_messages) == 1
        assert sent_messages[0]["request_type"] == "gap_create"

    def test_returns_none_on_empty_group(self):
        """Should return None if the group has no gaps."""
        group = GapGroup(gaps=[])
        result = trigger_template_creation(
            group=group,
            sender=lambda m: True,
            update_tracker=False,
        )
        assert result is None

    def test_returns_none_on_sender_failure(self):
        """Should return None if the sender returns False."""
        group = _build_gap_group([make_gap()])

        result = trigger_template_creation(
            group=group,
            sender=lambda m: False,
            update_tracker=False,
        )
        assert result is None

    def test_returns_none_on_sender_exception(self):
        """Should handle sender exceptions gracefully."""
        group = _build_gap_group([make_gap()])

        def bad_sender(msg: Dict) -> bool:
            raise IOError("Connection failed")

        result = trigger_template_creation(
            group=group,
            sender=bad_sender,
            update_tracker=False,
        )
        assert result is None

    def test_request_has_all_fields(self):
        """CreationRequest should include all required fields."""
        group = _build_gap_group([
            make_gap(
                gap_id="GAP-001",
                keywords=["testing", "implementation", "auth"],
                operations=["create", "test"],
                best_score=30.0,
            ),
        ])

        result = trigger_template_creation(
            group=group,
            sender=lambda m: True,
            update_tracker=False,
        )

        assert result is not None
        d = result.to_dict()
        assert "to_agent" in d
        assert "request_type" in d
        assert "gap_ids" in d
        assert "common_keywords" in d
        assert "all_keywords" in d
        assert "common_agents" in d
        assert "common_operations" in d
        assert "all_operations" in d
        assert "avg_best_match" in d
        assert "inferred_category" in d
        assert "created_at" in d

    def test_updates_tracker_on_success(self, tmp_path):
        """Should update gap statuses in GAP_TRACKER.md on success."""
        gaps = [make_gap(gap_id=f"GAP-{i}") for i in range(5)]
        tracker = tmp_path / "GAP_TRACKER.md"
        tracker.write_text(make_tracker_content(gaps), encoding="utf-8")

        group = _build_gap_group(gaps)

        result = trigger_template_creation(
            group=group,
            sender=lambda m: True,
            update_tracker=True,
            tracker_path=tracker,
        )

        assert result is not None
        content = tracker.read_text(encoding="utf-8")
        for i in range(5):
            assert "creation_triggered" in content

    def test_no_tracker_update_when_disabled(self, tmp_path):
        """Should not update tracker when update_tracker=False."""
        gaps = [make_gap(gap_id=f"GAP-{i}") for i in range(5)]
        tracker = tmp_path / "GAP_TRACKER.md"
        tracker.write_text(make_tracker_content(gaps), encoding="utf-8")

        group = _build_gap_group(gaps)

        trigger_template_creation(
            group=group,
            sender=lambda m: True,
            update_tracker=False,
        )

        content = tracker.read_text(encoding="utf-8")
        # All should still be accumulating
        assert "creation_triggered" not in content


# =============================================================================
# Tests: _update_gap_statuses()
# =============================================================================


class TestUpdateGapStatuses:
    """Tests for the _update_gap_statuses() helper."""

    def test_updates_matching_gaps(self, tmp_path):
        """Should update status of matching gap IDs."""
        gaps = [
            make_gap(gap_id="GAP-001"),
            make_gap(gap_id="GAP-002"),
            make_gap(gap_id="GAP-003"),
        ]
        tracker = tmp_path / "GAP_TRACKER.md"
        tracker.write_text(make_tracker_content(gaps), encoding="utf-8")

        result = _update_gap_statuses(
            gap_ids=["GAP-001", "GAP-003"],
            new_status="creation_triggered",
            tracker_path=tracker,
        )

        assert result is True
        content = tracker.read_text(encoding="utf-8")
        lines = content.split("\n")

        # Find the gap rows and check their statuses
        for line in lines:
            if "GAP-001" in line:
                assert "creation_triggered" in line
            elif "GAP-002" in line:
                assert "accumulating" in line
            elif "GAP-003" in line:
                assert "creation_triggered" in line

    def test_returns_false_for_missing_file(self, tmp_path):
        """Should return False if tracker file doesn't exist."""
        result = _update_gap_statuses(
            gap_ids=["GAP-001"],
            new_status="creation_triggered",
            tracker_path=tmp_path / "nonexistent.md",
        )
        assert result is False

    def test_returns_false_for_no_matching_ids(self, tmp_path):
        """Should return False if no gap IDs match."""
        gaps = [make_gap(gap_id="GAP-001")]
        tracker = tmp_path / "GAP_TRACKER.md"
        tracker.write_text(make_tracker_content(gaps), encoding="utf-8")

        result = _update_gap_statuses(
            gap_ids=["GAP-NONEXISTENT"],
            new_status="creation_triggered",
            tracker_path=tracker,
        )
        assert result is False


# =============================================================================
# Tests: _default_file_sender()
# =============================================================================


class TestDefaultFileSender:
    """Tests for the _default_file_sender() function."""

    def test_writes_json_file(self, tmp_path):
        """Should write a JSON file to the outbox directory."""
        with patch(
            "scripts.template_matching.gap_aggregator.A2A_OUTBOX_DIR",
            tmp_path / "outbox",
        ):
            request = {"request_type": "gap_create", "gap_ids": ["GAP-001"]}
            result = _default_file_sender(request)

        assert result is True
        files = list((tmp_path / "outbox").glob("gap_create_*.json"))
        assert len(files) == 1

        content = json.loads(files[0].read_text(encoding="utf-8"))
        assert content["request_type"] == "gap_create"
        assert content["gap_ids"] == ["GAP-001"]

    def test_creates_outbox_directory(self, tmp_path):
        """Should create the outbox directory if it doesn't exist."""
        outbox = tmp_path / "new" / "outbox"
        with patch(
            "scripts.template_matching.gap_aggregator.A2A_OUTBOX_DIR",
            outbox,
        ):
            result = _default_file_sender({"test": True})

        assert result is True
        assert outbox.exists()


# =============================================================================
# Tests: run_aggregation_check()
# =============================================================================


class TestRunAggregationCheck:
    """Tests for the run_aggregation_check() full pipeline."""

    def test_no_gaps_returns_none(self, tmp_path):
        """Should return None when no gaps exist."""
        tracker = tmp_path / "GAP_TRACKER.md"
        tracker.write_text(make_tracker_content(), encoding="utf-8")

        result = run_aggregation_check(tracker_path=tracker)
        assert result is None

    def test_below_critical_mass_returns_none(self, tmp_path):
        """Should return None when gaps are below critical mass."""
        gaps = [make_gap(gap_id=f"GAP-{i}") for i in range(3)]
        tracker = tmp_path / "GAP_TRACKER.md"
        tracker.write_text(make_tracker_content(gaps), encoding="utf-8")

        result = run_aggregation_check(
            tracker_path=tracker,
            sender=lambda m: True,
        )
        assert result is None

    def test_triggers_at_critical_mass(self, tmp_path):
        """Should trigger creation when critical mass is reached."""
        gaps = [make_gap(gap_id=f"GAP-{i}") for i in range(5)]
        tracker = tmp_path / "GAP_TRACKER.md"
        tracker.write_text(make_tracker_content(gaps), encoding="utf-8")

        sent = []

        def capture_sender(msg: Dict) -> bool:
            sent.append(msg)
            return True

        result = run_aggregation_check(
            tracker_path=tracker,
            sender=capture_sender,
        )

        assert result is not None
        assert result.request_type == "gap_create"
        assert len(sent) == 1
        assert len(sent[0]["gap_ids"]) == 5

    def test_custom_threshold(self, tmp_path):
        """Should respect custom critical mass threshold."""
        gaps = [make_gap(gap_id=f"GAP-{i}") for i in range(3)]
        tracker = tmp_path / "GAP_TRACKER.md"
        tracker.write_text(make_tracker_content(gaps), encoding="utf-8")

        result = run_aggregation_check(
            tracker_path=tracker,
            sender=lambda m: True,
            critical_mass_threshold=3,
        )
        assert result is not None

    def test_statuses_updated_after_trigger(self, tmp_path):
        """Gap statuses should be updated to creation_triggered after success."""
        gaps = [make_gap(gap_id=f"GAP-{i}") for i in range(5)]
        tracker = tmp_path / "GAP_TRACKER.md"
        tracker.write_text(make_tracker_content(gaps), encoding="utf-8")

        run_aggregation_check(
            tracker_path=tracker,
            sender=lambda m: True,
        )

        content = tracker.read_text(encoding="utf-8")
        for i in range(5):
            # Each gap should now have creation_triggered status
            assert f"GAP-{i}" in content
        assert "creation_triggered" in content


# =============================================================================
# Tests: Constants
# =============================================================================


class TestConstants:
    """Verify constant values match the spec."""

    def test_similarity_keywords_min(self):
        assert SIMILARITY_KEYWORDS_MIN == 2

    def test_similarity_operations_min(self):
        assert SIMILARITY_OPERATIONS_MIN == 1

    def test_critical_mass(self):
        assert CRITICAL_MASS == 5

    def test_category_inference_map_has_all_categories(self):
        """Map should cover all 5 template categories."""
        categories = set(CATEGORY_INFERENCE_MAP.values())
        assert "reports" in categories
        assert "checklists" in categories
        assert "metrics" in categories
        assert "search" in categories
        assert "rubrics" in categories
