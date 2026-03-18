"""
Unit tests for the Gap Detection Module.

Tests cover:
1. TemplateGap dataclass creation and gap_id generation
2. detect_gaps() with default and category-specific thresholds
3. get_gap_threshold() for different agent categories
4. save_gap() persistence to GAP_TRACKER.md
5. load_existing_gaps() parsing from GAP_TRACKER.md
6. Edge cases (empty results, no templates, threshold boundaries)

Version: 1.0.0
"""

import pytest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from scripts.template_matching.matching_engine import (
    TaskContext,
    TemplateMatch,
    MatchingResult,
)
from scripts.template_matching.template_loader import MatchingSignals, Template
from scripts.template_matching.gap_detector import (
    TemplateGap,
    GapContext,
    detect_gaps,
    detect_gaps_from_result,
    save_gap,
    load_existing_gaps,
    get_gap_threshold,
    get_template_category_threshold,
    DEFAULT_GAP_THRESHOLD,
    AGENT_CATEGORY_THRESHOLDS,
    TEMPLATE_CATEGORY_GAP_THRESHOLDS,
    _generate_gap_id,
    _get_agent_category_prefix,
    _suggest_template_name,
    _format_gap_row,
    _parse_gap_table,
    _find_gap_table_insert_index,
    _update_last_updated,
)


# =============================================================================
# Helpers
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


_SENTINEL = object()


def make_task(
    task_id: str = "TASK-001",
    agent_id: str = "spec-impl",
    agent_category: str = "spec-*",
    keywords: object = _SENTINEL,
    operations: object = _SENTINEL,
    file_types: object = _SENTINEL,
    sprint_phase: str = "implementation",
    criticality: str = "normal",
) -> TaskContext:
    """Helper to create TaskContext instances for testing."""
    return TaskContext(
        task_id=task_id,
        agent_id=agent_id,
        agent_category=agent_category,
        description="Test task description",
        keywords=["testing", "implementation"] if keywords is _SENTINEL else keywords,
        operations=["create", "test"] if operations is _SENTINEL else operations,
        files_touched=["test_file.py"],
        file_types=[".py"] if file_types is _SENTINEL else file_types,
        sprint_phase=sprint_phase,
        criticality=criticality,
        prior_template_success={},
    )


def make_template_match(
    template_id: str,
    score: float,
    task: TaskContext,
) -> TemplateMatch:
    """Helper to create TemplateMatch instances for testing."""
    template = make_template(template_id)
    return TemplateMatch(
        template_id=template_id,
        template=template,
        score=score,
        task=task,
    )


# Sample GAP_TRACKER.md content for testing
SAMPLE_TRACKER_EMPTY = """# Template Gap Tracker

> Accumulates unmet template needs based on weak match scores.

**Last Updated**: 2026-02-09T00:00:00Z
**Gap Threshold**: < 50 (best match score below this = gap)

---

## Active Gaps

Gaps accumulate here until they reach critical mass or are manually addressed.

| Gap ID | Keywords | Agent Category | Operations | File Types | Best Match | Count | First Seen | Status |
|--------|----------|----------------|------------|------------|------------|-------|------------|--------|
| *(no gaps yet)* | - | - | - | - | - | - | - | - |

### Gap Status Values

| Status | Meaning |
|--------|---------|
| `accumulating` | Gap logged, waiting for similar gaps to reach critical mass |

---
"""

SAMPLE_TRACKER_WITH_GAPS = """# Template Gap Tracker

> Accumulates unmet template needs based on weak match scores.

**Last Updated**: 2026-02-10T12:00:00Z
**Gap Threshold**: < 50 (best match score below this = gap)

---

## Active Gaps

Gaps accumulate here until they reach critical mass or are manually addressed.

| Gap ID | Keywords | Agent Category | Operations | File Types | Best Match | Count | First Seen | Status |
|--------|----------|----------------|------------|------------|------------|-------|------------|--------|
| GAP-20260210-abc12345 | auth, middleware, security | spec-* | create, test | .py | 35.0 | 1 | 2026-02-10 | accumulating |
| GAP-20260210-def67890 | deploy, pipeline, ci | ops-* | create, deploy | .yml, .yaml | 28.0 | 1 | 2026-02-10 | accumulating |

### Gap Status Values

| Status | Meaning |
|--------|---------|
| `accumulating` | Gap logged, waiting for similar gaps to reach critical mass |

---
"""


# =============================================================================
# Test: Gap ID Generation
# =============================================================================


class TestGapIdGeneration:
    """Tests for gap ID generation."""

    def test_gap_id_format(self):
        """Gap IDs follow GAP-{timestamp}-{hash} format."""
        ts = datetime(2026, 2, 10, 14, 30, 0)
        gap_id = _generate_gap_id("TASK-001", ts)
        assert gap_id.startswith("GAP-20260210143000-")
        assert len(gap_id) > len("GAP-20260210143000-")

    def test_gap_id_uniqueness(self):
        """Different tasks at the same time produce different IDs."""
        ts = datetime(2026, 2, 10, 14, 30, 0)
        id1 = _generate_gap_id("TASK-001", ts)
        id2 = _generate_gap_id("TASK-002", ts)
        assert id1 != id2

    def test_gap_id_deterministic(self):
        """Same input produces same gap ID."""
        ts = datetime(2026, 2, 10, 14, 30, 0)
        id1 = _generate_gap_id("TASK-001", ts)
        id2 = _generate_gap_id("TASK-001", ts)
        assert id1 == id2

    def test_auto_generated_on_init(self):
        """TemplateGap generates gap_id automatically if not provided."""
        context = GapContext(
            task_keywords=["test"],
            agent_id="spec-impl",
            agent_category="spec-*",
            operations=["create"],
            file_types=[".py"],
            description="test",
        )
        gap = TemplateGap(
            task_id="TASK-001",
            best_score=30.0,
            threshold=50.0,
            category="spec",
            suggested_template_name="spec-test-template",
            context=context,
        )
        assert gap.gap_id.startswith("GAP-")
        assert len(gap.gap_id) > 4


# =============================================================================
# Test: Agent Category Prefix Extraction
# =============================================================================


class TestAgentCategoryPrefix:
    """Tests for _get_agent_category_prefix."""

    def test_wildcard_pattern(self):
        assert _get_agent_category_prefix("spec-*") == "spec"

    def test_full_agent_id(self):
        assert _get_agent_category_prefix("ops-health-check") == "ops"

    def test_simple_category(self):
        assert _get_agent_category_prefix("impl") == "impl"

    def test_double_wildcard(self):
        assert _get_agent_category_prefix("test-*") == "test"

    def test_hyphenated_category(self):
        assert _get_agent_category_prefix("util-cli-design") == "util"


# =============================================================================
# Test: Template Name Suggestion
# =============================================================================


class TestSuggestTemplateName:
    """Tests for _suggest_template_name."""

    def test_basic_suggestion(self):
        task = make_task(keywords=["auth", "middleware"])
        name = _suggest_template_name(task)
        assert name.startswith("spec-")
        assert "auth" in name
        assert "middleware" in name

    def test_no_keywords_fallback(self):
        task = make_task(keywords=[])
        name = _suggest_template_name(task)
        assert "general" in name

    def test_truncates_to_three_keywords(self):
        task = make_task(keywords=["a", "b", "c", "d", "e"])
        name = _suggest_template_name(task)
        # Only first 3 keywords (sorted) should appear
        parts = name.split("-")
        # prefix + 3 keywords + "template"
        assert len(parts) <= 5  # prefix-kw1-kw2-kw3-template


# =============================================================================
# Test: Gap Threshold Functions
# =============================================================================


class TestGapThresholds:
    """Tests for get_gap_threshold and category-specific thresholds."""

    def test_default_threshold(self):
        """Default gap threshold is 50."""
        assert DEFAULT_GAP_THRESHOLD == 50

    def test_ops_threshold(self):
        """Ops tasks have lower threshold (40)."""
        task = make_task(agent_category="ops-*")
        assert get_gap_threshold(task) == 40.0

    def test_impl_threshold(self):
        """Impl tasks use default threshold (50)."""
        task = make_task(agent_category="impl-*")
        assert get_gap_threshold(task) == 50.0

    def test_test_threshold(self):
        """Test tasks have slightly lower threshold (45)."""
        task = make_task(agent_category="test-*")
        assert get_gap_threshold(task) == 45.0

    def test_spec_threshold(self):
        """Spec tasks use default threshold (50)."""
        task = make_task(agent_category="spec-*")
        assert get_gap_threshold(task) == 50.0

    def test_unknown_category_uses_default(self):
        """Unknown agent categories fall back to default threshold."""
        task = make_task(agent_category="custom-agent")
        assert get_gap_threshold(task) == 50.0

    def test_template_category_thresholds(self):
        """Template-category-specific thresholds match spec."""
        assert get_template_category_threshold("reports") == 50.0
        assert get_template_category_threshold("checklists") == 55.0
        assert get_template_category_threshold("metrics") == 45.0
        assert get_template_category_threshold("search") == 50.0
        assert get_template_category_threshold("rubrics") == 55.0

    def test_unknown_template_category_uses_default(self):
        assert get_template_category_threshold("unknown") == 50.0

    def test_agent_category_thresholds_dict(self):
        """All documented agent category thresholds are present."""
        assert AGENT_CATEGORY_THRESHOLDS["ops"] == 40
        assert AGENT_CATEGORY_THRESHOLDS["impl"] == 50
        assert AGENT_CATEGORY_THRESHOLDS["test"] == 45


# =============================================================================
# Test: Core Gap Detection
# =============================================================================


class TestDetectGaps:
    """Tests for detect_gaps()."""

    def test_no_gap_when_score_above_threshold(self):
        """No gap when best match is above threshold."""
        task = make_task()
        match = make_template_match("tmpl-1", score=60.0, task=task)
        result = detect_gaps(task, [match])
        assert result is None

    def test_gap_detected_below_default_threshold(self):
        """Gap detected when best score < default threshold."""
        task = make_task(agent_category="spec-*")
        match = make_template_match("tmpl-1", score=40.0, task=task)
        gap = detect_gaps(task, [match])
        assert gap is not None
        assert gap.best_score == 40.0
        assert gap.threshold == 50.0
        assert gap.category == "spec"

    def test_gap_with_ops_category_threshold(self):
        """Ops tasks use lower threshold (40). Score of 35 is a gap."""
        task = make_task(agent_category="ops-health-check")
        match = make_template_match("tmpl-1", score=35.0, task=task)
        gap = detect_gaps(task, [match])
        assert gap is not None
        assert gap.threshold == 40.0

    def test_no_gap_for_ops_at_40(self):
        """Ops task with score exactly at threshold is not a gap."""
        task = make_task(agent_category="ops-*")
        match = make_template_match("tmpl-1", score=40.0, task=task)
        gap = detect_gaps(task, [match])
        assert gap is None

    def test_gap_for_test_category(self):
        """Test tasks use threshold 45. Score of 44 is a gap."""
        task = make_task(agent_category="test-*")
        match = make_template_match("tmpl-1", score=44.0, task=task)
        gap = detect_gaps(task, [match])
        assert gap is not None
        assert gap.threshold == 45.0

    def test_gap_with_empty_results(self):
        """Gap detected when no templates match at all."""
        task = make_task()
        gap = detect_gaps(task, [])
        assert gap is not None
        assert gap.best_score == 0.0
        assert gap.best_match_template is None

    def test_gap_uses_best_of_multiple_matches(self):
        """Gap detection uses the highest score among all matches."""
        task = make_task(agent_category="spec-*")
        matches = [
            make_template_match("tmpl-1", score=20.0, task=task),
            make_template_match("tmpl-2", score=45.0, task=task),
            make_template_match("tmpl-3", score=30.0, task=task),
        ]
        gap = detect_gaps(task, matches)
        assert gap is not None
        assert gap.best_score == 45.0
        assert gap.best_match_template == "tmpl-2"

    def test_no_gap_when_one_match_above_threshold(self):
        """No gap if at least one match meets the threshold."""
        task = make_task(agent_category="spec-*")
        matches = [
            make_template_match("tmpl-1", score=20.0, task=task),
            make_template_match("tmpl-2", score=55.0, task=task),
        ]
        gap = detect_gaps(task, matches)
        assert gap is None

    def test_threshold_override(self):
        """Threshold override takes precedence over category threshold."""
        task = make_task(agent_category="ops-*")  # Would normally be 40
        match = make_template_match("tmpl-1", score=55.0, task=task)
        gap = detect_gaps(task, [match], threshold_override=60.0)
        assert gap is not None
        assert gap.threshold == 60.0

    def test_gap_has_full_context(self):
        """Detected gap includes full task context."""
        task = make_task(
            task_id="TASK-042",
            agent_id="ops-deploy",
            agent_category="ops-*",
            keywords=["deploy", "pipeline", "ci"],
            operations=["create", "deploy"],
            file_types=[".yml"],
            sprint_phase="deployment",
        )
        match = make_template_match("tmpl-1", score=25.0, task=task)
        gap = detect_gaps(task, [match])

        assert gap is not None
        assert gap.task_id == "TASK-042"
        assert gap.context.task_keywords == ["deploy", "pipeline", "ci"]
        assert gap.context.agent_id == "ops-deploy"
        assert gap.context.agent_category == "ops-*"
        assert gap.context.operations == ["create", "deploy"]
        assert gap.context.file_types == [".yml"]
        assert gap.context.sprint_phase == "deployment"
        assert len(gap.context.all_scores) == 1
        assert gap.context.all_scores[0]["template_id"] == "tmpl-1"

    def test_gap_suggested_template_name(self):
        """Gap includes a suggested template name."""
        task = make_task(
            agent_category="ops-*",
            keywords=["deploy", "pipeline"],
        )
        match = make_template_match("tmpl-1", score=30.0, task=task)
        gap = detect_gaps(task, [match])
        assert gap is not None
        assert gap.suggested_template_name.startswith("ops-")
        assert "template" in gap.suggested_template_name

    def test_gap_status_is_accumulating(self):
        """New gaps start with status 'accumulating'."""
        task = make_task()
        gap = detect_gaps(task, [])
        assert gap is not None
        assert gap.status == "accumulating"

    def test_boundary_at_threshold(self):
        """Score exactly at threshold is NOT a gap."""
        task = make_task(agent_category="spec-*")  # threshold=50
        match = make_template_match("tmpl-1", score=50.0, task=task)
        gap = detect_gaps(task, [match])
        assert gap is None

    def test_boundary_just_below_threshold(self):
        """Score just below threshold IS a gap."""
        task = make_task(agent_category="spec-*")  # threshold=50
        match = make_template_match("tmpl-1", score=49.99, task=task)
        gap = detect_gaps(task, [match])
        assert gap is not None


# =============================================================================
# Test: detect_gaps_from_result convenience wrapper
# =============================================================================


class TestDetectGapsFromResult:
    """Tests for detect_gaps_from_result()."""

    def test_delegates_to_detect_gaps(self):
        """Wrapper correctly delegates to detect_gaps."""
        task = make_task()
        match = make_template_match("tmpl-1", score=30.0, task=task)
        result = MatchingResult(
            task_id=task.task_id,
            assigned_templates=[],
            all_scores=[match],
            gap_detected=True,
        )
        gap = detect_gaps_from_result(result, task)
        assert gap is not None
        assert gap.best_score == 30.0

    def test_no_gap_from_good_result(self):
        """No gap when MatchingResult has high scores."""
        task = make_task()
        match = make_template_match("tmpl-1", score=70.0, task=task)
        result = MatchingResult(
            task_id=task.task_id,
            assigned_templates=[match],
            all_scores=[match],
            gap_detected=False,
        )
        gap = detect_gaps_from_result(result, task)
        assert gap is None


# =============================================================================
# Test: GAP_TRACKER.md Persistence (save_gap)
# =============================================================================


class TestSaveGap:
    """Tests for save_gap() file persistence."""

    def _make_gap(self, gap_id: str = "GAP-20260210-test1234") -> TemplateGap:
        context = GapContext(
            task_keywords=["auth", "middleware", "security"],
            agent_id="spec-impl",
            agent_category="spec-*",
            operations=["create", "test"],
            file_types=[".py"],
            description="Implement auth middleware",
            sprint_phase="implementation",
        )
        return TemplateGap(
            task_id="TASK-001",
            best_score=35.0,
            threshold=50.0,
            category="spec",
            suggested_template_name="spec-auth-middleware-template",
            context=context,
            gap_id=gap_id,
            detected_at=datetime(2026, 2, 10, 14, 30, 0),
            status="accumulating",
            best_match_template="tmpl-reports-v1",
        )

    def test_save_to_empty_tracker(self, tmp_path):
        """Saves gap replacing the 'no gaps yet' placeholder."""
        tracker = tmp_path / "GAP_TRACKER.md"
        tracker.write_text(SAMPLE_TRACKER_EMPTY, encoding="utf-8")

        gap = self._make_gap()
        result = save_gap(gap, tracker_path=tracker)

        assert result is True
        content = tracker.read_text(encoding="utf-8")
        assert "GAP-20260210-test1234" in content
        assert "*(no gaps yet)*" not in content
        assert "auth, middleware, security" in content

    def test_save_appends_to_existing_gaps(self, tmp_path):
        """Appends a new gap row to a tracker that already has gaps."""
        tracker = tmp_path / "GAP_TRACKER.md"
        tracker.write_text(SAMPLE_TRACKER_WITH_GAPS, encoding="utf-8")

        gap = self._make_gap(gap_id="GAP-20260211-new12345")
        result = save_gap(gap, tracker_path=tracker)

        assert result is True
        content = tracker.read_text(encoding="utf-8")
        assert "GAP-20260210-abc12345" in content  # Existing gap preserved
        assert "GAP-20260211-new12345" in content  # New gap added

    def test_save_updates_last_updated_timestamp(self, tmp_path):
        """Saving a gap updates the Last Updated timestamp."""
        tracker = tmp_path / "GAP_TRACKER.md"
        tracker.write_text(SAMPLE_TRACKER_EMPTY, encoding="utf-8")

        gap = self._make_gap()
        save_gap(gap, tracker_path=tracker)

        content = tracker.read_text(encoding="utf-8")
        assert "2026-02-09T00:00:00Z" not in content  # Old timestamp replaced

    def test_save_fails_if_file_missing(self, tmp_path):
        """Returns False if tracker file does not exist."""
        tracker = tmp_path / "nonexistent.md"
        gap = self._make_gap()
        result = save_gap(gap, tracker_path=tracker)
        assert result is False

    def test_format_gap_row(self):
        """_format_gap_row produces a valid markdown table row."""
        gap = self._make_gap()
        row = _format_gap_row(gap)
        assert row.startswith("| GAP-20260210-test1234")
        assert "auth, middleware, security" in row
        assert "spec-*" in row
        assert "create, test" in row
        assert ".py" in row
        assert "35.0" in row
        assert "2026-02-10" in row
        assert "accumulating" in row


# =============================================================================
# Test: GAP_TRACKER.md Loading (load_existing_gaps)
# =============================================================================


class TestLoadExistingGaps:
    """Tests for load_existing_gaps() parsing."""

    def test_load_empty_tracker(self, tmp_path):
        """Returns empty list for tracker with no gaps."""
        tracker = tmp_path / "GAP_TRACKER.md"
        tracker.write_text(SAMPLE_TRACKER_EMPTY, encoding="utf-8")
        gaps = load_existing_gaps(tracker_path=tracker)
        assert gaps == []

    def test_load_tracker_with_gaps(self, tmp_path):
        """Parses existing gaps from tracker."""
        tracker = tmp_path / "GAP_TRACKER.md"
        tracker.write_text(SAMPLE_TRACKER_WITH_GAPS, encoding="utf-8")
        gaps = load_existing_gaps(tracker_path=tracker)

        assert len(gaps) == 2

        # First gap
        assert gaps[0].gap_id == "GAP-20260210-abc12345"
        assert gaps[0].context.agent_category == "spec-*"
        assert gaps[0].best_score == 35.0
        assert gaps[0].status == "accumulating"
        assert "auth" in gaps[0].context.task_keywords

        # Second gap
        assert gaps[1].gap_id == "GAP-20260210-def67890"
        assert gaps[1].context.agent_category == "ops-*"
        assert gaps[1].best_score == 28.0

    def test_load_nonexistent_file(self, tmp_path):
        """Returns empty list for missing file."""
        tracker = tmp_path / "missing.md"
        gaps = load_existing_gaps(tracker_path=tracker)
        assert gaps == []

    def test_roundtrip_save_and_load(self, tmp_path):
        """Saved gap can be loaded back."""
        tracker = tmp_path / "GAP_TRACKER.md"
        tracker.write_text(SAMPLE_TRACKER_EMPTY, encoding="utf-8")

        context = GapContext(
            task_keywords=["deploy", "pipeline"],
            agent_id="ops-deploy",
            agent_category="ops-*",
            operations=["create", "deploy"],
            file_types=[".yml"],
            description="Deploy pipeline setup",
        )
        gap = TemplateGap(
            task_id="TASK-099",
            best_score=25.5,
            threshold=40.0,
            category="ops",
            suggested_template_name="ops-deploy-pipeline-template",
            context=context,
            gap_id="GAP-20260211-roundtrip",
            detected_at=datetime(2026, 2, 11, 10, 0, 0),
        )

        save_gap(gap, tracker_path=tracker)
        loaded = load_existing_gaps(tracker_path=tracker)

        assert len(loaded) == 1
        assert loaded[0].gap_id == "GAP-20260211-roundtrip"
        assert loaded[0].best_score == 25.5
        assert loaded[0].context.agent_category == "ops-*"
        assert "deploy" in loaded[0].context.task_keywords
        assert "pipeline" in loaded[0].context.task_keywords


# =============================================================================
# Test: Internal Helper Functions
# =============================================================================


class TestInternalHelpers:
    """Tests for internal helper functions."""

    def test_find_gap_table_insert_index_empty(self):
        """Finds correct insert position in empty tracker."""
        lines = SAMPLE_TRACKER_EMPTY.split("\n")
        idx = _find_gap_table_insert_index(lines)
        # Should point to a position after the placeholder row
        # (which is a table row starting with |)
        assert idx >= 0

    def test_find_gap_table_insert_index_with_gaps(self):
        """Finds correct insert position after existing rows."""
        lines = SAMPLE_TRACKER_WITH_GAPS.split("\n")
        idx = _find_gap_table_insert_index(lines)
        assert idx >= 0
        # Insert should be after the last data row
        # but before the next section
        if idx < len(lines):
            assert not lines[idx].strip().startswith("| GAP-")

    def test_update_last_updated(self):
        """Updates the Last Updated timestamp in content."""
        content = "**Last Updated**: 2026-02-09T00:00:00Z\n"
        updated = _update_last_updated(content)
        assert "2026-02-09T00:00:00Z" not in updated
        assert "**Last Updated**:" in updated

    def test_parse_gap_table_empty(self):
        """Parses empty gap table correctly."""
        gaps = _parse_gap_table(SAMPLE_TRACKER_EMPTY)
        assert gaps == []

    def test_parse_gap_table_with_data(self):
        """Parses gap table with data rows."""
        gaps = _parse_gap_table(SAMPLE_TRACKER_WITH_GAPS)
        assert len(gaps) == 2
        assert gaps[0].gap_id == "GAP-20260210-abc12345"
        assert gaps[1].gap_id == "GAP-20260210-def67890"


# =============================================================================
# Test: Edge Cases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_gap_with_single_keyword(self):
        """Task with a single keyword still produces a valid gap."""
        task = make_task(keywords=["deploy"])
        gap = detect_gaps(task, [])
        assert gap is not None
        assert gap.context.task_keywords == ["deploy"]

    def test_gap_with_no_operations(self):
        """Task with no operations still detects gap."""
        task = make_task(operations=[])
        gap = detect_gaps(task, [])
        assert gap is not None
        assert gap.context.operations == []

    def test_multiple_saves_to_same_tracker(self, tmp_path):
        """Multiple gaps can be saved sequentially."""
        tracker = tmp_path / "GAP_TRACKER.md"
        tracker.write_text(SAMPLE_TRACKER_EMPTY, encoding="utf-8")

        for i in range(3):
            context = GapContext(
                task_keywords=[f"keyword-{i}"],
                agent_id="spec-impl",
                agent_category="spec-*",
                operations=["create"],
                file_types=[".py"],
                description=f"Task {i}",
            )
            gap = TemplateGap(
                task_id=f"TASK-{i:03d}",
                best_score=float(20 + i * 5),
                threshold=50.0,
                category="spec",
                suggested_template_name=f"spec-task{i}-template",
                context=context,
                gap_id=f"GAP-20260211-multi{i:04d}",
                detected_at=datetime(2026, 2, 11, 10, i, 0),
            )
            save_gap(gap, tracker_path=tracker)

        loaded = load_existing_gaps(tracker_path=tracker)
        assert len(loaded) == 3

    def test_gap_context_all_scores_populated(self):
        """Gap context includes all template scores."""
        task = make_task()
        matches = [
            make_template_match("tmpl-1", score=20.0, task=task),
            make_template_match("tmpl-2", score=35.0, task=task),
            make_template_match("tmpl-3", score=10.0, task=task),
        ]
        gap = detect_gaps(task, matches)
        assert gap is not None
        assert len(gap.context.all_scores) == 3
        # Verify score values
        score_dict = {s["template_id"]: s["score"] for s in gap.context.all_scores}
        assert score_dict["tmpl-1"] == 20.0
        assert score_dict["tmpl-2"] == 35.0
        assert score_dict["tmpl-3"] == 10.0

    def test_gap_dataclass_defaults(self):
        """TemplateGap has sensible defaults."""
        context = GapContext(
            task_keywords=["test"],
            agent_id="spec-impl",
            agent_category="spec-*",
            operations=["create"],
            file_types=[".py"],
            description="test",
        )
        gap = TemplateGap(
            task_id="T1",
            best_score=0.0,
            threshold=50.0,
            category="spec",
            suggested_template_name="test",
            context=context,
        )
        assert gap.status == "accumulating"
        assert gap.best_match_template is None
        assert gap.gap_id.startswith("GAP-")
        assert isinstance(gap.detected_at, datetime)
