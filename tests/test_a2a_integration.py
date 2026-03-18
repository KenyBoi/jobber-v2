"""
Unit tests for the A2A Integration Hook module.

Tests cover:
1. on_task_complete - Full matching pipeline triggered by task ID
2. on_task_complete_safe - Exception-safe wrapper
3. MatchingHookResult - Result dataclass and serialization
4. _resolve_pool_task_path - Pool task path resolution
5. _log_adoption_to_tracker - DEGRADATION_TRACKER.md logging
6. _find_maintenance_log_insert_index - Maintenance log table parsing
7. Edge cases: missing files, invalid JSON, non-completed tasks, no templates
8. Gap detection integration
9. Error handling guarantees

Version: 1.0.0
"""

import json
import os
import pytest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch, MagicMock

from scripts.template_matching.a2a_integration import (
    MatchingHookResult,
    on_task_complete,
    on_task_complete_safe,
    _get_a2a_data_dir,
    _resolve_pool_task_path,
    _log_adoption_to_tracker,
    _find_maintenance_log_insert_index,
)
from scripts.template_matching.matching_engine import (
    TaskContext,
    TemplateMatch,
    MatchingResult,
)
from scripts.template_matching.template_loader import (
    MatchingSignals,
    Template,
)


# =============================================================================
# Helpers
# =============================================================================


_SENTINEL = object()


def make_template(
    template_id: str = "reports-task-completion-v1.0.0",
    category: str = "reports",
    status: str = "active",
    matching_signals: MatchingSignals = None,
) -> Template:
    """Helper to create Template instances for testing."""
    if matching_signals is None:
        matching_signals = MatchingSignals(
            task_keywords=["implementation", "create", "build"],
            operations=["create", "modify"],
            file_types=[".py"],
            agent_categories=["spec-*"],
            context_tags=["implementation"],
        )
    return Template(
        template_id=template_id,
        version="1.0.0",
        category=category,
        purpose="Test template",
        status=status,
        specialty_scope=["spec-*"],
        matching_signals=matching_signals,
        file_path=Path(f"/fake/path/{template_id}.md"),
    )


def make_completed_task_data(
    task_id: str = "pt-test-001",
    status: str = "completed",
    agent_id: str = "spec-impl",
) -> dict:
    """Helper to create a completed pool task JSON dict."""
    return {
        "id": task_id,
        "sprintId": "spr-test-001",
        "title": "Implement core matching engine module",
        "description": (
            "Create the core matching engine as a Python module. "
            "Implement scoring functions for task-template alignment."
        ),
        "input": "## Implementation Task\n\nBuild matching engine.",
        "status": status,
        "dependsOn": [],
        "fileScope": [
            "scripts/template_matching/matching_engine.py",
            "tests/test_matching_engine.py",
        ],
        "artifacts": [],
        "priority": 1,
        "estimatedComplexity": "medium",
        "tags": ["implementation", "matching", "engine"],
        "createdAt": "2026-02-09T10:00:00.000Z",
        "updatedAt": "2026-02-09T12:30:00.000Z",
        "claimedBy": agent_id,
        "claimedAt": "2026-02-09T10:05:00.000Z",
        "startedAt": "2026-02-09T10:05:30.000Z",
        "completedAt": "2026-02-09T12:30:00.000Z",
        "output": "Successfully implemented matching engine with 4 scoring functions.",
    }


# Sample DEGRADATION_TRACKER.md content for testing
SAMPLE_TRACKER_CONTENT = """\
# Template Degradation Dashboard

> Tracks degradation scores for all active templates.

**Last Calculated**: 2026-02-08T23:32:00Z
**Calculation Period**: 2026-02-01 to 2026-02-08

---

## Degradation Scores (Current Week)

### All Templates

| Template ID | Staleness | Accuracy | Adoption | Feedback | Composite | Status |
|-------------|-----------|----------|----------|----------|-----------|--------|
| reports-task-completion-v1.0.0 | 0 | 0 | 0 | 0 | **0** | Healthy |

---

## Maintenance Log

| Date | Action | Details |
|------|--------|---------|
| 2026-02-08 | Dashboard created | Initial setup with 3 templates |

---
"""

SAMPLE_TRACKER_NO_MAINTENANCE = """\
# Template Degradation Dashboard

**Last Calculated**: 2026-02-08T23:32:00Z

---

## Degradation Scores (Current Week)

No maintenance log section here.

---
"""


# =============================================================================
# MatchingHookResult Tests
# =============================================================================


class TestMatchingHookResult:
    """Tests for the MatchingHookResult class."""

    def test_default_creation(self):
        """Default result is success with no templates."""
        result = MatchingHookResult(task_id="pt-001")
        assert result.task_id == "pt-001"
        assert result.success is True
        assert result.assigned_templates == []
        assert result.gap_detected is False
        assert result.error is None
        assert result.match_count == 0
        assert result.best_score == 0.0

    def test_error_result(self):
        """Error result captures failure details."""
        result = MatchingHookResult(
            task_id="pt-001",
            success=False,
            error="File not found",
        )
        assert result.success is False
        assert result.error == "File not found"

    def test_to_dict_empty(self):
        """to_dict() works with no assigned templates."""
        result = MatchingHookResult(task_id="pt-001")
        d = result.to_dict()
        assert d["task_id"] == "pt-001"
        assert d["success"] is True
        assert d["assigned_templates"] == []
        assert d["gap_detected"] is False
        assert d["error"] is None
        assert d["match_count"] == 0
        assert d["best_score"] == 0.0

    def test_to_dict_with_templates(self):
        """to_dict() serializes assigned templates correctly."""
        template = make_template()
        task = TaskContext(
            task_id="pt-001",
            agent_id="spec-impl",
            agent_category="spec-*",
            description="Test",
            keywords=["test"],
            operations=["create"],
            files_touched=["file.py"],
            file_types=[".py"],
        )
        tm = TemplateMatch(
            template_id="reports-task-completion-v1.0.0",
            template=template,
            score=82.5,
            task=task,
        )
        result = MatchingHookResult(
            task_id="pt-001",
            assigned_templates=[tm],
            match_count=3,
            best_score=82.5,
        )
        d = result.to_dict()
        assert len(d["assigned_templates"]) == 1
        assert d["assigned_templates"][0]["template_id"] == "reports-task-completion-v1.0.0"
        assert d["assigned_templates"][0]["score"] == 82.5
        assert d["match_count"] == 3
        assert d["best_score"] == 82.5

    def test_to_dict_is_json_serializable(self):
        """to_dict() output can be serialized to JSON without errors."""
        result = MatchingHookResult(
            task_id="pt-001",
            best_score=75.123456,
        )
        serialized = json.dumps(result.to_dict())
        assert '"task_id": "pt-001"' in serialized
        # best_score should be rounded to 2 decimal places
        assert "75.12" in serialized


# =============================================================================
# Path Resolution Tests
# =============================================================================


class TestPathResolution:
    """Tests for A2A data directory and pool task path resolution."""

    def test_get_a2a_data_dir_default(self):
        """Default A2A data dir points to user home .claude directory."""
        with patch.dict(os.environ, {}, clear=True):
            # Remove A2A_DATA_DIR if set
            os.environ.pop("A2A_DATA_DIR", None)
            data_dir = _get_a2a_data_dir()
            assert "admem-a2a" in str(data_dir)
            assert "algotrendy-v6" in str(data_dir)

    def test_get_a2a_data_dir_from_env(self):
        """A2A_DATA_DIR env var overrides default path."""
        custom_path = "/custom/a2a/data"
        with patch.dict(os.environ, {"A2A_DATA_DIR": custom_path}):
            data_dir = _get_a2a_data_dir()
            # Compare as Path objects for platform-independent path comparison
            assert data_dir == Path(custom_path)

    def test_resolve_pool_task_path(self):
        """Pool task path resolves to {data_dir}/pool-tasks/{task_id}.json."""
        data_dir = Path("/test/a2a/data")
        path = _resolve_pool_task_path("pt-abc123", a2a_data_dir=data_dir)
        assert path == data_dir / "pool-tasks" / "pt-abc123.json"

    def test_resolve_pool_task_path_default_dir(self):
        """Pool task path uses default A2A dir when none specified."""
        with patch.dict(os.environ, {"A2A_DATA_DIR": "/env/data"}):
            path = _resolve_pool_task_path("pt-xyz")
            assert str(path) == str(Path("/env/data") / "pool-tasks" / "pt-xyz.json")


# =============================================================================
# Adoption Logging Tests
# =============================================================================


class TestAdoptionLogging:
    """Tests for logging adoption data to DEGRADATION_TRACKER.md."""

    def test_log_adoption_success(self, tmp_path):
        """Adoption entry is appended to Maintenance Log table."""
        tracker = tmp_path / "DEGRADATION_TRACKER.md"
        tracker.write_text(SAMPLE_TRACKER_CONTENT, encoding="utf-8")

        task = TaskContext(
            task_id="pt-001",
            agent_id="spec-impl",
            agent_category="spec-*",
            description="Test",
            keywords=["test"],
            operations=["create"],
            files_touched=["file.py"],
            file_types=[".py"],
        )
        template = make_template()
        tm = TemplateMatch(
            template_id="reports-task-completion-v1.0.0",
            template=template,
            score=82.5,
            task=task,
        )
        result = MatchingResult(
            task_id="pt-001",
            assigned_templates=[tm],
            all_scores=[tm],
            gap_detected=False,
        )

        success = _log_adoption_to_tracker(
            task_id="pt-001",
            matching_result=result,
            tracker_path=tracker,
        )
        assert success is True

        content = tracker.read_text(encoding="utf-8")
        assert "pt-001" in content
        assert "Template matching" in content
        assert "reports-task-completion-v1.0.0" in content
        assert "best_score=82.5" in content

    def test_log_adoption_gap_detected(self, tmp_path):
        """Gap detection is noted in the maintenance log entry."""
        tracker = tmp_path / "DEGRADATION_TRACKER.md"
        tracker.write_text(SAMPLE_TRACKER_CONTENT, encoding="utf-8")

        result = MatchingResult(
            task_id="pt-002",
            assigned_templates=[],
            all_scores=[],
            gap_detected=True,
        )

        success = _log_adoption_to_tracker(
            task_id="pt-002",
            matching_result=result,
            tracker_path=tracker,
        )
        assert success is True

        content = tracker.read_text(encoding="utf-8")
        assert "Template matching (GAP)" in content
        assert "(no match)" in content

    def test_log_adoption_missing_tracker(self, tmp_path):
        """Returns False when DEGRADATION_TRACKER.md does not exist."""
        missing_path = tmp_path / "nonexistent.md"
        result = MatchingResult(
            task_id="pt-003",
            assigned_templates=[],
            all_scores=[],
        )
        success = _log_adoption_to_tracker(
            task_id="pt-003",
            matching_result=result,
            tracker_path=missing_path,
        )
        assert success is False

    def test_log_adoption_no_maintenance_section(self, tmp_path):
        """Returns False when Maintenance Log section is missing."""
        tracker = tmp_path / "DEGRADATION_TRACKER.md"
        tracker.write_text(SAMPLE_TRACKER_NO_MAINTENANCE, encoding="utf-8")

        result = MatchingResult(
            task_id="pt-004",
            assigned_templates=[],
            all_scores=[],
        )
        success = _log_adoption_to_tracker(
            task_id="pt-004",
            matching_result=result,
            tracker_path=tracker,
        )
        assert success is False

    def test_log_adoption_updates_timestamp(self, tmp_path):
        """Last Calculated timestamp is updated after logging."""
        tracker = tmp_path / "DEGRADATION_TRACKER.md"
        tracker.write_text(SAMPLE_TRACKER_CONTENT, encoding="utf-8")

        result = MatchingResult(
            task_id="pt-005",
            assigned_templates=[],
            all_scores=[],
        )
        _log_adoption_to_tracker(
            task_id="pt-005",
            matching_result=result,
            tracker_path=tracker,
        )

        content = tracker.read_text(encoding="utf-8")
        # Original timestamp was 2026-02-08T23:32:00Z -- should be updated
        assert "2026-02-08T23:32:00Z" not in content
        assert "**Last Calculated**:" in content

    def test_log_adoption_multiple_entries(self, tmp_path):
        """Multiple adoption entries append correctly."""
        tracker = tmp_path / "DEGRADATION_TRACKER.md"
        tracker.write_text(SAMPLE_TRACKER_CONTENT, encoding="utf-8")

        for task_id in ["pt-a", "pt-b", "pt-c"]:
            result = MatchingResult(
                task_id=task_id,
                assigned_templates=[],
                all_scores=[],
            )
            _log_adoption_to_tracker(
                task_id=task_id,
                matching_result=result,
                tracker_path=tracker,
            )

        content = tracker.read_text(encoding="utf-8")
        assert "pt-a" in content
        assert "pt-b" in content
        assert "pt-c" in content


# =============================================================================
# _find_maintenance_log_insert_index Tests
# =============================================================================


class TestFindMaintenanceLogInsertIndex:
    """Tests for the maintenance log table index finder."""

    def test_finds_insert_after_last_row(self):
        """Inserts after the last data row in the table."""
        lines = SAMPLE_TRACKER_CONTENT.split("\n")
        idx = _find_maintenance_log_insert_index(lines)
        assert idx >= 0
        # The line before insert should be a table row
        assert lines[idx - 1].strip().startswith("|")

    def test_returns_negative_when_no_maintenance_section(self):
        """Returns -1 when Maintenance Log section is missing."""
        lines = SAMPLE_TRACKER_NO_MAINTENANCE.split("\n")
        idx = _find_maintenance_log_insert_index(lines)
        assert idx == -1

    def test_inserts_before_section_break(self):
        """Inserts before the --- section break after the table."""
        lines = SAMPLE_TRACKER_CONTENT.split("\n")
        idx = _find_maintenance_log_insert_index(lines)
        assert idx >= 0
        # The line at insert index should be "---" or empty
        # (insert BEFORE the break)
        remaining = lines[idx:]
        assert any(line.strip() == "---" for line in remaining[:3])

    def test_empty_table(self):
        """Handles a maintenance log with only the header row."""
        content = """\
## Maintenance Log

| Date | Action | Details |
|------|--------|---------|

---
"""
        lines = content.split("\n")
        idx = _find_maintenance_log_insert_index(lines)
        assert idx >= 0


# =============================================================================
# on_task_complete Tests
# =============================================================================


class TestOnTaskComplete:
    """Tests for the main integration hook."""

    def test_full_pipeline_success(self, tmp_path):
        """Full pipeline: load task -> build context -> match -> log -> return."""
        # Set up pool task file
        pool_tasks_dir = tmp_path / "pool-tasks"
        pool_tasks_dir.mkdir()
        task_data = make_completed_task_data()
        task_file = pool_tasks_dir / "pt-test-001.json"
        task_file.write_text(json.dumps(task_data), encoding="utf-8")

        # Set up tracker
        tracker = tmp_path / "DEGRADATION_TRACKER.md"
        tracker.write_text(SAMPLE_TRACKER_CONTENT, encoding="utf-8")

        # Set up a mock template directory with at least one template
        templates_dir = tmp_path / "templates" / "reports"
        templates_dir.mkdir(parents=True)
        template_content = """\
---
template_id: reports-task-completion-v1.0.0
version: "1.0.0"
purpose: "Task completion report"
status: active
specialty_scope:
  - spec-*
matching_signals:
  task_keywords: ["implementation", "create", "build", "matching", "engine"]
  operations: ["create", "modify"]
  file_types: [".py"]
  agent_categories: ["spec-*"]
  context_tags: ["implementation"]
  task_weight: 0.65
  agent_weight: 0.35
---

# Task Completion Report
"""
        template_file = templates_dir / "reports-task-completion-v1.0.0.md"
        template_file.write_text(template_content, encoding="utf-8")

        result = on_task_complete(
            task_id="pt-test-001",
            a2a_data_dir=tmp_path,
            templates_path=tmp_path / "templates",
            tracker_path=tracker,
        )

        assert result.success is True
        assert result.task_id == "pt-test-001"
        assert result.match_count >= 1
        assert result.best_score > 0

    def test_missing_task_file(self, tmp_path):
        """Returns error when pool task file does not exist."""
        result = on_task_complete(
            task_id="pt-nonexistent",
            a2a_data_dir=tmp_path,
        )
        assert result.success is False
        assert "not found" in result.error

    def test_invalid_json(self, tmp_path):
        """Returns error when pool task file contains invalid JSON."""
        pool_tasks_dir = tmp_path / "pool-tasks"
        pool_tasks_dir.mkdir()
        bad_file = pool_tasks_dir / "pt-bad.json"
        bad_file.write_text("{invalid json}", encoding="utf-8")

        result = on_task_complete(
            task_id="pt-bad",
            a2a_data_dir=tmp_path,
        )
        assert result.success is False
        assert "Invalid" in result.error or "JSON" in result.error

    def test_non_completed_task(self, tmp_path):
        """Returns error when task status is not 'completed'."""
        pool_tasks_dir = tmp_path / "pool-tasks"
        pool_tasks_dir.mkdir()
        task_data = make_completed_task_data(status="working")
        task_file = pool_tasks_dir / "pt-working.json"
        task_file.write_text(json.dumps(task_data), encoding="utf-8")

        result = on_task_complete(
            task_id="pt-working",
            a2a_data_dir=tmp_path,
        )
        assert result.success is False
        assert "not completed" in result.error

    def test_no_active_templates(self, tmp_path):
        """Returns success with warning when no templates found."""
        pool_tasks_dir = tmp_path / "pool-tasks"
        pool_tasks_dir.mkdir()
        task_data = make_completed_task_data()
        task_file = pool_tasks_dir / "pt-test-001.json"
        task_file.write_text(json.dumps(task_data), encoding="utf-8")

        # Point to empty templates directory
        empty_templates = tmp_path / "empty-templates"
        empty_templates.mkdir()

        result = on_task_complete(
            task_id="pt-test-001",
            a2a_data_dir=tmp_path,
            templates_path=empty_templates,
        )
        assert result.success is True
        assert result.error is not None
        assert "No active templates" in result.error

    def test_gap_detection_triggered(self, tmp_path):
        """Gap is detected and saved when best match is below threshold."""
        pool_tasks_dir = tmp_path / "pool-tasks"
        pool_tasks_dir.mkdir()
        task_data = make_completed_task_data()
        # Change description to something that won't match well
        task_data["description"] = "Deploy quantum encryption module to Mars satellite"
        task_data["tags"] = ["quantum", "mars", "satellite"]
        task_data["fileScope"] = ["quantum/entanglement.rs"]
        task_file = pool_tasks_dir / "pt-test-001.json"
        task_file.write_text(json.dumps(task_data), encoding="utf-8")

        # Set up tracker for adoption logging
        tracker = tmp_path / "DEGRADATION_TRACKER.md"
        tracker.write_text(SAMPLE_TRACKER_CONTENT, encoding="utf-8")

        # Create a template that won't match the quantum task
        templates_dir = tmp_path / "templates" / "reports"
        templates_dir.mkdir(parents=True)
        template_content = """\
---
template_id: reports-basic-v1.0.0
version: "1.0.0"
purpose: "Basic report"
status: active
specialty_scope:
  - ops-*
matching_signals:
  task_keywords: ["database", "migration", "schema"]
  operations: ["deploy"]
  file_types: [".sql"]
  agent_categories: ["ops-*"]
  context_tags: ["deployment"]
---

# Basic Report
"""
        (templates_dir / "reports-basic-v1.0.0.md").write_text(
            template_content, encoding="utf-8"
        )

        # Also set up GAP_TRACKER.md for gap persistence
        gap_tracker = tmp_path / "GAP_TRACKER.md"
        gap_tracker_content = """\
# Template Gap Tracker

## Active Gaps

| Gap ID | Keywords | Agent Category | Operations | File Types | Best Match | Count | First Seen | Status |
|--------|----------|----------------|------------|------------|------------|-------|------------|--------|
| *(no gaps yet)* | - | - | - | - | - | - | - | - |

---
"""
        gap_tracker.write_text(gap_tracker_content, encoding="utf-8")

        with patch(
            "scripts.template_matching.a2a_integration.save_gap"
        ) as mock_save_gap:
            mock_save_gap.return_value = True
            result = on_task_complete(
                task_id="pt-test-001",
                a2a_data_dir=tmp_path,
                templates_path=tmp_path / "templates",
                tracker_path=tracker,
                gap_threshold=90.0,  # High threshold to force gap detection
            )

        assert result.success is True
        assert result.gap_detected is True

    def test_tracker_logging_failure_is_nonfatal(self, tmp_path):
        """Matching still succeeds even if tracker logging fails."""
        pool_tasks_dir = tmp_path / "pool-tasks"
        pool_tasks_dir.mkdir()
        task_data = make_completed_task_data()
        task_file = pool_tasks_dir / "pt-test-001.json"
        task_file.write_text(json.dumps(task_data), encoding="utf-8")

        # Use mock templates to avoid YAML dependency issues
        mock_templates = [make_template()]

        with patch(
            "scripts.template_matching.a2a_integration.load_active_templates",
            return_value=mock_templates,
        ):
            with patch(
                "scripts.template_matching.a2a_integration._log_adoption_to_tracker",
                side_effect=IOError("Disk full"),
            ):
                result = on_task_complete(
                    task_id="pt-test-001",
                    a2a_data_dir=tmp_path,
                )

        # Should still succeed -- tracker failure is non-fatal
        assert result.success is True

    def test_result_contains_all_assigned_templates(self, tmp_path):
        """All templates above threshold are returned in assigned_templates."""
        pool_tasks_dir = tmp_path / "pool-tasks"
        pool_tasks_dir.mkdir()
        task_data = make_completed_task_data()
        task_file = pool_tasks_dir / "pt-test-001.json"
        task_file.write_text(json.dumps(task_data), encoding="utf-8")

        # Create two templates that should match well
        t1 = make_template(
            template_id="reports-task-completion-v1.0.0",
            matching_signals=MatchingSignals(
                task_keywords=["implementation", "create", "matching", "engine", "module"],
                operations=["create", "modify"],
                file_types=[".py"],
                agent_categories=["spec-*"],
                context_tags=["implementation"],
            ),
        )
        t2 = make_template(
            template_id="checklists-code-review-v1.0.0",
            category="checklists",
            matching_signals=MatchingSignals(
                task_keywords=["implementation", "create", "build", "code"],
                operations=["create", "test"],
                file_types=[".py"],
                agent_categories=["spec-*"],
                context_tags=["implementation"],
            ),
        )

        with patch(
            "scripts.template_matching.a2a_integration.load_active_templates",
            return_value=[t1, t2],
        ):
            with patch(
                "scripts.template_matching.a2a_integration._log_adoption_to_tracker",
                return_value=True,
            ):
                result = on_task_complete(
                    task_id="pt-test-001",
                    a2a_data_dir=tmp_path,
                    assignment_threshold=30.0,  # Low threshold so both match
                )

        assert result.success is True
        assert result.match_count == 2
        # At least one should be assigned at threshold 30
        assert len(result.assigned_templates) >= 1


# =============================================================================
# on_task_complete_safe Tests
# =============================================================================


class TestOnTaskCompleteSafe:
    """Tests for the exception-safe wrapper."""

    def test_returns_result_on_success(self, tmp_path):
        """Delegates to on_task_complete and returns its result."""
        pool_tasks_dir = tmp_path / "pool-tasks"
        pool_tasks_dir.mkdir()
        task_data = make_completed_task_data()
        task_file = pool_tasks_dir / "pt-test-001.json"
        task_file.write_text(json.dumps(task_data), encoding="utf-8")

        mock_templates = [make_template()]

        with patch(
            "scripts.template_matching.a2a_integration.load_active_templates",
            return_value=mock_templates,
        ):
            with patch(
                "scripts.template_matching.a2a_integration._log_adoption_to_tracker",
                return_value=True,
            ):
                result = on_task_complete_safe(
                    task_id="pt-test-001",
                    a2a_data_dir=tmp_path,
                )

        assert result.success is True

    def test_catches_unexpected_exception(self):
        """Catches unexpected exceptions and returns error result."""
        with patch(
            "scripts.template_matching.a2a_integration._resolve_pool_task_path",
            side_effect=RuntimeError("Unexpected crash"),
        ):
            result = on_task_complete_safe(task_id="pt-crash")

        assert result.success is False
        assert "Unexpected error" in result.error
        assert "RuntimeError" in result.error

    def test_does_not_catch_keyboard_interrupt(self):
        """KeyboardInterrupt is NOT caught (re-raised)."""
        with patch(
            "scripts.template_matching.a2a_integration._resolve_pool_task_path",
            side_effect=KeyboardInterrupt(),
        ):
            with pytest.raises(KeyboardInterrupt):
                on_task_complete_safe(task_id="pt-interrupt")

    def test_does_not_catch_system_exit(self):
        """SystemExit is NOT caught (re-raised)."""
        with patch(
            "scripts.template_matching.a2a_integration._resolve_pool_task_path",
            side_effect=SystemExit(1),
        ):
            with pytest.raises(SystemExit):
                on_task_complete_safe(task_id="pt-exit")

    def test_returns_error_for_missing_task(self):
        """Missing task file results in error, not exception."""
        result = on_task_complete_safe(
            task_id="pt-nonexistent",
            a2a_data_dir=Path("/nonexistent/path"),
        )
        assert result.success is False
        assert result.task_id == "pt-nonexistent"


# =============================================================================
# Edge Cases
# =============================================================================


class TestEdgeCases:
    """Edge case tests for robustness."""

    def test_empty_task_id(self, tmp_path):
        """Empty task_id is handled gracefully."""
        result = on_task_complete(
            task_id="",
            a2a_data_dir=tmp_path,
        )
        assert result.success is False

    def test_task_with_no_description(self, tmp_path):
        """Task with empty description still processes."""
        pool_tasks_dir = tmp_path / "pool-tasks"
        pool_tasks_dir.mkdir()
        task_data = make_completed_task_data()
        task_data["description"] = ""
        task_data["title"] = "Minimal task"
        task_file = pool_tasks_dir / "pt-minimal.json"
        task_file.write_text(json.dumps(task_data), encoding="utf-8")

        mock_templates = [make_template()]

        with patch(
            "scripts.template_matching.a2a_integration.load_active_templates",
            return_value=mock_templates,
        ):
            with patch(
                "scripts.template_matching.a2a_integration._log_adoption_to_tracker",
                return_value=True,
            ):
                result = on_task_complete(
                    task_id="pt-minimal",
                    a2a_data_dir=tmp_path,
                )

        assert result.success is True

    def test_task_with_no_file_scope(self, tmp_path):
        """Task with empty fileScope still processes."""
        pool_tasks_dir = tmp_path / "pool-tasks"
        pool_tasks_dir.mkdir()
        task_data = make_completed_task_data()
        task_data["fileScope"] = []
        task_file = pool_tasks_dir / "pt-nofiles.json"
        task_file.write_text(json.dumps(task_data), encoding="utf-8")

        mock_templates = [make_template()]

        with patch(
            "scripts.template_matching.a2a_integration.load_active_templates",
            return_value=mock_templates,
        ):
            with patch(
                "scripts.template_matching.a2a_integration._log_adoption_to_tracker",
                return_value=True,
            ):
                result = on_task_complete(
                    task_id="pt-nofiles",
                    a2a_data_dir=tmp_path,
                )

        assert result.success is True

    def test_custom_thresholds(self, tmp_path):
        """Custom assignment and gap thresholds are respected."""
        pool_tasks_dir = tmp_path / "pool-tasks"
        pool_tasks_dir.mkdir()
        task_data = make_completed_task_data()
        task_file = pool_tasks_dir / "pt-test-001.json"
        task_file.write_text(json.dumps(task_data), encoding="utf-8")

        mock_templates = [make_template()]

        with patch(
            "scripts.template_matching.a2a_integration.load_active_templates",
            return_value=mock_templates,
        ):
            with patch(
                "scripts.template_matching.a2a_integration._log_adoption_to_tracker",
                return_value=True,
            ):
                # Very high assignment threshold -- nothing should be assigned
                result = on_task_complete(
                    task_id="pt-test-001",
                    a2a_data_dir=tmp_path,
                    assignment_threshold=99.0,
                )

        assert result.success is True
        assert len(result.assigned_templates) == 0

    def test_gap_save_failure_is_nonfatal(self, tmp_path):
        """Gap persistence failure does not break the pipeline."""
        pool_tasks_dir = tmp_path / "pool-tasks"
        pool_tasks_dir.mkdir()
        task_data = make_completed_task_data()
        task_file = pool_tasks_dir / "pt-test-001.json"
        task_file.write_text(json.dumps(task_data), encoding="utf-8")

        mock_templates = [make_template(
            matching_signals=MatchingSignals(
                task_keywords=["unrelated"],
                operations=["unrelated"],
                file_types=[".go"],
                agent_categories=["ops-*"],
            ),
        )]

        with patch(
            "scripts.template_matching.a2a_integration.load_active_templates",
            return_value=mock_templates,
        ):
            with patch(
                "scripts.template_matching.a2a_integration._log_adoption_to_tracker",
                return_value=True,
            ):
                with patch(
                    "scripts.template_matching.a2a_integration.save_gap",
                    side_effect=IOError("Cannot write"),
                ):
                    result = on_task_complete(
                        task_id="pt-test-001",
                        a2a_data_dir=tmp_path,
                        gap_threshold=99.0,  # Force gap detection
                    )

        # Pipeline should still succeed despite gap save failure
        assert result.success is True
