"""
Unit tests for the Enhancement Detector Module.

Tests cover:
1. WeakMatchRecord — serialization, deserialization, defaults
2. EnhancementRequest — serialization, defaults, A2A format
3. record_weak_match() — JSONL persistence
4. load_weak_matches() — reading and parsing JSONL tracker
5. load_weak_matches_for_template() — filtered loading
6. detect_enhancement_needed() — weak zone detection and trigger logic
7. _build_enhancement_request() — missing keyword/category analysis
8. trigger_template_enhancement() — A2A sending and tracker update
9. _update_enhancement_candidates() — GAP_TRACKER.md table operations
10. run_enhancement_check() — full pipeline integration
11. Edge cases (empty results, boundary scores, no missing keywords)

Version: 1.0.0
"""

import json
import pytest
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from unittest.mock import patch, MagicMock
from dataclasses import dataclass, field

from scripts.template_matching.matching_engine import (
    MatchingResult,
    TaskContext,
    TemplateMatch,
)
from scripts.template_matching.template_loader import (
    MatchingSignals,
    Template,
)
from scripts.template_matching.enhancement_detector import (
    WeakMatchRecord,
    EnhancementRequest,
    detect_enhancement_needed,
    trigger_template_enhancement,
    run_enhancement_check,
    record_weak_match,
    load_weak_matches,
    load_weak_matches_for_template,
    _build_enhancement_request,
    _default_file_sender,
    _update_enhancement_candidates,
    _replace_enhancement_row,
    _append_enhancement_row,
    ENHANCEMENT_FLOOR,
    ENHANCEMENT_CEILING,
    ENHANCEMENT_TRIGGER_COUNT,
    CATEGORY_ENHANCEMENT_CEILINGS,
    A2A_OUTBOX_DIR,
)


# =============================================================================
# Helpers
# =============================================================================


def make_template(
    template_id: str = "reports-sprint-completion-v1.0.0",
    category: str = "reports",
    keywords: Optional[List[str]] = None,
    agent_categories: Optional[List[str]] = None,
    operations: Optional[List[str]] = None,
) -> Template:
    """Helper to create Template instances for testing."""
    if keywords is None:
        keywords = ["sprint", "completion", "summary"]
    if agent_categories is None:
        agent_categories = ["spec-*"]
    if operations is None:
        operations = ["create", "review"]

    signals = MatchingSignals(
        task_keywords=keywords,
        agent_categories=agent_categories,
        operations=operations,
        file_types=[".py", ".md"],
        context_tags=["implementation"],
    )

    return Template(
        template_id=template_id,
        version="1.0.0",
        category=category,
        purpose="Test template for enhancement detector tests",
        status="active",
        specialty_scope=agent_categories,
        matching_signals=signals,
        file_path=Path(f"templates/{category}/{template_id}.md"),
    )


def make_task(
    task_id: str = "TASK-001",
    agent_id: str = "spec-impl",
    agent_category: str = "spec-*",
    keywords: Optional[List[str]] = None,
    operations: Optional[List[str]] = None,
) -> TaskContext:
    """Helper to create TaskContext instances for testing."""
    if keywords is None:
        keywords = ["implement", "testing", "middleware", "deployment"]
    if operations is None:
        operations = ["create", "test"]

    return TaskContext(
        task_id=task_id,
        agent_id=agent_id,
        agent_category=agent_category,
        description="Test task description",
        keywords=keywords,
        operations=operations,
        files_touched=["src/test.py"],
        file_types=[".py"],
        sprint_phase="implementation",
    )


def make_template_match(
    template_id: str = "reports-sprint-completion-v1.0.0",
    score: float = 55.0,
    task: Optional[TaskContext] = None,
    template: Optional[Template] = None,
) -> TemplateMatch:
    """Helper to create TemplateMatch instances for testing."""
    if task is None:
        task = make_task()
    if template is None:
        template = make_template(template_id=template_id)

    return TemplateMatch(
        template_id=template_id,
        template=template,
        score=score,
        task=task,
    )


def make_matching_result(
    matches: Optional[List[TemplateMatch]] = None,
    task_id: str = "TASK-001",
) -> MatchingResult:
    """Helper to create MatchingResult instances for testing."""
    if matches is None:
        matches = [make_template_match()]

    return MatchingResult(
        task_id=task_id,
        assigned_templates=[m for m in matches if m.score >= 65],
        all_scores=matches,
        gap_detected=all(m.score < 50 for m in matches),
    )


def make_tracker_content(
    enhancement_rows: Optional[List[str]] = None,
) -> str:
    """Build a minimal GAP_TRACKER.md content for testing."""
    header = """# Template Gap Tracker

**Last Updated**: 2026-02-13T00:00:00Z
**Gap Threshold**: < 50

---

## Active Gaps

| Gap ID | Keywords | Agent Category | Operations | File Types | Best Match | Count | First Seen | Status |
|--------|----------|----------------|------------|------------|------------|-------|------------|--------|
| *(no gaps yet)* | - | - | - | - | - | - | - | - |

---

## Enhancement Candidates

Templates that match but score weakly (50-65) accumulate here.
After 3+ weak matches, enhancement is triggered.

| Template ID | Weak Match Count | Avg Score | Missing Keywords | Last Weak Match | Status |
|-------------|------------------|-----------|------------------|-----------------|--------|
"""
    if not enhancement_rows:
        header += "| *(none yet)* | - | - | - | - | - |\n"
    else:
        for row in enhancement_rows:
            header += row + "\n"

    header += """
---

## Creation Triggers (History)
"""
    return header


# =============================================================================
# Tests: WeakMatchRecord
# =============================================================================


class TestWeakMatchRecord:
    """Tests for WeakMatchRecord dataclass."""

    def test_basic_creation(self):
        """WeakMatchRecord should have all required fields."""
        record = WeakMatchRecord(
            template_id="tmpl-001",
            task_id="TASK-001",
            score=55.0,
            task_keywords=["impl", "test"],
            agent_category="spec-*",
            operations=["create"],
        )
        assert record.template_id == "tmpl-001"
        assert record.score == 55.0
        assert record.recorded_at != ""

    def test_to_dict(self):
        """to_dict should produce JSON-serializable output."""
        record = WeakMatchRecord(
            template_id="tmpl-001",
            task_id="TASK-001",
            score=55.123,
            task_keywords=["impl"],
            agent_category="spec-*",
            operations=["create"],
            recorded_at="2026-02-13T10:00:00",
        )
        d = record.to_dict()
        assert d["template_id"] == "tmpl-001"
        assert d["score"] == 55.12  # Rounded to 2 decimal places
        assert d["recorded_at"] == "2026-02-13T10:00:00"
        # Verify JSON-serializable
        json.dumps(d)

    def test_from_dict(self):
        """from_dict should reconstruct a WeakMatchRecord from a dict."""
        data = {
            "template_id": "tmpl-002",
            "task_id": "TASK-002",
            "score": 60.5,
            "task_keywords": ["deploy", "monitor"],
            "agent_category": "ops-*",
            "operations": ["deploy"],
            "recorded_at": "2026-02-13T12:00:00",
        }
        record = WeakMatchRecord.from_dict(data)
        assert record.template_id == "tmpl-002"
        assert record.score == 60.5
        assert record.task_keywords == ["deploy", "monitor"]

    def test_from_dict_missing_optional_fields(self):
        """from_dict should handle missing optional fields gracefully."""
        data = {
            "template_id": "tmpl-003",
            "task_id": "TASK-003",
            "score": 52.0,
        }
        record = WeakMatchRecord.from_dict(data)
        assert record.template_id == "tmpl-003"
        assert record.task_keywords == []
        assert record.agent_category == ""

    def test_roundtrip(self):
        """to_dict -> from_dict should preserve all fields."""
        original = WeakMatchRecord(
            template_id="tmpl-rt",
            task_id="TASK-RT",
            score=57.5,
            task_keywords=["alpha", "beta"],
            agent_category="util-*",
            operations=["create", "modify"],
            recorded_at="2026-02-13T10:00:00",
        )
        restored = WeakMatchRecord.from_dict(original.to_dict())
        assert restored.template_id == original.template_id
        assert restored.task_id == original.task_id
        assert restored.score == 57.5  # Rounded from 57.5
        assert restored.agent_category == original.agent_category


# =============================================================================
# Tests: EnhancementRequest
# =============================================================================


class TestEnhancementRequest:
    """Tests for EnhancementRequest dataclass."""

    def test_defaults(self):
        """Default values should be set correctly."""
        req = EnhancementRequest()
        assert req.to_agent == "template-specialist"
        assert req.request_type == "enhance"
        assert req.template_id == ""
        assert req.created_at != ""

    def test_to_dict(self):
        """to_dict should produce JSON-serializable output."""
        req = EnhancementRequest(
            template_id="tmpl-001",
            weak_match_count=5,
            avg_weak_score=58.333,
            missing_keywords=["deploy", "monitoring"],
            missing_categories=["ops-*"],
        )
        d = req.to_dict()
        assert d["request_type"] == "enhance"
        assert d["template_id"] == "tmpl-001"
        assert d["avg_weak_score"] == 58.33  # Rounded
        assert d["missing_keywords"] == ["deploy", "monitoring"]
        # Verify JSON-serializable
        json.dumps(d)

    def test_custom_created_at(self):
        """Custom created_at should be preserved."""
        req = EnhancementRequest(created_at="2026-01-01T00:00:00")
        assert req.created_at == "2026-01-01T00:00:00"


# =============================================================================
# Tests: record_weak_match() / load_weak_matches()
# =============================================================================


class TestWeakMatchTracking:
    """Tests for JSONL-based weak match persistence."""

    def test_record_and_load(self, tmp_path):
        """Records should be persistable and loadable via JSONL."""
        tracker = tmp_path / "weak_tracker.jsonl"

        record1 = WeakMatchRecord(
            template_id="tmpl-001",
            task_id="TASK-001",
            score=55.0,
            task_keywords=["alpha"],
            agent_category="spec-*",
            operations=["create"],
        )
        record2 = WeakMatchRecord(
            template_id="tmpl-001",
            task_id="TASK-002",
            score=60.0,
            task_keywords=["beta"],
            agent_category="spec-*",
            operations=["test"],
        )

        assert record_weak_match(record1, tracker_path=tracker) is True
        assert record_weak_match(record2, tracker_path=tracker) is True

        loaded = load_weak_matches(tracker_path=tracker)
        assert len(loaded) == 2
        assert loaded[0].template_id == "tmpl-001"
        assert loaded[1].task_id == "TASK-002"

    def test_load_empty_file(self, tmp_path):
        """Loading from a nonexistent file should return empty list."""
        tracker = tmp_path / "nonexistent.jsonl"
        loaded = load_weak_matches(tracker_path=tracker)
        assert loaded == []

    def test_load_corrupted_line(self, tmp_path):
        """Corrupted JSONL lines should be skipped with a warning."""
        tracker = tmp_path / "corrupted.jsonl"
        tracker.write_text(
            '{"template_id":"tmpl-001","task_id":"T1","score":55}\n'
            'NOT_JSON_LINE\n'
            '{"template_id":"tmpl-002","task_id":"T2","score":60}\n',
            encoding="utf-8",
        )
        loaded = load_weak_matches(tracker_path=tracker)
        assert len(loaded) == 2  # Corrupted line skipped

    def test_load_for_specific_template(self, tmp_path):
        """load_weak_matches_for_template should filter by template_id."""
        tracker = tmp_path / "tracker.jsonl"

        for i, tmpl_id in enumerate(["tmpl-A", "tmpl-B", "tmpl-A", "tmpl-C"]):
            record = WeakMatchRecord(
                template_id=tmpl_id,
                task_id=f"TASK-{i}",
                score=55.0,
                task_keywords=["kw"],
                agent_category="spec-*",
                operations=["create"],
            )
            record_weak_match(record, tracker_path=tracker)

        filtered = load_weak_matches_for_template("tmpl-A", tracker_path=tracker)
        assert len(filtered) == 2
        assert all(r.template_id == "tmpl-A" for r in filtered)

    def test_record_creates_directory(self, tmp_path):
        """record_weak_match should create parent directories if needed."""
        tracker = tmp_path / "nested" / "dir" / "tracker.jsonl"
        record = WeakMatchRecord(
            template_id="tmpl-001",
            task_id="TASK-001",
            score=55.0,
            task_keywords=[],
            agent_category="",
            operations=[],
        )
        assert record_weak_match(record, tracker_path=tracker) is True
        assert tracker.exists()

    def test_empty_jsonl_lines_skipped(self, tmp_path):
        """Empty lines in JSONL should be silently skipped."""
        tracker = tmp_path / "with_blanks.jsonl"
        tracker.write_text(
            '\n\n{"template_id":"tmpl-001","task_id":"T1","score":55}\n\n',
            encoding="utf-8",
        )
        loaded = load_weak_matches(tracker_path=tracker)
        assert len(loaded) == 1


# =============================================================================
# Tests: detect_enhancement_needed()
# =============================================================================


class TestDetectEnhancementNeeded:
    """Tests for the detect_enhancement_needed() function."""

    def test_no_weak_matches_returns_empty(self, tmp_path):
        """If no templates score in the weak zone, return empty list."""
        tracker = tmp_path / "tracker.jsonl"
        match_high = make_template_match(score=80.0)
        match_low = make_template_match(
            template_id="tmpl-low", score=30.0,
            template=make_template(template_id="tmpl-low"),
        )
        result = make_matching_result(matches=[match_high, match_low])
        task = make_task()

        requests = detect_enhancement_needed(result, task, tracker_path=tracker)
        assert requests == []

    def test_weak_match_below_trigger_count(self, tmp_path):
        """Weak matches below trigger count should not produce requests."""
        tracker = tmp_path / "tracker.jsonl"
        match = make_template_match(score=55.0)
        result = make_matching_result(matches=[match])
        task = make_task()

        # Only 1 weak match (trigger count is 3)
        requests = detect_enhancement_needed(result, task, tracker_path=tracker)
        assert requests == []

    def test_triggers_after_enough_weak_matches(self, tmp_path):
        """After 3+ weak matches for a template, enhancement should trigger."""
        tracker = tmp_path / "tracker.jsonl"
        template = make_template(
            template_id="tmpl-weak",
            keywords=["sprint", "completion"],
            agent_categories=["spec-*"],
        )

        # Pre-seed 2 weak matches
        for i in range(2):
            record = WeakMatchRecord(
                template_id="tmpl-weak",
                task_id=f"TASK-PREV-{i}",
                score=55.0 + i,
                task_keywords=["implement", "testing", "deployment"],
                agent_category="spec-*",
                operations=["create"],
            )
            record_weak_match(record, tracker_path=tracker)

        # Third weak match comes from the current matching result
        match = make_template_match(
            template_id="tmpl-weak",
            score=58.0,
            template=template,
        )
        result = make_matching_result(matches=[match])
        task = make_task(
            keywords=["implement", "testing", "middleware", "deployment"],
        )

        requests = detect_enhancement_needed(result, task, tracker_path=tracker)
        assert len(requests) == 1
        assert requests[0].template_id == "tmpl-weak"
        assert requests[0].weak_match_count == 3

    def test_identifies_missing_keywords(self, tmp_path):
        """Enhancement request should list keywords missing from the template."""
        tracker = tmp_path / "tracker.jsonl"
        template = make_template(
            template_id="tmpl-missing-kw",
            keywords=["sprint"],  # Only has "sprint"
            agent_categories=["spec-*"],
        )

        # Pre-seed with 2 records that have keywords not in template
        for i in range(2):
            record = WeakMatchRecord(
                template_id="tmpl-missing-kw",
                task_id=f"TASK-PREV-{i}",
                score=55.0,
                task_keywords=["deploy", "monitoring"],
                agent_category="spec-*",
                operations=["create"],
            )
            record_weak_match(record, tracker_path=tracker)

        match = make_template_match(
            template_id="tmpl-missing-kw",
            score=52.0,
            template=template,
        )
        result = make_matching_result(matches=[match])
        task = make_task(keywords=["deploy", "monitoring", "observability"])

        requests = detect_enhancement_needed(result, task, tracker_path=tracker)
        assert len(requests) == 1
        # "deploy", "monitoring", "observability" are all missing from template (which only has "sprint")
        assert "deploy" in requests[0].missing_keywords
        assert "monitoring" in requests[0].missing_keywords

    def test_identifies_missing_agent_categories(self, tmp_path):
        """Enhancement request should list agent categories missing from template."""
        tracker = tmp_path / "tracker.jsonl"
        template = make_template(
            template_id="tmpl-missing-cat",
            keywords=["deploy", "monitoring"],
            agent_categories=["spec-*"],  # Only spec agents
        )

        # Pre-seed with ops agent weak matches
        for i in range(2):
            record = WeakMatchRecord(
                template_id="tmpl-missing-cat",
                task_id=f"TASK-PREV-{i}",
                score=55.0,
                task_keywords=["deploy", "monitoring"],
                agent_category="ops-*",  # Different category
                operations=["deploy"],
            )
            record_weak_match(record, tracker_path=tracker)

        match = make_template_match(
            template_id="tmpl-missing-cat",
            score=53.0,
            template=template,
        )
        result = make_matching_result(matches=[match])
        task = make_task(
            agent_category="ops-*",
            keywords=["deploy", "monitoring"],
        )

        requests = detect_enhancement_needed(result, task, tracker_path=tracker)
        assert len(requests) == 1
        assert "ops-*" in requests[0].missing_categories

    def test_no_request_when_nothing_missing(self, tmp_path):
        """If template already covers all keywords/categories, no request."""
        tracker = tmp_path / "tracker.jsonl"
        template = make_template(
            template_id="tmpl-complete",
            keywords=["implement", "testing", "middleware", "deployment"],
            agent_categories=["spec-*"],
        )

        # Pre-seed with matches that only use keywords the template already has
        for i in range(2):
            record = WeakMatchRecord(
                template_id="tmpl-complete",
                task_id=f"TASK-PREV-{i}",
                score=55.0,
                task_keywords=["implement", "testing"],
                agent_category="spec-*",
                operations=["create"],
            )
            record_weak_match(record, tracker_path=tracker)

        match = make_template_match(
            template_id="tmpl-complete",
            score=58.0,
            template=template,
        )
        result = make_matching_result(matches=[match])
        task = make_task(
            keywords=["implement", "testing"],
            operations=["create"],
        )

        requests = detect_enhancement_needed(result, task, tracker_path=tracker)
        # No request because template already covers all keywords and categories
        assert requests == []

    def test_custom_floor_ceiling(self, tmp_path):
        """Custom floor and ceiling should be respected."""
        tracker = tmp_path / "tracker.jsonl"
        template = make_template(template_id="tmpl-custom")

        # Pre-seed 2 matches in custom range
        for i in range(2):
            record = WeakMatchRecord(
                template_id="tmpl-custom",
                task_id=f"TASK-PREV-{i}",
                score=72.0,
                task_keywords=["implement"],
                agent_category="spec-*",
                operations=["create"],
            )
            record_weak_match(record, tracker_path=tracker)

        match = make_template_match(
            template_id="tmpl-custom",
            score=73.0,
            template=template,
        )
        result = make_matching_result(matches=[match])
        task = make_task(keywords=["implement", "middleware", "deployment"])

        # Default floor/ceiling (50-65) should NOT detect 73 as weak
        requests_default = detect_enhancement_needed(result, task, tracker_path=tracker)
        assert requests_default == []

        # Custom floor=70, ceiling=80 SHOULD detect 73 as weak
        # But need fresh tracker since the 73 wasn't recorded yet in default range
        tracker2 = tmp_path / "tracker2.jsonl"
        for i in range(3):
            record = WeakMatchRecord(
                template_id="tmpl-custom",
                task_id=f"TASK-C-{i}",
                score=73.0,
                task_keywords=["implement", "middleware"],
                agent_category="spec-*",
                operations=["create"],
            )
            record_weak_match(record, tracker_path=tracker2)

        requests_custom = detect_enhancement_needed(
            result, task,
            tracker_path=tracker2,
            floor=70, ceiling=80,
            trigger_count=3,
        )
        # 3 records + 1 new = 4 total, but the new one needs to be in range too
        # The match score is 73 which is in [70, 80), so it gets recorded
        # After recording: 4 total, >= trigger_count of 3
        assert len(requests_custom) >= 1

    def test_boundary_score_at_floor(self, tmp_path):
        """Score exactly at floor should be included in weak zone."""
        tracker = tmp_path / "tracker.jsonl"
        template = make_template(
            template_id="tmpl-floor",
            keywords=["sprint"],
            agent_categories=["spec-*"],
        )

        for i in range(2):
            record = WeakMatchRecord(
                template_id="tmpl-floor",
                task_id=f"TASK-PREV-{i}",
                score=50.0,
                task_keywords=["deploy"],
                agent_category="spec-*",
                operations=["create"],
            )
            record_weak_match(record, tracker_path=tracker)

        match = make_template_match(
            template_id="tmpl-floor",
            score=50.0,  # Exactly at floor
            template=template,
        )
        result = make_matching_result(matches=[match])
        task = make_task(keywords=["deploy"])

        requests = detect_enhancement_needed(result, task, tracker_path=tracker)
        assert len(requests) == 1

    def test_boundary_score_at_ceiling_excluded(self, tmp_path):
        """Score exactly at ceiling should NOT be in weak zone."""
        tracker = tmp_path / "tracker.jsonl"
        match = make_template_match(score=65.0)  # Exactly at ceiling
        result = make_matching_result(matches=[match])
        task = make_task()

        requests = detect_enhancement_needed(result, task, tracker_path=tracker)
        assert requests == []

    def test_multiple_templates_in_weak_zone(self, tmp_path):
        """Multiple templates can trigger enhancement in the same result."""
        tracker = tmp_path / "tracker.jsonl"
        template_a = make_template(
            template_id="tmpl-A",
            keywords=["sprint"],
            agent_categories=["spec-*"],
        )
        template_b = make_template(
            template_id="tmpl-B",
            keywords=["review"],
            agent_categories=["spec-*"],
        )

        # Pre-seed 2 records for each template
        for tmpl_id in ["tmpl-A", "tmpl-B"]:
            for i in range(2):
                record = WeakMatchRecord(
                    template_id=tmpl_id,
                    task_id=f"TASK-{tmpl_id}-{i}",
                    score=55.0,
                    task_keywords=["deploy", "monitoring"],
                    agent_category="spec-*",
                    operations=["create"],
                )
                record_weak_match(record, tracker_path=tracker)

        match_a = make_template_match(
            template_id="tmpl-A", score=55.0, template=template_a,
        )
        match_b = make_template_match(
            template_id="tmpl-B", score=58.0, template=template_b,
        )
        result = make_matching_result(matches=[match_a, match_b])
        task = make_task(keywords=["deploy", "monitoring"])

        requests = detect_enhancement_needed(result, task, tracker_path=tracker)
        template_ids = [r.template_id for r in requests]
        assert "tmpl-A" in template_ids
        assert "tmpl-B" in template_ids


# =============================================================================
# Tests: _build_enhancement_request()
# =============================================================================


class TestBuildEnhancementRequest:
    """Tests for _build_enhancement_request()."""

    def test_computes_missing_keywords(self):
        """Should identify keywords in tasks but not in template."""
        template = make_template(
            template_id="tmpl-001",
            keywords=["sprint", "completion"],
        )
        match = make_template_match(
            template_id="tmpl-001",
            score=55.0,
            template=template,
        )
        records = [
            WeakMatchRecord(
                template_id="tmpl-001",
                task_id=f"T-{i}",
                score=55.0,
                task_keywords=["deploy", "monitoring", "sprint"],
                agent_category="spec-*",
                operations=["create"],
            )
            for i in range(3)
        ]

        request = _build_enhancement_request(match, records)
        assert request is not None
        assert "deploy" in request.missing_keywords
        assert "monitoring" in request.missing_keywords
        # "sprint" is in the template so should NOT be missing
        assert "sprint" not in request.missing_keywords

    def test_computes_missing_categories(self):
        """Should identify agent categories in tasks but not in template."""
        template = make_template(
            template_id="tmpl-001",
            agent_categories=["spec-*"],
        )
        match = make_template_match(
            template_id="tmpl-001",
            score=55.0,
            template=template,
        )
        records = [
            WeakMatchRecord(
                template_id="tmpl-001",
                task_id=f"T-{i}",
                score=55.0,
                task_keywords=["deploy"],
                agent_category="ops-*",
                operations=["deploy"],
            )
            for i in range(3)
        ]

        request = _build_enhancement_request(match, records)
        assert request is not None
        assert "ops-*" in request.missing_categories

    def test_returns_none_when_nothing_missing(self):
        """Should return None if template already covers everything."""
        template = make_template(
            template_id="tmpl-covered",
            keywords=["deploy", "monitoring"],
            agent_categories=["spec-*"],
        )
        match = make_template_match(
            template_id="tmpl-covered",
            score=55.0,
            template=template,
        )
        records = [
            WeakMatchRecord(
                template_id="tmpl-covered",
                task_id=f"T-{i}",
                score=55.0,
                task_keywords=["deploy", "monitoring"],
                agent_category="spec-*",
                operations=["create"],
            )
            for i in range(3)
        ]

        request = _build_enhancement_request(match, records)
        assert request is None

    def test_computes_avg_weak_score(self):
        """Average weak score should be correctly calculated."""
        template = make_template(
            template_id="tmpl-avg",
            keywords=["sprint"],
        )
        match = make_template_match(
            template_id="tmpl-avg",
            score=55.0,
            template=template,
        )
        records = [
            WeakMatchRecord(
                template_id="tmpl-avg",
                task_id=f"T-{i}",
                score=score,
                task_keywords=["deploy"],
                agent_category="spec-*",
                operations=["create"],
            )
            for i, score in enumerate([50.0, 55.0, 60.0])
        ]

        request = _build_enhancement_request(match, records)
        assert request is not None
        assert request.avg_weak_score == 55.0

    def test_case_insensitive_keyword_comparison(self):
        """Keyword comparison should be case-insensitive."""
        template = make_template(
            template_id="tmpl-case",
            keywords=["Deploy", "Monitoring"],  # Mixed case
        )
        match = make_template_match(
            template_id="tmpl-case",
            score=55.0,
            template=template,
        )
        records = [
            WeakMatchRecord(
                template_id="tmpl-case",
                task_id=f"T-{i}",
                score=55.0,
                task_keywords=["deploy", "monitoring"],  # Lowercase
                agent_category="spec-*",
                operations=["create"],
            )
            for i in range(3)
        ]

        request = _build_enhancement_request(match, records)
        # Keywords should match case-insensitively, so nothing missing
        assert request is None


# =============================================================================
# Tests: trigger_template_enhancement()
# =============================================================================


class TestTriggerTemplateEnhancement:
    """Tests for trigger_template_enhancement()."""

    def test_sends_via_custom_sender(self):
        """Should use the custom sender when provided."""
        sent_requests = []

        def capture_sender(request_dict):
            sent_requests.append(request_dict)
            return True

        request = EnhancementRequest(
            template_id="tmpl-001",
            weak_match_count=3,
            avg_weak_score=55.0,
            missing_keywords=["deploy"],
        )

        success = trigger_template_enhancement(
            request=request,
            sender=capture_sender,
            update_tracker=False,
        )
        assert success is True
        assert len(sent_requests) == 1
        assert sent_requests[0]["request_type"] == "enhance"
        assert sent_requests[0]["template_id"] == "tmpl-001"

    def test_returns_false_on_sender_failure(self):
        """Should return False when the sender returns failure."""
        def failing_sender(request_dict):
            return False

        request = EnhancementRequest(template_id="tmpl-001")
        success = trigger_template_enhancement(
            request=request,
            sender=failing_sender,
            update_tracker=False,
        )
        assert success is False

    def test_returns_false_on_sender_exception(self):
        """Should return False when the sender raises an exception."""
        def exploding_sender(request_dict):
            raise IOError("Network error")

        request = EnhancementRequest(template_id="tmpl-001")
        success = trigger_template_enhancement(
            request=request,
            sender=exploding_sender,
            update_tracker=False,
        )
        assert success is False

    def test_rejects_empty_template_id(self):
        """Should reject requests with no template_id."""
        request = EnhancementRequest(template_id="")
        success = trigger_template_enhancement(
            request=request,
            sender=lambda d: True,
            update_tracker=False,
        )
        assert success is False

    def test_updates_gap_tracker(self, tmp_path):
        """Should update the Enhancement Candidates table in GAP_TRACKER.md."""
        tracker = tmp_path / "GAP_TRACKER.md"
        tracker.write_text(make_tracker_content(), encoding="utf-8")

        request = EnhancementRequest(
            template_id="tmpl-001",
            weak_match_count=3,
            avg_weak_score=56.5,
            missing_keywords=["deploy", "monitoring"],
        )

        success = trigger_template_enhancement(
            request=request,
            sender=lambda d: True,
            update_tracker=True,
            tracker_path=tracker,
        )
        assert success is True

        content = tracker.read_text(encoding="utf-8")
        assert "tmpl-001" in content
        assert "enhancement_triggered" in content

    def test_default_file_sender(self, tmp_path):
        """Default file sender should write JSON to the outbox directory."""
        outbox = tmp_path / "outbox"

        with patch(
            "scripts.template_matching.enhancement_detector.A2A_OUTBOX_DIR",
            outbox,
        ):
            request_dict = {
                "to_agent": "template-specialist",
                "request_type": "enhance",
                "template_id": "tmpl-001",
            }
            success = _default_file_sender(request_dict)
            assert success is True

            files = list(outbox.glob("enhance_*.json"))
            assert len(files) == 1

            data = json.loads(files[0].read_text(encoding="utf-8"))
            assert data["request_type"] == "enhance"
            assert data["template_id"] == "tmpl-001"


# =============================================================================
# Tests: _update_enhancement_candidates()
# =============================================================================


class TestUpdateEnhancementCandidates:
    """Tests for GAP_TRACKER.md enhancement candidates table updates."""

    def test_replaces_placeholder(self, tmp_path):
        """Should replace '*(none yet)*' placeholder with real data."""
        tracker = tmp_path / "GAP_TRACKER.md"
        tracker.write_text(make_tracker_content(), encoding="utf-8")

        request = EnhancementRequest(
            template_id="tmpl-new",
            weak_match_count=4,
            avg_weak_score=57.0,
            missing_keywords=["deploy", "infra"],
        )

        result = _update_enhancement_candidates(request, tracker_path=tracker)
        assert result is True

        content = tracker.read_text(encoding="utf-8")
        assert "*(none yet)*" not in content
        assert "tmpl-new" in content
        assert "enhancement_triggered" in content

    def test_appends_new_row(self, tmp_path):
        """Should append a new row when template is not yet listed."""
        existing_row = (
            "| tmpl-existing | 3 | 55.0 | old_kw | 2026-02-10 | enhancement_triggered |"
        )
        tracker = tmp_path / "GAP_TRACKER.md"
        tracker.write_text(
            make_tracker_content(enhancement_rows=[existing_row]),
            encoding="utf-8",
        )

        request = EnhancementRequest(
            template_id="tmpl-second",
            weak_match_count=5,
            avg_weak_score=59.0,
            missing_keywords=["auth"],
        )

        result = _update_enhancement_candidates(request, tracker_path=tracker)
        assert result is True

        content = tracker.read_text(encoding="utf-8")
        assert "tmpl-existing" in content
        assert "tmpl-second" in content

    def test_updates_existing_row(self, tmp_path):
        """Should update an existing row when template is already listed."""
        existing_row = (
            "| tmpl-update | 2 | 53.0 | old_kw | 2026-02-10 | accumulating |"
        )
        tracker = tmp_path / "GAP_TRACKER.md"
        tracker.write_text(
            make_tracker_content(enhancement_rows=[existing_row]),
            encoding="utf-8",
        )

        request = EnhancementRequest(
            template_id="tmpl-update",
            weak_match_count=4,
            avg_weak_score=57.5,
            missing_keywords=["new_kw"],
        )

        result = _update_enhancement_candidates(request, tracker_path=tracker)
        assert result is True

        content = tracker.read_text(encoding="utf-8")
        assert "| 4 |" in content  # Updated weak match count
        assert "enhancement_triggered" in content

    def test_missing_tracker_file(self, tmp_path):
        """Should return False when GAP_TRACKER.md doesn't exist."""
        tracker = tmp_path / "nonexistent.md"
        request = EnhancementRequest(template_id="tmpl-001")
        result = _update_enhancement_candidates(request, tracker_path=tracker)
        assert result is False


# =============================================================================
# Tests: _replace_enhancement_row() / _append_enhancement_row()
# =============================================================================


class TestRowManipulation:
    """Tests for row-level content manipulation helpers."""

    def test_replace_finds_correct_row(self):
        """_replace_enhancement_row should find and replace the right row."""
        content = make_tracker_content(enhancement_rows=[
            "| tmpl-A | 2 | 53.0 | kw_a | 2026-02-10 | accumulating |",
            "| tmpl-B | 3 | 55.0 | kw_b | 2026-02-11 | accumulating |",
        ])
        new_row = "| tmpl-B | 5 | 58.0 | kw_b, kw_c | 2026-02-13 | enhancement_triggered |"
        result = _replace_enhancement_row(content, "tmpl-B", new_row)
        assert "| 5 |" in result
        assert "kw_b, kw_c" in result
        # tmpl-A should be unchanged
        assert "| tmpl-A | 2 | 53.0" in result

    def test_replace_returns_unchanged_if_not_found(self):
        """_replace_enhancement_row should return unchanged content if ID not found."""
        content = make_tracker_content()
        result = _replace_enhancement_row(content, "tmpl-nonexistent", "new row")
        assert result == content

    def test_append_adds_row_before_section_marker(self):
        """_append_enhancement_row should insert before the next section."""
        content = make_tracker_content(enhancement_rows=[
            "| tmpl-existing | 3 | 55.0 | kw | 2026-02-10 | accumulating |",
        ])
        new_row = "| tmpl-new | 4 | 57.0 | new_kw | 2026-02-13 | enhancement_triggered |"
        result = _append_enhancement_row(content, new_row)
        assert "tmpl-new" in result
        # New row should come before "---" or "## Creation Triggers"
        lines = result.split("\n")
        new_idx = next(i for i, l in enumerate(lines) if "tmpl-new" in l)
        section_idx = next(i for i, l in enumerate(lines) if "Creation Triggers" in l)
        assert new_idx < section_idx


# =============================================================================
# Tests: run_enhancement_check()
# =============================================================================


class TestRunEnhancementCheck:
    """Tests for the full enhancement pipeline."""

    def test_full_pipeline(self, tmp_path):
        """Full pipeline should detect, trigger, and update tracker."""
        weak_tracker = tmp_path / "weak_tracker.jsonl"
        gap_tracker = tmp_path / "GAP_TRACKER.md"
        gap_tracker.write_text(make_tracker_content(), encoding="utf-8")

        template = make_template(
            template_id="tmpl-pipeline",
            keywords=["sprint"],
            agent_categories=["spec-*"],
        )

        # Pre-seed 2 weak matches
        for i in range(2):
            record = WeakMatchRecord(
                template_id="tmpl-pipeline",
                task_id=f"TASK-PREV-{i}",
                score=55.0,
                task_keywords=["deploy", "monitoring"],
                agent_category="spec-*",
                operations=["create"],
            )
            record_weak_match(record, tracker_path=weak_tracker)

        match = make_template_match(
            template_id="tmpl-pipeline",
            score=57.0,
            template=template,
        )
        result = make_matching_result(matches=[match])
        task = make_task(keywords=["deploy", "monitoring"])

        sent = []

        def capture(d):
            sent.append(d)
            return True

        triggered = run_enhancement_check(
            matching_result=result,
            task=task,
            tracker_path=weak_tracker,
            sender=capture,
            gap_tracker_path=gap_tracker,
        )

        assert len(triggered) == 1
        assert triggered[0].template_id == "tmpl-pipeline"
        assert len(sent) == 1
        assert sent[0]["request_type"] == "enhance"

        # GAP_TRACKER.md should be updated
        content = gap_tracker.read_text(encoding="utf-8")
        assert "tmpl-pipeline" in content

    def test_no_enhancement_when_all_scores_high(self, tmp_path):
        """Pipeline should return empty when no scores are in weak zone."""
        weak_tracker = tmp_path / "weak_tracker.jsonl"
        match = make_template_match(score=80.0)
        result = make_matching_result(matches=[match])
        task = make_task()

        triggered = run_enhancement_check(
            matching_result=result,
            task=task,
            tracker_path=weak_tracker,
        )
        assert triggered == []

    def test_sender_failure_excludes_from_results(self, tmp_path):
        """If sender fails, the request should not appear in triggered list."""
        weak_tracker = tmp_path / "weak_tracker.jsonl"
        template = make_template(
            template_id="tmpl-fail",
            keywords=["sprint"],
        )

        for i in range(2):
            record = WeakMatchRecord(
                template_id="tmpl-fail",
                task_id=f"TASK-PREV-{i}",
                score=55.0,
                task_keywords=["deploy"],
                agent_category="spec-*",
                operations=["create"],
            )
            record_weak_match(record, tracker_path=weak_tracker)

        match = make_template_match(
            template_id="tmpl-fail",
            score=55.0,
            template=template,
        )
        result = make_matching_result(matches=[match])
        task = make_task(keywords=["deploy"])

        triggered = run_enhancement_check(
            matching_result=result,
            task=task,
            tracker_path=weak_tracker,
            sender=lambda d: False,  # Always fails
        )
        assert triggered == []


# =============================================================================
# Tests: Constants
# =============================================================================


class TestConstants:
    """Tests for module constants."""

    def test_enhancement_floor(self):
        """ENHANCEMENT_FLOOR should be 50 per spec."""
        assert ENHANCEMENT_FLOOR == 50

    def test_enhancement_ceiling(self):
        """ENHANCEMENT_CEILING should be 65 per spec."""
        assert ENHANCEMENT_CEILING == 65

    def test_trigger_count(self):
        """ENHANCEMENT_TRIGGER_COUNT should be 3 per spec."""
        assert ENHANCEMENT_TRIGGER_COUNT == 3

    def test_category_ceilings(self):
        """Category-specific ceilings should match GAP_TRACKER.md config."""
        assert CATEGORY_ENHANCEMENT_CEILINGS["reports"] == 65
        assert CATEGORY_ENHANCEMENT_CEILINGS["checklists"] == 70
        assert CATEGORY_ENHANCEMENT_CEILINGS["metrics"] == 60


# =============================================================================
# Tests: Edge Cases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_empty_matching_result(self, tmp_path):
        """Empty matching result should return no enhancement requests."""
        tracker = tmp_path / "tracker.jsonl"
        result = make_matching_result(matches=[])
        task = make_task()

        # Handle empty all_scores
        result.all_scores = []
        requests = detect_enhancement_needed(result, task, tracker_path=tracker)
        assert requests == []

    def test_score_just_below_floor(self, tmp_path):
        """Score at 49.99 (below floor) should not be in weak zone."""
        tracker = tmp_path / "tracker.jsonl"
        match = make_template_match(score=49.99)
        result = make_matching_result(matches=[match])
        task = make_task()

        requests = detect_enhancement_needed(result, task, tracker_path=tracker)
        assert requests == []

    def test_score_just_below_ceiling(self, tmp_path):
        """Score at 64.99 (just below ceiling) should be in weak zone."""
        tracker = tmp_path / "tracker.jsonl"
        template = make_template(
            template_id="tmpl-near-ceil",
            keywords=["sprint"],
        )

        for i in range(2):
            record = WeakMatchRecord(
                template_id="tmpl-near-ceil",
                task_id=f"TASK-PREV-{i}",
                score=64.0,
                task_keywords=["deploy"],
                agent_category="spec-*",
                operations=["create"],
            )
            record_weak_match(record, tracker_path=tracker)

        match = make_template_match(
            template_id="tmpl-near-ceil",
            score=64.99,
            template=template,
        )
        result = make_matching_result(matches=[match])
        task = make_task(keywords=["deploy"])

        requests = detect_enhancement_needed(result, task, tracker_path=tracker)
        assert len(requests) == 1

    def test_trigger_count_of_one(self, tmp_path):
        """Trigger count of 1 should fire on first weak match."""
        tracker = tmp_path / "tracker.jsonl"
        template = make_template(
            template_id="tmpl-instant",
            keywords=["sprint"],
        )
        match = make_template_match(
            template_id="tmpl-instant",
            score=55.0,
            template=template,
        )
        result = make_matching_result(matches=[match])
        task = make_task(keywords=["deploy"])

        requests = detect_enhancement_needed(
            result, task,
            tracker_path=tracker,
            trigger_count=1,
        )
        assert len(requests) == 1

    def test_large_number_of_weak_matches(self, tmp_path):
        """Should handle many weak match records without issues."""
        tracker = tmp_path / "tracker.jsonl"
        template = make_template(
            template_id="tmpl-large",
            keywords=["sprint"],
        )

        # Seed 100 weak matches
        for i in range(100):
            record = WeakMatchRecord(
                template_id="tmpl-large",
                task_id=f"TASK-{i}",
                score=55.0 + (i % 10),
                task_keywords=["deploy", "monitoring", f"kw-{i}"],
                agent_category="spec-*",
                operations=["create"],
            )
            record_weak_match(record, tracker_path=tracker)

        match = make_template_match(
            template_id="tmpl-large",
            score=58.0,
            template=template,
        )
        result = make_matching_result(matches=[match])
        task = make_task(keywords=["deploy", "monitoring"])

        requests = detect_enhancement_needed(result, task, tracker_path=tracker)
        assert len(requests) == 1
        assert requests[0].weak_match_count == 101  # 100 + 1 new
