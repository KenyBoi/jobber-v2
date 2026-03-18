"""
Unit tests for the Task Context Extraction module.

Tests cover:
1. extract_keywords - NLP-lite keyword extraction with stopword filtering
2. infer_operations - Operation detection from text and file scope
3. extract_file_types - File extension extraction
4. infer_sprint_phase - Phase inference from description and metadata
5. infer_agent_category - Agent category pattern inference
6. build_task_context - Full task context building from pool task JSON
7. build_task_context_from_file - File-based context building
8. Edge cases and error handling

Version: 1.0.0
"""

import json
import pytest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from scripts.template_matching.task_context import (
    extract_keywords,
    infer_operations,
    extract_file_types,
    infer_sprint_phase,
    infer_agent_category,
    load_pool_task,
    build_task_context,
    build_task_context_from_file,
    STOPWORDS,
    OPERATION_PATTERNS,
    PHASE_INDICATORS,
    MIN_KEYWORD_LENGTH,
    _parse_timestamp,
    _infer_criticality,
)

from scripts.template_matching.matching_engine import TaskContext


# =============================================================================
# Fixtures: Sample pool task data
# =============================================================================


@pytest.fixture
def sample_completed_task() -> dict:
    """A completed pool task JSON structure mimicking real A2A data."""
    return {
        "id": "pt-08ff6a4f",
        "sprintId": "spr-3e21becf",
        "title": "Agent C: Commit admem build fixes",
        "description": (
            "Review and commit the 3 files modified by Agent C's build fix session: "
            "admem/package.json (@types/node added), admem/tsconfig.json "
            "(types/**/*.d.ts include), admem/types/openclaw-plugin-sdk.d.ts "
            "(new type stub). BUILD_FIX_REPORT.md already exists."
        ),
        "input": "## Agent C Build Fix Commit\n\nproject_path: ...\n",
        "status": "completed",
        "dependsOn": [],
        "fileScope": [
            "admem/package.json",
            "admem/tsconfig.json",
            "admem/types/openclaw-plugin-sdk.d.ts",
            "admem/BUILD_FIX_REPORT.md",
        ],
        "artifacts": [],
        "priority": 0,
        "estimatedComplexity": "small",
        "tags": ["commit", "admem", "build-fix"],
        "createdAt": "2026-02-04T10:44:03.235Z",
        "updatedAt": "2026-02-04T10:52:20.315Z",
        "claimedBy": "agent-c-commit",
        "claimedAt": "2026-02-04T10:50:45.820Z",
        "startedAt": "2026-02-04T10:50:49.351Z",
        "output": (
            "Successfully verified and committed all admem build fixes.\n\n"
            "## Verification Results\n\n### Build Checks (PASSED)\n"
            "- `npm run build`: 0 errors (60 files emitted)\n"
            "- `npm run check`: 0 errors (tsc --noEmit)\n"
        ),
        "completedAt": "2026-02-04T10:52:20.315Z",
        "metadata": {
            "taskNum": "VERS-005",
            "level": 0,
            "agent": "ops-cicd-architect",
        },
    }


@pytest.fixture
def sample_impl_task() -> dict:
    """An implementation task for testing keyword and operation extraction."""
    return {
        "id": "pt-c64c0a7f",
        "sprintId": "spr-tms-001",
        "title": "TASK-003: Task Context Extraction",
        "description": (
            "Create a module to extract task context from completed agent tasks, "
            "preparing input for the matching engine.\n\n"
            "Deliverables:\n- task_context.py\n"
            "- Dataclass: TaskContext matching spec\n"
            "- Functions: extract_keywords(), infer_context_tags(), build_task_context()"
        ),
        "input": "## Spec Dispatch Context\n...",
        "status": "working",
        "dependsOn": ["pt-d7b3fc8a"],
        "fileScope": ["scripts/template_matching/task_context.py"],
        "artifacts": [],
        "priority": 2,
        "estimatedComplexity": "medium",
        "tags": ["extraction", "context", "phase2"],
        "createdAt": "2026-02-09T12:08:26.783899Z",
        "updatedAt": "2026-02-13T04:55:18.009Z",
        "metadata": {
            "taskNum": "TASK-003",
            "level": 1,
            "agent": "spec-impl",
        },
        "claimedBy": "spec-impl-task-context",
        "claimedAt": "2026-02-13T04:55:12.663Z",
        "startedAt": "2026-02-13T04:55:18.009Z",
    }


@pytest.fixture
def sample_test_task() -> dict:
    """A testing task for phase inference tests."""
    return {
        "id": "pt-test-001",
        "sprintId": "spr-test-001",
        "title": "Write unit tests for matching engine",
        "description": (
            "Validate the matching engine with comprehensive unit tests. "
            "Verify all scoring functions and edge cases. "
            "Achieve 85% code coverage minimum."
        ),
        "status": "completed",
        "fileScope": [
            "tests/test_matching_engine.py",
            "tests/conftest.py",
        ],
        "tags": ["testing", "quality", "coverage"],
        "priority": 3,
        "metadata": {"agent": "spec-test"},
        "claimedBy": "spec-test-engine",
        "startedAt": "2026-02-10T08:00:00.000Z",
        "completedAt": "2026-02-10T10:00:00.000Z",
    }


# =============================================================================
# Tests: extract_keywords
# =============================================================================


class TestExtractKeywords:
    """Tests for the extract_keywords function."""

    def test_basic_extraction(self):
        """Extract keywords from a simple description."""
        text = "Create a module to extract task context"
        keywords = extract_keywords(text)
        assert "module" in keywords
        assert "extract" in keywords
        assert "task" in keywords
        assert "context" in keywords

    def test_stopword_removal(self):
        """Verify that stopwords are filtered out."""
        text = "This is a very simple test of the extraction system"
        keywords = extract_keywords(text)
        # Stopwords should be removed
        assert "this" not in keywords
        assert "is" not in keywords
        assert "a" not in keywords
        assert "very" not in keywords
        assert "the" not in keywords
        assert "of" not in keywords
        # Non-stopwords should remain
        assert "simple" in keywords
        assert "test" in keywords
        assert "extraction" in keywords
        assert "system" in keywords

    def test_lowercase_normalization(self):
        """Keywords should be normalized to lowercase."""
        text = "Implement TaskContext Dataclass"
        keywords = extract_keywords(text)
        assert "taskcontext" in keywords
        assert "dataclass" in keywords
        # No uppercase variants
        assert "TaskContext" not in keywords
        assert "Dataclass" not in keywords

    def test_deduplication(self):
        """Duplicate keywords should be removed."""
        text = "test the test module for testing tests"
        keywords = extract_keywords(text)
        # 'test' should appear only once
        assert keywords.count("test") == 1

    def test_sorted_output(self):
        """Keywords should be sorted alphabetically."""
        text = "zebra alpha module beta"
        keywords = extract_keywords(text)
        assert keywords == sorted(keywords)

    def test_extra_keywords_included(self):
        """Explicit extra keywords should be added."""
        text = "Build a module"
        keywords = extract_keywords(text, extra_keywords=["custom-tag", "special"])
        assert "custom-tag" in keywords
        assert "special" in keywords

    def test_extra_keywords_dedup_with_text(self):
        """Extra keywords that overlap with text should not duplicate."""
        text = "Build a module for extraction"
        keywords = extract_keywords(text, extra_keywords=["extraction", "module"])
        assert keywords.count("extraction") == 1
        assert keywords.count("module") == 1

    def test_empty_text(self):
        """Empty text should return empty list (or just extra keywords)."""
        assert extract_keywords("") == []
        assert extract_keywords("   ") == []
        assert extract_keywords(None) == []

    def test_empty_text_with_extras(self):
        """Empty text but with extra keywords should return extras."""
        keywords = extract_keywords("", extra_keywords=["alpha", "beta"])
        assert "alpha" in keywords
        assert "beta" in keywords

    def test_hyphenated_words(self):
        """Hyphenated words should be kept as single tokens."""
        text = "Use the task-context module for agent-builder"
        keywords = extract_keywords(text)
        assert "task-context" in keywords
        assert "agent-builder" in keywords

    def test_min_keyword_length(self):
        """Keywords shorter than MIN_KEYWORD_LENGTH should be filtered."""
        text = "A b cd ef module"
        keywords = extract_keywords(text)
        # Single-char words filtered (also stopwords)
        assert "cd" in keywords
        assert "ef" in keywords
        assert "module" in keywords

    def test_punctuation_handling(self):
        """Punctuation-heavy text should still extract meaningful keywords."""
        text = "Create (task_context.py) with: extract_keywords(), infer_context_tags()"
        keywords = extract_keywords(text)
        assert "create" in keywords

    def test_technical_terms_preserved(self):
        """Technical terms should not be filtered as stopwords."""
        text = "implement dataclass TaskContext matching engine"
        keywords = extract_keywords(text)
        assert "implement" in keywords
        assert "dataclass" in keywords
        assert "taskcontext" in keywords
        assert "matching" in keywords
        assert "engine" in keywords


# =============================================================================
# Tests: infer_operations
# =============================================================================


class TestInferOperations:
    """Tests for the infer_operations function."""

    def test_create_detection(self):
        """Detect create operation from description."""
        ops = infer_operations("Create a new module for task extraction")
        assert "create" in ops

    def test_modify_detection(self):
        """Detect modify operation from description."""
        ops = infer_operations("Update the existing matching engine")
        assert "modify" in ops

    def test_delete_detection(self):
        """Detect delete operation from description."""
        ops = infer_operations("Remove deprecated functions from the module")
        assert "delete" in ops

    def test_refactor_detection(self):
        """Detect refactor operation from description."""
        ops = infer_operations("Refactor the template loader for clarity")
        assert "refactor" in ops

    def test_test_detection_from_description(self):
        """Detect test operation from description keywords."""
        ops = infer_operations("Write unit tests for the matching engine")
        assert "test" in ops

    def test_test_detection_from_file_scope(self):
        """Detect test operation from test file in file scope."""
        ops = infer_operations(
            "Improve code quality",
            file_scope=["tests/test_matching_engine.py"],
        )
        assert "test" in ops

    def test_fix_detection(self):
        """Detect fix operation from description."""
        ops = infer_operations("Fix the broken build in admem module")
        assert "fix" in ops

    def test_deploy_detection(self):
        """Detect deploy operation from description."""
        ops = infer_operations("Deploy the matching system to production")
        assert "deploy" in ops

    def test_configure_detection_from_file(self):
        """Detect configure from config files in scope."""
        ops = infer_operations(
            "Adjust settings",
            file_scope=["config/settings.yaml", "pyproject.toml"],
        )
        assert "configure" in ops

    def test_review_detection(self):
        """Detect review operation."""
        ops = infer_operations("Review and audit the security configuration")
        assert "review" in ops

    def test_multiple_operations(self):
        """Multiple operations can be detected from one description."""
        ops = infer_operations(
            "Create new tests and refactor the existing module"
        )
        assert "create" in ops
        assert "test" in ops
        assert "refactor" in ops

    def test_default_modify_on_no_match(self):
        """When no operations are detected, default to 'modify'."""
        ops = infer_operations("Something happened")
        assert "modify" in ops

    def test_output_text_analysis(self):
        """Operations should also be inferred from output text."""
        ops = infer_operations(
            "Complete the task",
            output_text="Successfully created 3 new files and deleted 2 old ones",
        )
        assert "create" in ops
        assert "delete" in ops

    def test_sorted_output(self):
        """Operations should be sorted alphabetically."""
        ops = infer_operations("Create tests and fix bugs then deploy")
        assert ops == sorted(ops)

    def test_empty_description(self):
        """Empty description should return default operation."""
        ops = infer_operations("")
        assert "modify" in ops

    def test_configure_from_description(self):
        """Detect configure from description keywords."""
        ops = infer_operations("Configure the CI/CD pipeline and wire up hooks")
        assert "configure" in ops


# =============================================================================
# Tests: extract_file_types
# =============================================================================


class TestExtractFileTypes:
    """Tests for the extract_file_types function."""

    def test_basic_extraction(self):
        """Extract file types from paths."""
        types = extract_file_types([
            "src/module.py",
            "src/component.ts",
            "config/settings.json",
        ])
        assert ".py" in types
        assert ".ts" in types
        assert ".json" in types

    def test_deduplication(self):
        """Duplicate extensions should be removed."""
        types = extract_file_types([
            "src/a.py",
            "src/b.py",
            "tests/test_c.py",
        ])
        assert types.count(".py") == 1

    def test_sorted_output(self):
        """File types should be sorted."""
        types = extract_file_types(["z.ts", "a.py", "m.json"])
        assert types == sorted(types)

    def test_empty_list(self):
        """Empty file list returns empty types."""
        assert extract_file_types([]) == []

    def test_no_extension(self):
        """Files without extensions should be skipped."""
        types = extract_file_types(["Makefile", "Dockerfile", "src/module.py"])
        assert ".py" in types
        assert len(types) == 1

    def test_dotfile_handling(self):
        """Dotfiles like .gitignore should extract correctly."""
        types = extract_file_types([".gitignore", "src/module.py"])
        # .gitignore -> extension is .gitignore
        assert ".py" in types

    def test_markdown_extension(self):
        """Markdown files should be detected."""
        types = extract_file_types(["README.md", "docs/guide.md"])
        assert ".md" in types


# =============================================================================
# Tests: infer_sprint_phase
# =============================================================================


class TestInferSprintPhase:
    """Tests for the infer_sprint_phase function."""

    def test_explicit_metadata_phase(self):
        """Metadata with explicit phase should take precedence."""
        phase = infer_sprint_phase(
            description="Do something",
            metadata={"phase": "testing"},
        )
        assert phase == "testing"

    def test_planning_from_description(self):
        """Planning phase inferred from description keywords."""
        phase = infer_sprint_phase("Design the architecture and plan the sprint")
        assert phase == "planning"

    def test_implementation_from_description(self):
        """Implementation phase inferred from description keywords."""
        phase = infer_sprint_phase("Implement the core matching engine module")
        assert phase == "implementation"

    def test_testing_from_description(self):
        """Testing phase inferred from description keywords."""
        phase = infer_sprint_phase(
            "Validate all test cases and verify coverage"
        )
        assert phase == "testing"

    def test_deployment_from_description(self):
        """Deployment phase inferred from description keywords."""
        phase = infer_sprint_phase("Deploy the release to production and rollout")
        assert phase == "deployment"

    def test_tags_influence_phase(self):
        """Tags should influence phase detection."""
        phase = infer_sprint_phase(
            description="Complete the task",
            tags=["testing", "qa", "coverage"],
        )
        assert phase == "testing"

    def test_default_implementation(self):
        """Default phase should be 'implementation' when no signals."""
        phase = infer_sprint_phase("Something generic happened")
        assert phase == "implementation"

    def test_explicit_sprint_phase_key(self):
        """Metadata with sprint_phase key should be recognized."""
        phase = infer_sprint_phase(
            description="Work on stuff",
            metadata={"sprint_phase": "deployment"},
        )
        assert phase == "deployment"


# =============================================================================
# Tests: infer_agent_category
# =============================================================================


class TestInferAgentCategory:
    """Tests for the infer_agent_category function."""

    def test_spec_impl(self):
        """spec-impl -> spec-*."""
        assert infer_agent_category("spec-impl") == "spec-*"

    def test_ops_health_check(self):
        """ops-health-check -> ops-*."""
        assert infer_agent_category("ops-health-check") == "ops-*"

    def test_no_hyphen(self):
        """Agent without hyphen returns itself."""
        assert infer_agent_category("standalone") == "standalone"

    def test_empty(self):
        """Empty agent returns wildcard."""
        assert infer_agent_category("") == "*"

    def test_complex_agent_name(self):
        """Multi-hyphen name uses first segment."""
        assert infer_agent_category("agent-c-commit") == "agent-*"


# =============================================================================
# Tests: build_task_context
# =============================================================================


class TestBuildTaskContext:
    """Tests for the build_task_context function."""

    def test_returns_task_context_instance(self, sample_completed_task):
        """Should return a TaskContext dataclass instance."""
        ctx = build_task_context(sample_completed_task)
        assert isinstance(ctx, TaskContext)

    def test_task_id_populated(self, sample_completed_task):
        """Task ID should come from the pool task 'id' field."""
        ctx = build_task_context(sample_completed_task)
        assert ctx.task_id == "pt-08ff6a4f"

    def test_agent_id_from_claimed_by(self, sample_completed_task):
        """Agent ID should come from 'claimedBy' field."""
        ctx = build_task_context(sample_completed_task)
        assert ctx.agent_id == "agent-c-commit"

    def test_agent_id_fallback_to_metadata(self):
        """If no claimedBy, fall back to metadata agent."""
        task = {
            "id": "pt-test",
            "title": "Test task",
            "description": "A test",
            "metadata": {"agent": "spec-impl"},
        }
        ctx = build_task_context(task)
        assert ctx.agent_id == "spec-impl"

    def test_agent_category_inferred(self, sample_completed_task):
        """Agent category should be inferred from agent ID."""
        ctx = build_task_context(sample_completed_task)
        assert ctx.agent_category == "agent-*"

    def test_description_populated(self, sample_completed_task):
        """Description should come from the task description."""
        ctx = build_task_context(sample_completed_task)
        assert "Review and commit" in ctx.description

    def test_keywords_extracted(self, sample_completed_task):
        """Keywords should be extracted from title + description."""
        ctx = build_task_context(sample_completed_task)
        assert len(ctx.keywords) > 0
        # Tags should be included
        assert "commit" in ctx.keywords
        assert "admem" in ctx.keywords
        assert "build-fix" in ctx.keywords

    def test_operations_inferred(self, sample_completed_task):
        """Operations should be inferred from description and output."""
        ctx = build_task_context(sample_completed_task)
        assert len(ctx.operations) > 0
        # "Review" in description should trigger review
        assert "review" in ctx.operations

    def test_file_scope_preserved(self, sample_completed_task):
        """Files touched should come from fileScope."""
        ctx = build_task_context(sample_completed_task)
        assert "admem/package.json" in ctx.files_touched
        assert "admem/tsconfig.json" in ctx.files_touched

    def test_file_types_extracted(self, sample_completed_task):
        """File types should be extracted from file scope."""
        ctx = build_task_context(sample_completed_task)
        assert ".json" in ctx.file_types
        assert ".md" in ctx.file_types
        assert ".ts" in ctx.file_types

    def test_sprint_phase_inferred(self, sample_impl_task):
        """Sprint phase should be inferred from description."""
        ctx = build_task_context(sample_impl_task)
        # "Create a module" -> implementation
        assert ctx.sprint_phase == "implementation"

    def test_criticality_from_priority(self, sample_completed_task):
        """Criticality inferred from priority field."""
        # Priority 0 -> critical
        ctx = build_task_context(sample_completed_task)
        assert ctx.criticality == "critical"

    def test_criticality_high(self, sample_impl_task):
        """Priority 2 -> high."""
        ctx = build_task_context(sample_impl_task)
        assert ctx.criticality == "high"

    def test_criticality_normal(self, sample_test_task):
        """Priority 3 -> high (boundary), priority 4+ -> normal."""
        ctx = build_task_context(sample_test_task)
        assert ctx.criticality == "high"

    def test_timestamps_parsed(self, sample_completed_task):
        """Timestamps should be parsed from ISO format."""
        ctx = build_task_context(sample_completed_task)
        assert isinstance(ctx.started_at, datetime)
        assert isinstance(ctx.completed_at, datetime)

    def test_prior_template_success_empty(self, sample_completed_task):
        """Prior template success should be empty (not in pool task data)."""
        ctx = build_task_context(sample_completed_task)
        assert ctx.prior_template_success == {}

    def test_extra_keywords_included(self, sample_completed_task):
        """Extra keywords should be merged in."""
        ctx = build_task_context(
            sample_completed_task,
            extra_keywords=["custom-signal", "override"],
        )
        assert "custom-signal" in ctx.keywords
        assert "override" in ctx.keywords

    def test_missing_id_raises(self):
        """Missing 'id' field should raise KeyError."""
        with pytest.raises(KeyError, match="id"):
            build_task_context({"title": "no id"})

    def test_minimal_task_data(self):
        """Should work with minimal required fields."""
        ctx = build_task_context({"id": "pt-minimal"})
        assert ctx.task_id == "pt-minimal"
        assert ctx.agent_id == "unknown"
        assert ctx.description == ""
        assert isinstance(ctx.keywords, list)
        assert isinstance(ctx.operations, list)

    def test_modified_files_merged(self):
        """modifiedFiles should be merged with fileScope."""
        task = {
            "id": "pt-merge-test",
            "description": "Test merge",
            "fileScope": ["src/a.py"],
            "modifiedFiles": ["src/b.ts", "src/a.py"],
        }
        ctx = build_task_context(task)
        assert "src/a.py" in ctx.files_touched
        assert "src/b.ts" in ctx.files_touched
        # No duplicates
        assert len(ctx.files_touched) == 2


# =============================================================================
# Tests: build_task_context_from_file
# =============================================================================


class TestBuildTaskContextFromFile:
    """Tests for the file-based context builder."""

    def test_load_and_build(self, tmp_path):
        """Should load JSON and build context."""
        task_data = {
            "id": "pt-from-file",
            "title": "File-loaded task",
            "description": "Create a component",
            "fileScope": ["src/component.ts"],
            "tags": ["frontend"],
            "priority": 5,
            "metadata": {"agent": "spec-impl"},
            "claimedBy": "spec-impl-001",
            "startedAt": "2026-02-10T08:00:00.000Z",
        }
        task_file = tmp_path / "pt-from-file.json"
        task_file.write_text(json.dumps(task_data), encoding="utf-8")

        ctx = build_task_context_from_file(task_file)
        assert ctx.task_id == "pt-from-file"
        assert ctx.agent_id == "spec-impl-001"
        assert ".ts" in ctx.file_types

    def test_file_not_found(self, tmp_path):
        """Should raise FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError):
            build_task_context_from_file(tmp_path / "nonexistent.json")


# =============================================================================
# Tests: load_pool_task
# =============================================================================


class TestLoadPoolTask:
    """Tests for the pool task JSON loader."""

    def test_valid_json(self, tmp_path):
        """Should parse valid JSON."""
        data = {"id": "pt-valid", "title": "Valid task"}
        f = tmp_path / "pt-valid.json"
        f.write_text(json.dumps(data), encoding="utf-8")
        result = load_pool_task(f)
        assert result["id"] == "pt-valid"

    def test_invalid_json(self, tmp_path):
        """Should raise on malformed JSON."""
        f = tmp_path / "bad.json"
        f.write_text("not valid json {{{", encoding="utf-8")
        with pytest.raises(json.JSONDecodeError):
            load_pool_task(f)

    def test_non_dict_json(self, tmp_path):
        """Should raise ValueError if JSON is not a dict."""
        f = tmp_path / "array.json"
        f.write_text("[1, 2, 3]", encoding="utf-8")
        with pytest.raises(ValueError, match="Expected dict"):
            load_pool_task(f)

    def test_file_not_found(self, tmp_path):
        """Should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_pool_task(tmp_path / "missing.json")


# =============================================================================
# Tests: Internal Helpers
# =============================================================================


class TestParseTimestamp:
    """Tests for timestamp parsing."""

    def test_iso_with_z(self):
        """Parse ISO timestamp with Z suffix."""
        dt = _parse_timestamp("2026-02-04T10:44:03.235Z")
        assert dt.year == 2026
        assert dt.month == 2
        assert dt.day == 4

    def test_iso_with_offset(self):
        """Parse ISO timestamp with timezone offset."""
        dt = _parse_timestamp("2026-02-04T10:44:03+00:00")
        assert dt.year == 2026

    def test_none_returns_now(self):
        """None input returns current time."""
        dt = _parse_timestamp(None)
        assert isinstance(dt, datetime)
        # Should be very recent
        assert (datetime.now() - dt).total_seconds() < 5

    def test_empty_returns_now(self):
        """Empty string returns current time."""
        dt = _parse_timestamp("")
        assert isinstance(dt, datetime)

    def test_invalid_string_returns_now(self):
        """Invalid timestamp returns current time."""
        dt = _parse_timestamp("not-a-date")
        assert isinstance(dt, datetime)


class TestInferCriticality:
    """Tests for criticality inference."""

    def test_critical_from_priority(self):
        """Priority 0-1 is critical."""
        assert _infer_criticality({"priority": 0}) == "critical"
        assert _infer_criticality({"priority": 1}) == "critical"

    def test_high_from_priority(self):
        """Priority 2-3 is high."""
        assert _infer_criticality({"priority": 2}) == "high"
        assert _infer_criticality({"priority": 3}) == "high"

    def test_normal_from_priority(self):
        """Priority 4+ is normal."""
        assert _infer_criticality({"priority": 4}) == "normal"
        assert _infer_criticality({"priority": 10}) == "normal"

    def test_explicit_metadata_criticality(self):
        """Metadata criticality overrides priority."""
        data = {
            "priority": 10,
            "metadata": {"criticality": "critical"},
        }
        assert _infer_criticality(data) == "critical"

    def test_default_normal(self):
        """No priority or metadata returns normal."""
        assert _infer_criticality({}) == "normal"


# =============================================================================
# Tests: Integration with matching engine types
# =============================================================================


class TestIntegrationWithMatchingEngine:
    """Verify that built TaskContext works with the matching engine."""

    def test_context_compatible_with_infer_context_tags(self, sample_completed_task):
        """Built TaskContext should work with infer_context_tags from matching_engine."""
        from scripts.template_matching.matching_engine import infer_context_tags

        ctx = build_task_context(sample_completed_task)
        tags = infer_context_tags(ctx)
        assert isinstance(tags, set)
        # Should have at least the sprint phase as a tag
        assert ctx.sprint_phase in tags

    def test_context_compatible_with_compute_task_match(self, sample_impl_task):
        """Built TaskContext should be usable in compute_task_match."""
        from scripts.template_matching.matching_engine import compute_task_match
        from scripts.template_matching.template_loader import MatchingSignals, Template

        ctx = build_task_context(sample_impl_task)

        # Create a dummy template
        template = Template(
            template_id="test-template",
            version="1.0.0",
            category="reports",
            purpose="Test",
            status="active",
            specialty_scope=[],
            matching_signals=MatchingSignals(
                task_keywords=["extraction", "context", "module"],
                operations=["create"],
                file_types=[".py"],
                agent_categories=["spec-*"],
                context_tags=["implementation"],
            ),
            file_path=Path("/fake/test-template.md"),
        )

        score = compute_task_match(ctx, template)
        assert isinstance(score, float)
        assert 0 <= score <= 100
