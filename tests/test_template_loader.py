"""
Unit tests for template_loader.py

Tests loading and parsing of agent templates from YAML frontmatter.
"""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
import tempfile
import os

from scripts.template_matching.template_loader import (
    MatchingSignals,
    Template,
    TemplateLoadError,
    YAMLNotAvailableError,
    load_template,
    load_active_templates,
    load_all_templates,
    parse_matching_signals,
    get_templates_by_category,
    get_template_by_id,
    VALID_CATEGORIES,
    VALID_STATUSES,
    _extract_yaml_frontmatter,
    _infer_category_from_path,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def sample_template_content():
    """Sample template content with valid YAML frontmatter."""
    return """# Sample Template

---
template_id: test-template-v1.0.0
version: 1.0.0
created: 2026-02-08T23:32:00Z
last_reviewed: 2026-02-08T23:32:00Z
specialty_scope:
  - spec-impl
  - spec-test
purpose: Test template for unit testing
status: active
matching_signals:
  task_keywords:
    - test
    - verify
  file_types:
    - "*.py"
    - "*.ts"
  operations:
    - create
    - modify
  agent_categories:
    - spec-impl
  context_tags:
    - testing
  task_weight: 0.65
  agent_weight: 0.35
---

## Purpose

This is a sample template for testing purposes.

## Schema

Some schema content here.
"""


@pytest.fixture
def minimal_template_content():
    """Template with only required fields."""
    return """---
template_id: minimal-template-v1.0.0
status: active
---

Content here.
"""


@pytest.fixture
def malformed_yaml_content():
    """Template with malformed YAML."""
    return """---
template_id: broken-template
status: [active  # Missing closing bracket
matching_signals:
  - invalid: structure
---

Content.
"""


@pytest.fixture
def no_frontmatter_content():
    """Template with no YAML frontmatter."""
    return """# Just Markdown

No frontmatter here, just regular content.

## Section

More content.
"""


@pytest.fixture
def temp_templates_dir(sample_template_content, minimal_template_content):
    """Create a temporary templates directory structure."""
    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir) / "templates"

        # Create category directories
        reports_dir = base / "reports"
        checklists_dir = base / "checklists"
        metrics_dir = base / "metrics"

        reports_dir.mkdir(parents=True)
        checklists_dir.mkdir(parents=True)
        metrics_dir.mkdir(parents=True)

        # Create sample templates
        (reports_dir / "reports-sample-v1.0.0.md").write_text(
            sample_template_content.replace("test-template-v1.0.0", "reports-sample-v1.0.0")
        )

        (checklists_dir / "checklists-minimal-v1.0.0.md").write_text(
            minimal_template_content.replace("minimal-template-v1.0.0", "checklists-minimal-v1.0.0")
        )

        # Create a draft template
        draft_content = sample_template_content.replace(
            "status: active", "status: draft"
        ).replace("test-template-v1.0.0", "metrics-draft-v1.0.0")
        (metrics_dir / "metrics-draft-v1.0.0.md").write_text(draft_content)

        yield base


# ============================================================================
# Test MatchingSignals
# ============================================================================

class TestMatchingSignals:
    """Tests for MatchingSignals dataclass."""

    def test_default_values(self):
        """Test default values are sensible."""
        signals = MatchingSignals()

        assert signals.task_keywords == []
        assert signals.file_types == []
        assert signals.operations == []
        assert signals.agent_categories == []
        assert signals.context_tags == []
        assert signals.task_weight == 0.65
        assert signals.agent_weight == 0.35

    def test_custom_values(self):
        """Test custom values are preserved."""
        signals = MatchingSignals(
            task_keywords=["test", "verify"],
            file_types=["*.py"],
            operations=["create"],
            agent_categories=["spec-impl"],
            context_tags=["testing"],
            task_weight=0.70,
            agent_weight=0.30,
        )

        assert signals.task_keywords == ["test", "verify"]
        assert signals.file_types == ["*.py"]
        assert signals.task_weight == 0.70
        assert signals.agent_weight == 0.30


class TestParseMatchingSignals:
    """Tests for parse_matching_signals function."""

    def test_full_signals(self):
        """Test parsing complete matching signals."""
        yaml_data = {
            "matching_signals": {
                "task_keywords": ["test", "verify"],
                "file_types": ["*.py"],
                "operations": ["create"],
                "agent_categories": ["spec-impl"],
                "context_tags": ["testing"],
                "task_weight": 0.60,
                "agent_weight": 0.40,
            }
        }

        signals = parse_matching_signals(yaml_data)

        assert signals.task_keywords == ["test", "verify"]
        assert signals.file_types == ["*.py"]
        assert signals.operations == ["create"]
        assert signals.agent_categories == ["spec-impl"]
        assert signals.context_tags == ["testing"]
        assert signals.task_weight == 0.60
        assert signals.agent_weight == 0.40

    def test_missing_signals(self):
        """Test parsing when matching_signals is missing."""
        yaml_data = {}

        signals = parse_matching_signals(yaml_data)

        assert signals.task_keywords == []
        assert signals.file_types == []
        assert signals.task_weight == 0.65  # default
        assert signals.agent_weight == 0.35  # default

    def test_partial_signals(self):
        """Test parsing with only some fields present."""
        yaml_data = {
            "matching_signals": {
                "task_keywords": ["test"],
                "task_weight": 0.80,
            }
        }

        signals = parse_matching_signals(yaml_data)

        assert signals.task_keywords == ["test"]
        assert signals.file_types == []  # default
        assert signals.task_weight == 0.80
        assert signals.agent_weight == 0.35  # default

    def test_invalid_weight_types(self):
        """Test handling of invalid weight types."""
        yaml_data = {
            "matching_signals": {
                "task_weight": "invalid",
                "agent_weight": None,
            }
        }

        signals = parse_matching_signals(yaml_data)

        # Should fall back to defaults
        assert signals.task_weight == 0.65
        assert signals.agent_weight == 0.35

    def test_weight_clamping(self):
        """Test that weights are clamped to valid range."""
        yaml_data = {
            "matching_signals": {
                "task_weight": 1.5,  # > 1.0
                "agent_weight": -0.5,  # < 0.0
            }
        }

        signals = parse_matching_signals(yaml_data)

        assert signals.task_weight == 1.0  # clamped
        assert signals.agent_weight == 0.0  # clamped

    def test_scalar_to_list_coercion(self):
        """Test that scalar values are coerced to lists."""
        yaml_data = {
            "matching_signals": {
                "task_keywords": "single_keyword",  # should become list
            }
        }

        signals = parse_matching_signals(yaml_data)

        assert signals.task_keywords == ["single_keyword"]


# ============================================================================
# Test YAML Frontmatter Extraction
# ============================================================================

class TestExtractYAMLFrontmatter:
    """Tests for _extract_yaml_frontmatter function."""

    def test_standard_frontmatter(self, sample_template_content):
        """Test extracting standard frontmatter."""
        yaml_content = _extract_yaml_frontmatter(sample_template_content)

        assert yaml_content is not None
        assert "template_id: test-template-v1.0.0" in yaml_content
        assert "status: active" in yaml_content

    def test_no_frontmatter(self, no_frontmatter_content):
        """Test with no frontmatter present."""
        yaml_content = _extract_yaml_frontmatter(no_frontmatter_content)

        assert yaml_content is None

    def test_frontmatter_at_start(self):
        """Test frontmatter at very start of file."""
        content = """---
key: value
---
Content here."""

        yaml_content = _extract_yaml_frontmatter(content)

        assert yaml_content is not None
        assert "key: value" in yaml_content

    def test_frontmatter_with_header(self):
        """Test frontmatter after initial header."""
        content = """# Title

---
key: value
---

Body content."""

        yaml_content = _extract_yaml_frontmatter(content)

        assert yaml_content is not None
        assert "key: value" in yaml_content


# ============================================================================
# Test Category Inference
# ============================================================================

class TestInferCategoryFromPath:
    """Tests for _infer_category_from_path function."""

    def test_reports_category(self):
        """Test inferring reports category."""
        path = Path("/some/path/templates/reports/reports-test-v1.0.0.md")
        category = _infer_category_from_path(path)

        assert category == "reports"

    def test_checklists_category(self):
        """Test inferring checklists category."""
        path = Path("/some/path/templates/checklists/checklists-review-v1.0.0.md")
        category = _infer_category_from_path(path)

        assert category == "checklists"

    def test_metrics_category(self):
        """Test inferring metrics category."""
        path = Path("/some/path/templates/metrics/metrics-baseline-v1.0.0.md")
        category = _infer_category_from_path(path)

        assert category == "metrics"

    def test_unknown_category(self):
        """Test inferring unknown category."""
        path = Path("/random/path/unknown-file.md")
        category = _infer_category_from_path(path)

        assert category == "unknown"

    def test_category_from_filename(self):
        """Test inferring category from filename prefix."""
        path = Path("/no/templates/dir/reports-something.md")
        category = _infer_category_from_path(path)

        assert category == "reports"


# ============================================================================
# Test load_template
# ============================================================================

class TestLoadTemplate:
    """Tests for load_template function."""

    def test_load_valid_template(self, sample_template_content):
        """Test loading a valid template."""
        with tempfile.NamedTemporaryFile(
            mode='w', suffix='.md', delete=False
        ) as f:
            f.write(sample_template_content)
            temp_path = Path(f.name)

        try:
            template = load_template(temp_path)

            assert template.template_id == "test-template-v1.0.0"
            assert template.version == "1.0.0"
            assert template.status == "active"
            assert template.purpose == "Test template for unit testing"
            assert "spec-impl" in template.specialty_scope
            assert template.matching_signals.task_keywords == ["test", "verify"]
            assert template.file_path == temp_path.resolve()
        finally:
            os.unlink(temp_path)

    def test_load_minimal_template(self, minimal_template_content):
        """Test loading a minimal template."""
        with tempfile.NamedTemporaryFile(
            mode='w', suffix='.md', delete=False
        ) as f:
            f.write(minimal_template_content)
            temp_path = Path(f.name)

        try:
            template = load_template(temp_path)

            assert template.template_id == "minimal-template-v1.0.0"
            assert template.version == "0.0.0"  # default
            assert template.status == "active"
            assert template.purpose == ""  # default
        finally:
            os.unlink(temp_path)

    def test_load_nonexistent_file(self):
        """Test loading a nonexistent file."""
        with pytest.raises(FileNotFoundError):
            load_template(Path("/nonexistent/path/template.md"))

    def test_load_no_frontmatter(self, no_frontmatter_content):
        """Test loading file with no frontmatter."""
        with tempfile.NamedTemporaryFile(
            mode='w', suffix='.md', delete=False
        ) as f:
            f.write(no_frontmatter_content)
            temp_path = Path(f.name)

        try:
            with pytest.raises(TemplateLoadError, match="No YAML frontmatter"):
                load_template(temp_path)
        finally:
            os.unlink(temp_path)

    def test_load_missing_template_id(self):
        """Test loading template without template_id."""
        content = """---
version: 1.0.0
status: active
---
Content."""

        with tempfile.NamedTemporaryFile(
            mode='w', suffix='.md', delete=False
        ) as f:
            f.write(content)
            temp_path = Path(f.name)

        try:
            with pytest.raises(TemplateLoadError, match="Missing required field 'template_id'"):
                load_template(temp_path)
        finally:
            os.unlink(temp_path)

    def test_load_invalid_status_fallback(self):
        """Test that invalid status falls back to 'draft'."""
        content = """---
template_id: test-v1.0.0
status: invalid_status
---
Content."""

        with tempfile.NamedTemporaryFile(
            mode='w', suffix='.md', delete=False
        ) as f:
            f.write(content)
            temp_path = Path(f.name)

        try:
            template = load_template(temp_path)
            assert template.status == "draft"
        finally:
            os.unlink(temp_path)


# ============================================================================
# Test load_active_templates
# ============================================================================

class TestLoadActiveTemplates:
    """Tests for load_active_templates function."""

    def test_load_from_temp_dir(self, temp_templates_dir):
        """Test loading active templates from temp directory."""
        templates = load_active_templates(temp_templates_dir)

        # Should only get active templates (not draft)
        assert len(templates) == 2

        template_ids = [t.template_id for t in templates]
        assert "reports-sample-v1.0.0" in template_ids
        assert "checklists-minimal-v1.0.0" in template_ids
        assert "metrics-draft-v1.0.0" not in template_ids  # draft excluded

    def test_load_from_nonexistent_dir(self):
        """Test loading from nonexistent directory."""
        templates = load_active_templates(Path("/nonexistent/path"))

        assert templates == []

    def test_load_from_real_templates_dir(self):
        """Test loading from actual templates directory (integration test)."""
        # This tests against the real templates in the project
        templates = load_active_templates()

        # Should find at least the 3 templates we know exist
        assert len(templates) >= 3

        template_ids = [t.template_id for t in templates]
        assert "reports-task-completion-v1.0.0" in template_ids
        assert "checklists-code-review-v1.0.0" in template_ids
        assert "metrics-baseline-definition-v1.0.0" in template_ids


# ============================================================================
# Test load_all_templates
# ============================================================================

class TestLoadAllTemplates:
    """Tests for load_all_templates function."""

    def test_includes_drafts(self, temp_templates_dir):
        """Test that load_all_templates includes draft templates."""
        templates = load_all_templates(temp_templates_dir)

        # Should get all templates including drafts
        assert len(templates) == 3

        template_ids = [t.template_id for t in templates]
        assert "metrics-draft-v1.0.0" in template_ids


# ============================================================================
# Test get_templates_by_category
# ============================================================================

class TestGetTemplatesByCategory:
    """Tests for get_templates_by_category function."""

    def test_filter_by_category(self, temp_templates_dir):
        """Test filtering templates by category."""
        reports = get_templates_by_category("reports", temp_templates_dir)

        assert len(reports) == 1
        assert reports[0].template_id == "reports-sample-v1.0.0"
        assert reports[0].category == "reports"

    def test_empty_category(self, temp_templates_dir):
        """Test filtering by category with no matches."""
        rubrics = get_templates_by_category("rubrics", temp_templates_dir)

        assert rubrics == []

    def test_include_drafts(self, temp_templates_dir):
        """Test including draft templates."""
        metrics = get_templates_by_category(
            "metrics", temp_templates_dir, active_only=False
        )

        assert len(metrics) == 1
        assert metrics[0].status == "draft"


# ============================================================================
# Test get_template_by_id
# ============================================================================

class TestGetTemplateById:
    """Tests for get_template_by_id function."""

    def test_find_existing_template(self, temp_templates_dir):
        """Test finding an existing template by ID."""
        template = get_template_by_id("reports-sample-v1.0.0", temp_templates_dir)

        assert template is not None
        assert template.template_id == "reports-sample-v1.0.0"

    def test_find_nonexistent_template(self, temp_templates_dir):
        """Test finding a nonexistent template by ID."""
        template = get_template_by_id("nonexistent-v1.0.0", temp_templates_dir)

        assert template is None


# ============================================================================
# Test Constants
# ============================================================================

class TestConstants:
    """Tests for module constants."""

    def test_valid_categories(self):
        """Test VALID_CATEGORIES contains expected values."""
        expected = {"reports", "checklists", "metrics", "search", "rubrics"}
        assert VALID_CATEGORIES == expected

    def test_valid_statuses(self):
        """Test VALID_STATUSES contains expected values."""
        expected = {"active", "deprecated", "draft"}
        assert VALID_STATUSES == expected


# ============================================================================
# Integration Tests
# ============================================================================

class TestIntegration:
    """Integration tests against real templates."""

    def test_load_real_reports_template(self):
        """Test loading the real reports-task-completion template."""
        template = get_template_by_id("reports-task-completion-v1.0.0")

        if template is None:
            pytest.skip("Template not found in default location")

        assert template.version == "1.0.0"
        assert template.category == "reports"
        assert template.status == "active"
        assert "spec-impl" in template.specialty_scope
        assert template.matching_signals.task_weight == 0.65

    def test_load_real_checklists_template(self):
        """Test loading the real checklists-code-review template."""
        template = get_template_by_id("checklists-code-review-v1.0.0")

        if template is None:
            pytest.skip("Template not found in default location")

        assert template.version == "1.0.0"
        assert template.category == "checklists"
        assert template.status == "active"
        assert "review" in template.matching_signals.task_keywords

    def test_load_real_metrics_template(self):
        """Test loading the real metrics-baseline-definition template."""
        template = get_template_by_id("metrics-baseline-definition-v1.0.0")

        if template is None:
            pytest.skip("Template not found in default location")

        assert template.version == "1.0.0"
        assert template.category == "metrics"
        assert template.status == "active"
        assert "ops-health-check" in template.specialty_scope


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
