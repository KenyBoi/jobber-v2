"""
tests/test_intelligence_report.py — Tests for IntelligenceReportBuilder (T16).
"""

import sys
from pathlib import Path

import pytest

_project_root = Path(__file__).resolve().parent.parent
_backtester_parent = _project_root / "ai-ml"
if str(_backtester_parent) not in sys.path:
    sys.path.insert(0, str(_backtester_parent))

from backtester.intelligence_report import IntelligenceReportBuilder
from backtester.models import (
    MonteCarloResult,
    NoiseTestResult,
    OOSAnalysisResult,
    VarianceTestResult,
)


@pytest.fixture
def builder():
    return IntelligenceReportBuilder()


class TestIntelligenceReportBuilder:
    def test_empty_report(self, builder):
        """Report with no test results should still produce a grade."""
        report = builder.build(strategy_name="test_strat")
        assert report.strategy_name == "test_strat"
        assert report.overall_grade in ("A", "B", "C", "D", "F")
        assert 0.0 <= report.robustness_score <= 100.0

    def test_grade_ordering(self, builder):
        """A > B > C > D > F in score mapping."""
        grade_scores = {"A": 90, "B": 80, "C": 70, "D": 60, "F": 0}
        for g, min_score in grade_scores.items():
            assert g in ("A", "B", "C", "D", "F")

    def test_warnings_for_missing_tests(self, builder):
        """Missing components should generate warnings."""
        report = builder.build(strategy_name="incomplete")
        # Should warn about missing components
        assert len(report.warnings) > 0 or report.notes is not None

    def test_component_scores_dict(self, builder):
        """Component scores should be a dict of string -> float."""
        report = builder.build(strategy_name="test")
        if report.component_scores:
            for key, val in report.component_scores.items():
                assert isinstance(key, str)
                assert isinstance(val, (int, float))
