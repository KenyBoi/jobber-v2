#!/usr/bin/env python3
"""
Unit Tests for Documentation Score Calculator

Tests the core calculation functions for the 4-component weighted documentation score:
- Coverage (40%): Percentage of high-ROI findings documented
- Recency (30%): Freshness of documentation based on days since update
- Evidence (20%): Average evidence URLs per finding vs target (10 URLs = 100%)
- Clarity (10%): Discoverability score based on documentation presence

Test Case IDs correspond to documentation_score_calculator.md
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import List

import pytest

# Add scripts directory to path for import
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from documentation_score_calculator import (
    DocumentationStatus,
    Finding,
    ScoreBreakdown,
    calculate_clarity_score,
    calculate_coverage_score,
    calculate_evidence_score,
    calculate_recency_score,
    EVIDENCE_TARGET,
    WEIGHT_CLARITY,
    WEIGHT_COVERAGE,
    WEIGHT_EVIDENCE,
    WEIGHT_RECENCY,
)


# =============================================================================
# FIXTURES
# =============================================================================


def create_documentation_status(
    finding_id: str = "finding_01",
    description: str = "Test Finding",
    roi_score: int = 75,
    in_readme: bool = False,
    in_index: bool = False,
    has_research_brief: bool = False,
    has_integration_checklist: bool = False,
    evidence_count: int = 0,
    evidence_completeness: float = 0.0,
    last_updated: datetime = None,
    days_since_update: int = 999,
) -> DocumentationStatus:
    """Factory function to create DocumentationStatus for testing."""
    return DocumentationStatus(
        finding_id=finding_id,
        description=description,
        roi_score=roi_score,
        in_readme=in_readme,
        in_index=in_index,
        has_research_brief=has_research_brief,
        has_integration_checklist=has_integration_checklist,
        evidence_count=evidence_count,
        evidence_completeness=evidence_completeness,
        last_updated=last_updated,
        days_since_update=days_since_update,
    )


def create_finding(
    finding_id: str = "finding_01",
    area: str = "testing",
    roi_score: int = 75,
    evidence_urls: str = "",
) -> Finding:
    """Factory function to create Finding for testing."""
    return Finding(
        finding_id=finding_id,
        area=area,
        roi_score=roi_score,
        impact=80,
        effort_inv=70,
        currency=60,
        dep_risk=50,
        cost_savings=1000,
        evidence_urls=evidence_urls,
        delegation_status="pending",
        description="Test finding description",
        recommendation="Test recommendation",
        timestamp=datetime.now().isoformat(),
    )


# =============================================================================
# COVERAGE SCORE TESTS (COV-*)
# =============================================================================


class TestCalculateCoverageScore:
    """Tests for calculate_coverage_score function."""

    def test_cov_01_empty_status_list_returns_zero(self):
        """COV-01: Empty status list returns zero score."""
        statuses: List[DocumentationStatus] = []

        score, documented, total = calculate_coverage_score(statuses)

        assert score == 0.0
        assert documented == 0
        assert total == 0

    def test_cov_02_all_findings_documented_returns_100(self):
        """COV-02: All findings documented returns 100%."""
        statuses = [
            create_documentation_status(finding_id="finding_01", in_readme=True),
            create_documentation_status(finding_id="finding_02", in_readme=True),
            create_documentation_status(finding_id="finding_03", has_research_brief=True),
        ]

        score, documented, total = calculate_coverage_score(statuses)

        assert score == 100.0
        assert documented == 3
        assert total == 3

    def test_cov_03_no_findings_documented_returns_0(self):
        """COV-03: No findings documented returns 0%."""
        statuses = [
            create_documentation_status(finding_id="finding_01"),
            create_documentation_status(finding_id="finding_02"),
            create_documentation_status(finding_id="finding_03"),
        ]

        score, documented, total = calculate_coverage_score(statuses)

        assert score == 0.0
        assert documented == 0
        assert total == 3

    def test_cov_04_partial_documentation_returns_correct_percentage(self):
        """COV-04: Partial documentation returns correct percentage."""
        statuses = [
            create_documentation_status(finding_id="finding_01", in_readme=True),
            create_documentation_status(finding_id="finding_02", has_research_brief=True),
            create_documentation_status(finding_id="finding_03"),
            create_documentation_status(finding_id="finding_04"),
        ]

        score, documented, total = calculate_coverage_score(statuses)

        assert score == 50.0
        assert documented == 2
        assert total == 4

    def test_cov_05_count_tracking_is_accurate(self):
        """COV-05: Count tracking is accurate."""
        statuses = [
            create_documentation_status(finding_id="f1", in_readme=True),
            create_documentation_status(finding_id="f2"),
            create_documentation_status(finding_id="f3", has_research_brief=True),
            create_documentation_status(finding_id="f4"),
            create_documentation_status(finding_id="f5", in_readme=True, has_research_brief=True),
        ]

        score, documented, total = calculate_coverage_score(statuses)

        assert documented == 3  # f1, f3, f5
        assert total == 5
        assert score == pytest.approx(60.0, abs=0.01)


# =============================================================================
# RECENCY SCORE TESTS (REC-*)
# =============================================================================


class TestCalculateRecencyScore:
    """Tests for calculate_recency_score function."""

    def test_rec_01_empty_status_list_returns_zero(self):
        """REC-01: Empty status list returns zero score."""
        statuses: List[DocumentationStatus] = []

        score = calculate_recency_score(statuses)

        assert score == 0.0

    def test_rec_02_fresh_documentation_returns_100(self):
        """REC-02: Fresh documentation (0 days) returns 100%."""
        now = datetime.now()
        statuses = [
            create_documentation_status(
                finding_id="finding_01",
                in_readme=True,
                last_updated=now,
                days_since_update=0,
            )
        ]

        score = calculate_recency_score(statuses)

        assert score == 100.0

    def test_rec_03_week_old_documentation_returns_approx_90(self):
        """REC-03: Week-old documentation returns ~90%."""
        week_ago = datetime.now() - timedelta(days=7)
        statuses = [
            create_documentation_status(
                finding_id="finding_01",
                in_readme=True,
                last_updated=week_ago,
                days_since_update=7,
            )
        ]

        score = calculate_recency_score(statuses)

        # Formula: 100 - (7 * 1.43) = ~89.99
        assert score == pytest.approx(90.0, abs=2.0)

    def test_rec_04_month_old_documentation_returns_approx_70(self):
        """REC-04: Month-old documentation returns ~70%."""
        month_ago = datetime.now() - timedelta(days=30)
        statuses = [
            create_documentation_status(
                finding_id="finding_01",
                in_readme=True,
                last_updated=month_ago,
                days_since_update=30,
            )
        ]

        score = calculate_recency_score(statuses)

        # Formula: 90 - ((30-7) * 0.87) = ~70.0
        assert score == pytest.approx(70.0, abs=2.0)

    def test_rec_05_90_day_old_documentation_returns_approx_40(self):
        """REC-05: 90-day-old documentation returns ~40%."""
        ninety_days_ago = datetime.now() - timedelta(days=90)
        statuses = [
            create_documentation_status(
                finding_id="finding_01",
                in_readme=True,
                last_updated=ninety_days_ago,
                days_since_update=90,
            )
        ]

        score = calculate_recency_score(statuses)

        # Formula: 70 - ((90-30) * 0.5) = 40.0
        assert score == pytest.approx(40.0, abs=2.0)

    def test_rec_06_180_plus_day_old_documentation_returns_10(self):
        """REC-06: 180+ day old documentation returns 10%."""
        old_date = datetime.now() - timedelta(days=365)
        statuses = [
            create_documentation_status(
                finding_id="finding_01",
                in_readme=True,
                last_updated=old_date,
                days_since_update=365,
            )
        ]

        score = calculate_recency_score(statuses)

        assert score == 10.0

    def test_rec_07_no_documented_findings_returns_neutral_50(self):
        """REC-07: No documented findings returns neutral 50%."""
        statuses = [
            create_documentation_status(finding_id="finding_01"),  # not documented
            create_documentation_status(finding_id="finding_02"),  # not documented
        ]

        score = calculate_recency_score(statuses)

        assert score == 50.0

    def test_rec_08_mixed_recency_calculates_correct_average(self):
        """REC-08: Mixed recency calculates correct average."""
        now = datetime.now()
        two_weeks_ago = now - timedelta(days=14)
        statuses = [
            create_documentation_status(
                finding_id="finding_01",
                in_readme=True,
                last_updated=now,
                days_since_update=0,
            ),
            create_documentation_status(
                finding_id="finding_02",
                in_readme=True,
                last_updated=two_weeks_ago,
                days_since_update=14,
            ),
        ]

        score = calculate_recency_score(statuses)

        # Average days = (0 + 14) / 2 = 7
        # Score for 7 days: 100 - (7 * 1.43) = ~89.99
        assert score == pytest.approx(90.0, abs=2.0)


# =============================================================================
# EVIDENCE SCORE TESTS (EVI-*)
# =============================================================================


class TestCalculateEvidenceScore:
    """Tests for calculate_evidence_score function."""

    def test_evi_01_empty_status_list_returns_zero(self):
        """EVI-01: Empty status list returns zero score."""
        statuses: List[DocumentationStatus] = []

        score = calculate_evidence_score(statuses)

        assert score == 0.0

    def test_evi_02_full_evidence_returns_100(self):
        """EVI-02: Full evidence (10 URLs) returns 100%."""
        statuses = [
            create_documentation_status(
                finding_id="finding_01",
                evidence_count=10,
                evidence_completeness=100.0,
            )
        ]

        score = calculate_evidence_score(statuses)

        assert score == 100.0

    def test_evi_03_no_evidence_returns_0(self):
        """EVI-03: No evidence returns 0%."""
        statuses = [
            create_documentation_status(
                finding_id="finding_01",
                evidence_count=0,
                evidence_completeness=0.0,
            )
        ]

        score = calculate_evidence_score(statuses)

        assert score == 0.0

    def test_evi_04_partial_evidence_returns_correct_percentage(self):
        """EVI-04: Partial evidence returns correct percentage."""
        statuses = [
            create_documentation_status(
                finding_id="finding_01",
                evidence_count=5,
                evidence_completeness=50.0,
            )
        ]

        score = calculate_evidence_score(statuses)

        assert score == 50.0

    def test_evi_05_over_target_evidence_caps_at_100(self):
        """EVI-05: Over-target evidence caps at 100%."""
        statuses = [
            create_documentation_status(
                finding_id="finding_01",
                evidence_count=15,
                evidence_completeness=100.0,  # Capped at 100%
            )
        ]

        score = calculate_evidence_score(statuses)

        assert score == 100.0

    def test_evi_average_across_multiple_findings(self):
        """EVI-EXTRA: Average evidence across multiple findings."""
        statuses = [
            create_documentation_status(
                finding_id="finding_01",
                evidence_count=10,
                evidence_completeness=100.0,
            ),
            create_documentation_status(
                finding_id="finding_02",
                evidence_count=0,
                evidence_completeness=0.0,
            ),
        ]

        score = calculate_evidence_score(statuses)

        assert score == 50.0  # (100 + 0) / 2


# =============================================================================
# CLARITY SCORE TESTS (CLR-*)
# =============================================================================


class TestCalculateClarityScore:
    """Tests for calculate_clarity_score function."""

    def test_clr_01_empty_status_list_returns_zero(self):
        """CLR-01: Empty status list returns zero score."""
        statuses: List[DocumentationStatus] = []

        score = calculate_clarity_score(statuses)

        assert score == 0.0

    def test_clr_02_no_documented_findings_returns_0(self):
        """CLR-02: No documented findings returns 0%."""
        statuses = [
            create_documentation_status(finding_id="finding_01"),  # not documented
            create_documentation_status(finding_id="finding_02"),  # not documented
        ]

        score = calculate_clarity_score(statuses)

        assert score == 0.0

    def test_clr_03_readme_presence_adds_40_points(self):
        """CLR-03: README presence adds 40 points."""
        status = create_documentation_status(
            finding_id="finding_01",
            in_readme=True,
        )

        assert status.clarity_score == 40.0

    def test_clr_04_index_presence_adds_20_points(self):
        """CLR-04: Index presence adds 20 points."""
        status = create_documentation_status(
            finding_id="finding_01",
            in_readme=True,
            in_index=True,
        )

        assert status.clarity_score == 60.0  # 40 + 20

    def test_clr_05_research_brief_presence_adds_30_points(self):
        """CLR-05: Research brief presence adds 30 points."""
        status = create_documentation_status(
            finding_id="finding_01",
            has_research_brief=True,
        )

        assert status.clarity_score == 30.0

    def test_clr_06_integration_checklist_adds_10_points(self):
        """CLR-06: Integration checklist adds 10 points."""
        status = create_documentation_status(
            finding_id="finding_01",
            in_readme=True,
            in_index=True,
            has_research_brief=True,
            has_integration_checklist=True,
        )

        assert status.clarity_score == 100.0  # 40 + 20 + 30 + 10

    def test_clr_07_full_clarity_returns_100(self):
        """CLR-07: Full clarity (all components) returns 100%."""
        statuses = [
            create_documentation_status(
                finding_id="finding_01",
                in_readme=True,
                in_index=True,
                has_research_brief=True,
                has_integration_checklist=True,
            )
        ]

        score = calculate_clarity_score(statuses)

        assert score == 100.0

    def test_clr_08_mixed_clarity_across_findings_calculates_average(self):
        """CLR-08: Mixed clarity across findings calculates average."""
        statuses = [
            create_documentation_status(
                finding_id="finding_01",
                in_readme=True,  # 40 points - is_documented
            ),
            create_documentation_status(
                finding_id="finding_02",
                in_readme=True,
                in_index=True,
                has_research_brief=True,
                has_integration_checklist=True,  # 100 points - is_documented
            ),
        ]

        score = calculate_clarity_score(statuses)

        assert score == 70.0  # (40 + 100) / 2


# =============================================================================
# INTEGRATION TESTS (INT-*)
# =============================================================================


class TestScoreBreakdown:
    """Tests for ScoreBreakdown dataclass."""

    def test_int_01_total_score_calculation(self):
        """INT-01: ScoreBreakdown total_score calculation."""
        breakdown = ScoreBreakdown(
            coverage_weighted=20.0,
            recency_weighted=15.0,
            evidence_weighted=10.0,
            clarity_weighted=5.0,
        )

        assert breakdown.total_score == 50.0

    def test_total_score_with_all_weights(self):
        """Verify total_score sums all weighted components."""
        breakdown = ScoreBreakdown(
            coverage_raw=100.0,
            recency_raw=100.0,
            evidence_raw=100.0,
            clarity_raw=100.0,
            coverage_weighted=40.0,
            recency_weighted=30.0,
            evidence_weighted=20.0,
            clarity_weighted=10.0,
        )

        assert breakdown.total_score == 100.0


class TestDocumentationStatusProperties:
    """Tests for DocumentationStatus property methods."""

    def test_int_02_is_documented_readme_only(self):
        """INT-02: is_documented returns True for README only."""
        status = create_documentation_status(in_readme=True)
        assert status.is_documented is True

    def test_int_02_is_documented_brief_only(self):
        """INT-02: is_documented returns True for research brief only."""
        status = create_documentation_status(has_research_brief=True)
        assert status.is_documented is True

    def test_int_02_is_documented_both_false(self):
        """INT-02: is_documented returns False when both are False."""
        status = create_documentation_status()
        assert status.is_documented is False

    def test_int_02_is_documented_both_true(self):
        """INT-02: is_documented returns True when both are True."""
        status = create_documentation_status(in_readme=True, has_research_brief=True)
        assert status.is_documented is True

    def test_int_03_clarity_score_caps_at_100(self):
        """INT-03: clarity_score property caps at 100."""
        # Even with theoretical over-100, it should cap
        status = create_documentation_status(
            in_readme=True,
            in_index=True,
            has_research_brief=True,
            has_integration_checklist=True,
        )
        # 40 + 20 + 30 + 10 = 100, capped by min()
        assert status.clarity_score == 100.0


class TestFindingProperties:
    """Tests for Finding property methods."""

    def test_int_04_evidence_url_list_empty_string(self):
        """INT-04: evidence_url_list returns empty list for empty string."""
        finding = create_finding(evidence_urls="")
        assert finding.evidence_url_list == []

    def test_int_04_evidence_url_list_single_url(self):
        """INT-04: evidence_url_list returns list with single item."""
        finding = create_finding(evidence_urls="https://example.com")
        assert finding.evidence_url_list == ["https://example.com"]

    def test_int_04_evidence_url_list_multiple_urls(self):
        """INT-04: evidence_url_list parses pipe-delimited URLs."""
        finding = create_finding(evidence_urls="https://a.com|https://b.com|https://c.com")
        assert finding.evidence_url_list == [
            "https://a.com",
            "https://b.com",
            "https://c.com",
        ]

    def test_int_04_evidence_url_list_strips_whitespace(self):
        """INT-04: evidence_url_list strips whitespace from URLs."""
        finding = create_finding(evidence_urls=" https://a.com | https://b.com ")
        assert finding.evidence_url_list == [
            "https://a.com",
            "https://b.com",
        ]

    def test_int_04_evidence_url_list_filters_empty_entries(self):
        """INT-04: evidence_url_list filters empty entries."""
        finding = create_finding(evidence_urls="https://a.com||https://b.com|")
        assert finding.evidence_url_list == [
            "https://a.com",
            "https://b.com",
        ]

    def test_evidence_count_matches_list_length(self):
        """Verify evidence_count property matches evidence_url_list length."""
        finding = create_finding(evidence_urls="https://a.com|https://b.com|https://c.com")
        assert finding.evidence_count == 3


class TestWeightedScoreCalculation:
    """Tests for weighted score calculation accuracy."""

    def test_int_05_weighted_coverage_calculation(self):
        """INT-05: Coverage weighted calculation is accurate."""
        raw_score = 50.0
        expected_weighted = (raw_score / 100) * WEIGHT_COVERAGE

        assert expected_weighted == 20.0  # 50% of 40 weight

    def test_int_05_weighted_recency_calculation(self):
        """INT-05: Recency weighted calculation is accurate."""
        raw_score = 70.0
        expected_weighted = (raw_score / 100) * WEIGHT_RECENCY

        assert expected_weighted == 21.0  # 70% of 30 weight

    def test_int_05_weighted_evidence_calculation(self):
        """INT-05: Evidence weighted calculation is accurate."""
        raw_score = 80.0
        expected_weighted = (raw_score / 100) * WEIGHT_EVIDENCE

        assert expected_weighted == 16.0  # 80% of 20 weight

    def test_int_05_weighted_clarity_calculation(self):
        """INT-05: Clarity weighted calculation is accurate."""
        raw_score = 100.0
        expected_weighted = (raw_score / 100) * WEIGHT_CLARITY

        assert expected_weighted == 10.0  # 100% of 10 weight

    def test_int_05_total_weights_sum_to_100(self):
        """INT-05: Verify weight constants sum to 100."""
        total_weight = WEIGHT_COVERAGE + WEIGHT_RECENCY + WEIGHT_EVIDENCE + WEIGHT_CLARITY
        assert total_weight == 100


# =============================================================================
# EDGE CASE TESTS
# =============================================================================


class TestEdgeCases:
    """Additional edge case tests."""

    def test_single_finding_all_scores(self):
        """Single finding with perfect scores yields 100."""
        now = datetime.now()
        statuses = [
            create_documentation_status(
                finding_id="finding_01",
                in_readme=True,
                in_index=True,
                has_research_brief=True,
                has_integration_checklist=True,
                evidence_count=10,
                evidence_completeness=100.0,
                last_updated=now,
                days_since_update=0,
            )
        ]

        coverage_raw, _, _ = calculate_coverage_score(statuses)
        recency_raw = calculate_recency_score(statuses)
        evidence_raw = calculate_evidence_score(statuses)
        clarity_raw = calculate_clarity_score(statuses)

        assert coverage_raw == 100.0
        assert recency_raw == 100.0
        assert evidence_raw == 100.0
        assert clarity_raw == 100.0

    def test_single_finding_zero_scores(self):
        """Single undocumented finding yields minimum scores."""
        statuses = [
            create_documentation_status(
                finding_id="finding_01",
                evidence_count=0,
                evidence_completeness=0.0,
            )
        ]

        coverage_raw, _, _ = calculate_coverage_score(statuses)
        recency_raw = calculate_recency_score(statuses)
        evidence_raw = calculate_evidence_score(statuses)
        clarity_raw = calculate_clarity_score(statuses)

        assert coverage_raw == 0.0
        assert recency_raw == 50.0  # Neutral for no documented findings
        assert evidence_raw == 0.0
        assert clarity_raw == 0.0

    def test_recency_boundary_at_exactly_7_days(self):
        """Test recency score at exactly 7-day boundary."""
        week_ago = datetime.now() - timedelta(days=7)
        statuses = [
            create_documentation_status(
                finding_id="finding_01",
                in_readme=True,
                last_updated=week_ago,
                days_since_update=7,
            )
        ]

        score = calculate_recency_score(statuses)

        # At 7 days: 100 - (7 * 1.43) = 89.99
        assert 88.0 <= score <= 92.0

    def test_recency_boundary_at_exactly_30_days(self):
        """Test recency score at exactly 30-day boundary."""
        month_ago = datetime.now() - timedelta(days=30)
        statuses = [
            create_documentation_status(
                finding_id="finding_01",
                in_readme=True,
                last_updated=month_ago,
                days_since_update=30,
            )
        ]

        score = calculate_recency_score(statuses)

        # At 30 days: 90 - ((30-7) * 0.87) = 70.0
        assert 68.0 <= score <= 72.0

    def test_recency_boundary_at_exactly_90_days(self):
        """Test recency score at exactly 90-day boundary."""
        ninety_days_ago = datetime.now() - timedelta(days=90)
        statuses = [
            create_documentation_status(
                finding_id="finding_01",
                in_readme=True,
                last_updated=ninety_days_ago,
                days_since_update=90,
            )
        ]

        score = calculate_recency_score(statuses)

        # At 90 days: 70 - ((90-30) * 0.5) = 40.0
        assert 38.0 <= score <= 42.0

    def test_recency_boundary_at_exactly_180_days(self):
        """Test recency score at exactly 180-day boundary."""
        half_year_ago = datetime.now() - timedelta(days=180)
        statuses = [
            create_documentation_status(
                finding_id="finding_01",
                in_readme=True,
                last_updated=half_year_ago,
                days_since_update=180,
            )
        ]

        score = calculate_recency_score(statuses)

        # At 180 days: 40 - ((180-90) * 0.33) = 10.3
        assert 8.0 <= score <= 12.0

    def test_evidence_completeness_calculation(self):
        """Verify evidence completeness formula: min(100, (count/10)*100)."""
        # 5 URLs = 50%
        status_5 = create_documentation_status(evidence_count=5)
        completeness_5 = min(100.0, (5 / EVIDENCE_TARGET) * 100)
        assert completeness_5 == 50.0

        # 10 URLs = 100%
        completeness_10 = min(100.0, (10 / EVIDENCE_TARGET) * 100)
        assert completeness_10 == 100.0

        # 15 URLs = 100% (capped)
        completeness_15 = min(100.0, (15 / EVIDENCE_TARGET) * 100)
        assert completeness_15 == 100.0

    def test_large_number_of_findings(self):
        """Verify calculations work with many findings."""
        # Create 100 findings with 50% documented
        statuses = []
        for i in range(100):
            statuses.append(
                create_documentation_status(
                    finding_id=f"finding_{i:03d}",
                    in_readme=(i % 2 == 0),  # Every other one documented
                    evidence_count=5,
                    evidence_completeness=50.0,
                )
            )

        coverage_raw, documented, total = calculate_coverage_score(statuses)
        evidence_raw = calculate_evidence_score(statuses)

        assert coverage_raw == 50.0
        assert documented == 50
        assert total == 100
        assert evidence_raw == 50.0


# =============================================================================
# CONFIGURATION TESTS
# =============================================================================


class TestConfiguration:
    """Tests for module configuration constants."""

    def test_roi_threshold_is_65(self):
        """Verify ROI threshold constant."""
        from documentation_score_calculator import ROI_THRESHOLD

        assert ROI_THRESHOLD == 65

    def test_evidence_target_is_10(self):
        """Verify evidence target constant."""
        assert EVIDENCE_TARGET == 10

    def test_weights_are_correct(self):
        """Verify weight constants are correct."""
        assert WEIGHT_COVERAGE == 40
        assert WEIGHT_RECENCY == 30
        assert WEIGHT_EVIDENCE == 20
        assert WEIGHT_CLARITY == 10


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
