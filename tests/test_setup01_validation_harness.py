from __future__ import annotations

import json
from pathlib import Path

from verification_harness.setup01_validation import ValidationStatus, validate_setup01


def _write(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


def test_setup01_validation_passes_with_positive_expectancy_low_drawdown_and_clean_review(
    tmp_path: Path,
) -> None:
    evidence_path = _write(
        tmp_path / "setup01-evidence.json",
        json.dumps(
            {
                "summary": {
                    "expectancy_per_trade_usd": 12.5,
                    "max_drawdown_pct": 7.25,
                },
                "trades": [
                    {"net_pnl": 20.0},
                    {"net_pnl": -5.0},
                    {"net_pnl": 22.5},
                ],
            }
        ),
    )
    review_path = _write(
        tmp_path / "setup01-review.md",
        "\n".join(
            [
                "# Setup-01 Review",
                "",
                "**STATUS**: PASS",
                "",
                "No critical issues found.",
                "No high severity findings remain.",
            ]
        ),
    )

    result = validate_setup01(evidence_path, review_path)

    assert result.overall_status is ValidationStatus.PASS
    assert result.expectancy.status is ValidationStatus.PASS
    assert result.drawdown.status is ValidationStatus.PASS
    assert result.rule_adherence.status is ValidationStatus.PASS
    assert result.extracted_metrics["expectancy"] == 12.5
    assert result.extracted_metrics["max_drawdown_pct"] == 7.25


def test_setup01_validation_blocks_when_evidence_is_missing_required_metrics(
    tmp_path: Path,
) -> None:
    evidence_path = _write(
        tmp_path / "setup01-evidence.json",
        json.dumps({"summary": {"trade_count": 14}}),
    )
    review_path = _write(
        tmp_path / "setup01-review.json",
        json.dumps(
            {
                "status": "PASS",
                "findings": [],
            }
        ),
    )

    result = validate_setup01(evidence_path, review_path)

    assert result.overall_status is ValidationStatus.BLOCKED
    assert result.expectancy.status is ValidationStatus.BLOCKED
    assert result.drawdown.status is ValidationStatus.BLOCKED
    assert result.rule_adherence.status is ValidationStatus.PASS


def test_setup01_validation_fails_on_review_severity_breach(tmp_path: Path) -> None:
    evidence_path = _write(
        tmp_path / "setup01-evidence.md",
        "\n".join(
            [
                "Expectancy: 1.75",
                "Max Drawdown: 9.5%",
            ]
        ),
    )
    review_path = _write(
        tmp_path / "setup01-review.json",
        json.dumps(
            {
                "status": "FAIL",
                "findings": [
                    {"severity": "high", "title": "Rule breach"},
                ],
            }
        ),
    )

    result = validate_setup01(evidence_path, review_path)

    assert result.overall_status is ValidationStatus.FAIL
    assert result.expectancy.status is ValidationStatus.PASS
    assert result.drawdown.status is ValidationStatus.PASS
    assert result.rule_adherence.status is ValidationStatus.FAIL
