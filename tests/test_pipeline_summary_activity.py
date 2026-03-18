import asyncio
import json
from pathlib import Path

from workflows.pipeline_config import HardenedPipelineConfig
from workflows.pipeline_summary_activity import generate_sprint_summary


def test_generate_sprint_summary_writes_operator_review_pipeline(tmp_path: Path) -> None:
    ledger_dir = tmp_path / "ledger"
    a2a_dir = tmp_path / "a2a"
    (a2a_dir / "sprints").mkdir(parents=True, exist_ok=True)
    sprint_file = a2a_dir / "sprints" / "spr-setup01.json"
    sprint_file.write_text(json.dumps({"id": "spr-setup01", "status": "active"}), encoding="utf-8")

    config = HardenedPipelineConfig(
        ledger_output_dir=str(ledger_dir),
        a2a_data_dir=str(a2a_dir),
        emit_completion_event=False,
    )

    manifest = {
        "pipeline_id": "hep-setup01",
        "sprint_id": "spr-setup01",
        "pipeline_name": "Setup-01 Pipeline",
        "estimated_duration_hours": 3.0,
        "dispatch_report_path": str(tmp_path / "dispatch.md"),
    }
    task_results = [
        {
            "pool_task_id": "pt-001",
            "task_num": "SETUP-01-A",
            "agent_name": "spec-impl",
            "status": "completed",
            "output": "Implemented merged metrics pipeline",
            "artifacts": ["metrics.json"],
            "files_changed": ["workflows/pipeline_summary_activity.py"],
            "tests_written": 2,
            "tests_passed": 2,
            "tests_failed": 0,
            "wall_clock_seconds": 120.0,
            "completed_at": "2026-03-14T01:00:00",
        },
        {
            "pool_task_id": "pt-002",
            "task_num": "SETUP-01-B",
            "agent_name": "spec-impl",
            "status": "completed",
            "output": "Formatted operator review output",
            "artifacts": ["review.md"],
            "files_changed": ["workflows/pipeline_types.py"],
            "tests_written": 1,
            "tests_passed": 1,
            "tests_failed": 0,
            "wall_clock_seconds": 90.0,
            "completed_at": "2026-03-14T01:05:00",
        },
    ]
    review_verdicts = [
        {
            "pool_task_id": "pt-001",
            "task_num": "SETUP-01-A",
            "agent_name": "spec-impl",
            "verdict": "accepted",
            "quality_score": 92.0,
            "score_breakdown": {"test_pass_rate": 100.0},
            "feedback": "Ready for promotion",
            "reviewed_at": "2026-03-14T01:10:00",
        },
        {
            "pool_task_id": "pt-002",
            "task_num": "SETUP-01-B",
            "agent_name": "spec-impl",
            "verdict": "accepted_with_notes",
            "quality_score": 74.0,
            "score_breakdown": {"code_review": 70.0},
            "feedback": "Review formatting is acceptable with notes",
            "reviewed_at": "2026-03-14T01:12:00",
        },
    ]

    summary = asyncio.run(
        generate_sprint_summary(
            manifest,
            task_results,
            review_verdicts,
            "2026-03-14T01:00:00",
            config.__dict__,
        )
    )

    merged_metrics_path = Path(summary["merged_metrics_path"])
    operator_review_path = Path(summary["operator_review_path"])
    promotion_evidence_path = Path(summary["promotion_evidence_path"])
    summary_report_path = Path(summary["summary_report_path"])

    assert merged_metrics_path.exists()
    assert operator_review_path.exists()
    assert promotion_evidence_path.exists()
    assert summary_report_path.exists()

    merged_metrics = json.loads(merged_metrics_path.read_text(encoding="utf-8"))
    assert merged_metrics["headline_metrics"]["total_tasks"] == 2
    assert merged_metrics["promotion_metrics"]["promotion_ready"] == 1
    assert merged_metrics["promotion_metrics"]["manual_review_required"] == 1

    operator_review = operator_review_path.read_text(encoding="utf-8")
    assert "## Merged Metrics" in operator_review
    assert "SETUP-01-A" in operator_review
    assert "promotion_ready" in operator_review

    promotion_evidence = json.loads(promotion_evidence_path.read_text(encoding="utf-8"))
    assert promotion_evidence["promotion_metrics"]["blocked"] == 0
    assert promotion_evidence["evidence"][0]["recommended_action"] == "promote"
    assert promotion_evidence["evidence"][1]["recommended_action"] == "review_then_promote"

    summary_report = summary_report_path.read_text(encoding="utf-8")
    assert str(merged_metrics_path) in summary_report
    assert str(operator_review_path) in summary_report
    assert str(promotion_evidence_path) in summary_report
