from pathlib import Path

from ledgers.confidence.monthly_refresh import (
    ACTIVE_LIVE_RUNTIME_FAMILY,
    MonthlyRefreshPipeline,
    validate_refresh_runtime_alignment,
)
from workflows.ml_training_activities import (
    ACTIVE_LIVE_RUNTIME_PRIMARY_ARTIFACT,
    TEMPORAL_TRAINING_MODEL_FAMILY,
    build_training_artifact_contract,
)


def test_build_training_artifact_contract_marks_live_runtime_incompatible(tmp_path):
    project_root = tmp_path / "repo"
    output_dir = project_root / "ledgers" / "confidence"
    output_dir.mkdir(parents=True)

    model_path = output_dir / "catboost_model.cbm"
    calibrator_path = output_dir / "isotonic_calibrator.json"
    checkpoint_path = output_dir / "checkpoint_final.cbm"
    metrics_path = output_dir / "catboost_metrics.json"

    for path in (model_path, calibrator_path, checkpoint_path, metrics_path):
        path.write_text("artifact", encoding="utf-8")

    contract = build_training_artifact_contract(
        project_root,
        agent_name="mem-confidence-trainer",
        output_dir=output_dir,
        model_path=model_path,
        calibrator_path=calibrator_path,
        checkpoint_path=checkpoint_path,
        metrics_path=metrics_path,
    )

    assert contract["producer"]["model_family"] == TEMPORAL_TRAINING_MODEL_FAMILY
    assert contract["artifacts"]["model_path"] == "ledgers/confidence/catboost_model.cbm"
    assert contract["runtime_compatibility"]["is_live_runtime_compatible"] is False
    assert (
        contract["runtime_compatibility"]["live_runtime_family"]
        == ACTIVE_LIVE_RUNTIME_FAMILY
    )
    assert ACTIVE_LIVE_RUNTIME_PRIMARY_ARTIFACT in contract["runtime_compatibility"]["reason"]


def test_validate_refresh_runtime_alignment_blocks_current_refresh_script():
    aligned, details = validate_refresh_runtime_alignment(
        "ledgers/confidence/train_v4_hierarchical.py"
    )

    assert aligned is False
    assert details["training_model_family"] == "v4-hierarchical"
    assert details["live_runtime_family"] == ACTIVE_LIVE_RUNTIME_FAMILY
    assert "Block live refresh" in details["reason"]


def test_monthly_refresh_status_surfaces_runtime_mismatch(tmp_path):
    pipeline = MonthlyRefreshPipeline(
        state_path=str(tmp_path / "refresh_state.json"),
        reports_dir=str(tmp_path / "refresh_reports"),
        project_root=str(tmp_path),
    )

    status = pipeline.get_status()

    assert status["runtime_contract_aligned"] is False
    assert status["training_model_family"] == "v4-hierarchical"
    assert status["live_runtime_family"] == ACTIVE_LIVE_RUNTIME_FAMILY
    assert "v5-combo-table" in status["runtime_contract_reason"]
