import json
from pathlib import Path

from utilities.shared.setup01_stop_target_report import (
    build_setup01_stop_target_adherence_report,
    render_setup01_stop_target_adherence_markdown,
    write_setup01_stop_target_adherence_report,
)


def test_build_setup01_stop_target_adherence_report_tracks_focus_150_cohort():
    payload = {
        "metadata": {"phase": "2v2", "engine": "tick-level"},
        "all_results": [
            {
                "strategy": "SetupA",
                "signal": "sig_a",
                "tp": 8,
                "sl": 1,
                "train_n": 150,
                "test_n": 99,
                "test_tp_pct": 0.0808,
                "test_sl_pct": 0.9192,
                "test_pf": 0.2653,
                "test_exp": -1.5127,
                "edge_retention": 0.5115,
                "grade": "FAIL",
            },
            {
                "strategy": "SetupB",
                "signal": "sig_b",
                "tp": 4,
                "sl": 2,
                "train_n": 150,
                "test_n": 99,
                "test_tp_pct": 0.3939,
                "test_sl_pct": 0.6061,
                "test_pf": 0.5537,
                "test_exp": -0.8764,
                "edge_retention": 0.975,
                "grade": "FAIL",
            },
            {
                "strategy": "SetupC",
                "signal": "sig_c",
                "tp": 12,
                "sl": 1,
                "train_n": 500,
                "test_n": 100,
                "test_tp_pct": 0.20,
                "test_sl_pct": 0.80,
                "test_pf": 0.65,
                "test_exp": -0.5,
                "edge_retention": 1.1,
                "grade": "FAIL",
            },
        ],
        "viable": [],
    }

    report = build_setup01_stop_target_adherence_report(payload, focus_train_n=150, top_n=2)

    assert report["summary"]["combos_reviewed"] == 3
    assert report["summary"]["viable_count"] == 0
    assert report["summary"]["weighted_target_rate"] == 0.2248
    assert report["summary"]["weighted_stop_rate"] == 0.7752
    assert len(report["focus_rows"]) == 2
    assert report["focus_rows"][0]["strategy"] == "SetupB"
    assert report["focus_rows"][0]["target_hits"] == 39
    assert report["focus_rows"][0]["stop_hits"] == 60
    assert report["top_by_target"][0]["strategy"] == "SetupB"


def test_render_setup01_stop_target_adherence_markdown_contains_honest_sections():
    report = {
        "metadata": {
            "engine": "tick-level",
            "phase": "2v2",
            "data_period": "2026-01-12 to 2026-02-19",
            "train_test_split": "70/30",
        },
        "summary": {
            "combos_reviewed": 2,
            "viable_count": 0,
            "total_test_trades": 198,
            "weighted_target_rate": 0.2,
            "weighted_stop_rate": 0.8,
            "weighted_stop_minus_target": 0.6,
        },
        "honest_verdict": {
            "status": "FAIL_CLOSED",
            "headline": "Targets lose to stops.",
            "evidence": ["0 viable strategies out of 2 tested combos"],
        },
        "focus_train_n": 150,
        "focus_rows": [
            {
                "strategy": "SetupB",
                "signal": "sig_b",
                "tp": 4,
                "sl": 2,
                "train_n": 150,
                "test_n": 99,
                "target_hits": 39,
                "stop_hits": 60,
                "test_tp_pct": 0.3939,
                "test_sl_pct": 0.6061,
                "test_pf": 0.5537,
                "test_exp": -0.8764,
                "grade": "FAIL",
            }
        ],
        "top_by_target": [
            {
                "strategy": "SetupB",
                "signal": "sig_b",
                "tp": 4,
                "sl": 2,
                "test_n": 99,
                "target_hits": 39,
                "stop_hits": 60,
                "test_tp_pct": 0.3939,
                "test_sl_pct": 0.6061,
                "test_pf": 0.5537,
                "edge_retention": 0.975,
                "grade": "FAIL",
            }
        ],
    }

    markdown = render_setup01_stop_target_adherence_markdown(report)

    assert "# Setup-01 Stop/Target Adherence Report" in markdown
    assert "## Honest Verdict" in markdown
    assert "Focus Cohort: `train_n = 150`" in markdown
    assert "SetupB" in markdown
    assert "39" in markdown
    assert "60" in markdown


def test_write_setup01_stop_target_adherence_report_writes_json_and_markdown(tmp_path: Path):
    input_payload = {
        "metadata": {"phase": "2v2", "engine": "tick-level"},
        "all_results": [
            {
                "strategy": "SetupB",
                "signal": "sig_b",
                "tp": 4,
                "sl": 2,
                "train_n": 150,
                "test_n": 99,
                "test_tp_pct": 0.3939,
                "test_sl_pct": 0.6061,
                "test_pf": 0.5537,
                "test_exp": -0.8764,
                "edge_retention": 0.975,
                "grade": "FAIL",
            }
        ],
        "viable": [],
    }
    input_path = tmp_path / "phase2v2_tick_level_results.json"
    input_path.write_text(json.dumps(input_payload), encoding="utf-8")

    result = write_setup01_stop_target_adherence_report(input_path, tmp_path)

    json_path = Path(result["json_path"])
    markdown_path = Path(result["markdown_path"])

    assert json_path.exists()
    assert markdown_path.exists()
    assert "Setup-01 Stop/Target Adherence Report" in markdown_path.read_text(encoding="utf-8")
