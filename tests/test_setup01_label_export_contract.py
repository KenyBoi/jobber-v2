from pathlib import Path

import pytest

from ledgers.confidence.setup01_label_export import (
    FORBIDDEN_FEATURE_KEYS,
    Setup01LabelExportError,
    build_setup01_label_export_contract,
    build_setup01_label_export_rows,
)


def test_build_setup01_label_export_contract_describes_boundary(tmp_path: Path) -> None:
    project_root = tmp_path / "repo"
    output_path = project_root / "ledgers" / "confidence" / "setup01_labels.jsonl"
    contract = build_setup01_label_export_contract(
        project_root,
        output_path=output_path,
        event_source_path=project_root / "ledgers" / "setup01_events.jsonl",
        trade_source_path=project_root / "ledgers" / "futures_positions.jsonl",
    )

    assert contract["contract_version"] == 1
    assert contract["surface"]["name"] == "setup01_label_row"
    assert contract["surface"]["primary_label"] == "win_label"
    assert contract["surface"]["output_path"] == "ledgers/confidence/setup01_labels.jsonl"
    assert contract["inputs"]["join_keys"] == ["position_id", "trade_id"]
    assert "pnl" in contract["feature_boundary"]["forbidden_feature_keys"]
    assert sorted(contract["feature_boundary"]["forbidden_feature_keys"]) == sorted(
        FORBIDDEN_FEATURE_KEYS
    )


def test_build_setup01_label_export_rows_is_deterministic_and_leakage_safe() -> None:
    events = [
        {
            "event_id": "evt-002",
            "setup_id": "setup-002",
            "position_id": "pos-002",
            "setup_timestamp_utc": "2026-03-14T14:32:00+00:00",
            "symbol": "MNQ",
            "side": "SELL",
            "setup_type": "setup-01",
            "pattern_strength": 0.72,
        },
        {
            "event_id": "evt-001",
            "setup_id": "setup-001",
            "position_id": "pos-001",
            "setup_timestamp_utc": "2026-03-14T14:30:00+00:00",
            "symbol": "MES",
            "side": "BUY",
            "setup_type": "setup-01",
            "pattern_strength": 0.91,
        },
    ]
    trades = [
        {
            "position_id": "pos-001",
            "trade_id": "trade-001",
            "symbol": "MES",
            "side": "BUY",
            "contracts": 1,
            "strategy_name": "setup01-breakout",
            "session_type": "RTH",
            "entry_price": 5000.25,
            "exit_price": 5004.25,
            "entry_timestamp_utc": "2026-03-14T14:31:00+00:00",
            "exit_timestamp_utc": "2026-03-14T14:36:00+00:00",
            "stop_loss": 4996.25,
            "target_price": 5008.25,
            "entry_snapshot_status": "captured",
            "bar_history": [[1, 2, 3, 4, 5, 6]],
            "pnl": 20.0,
            "exit_reason": "EXIT",
            "intermediate_outcomes": {
                "level_1": {"label": 1},
                "level_2": {"label": 1},
                "level_3": {"label": 0},
                "level_4": {"label": 0},
                "level_5": {"label": 1},
            },
        },
        {
            "position_id": "pos-002",
            "trade_id": "trade-002",
            "symbol": "MNQ",
            "side": "SELL",
            "contracts": 1,
            "strategy_name": "setup01-breakout",
            "session_type": "GLOBEX",
            "entry_price": 20123.0,
            "exit_price": 20130.0,
            "entry_timestamp_utc": "2026-03-14T14:33:00+00:00",
            "exit_timestamp_utc": "2026-03-14T14:35:00+00:00",
            "stop_loss": 20128.0,
            "target_price": 20113.0,
            "pnl": -14.0,
            "exit_reason": "SL",
        },
    ]

    rows = build_setup01_label_export_rows(reversed(events), reversed(trades))

    assert [row["join_key"] for row in rows] == ["pos-001", "pos-002"]
    assert rows[0]["feature_context"]["event_features"] == {"pattern_strength": 0.91}
    assert rows[0]["labels"] == {
        "win_label": 1,
        "direction_label": 1,
        "reached_2r_label": 1,
        "reached_5r_label": 0,
        "target_hit_label": 0,
        "avoid_stop_label": 1,
        "label_completeness": "complete",
    }
    assert rows[1]["labels"]["win_label"] == 0
    assert rows[1]["labels"]["direction_label"] == 0
    assert rows[1]["labels"]["label_completeness"] == "partial"
    assert rows[1]["outcome_context"]["pnl"] == -14.0
    assert rows[0]["setup_key"] != rows[1]["setup_key"]


def test_build_setup01_label_export_rows_fails_closed_on_leaky_event_field() -> None:
    events = [
        {
            "event_id": "evt-001",
            "position_id": "pos-001",
            "setup_timestamp_utc": "2026-03-14T14:30:00+00:00",
            "symbol": "MES",
            "side": "BUY",
            "pnl": 99.0,
        }
    ]
    trades = [
        {
            "position_id": "pos-001",
            "symbol": "MES",
            "side": "BUY",
            "entry_price": 5000.0,
            "exit_price": 5001.0,
            "entry_timestamp_utc": "2026-03-14T14:31:00+00:00",
            "exit_timestamp_utc": "2026-03-14T14:35:00+00:00",
            "pnl": 5.0,
        }
    ]

    with pytest.raises(Setup01LabelExportError, match="leakage-prone"):
        build_setup01_label_export_rows(events, trades)


def test_build_setup01_label_export_rows_fails_when_trade_missing() -> None:
    events = [
        {
            "event_id": "evt-001",
            "position_id": "pos-missing",
            "setup_timestamp_utc": "2026-03-14T14:30:00+00:00",
            "symbol": "MES",
            "side": "BUY",
        }
    ]

    with pytest.raises(Setup01LabelExportError, match="No matching trade found"):
        build_setup01_label_export_rows(events, [])
