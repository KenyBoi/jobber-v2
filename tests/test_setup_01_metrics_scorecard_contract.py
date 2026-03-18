import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft7Validator


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = PROJECT_ROOT / "contracts" / "setup_01_metrics_scorecard.schema.json"
CONTRACT_PATH = PROJECT_ROOT / "contracts" / "SETUP_01_METRICS_SCORECARD_CONTRACT.md"


@pytest.fixture(scope="module")
def schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def validator(schema: dict) -> Draft7Validator:
    return Draft7Validator(schema)


@pytest.fixture()
def valid_scorecard() -> dict:
    return {
        "contract_version": "setup-01-scorecard/v1",
        "scorecard_type": "setup-01-metrics",
        "generated_at": "2026-03-14T10:30:00Z",
        "strategy_id": "momentum_continuation",
        "measurement_window": {
            "start_at": "2026-03-01T00:00:00Z",
            "end_at": "2026-03-14T00:00:00Z",
            "closed_trades": 24,
            "sample_source": "futures_position_ledger",
            "sample_complete": True,
        },
        "metrics": {
            "expectancy": {
                "value": 18.25,
                "unit": "usd_per_trade",
                "sample_size": 24,
            },
            "win_rate": {
                "value_pct": 58.33,
                "wins": 14,
                "losses": 10,
                "breakevens": 0,
                "sample_size": 24,
            },
            "drawdown": {
                "max_drawdown": 210.0,
                "max_drawdown_pct": 8.4,
                "current_drawdown_pct": 2.1,
            },
        },
        "review": {
            "verdict": "watch",
            "notes": "Positive expectancy with acceptable drawdown.",
        },
        "invalidation": {
            "status": "valid",
            "blocks_review": False,
            "reasons": [],
            "evidence": [],
        },
    }


def _assert_valid(validator: Draft7Validator, payload: dict) -> None:
    errors = sorted(validator.iter_errors(payload), key=lambda err: list(err.path))
    assert errors == [], "\n".join(error.message for error in errors)


def test_valid_scorecard_payload_passes_schema(validator: Draft7Validator, valid_scorecard: dict) -> None:
    _assert_valid(validator, valid_scorecard)


def test_invalidated_scorecard_requires_blocking_reason_and_evidence(
    validator: Draft7Validator, valid_scorecard: dict
) -> None:
    payload = copy.deepcopy(valid_scorecard)
    payload["review"]["verdict"] = "unknown"
    payload["invalidation"] = {
        "status": "invalidated",
        "blocks_review": True,
        "reasons": ["reconciliation_mismatch"],
        "invalidated_at": "2026-03-14T10:45:00Z",
        "evidence": [
            {
                "kind": "ledger",
                "ref": "futures_positions.jsonl",
                "detail": "closed trade count does not match scorecard sample",
            }
        ],
    }

    _assert_valid(validator, payload)


def test_missing_expectancy_is_rejected(validator: Draft7Validator, valid_scorecard: dict) -> None:
    payload = copy.deepcopy(valid_scorecard)
    del payload["metrics"]["expectancy"]

    errors = list(validator.iter_errors(payload))

    assert any("expectancy" in error.message for error in errors)


def test_invalidated_scorecard_cannot_claim_reviewable_verdict(
    validator: Draft7Validator, valid_scorecard: dict
) -> None:
    payload = copy.deepcopy(valid_scorecard)
    payload["review"]["verdict"] = "pass"
    payload["invalidation"] = {
        "status": "invalidated",
        "blocks_review": True,
        "reasons": ["data_backfill"],
        "invalidated_at": "2026-03-14T10:45:00Z",
        "evidence": [{"kind": "file", "ref": "scorecards/scoring_metadata.json"}],
    }

    errors = list(validator.iter_errors(payload))

    assert any("unknown" in error.message for error in errors)


def test_contract_markdown_documents_required_review_dimensions() -> None:
    contract_text = CONTRACT_PATH.read_text(encoding="utf-8")

    assert "Expectancy" in contract_text
    assert "Win Rate" in contract_text
    assert "Drawdown" in contract_text
    assert "Invalidation Behavior" in contract_text
