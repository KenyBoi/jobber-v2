from __future__ import annotations

import json
from pathlib import Path


INDEX_PATH = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "specs"
    / "codex-recurring-automation"
    / "setup-01"
    / "operator_bundle_index.json"
)


def test_operator_bundle_index_groups_daily_and_weekly_reviews() -> None:
    payload = json.loads(INDEX_PATH.read_text(encoding="utf-8"))

    assert payload["bundle_id"] == "setup-01-operator-bundle-index"
    assert payload["lookup"]["daily_review"] == ["strategy-registry-surface-parity"]
    assert payload["lookup"]["weekly_review"] == [
        "production-entrypoint-contract-drift",
        "desktop-build-health",
        "critical-test-surface-watch",
    ]


def test_operator_bundle_index_preserves_canonical_artifact_fields() -> None:
    payload = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    artifacts = {artifact["artifact_key"]: artifact for artifact in payload["artifacts"]}

    assert set(artifacts) == {
        "strategy-registry-surface-parity",
        "production-entrypoint-contract-drift",
        "desktop-build-health",
        "critical-test-surface-watch",
    }

    for artifact in artifacts.values():
        assert artifact["cwds"] == "C:\\Users\\kenne\\algotrendy\\algotrendy-v6"
        assert artifact["status"] == "ACTIVE"
        assert artifact["prompt"]
        assert artifact["source_ref"].endswith("APPROVED_AUTOMATION_DIRECTIVES_2026-03-08.md")

    assert artifacts["strategy-registry-surface-parity"]["rrule"] == (
        "FREQ=DAILY;BYDAY=MO,TU,WE,TH,FR;BYHOUR=09;BYMINUTE=00;BYSECOND=00"
    )
    assert artifacts["production-entrypoint-contract-drift"]["rrule"] == (
        "FREQ=WEEKLY;BYDAY=WE;BYHOUR=10;BYMINUTE=00;BYSECOND=00"
    )
    assert artifacts["desktop-build-health"]["rrule"] == (
        "FREQ=WEEKLY;BYDAY=MO;BYHOUR=10;BYMINUTE=00;BYSECOND=00"
    )
    assert artifacts["critical-test-surface-watch"]["rrule"] == (
        "FREQ=WEEKLY;BYDAY=TU;BYHOUR=10;BYMINUTE=00;BYSECOND=00"
    )
