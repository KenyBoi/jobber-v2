"""Tests for candidate-entry signal snapshot schemas."""

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from infrastructure.memory_schemas import (
    CandidateEntrySignalSnapshot,
    SignalStateSnapshot,
)


def test_signal_state_snapshot_accepts_valid_payload():
    signal = SignalStateSnapshot(
        signal_name="trend_alignment",
        state="active",
        score=0.91,
        details={"timeframe": "5m"},
    )

    assert signal.signal_name == "trend_alignment"
    assert signal.state == "active"
    assert signal.score == 0.91


def test_candidate_entry_signal_snapshot_accepts_core_and_finesse_signals():
    snapshot = CandidateEntrySignalSnapshot(
        candidate_entry_time=datetime(2026, 3, 14, 14, 30, tzinfo=timezone.utc),
        symbol="mes",
        strategy_name="signal-stack-v1",
        core_signals=[
            SignalStateSnapshot(signal_name="trend_alignment", state="active"),
            SignalStateSnapshot(signal_name="structure_break", state="inactive"),
        ],
        finesse_signal=SignalStateSnapshot(
            signal_name="micro_pullback",
            state="neutral",
            score=0.45,
        ),
    )

    assert snapshot.schema_version == 1
    assert snapshot.symbol == "MES"
    assert len(snapshot.core_signals) == 2
    assert snapshot.finesse_signal is not None
    assert snapshot.finesse_signal.signal_name == "micro_pullback"


def test_candidate_entry_signal_snapshot_accepts_missing_finesse_signal():
    snapshot = CandidateEntrySignalSnapshot(
        candidate_entry_time=datetime.now(timezone.utc),
        symbol="MNQ",
        core_signals=[
            SignalStateSnapshot(signal_name="trend_alignment", state="active"),
        ],
    )

    assert snapshot.finesse_signal is None


def test_candidate_entry_signal_snapshot_rejects_empty_core_signals():
    with pytest.raises(ValidationError):
        CandidateEntrySignalSnapshot(
            candidate_entry_time=datetime.now(timezone.utc),
            symbol="MES",
            core_signals=[],
        )


def test_candidate_entry_signal_snapshot_rejects_duplicate_core_signal_names():
    with pytest.raises(ValidationError):
        CandidateEntrySignalSnapshot(
            candidate_entry_time=datetime.now(timezone.utc),
            symbol="MES",
            core_signals=[
                SignalStateSnapshot(signal_name="trend_alignment", state="active"),
                SignalStateSnapshot(signal_name="trend_alignment", state="inactive"),
            ],
        )


def test_candidate_entry_signal_snapshot_rejects_finesse_name_collision():
    with pytest.raises(ValidationError):
        CandidateEntrySignalSnapshot(
            candidate_entry_time=datetime.now(timezone.utc),
            symbol="MES",
            core_signals=[
                SignalStateSnapshot(signal_name="trend_alignment", state="active"),
            ],
            finesse_signal=SignalStateSnapshot(
                signal_name="trend_alignment",
                state="neutral",
            ),
        )


def test_candidate_entry_signal_snapshot_round_trips_json():
    snapshot = CandidateEntrySignalSnapshot(
        candidate_entry_time=datetime(2026, 3, 14, 14, 30, tzinfo=timezone.utc),
        symbol="MES",
        core_signals=[
            SignalStateSnapshot(
                signal_name="trend_alignment",
                state="active",
                score=0.88,
                details={"regime": "trend"},
            ),
        ],
    )

    encoded = snapshot.model_dump_json()
    decoded = CandidateEntrySignalSnapshot.model_validate_json(encoded)

    assert decoded == snapshot
