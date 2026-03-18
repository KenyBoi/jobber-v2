"""
tests/test_signal_ledger_parser.py

Unit tests for signal ledger parser (ledgers/confidence/signal_ledger_parser.py)

Test coverage:
- Valid JSONL parsing
- Schema validation
- Error handling for malformed data
- Edge cases (empty files, confidence boundaries, etc.)
"""

import json
import tempfile
from pathlib import Path
from datetime import datetime

import pytest

from ledgers.confidence.signal_ledger_parser import (
    SignalRecord,
    parse_signal_ledger,
    validate_signal_ledger_schema,
)


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def valid_signal_records():
    """Sample valid signal records."""
    return [
        {
            "timestamp": "2026-02-10T09:30:00Z",
            "strategy_id": "MEM_COMBO_GATE_v5",
            "signal_type": "ENTRY",
            "confidence": 0.85,
            "symbol": "MES",
            "entry_price": 5340.5,
            "exit_price": None,
        },
        {
            "timestamp": "2026-02-10T10:15:00Z",
            "strategy_id": "MEM_COMBO_GATE_v5",
            "signal_type": "EXIT",
            "confidence": 0.92,
            "symbol": "MES",
            "entry_price": 5340.5,
            "exit_price": 5345.0,
        },
        {
            "timestamp": "2026-02-10T11:00:00Z",
            "strategy_id": "SENTIMENT_GATE",
            "signal_type": "VETO",
            "confidence": 0.78,
            "symbol": "MNQ",
            "entry_price": 18200.0,
            "exit_price": None,
        },
    ]


def write_jsonl_file(filepath: Path, records: list) -> None:
    """Helper to write JSONL file."""
    with open(filepath, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def write_jsonl_file_with_blanks(filepath: Path, records: list) -> None:
    """Helper to write JSONL file with blank lines."""
    with open(filepath, "w", encoding="utf-8") as f:
        for i, record in enumerate(records):
            if i == 1:
                f.write("\n")  # Blank line between records
            f.write(json.dumps(record) + "\n")


# ============================================================================
# Tests: SignalRecord.from_dict()
# ============================================================================


class TestSignalRecordFromDict:
    """Tests for SignalRecord.from_dict() validation method."""

    def test_valid_record_with_exit_price(self):
        """Should create SignalRecord from valid dict with exit_price."""
        data = {
            "timestamp": "2026-02-10T09:30:00Z",
            "strategy_id": "MEM_COMBO_GATE_v5",
            "signal_type": "EXIT",
            "confidence": 0.92,
            "symbol": "MES",
            "entry_price": 5340.5,
            "exit_price": 5345.0,
        }
        record = SignalRecord.from_dict(data, line_num=1)
        assert record is not None
        assert record.timestamp == "2026-02-10T09:30:00Z"
        assert record.strategy_id == "MEM_COMBO_GATE_v5"
        assert record.signal_type == "EXIT"
        assert record.confidence == 0.92
        assert record.symbol == "MES"
        assert record.entry_price == 5340.5
        assert record.exit_price == 5345.0

    def test_valid_record_without_exit_price(self):
        """Should create SignalRecord from valid dict without exit_price."""
        data = {
            "timestamp": "2026-02-10T09:30:00Z",
            "strategy_id": "MEM_COMBO_GATE_v5",
            "signal_type": "ENTRY",
            "confidence": 0.85,
            "symbol": "MES",
            "entry_price": 5340.5,
            "exit_price": None,
        }
        record = SignalRecord.from_dict(data, line_num=1)
        assert record is not None
        assert record.exit_price is None

    def test_missing_required_field_timestamp(self):
        """Should return None when timestamp is missing."""
        data = {
            "strategy_id": "MEM_COMBO_GATE_v5",
            "signal_type": "ENTRY",
            "confidence": 0.85,
            "symbol": "MES",
            "entry_price": 5340.5,
        }
        record = SignalRecord.from_dict(data, line_num=1)
        assert record is None

    def test_missing_required_field_strategy_id(self):
        """Should return None when strategy_id is missing."""
        data = {
            "timestamp": "2026-02-10T09:30:00Z",
            "signal_type": "ENTRY",
            "confidence": 0.85,
            "symbol": "MES",
            "entry_price": 5340.5,
        }
        record = SignalRecord.from_dict(data, line_num=1)
        assert record is None

    def test_missing_required_field_confidence(self):
        """Should return None when confidence is missing."""
        data = {
            "timestamp": "2026-02-10T09:30:00Z",
            "strategy_id": "MEM_COMBO_GATE_v5",
            "signal_type": "ENTRY",
            "symbol": "MES",
            "entry_price": 5340.5,
        }
        record = SignalRecord.from_dict(data, line_num=1)
        assert record is None

    def test_wrong_type_confidence_string(self):
        """Should return None when confidence is not numeric."""
        data = {
            "timestamp": "2026-02-10T09:30:00Z",
            "strategy_id": "MEM_COMBO_GATE_v5",
            "signal_type": "ENTRY",
            "confidence": "0.85",  # String instead of float
            "symbol": "MES",
            "entry_price": 5340.5,
        }
        record = SignalRecord.from_dict(data, line_num=1)
        assert record is None

    def test_confidence_below_range(self):
        """Should return None when confidence < 0.0."""
        data = {
            "timestamp": "2026-02-10T09:30:00Z",
            "strategy_id": "MEM_COMBO_GATE_v5",
            "signal_type": "ENTRY",
            "confidence": -0.1,
            "symbol": "MES",
            "entry_price": 5340.5,
        }
        record = SignalRecord.from_dict(data, line_num=1)
        assert record is None

    def test_confidence_above_range(self):
        """Should return None when confidence > 1.0."""
        data = {
            "timestamp": "2026-02-10T09:30:00Z",
            "strategy_id": "MEM_COMBO_GATE_v5",
            "signal_type": "ENTRY",
            "confidence": 1.5,
            "symbol": "MES",
            "entry_price": 5340.5,
        }
        record = SignalRecord.from_dict(data, line_num=1)
        assert record is None

    def test_confidence_at_lower_boundary(self):
        """Should create record when confidence == 0.0."""
        data = {
            "timestamp": "2026-02-10T09:30:00Z",
            "strategy_id": "MEM_COMBO_GATE_v5",
            "signal_type": "ENTRY",
            "confidence": 0.0,
            "symbol": "MES",
            "entry_price": 5340.5,
        }
        record = SignalRecord.from_dict(data, line_num=1)
        assert record is not None
        assert record.confidence == 0.0

    def test_confidence_at_upper_boundary(self):
        """Should create record when confidence == 1.0."""
        data = {
            "timestamp": "2026-02-10T09:30:00Z",
            "strategy_id": "MEM_COMBO_GATE_v5",
            "signal_type": "ENTRY",
            "confidence": 1.0,
            "symbol": "MES",
            "entry_price": 5340.5,
        }
        record = SignalRecord.from_dict(data, line_num=1)
        assert record is not None
        assert record.confidence == 1.0

    def test_invalid_iso_timestamp(self):
        """Should return None when timestamp is not ISO 8601 format."""
        data = {
            "timestamp": "2026-02-10 09:30:00",  # Missing T separator
            "strategy_id": "MEM_COMBO_GATE_v5",
            "signal_type": "ENTRY",
            "confidence": 0.85,
            "symbol": "MES",
            "entry_price": 5340.5,
        }
        record = SignalRecord.from_dict(data, line_num=1)
        assert record is None

    def test_integer_confidence_valid(self):
        """Should accept integer confidence (converted to float)."""
        data = {
            "timestamp": "2026-02-10T09:30:00Z",
            "strategy_id": "MEM_COMBO_GATE_v5",
            "signal_type": "ENTRY",
            "confidence": 0,  # Integer 0
            "symbol": "MES",
            "entry_price": 5340.5,
        }
        record = SignalRecord.from_dict(data, line_num=1)
        assert record is not None
        assert record.confidence == 0.0


# ============================================================================
# Tests: parse_signal_ledger()
# ============================================================================


class TestParseSignalLedger:
    """Tests for parse_signal_ledger() main function."""

    def test_parse_valid_jsonl(self, temp_dir, valid_signal_records):
        """Should parse valid JSONL file correctly."""
        filepath = temp_dir / "signal_ledger.jsonl"
        write_jsonl_file(filepath, valid_signal_records)

        records = parse_signal_ledger(str(filepath))

        assert len(records) == 3
        assert records[0].strategy_id == "MEM_COMBO_GATE_v5"
        assert records[0].signal_type == "ENTRY"
        assert records[1].signal_type == "EXIT"
        assert records[1].exit_price == 5345.0
        assert records[2].strategy_id == "SENTIMENT_GATE"

    def test_parse_empty_file(self, temp_dir):
        """Should return empty list for empty file."""
        filepath = temp_dir / "empty_ledger.jsonl"
        filepath.write_text("")

        records = parse_signal_ledger(str(filepath))

        assert len(records) == 0

    def test_parse_file_with_blank_lines(self, temp_dir, valid_signal_records):
        """Should skip blank lines and parse valid records."""
        filepath = temp_dir / "signal_ledger.jsonl"
        write_jsonl_file_with_blanks(filepath, valid_signal_records)

        records = parse_signal_ledger(str(filepath))

        assert len(records) == 3

    def test_parse_file_with_malformed_json(self, temp_dir, valid_signal_records):
        """Should skip malformed JSON lines and parse valid ones."""
        filepath = temp_dir / "signal_ledger.jsonl"
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(json.dumps(valid_signal_records[0]) + "\n")
            f.write("{invalid json\n")  # Malformed
            f.write(json.dumps(valid_signal_records[1]) + "\n")

        records = parse_signal_ledger(str(filepath))

        # Should get 2 valid records, skipping the malformed one
        assert len(records) == 2
        assert records[0].signal_type == "ENTRY"
        assert records[1].signal_type == "EXIT"

    def test_parse_file_with_invalid_schema(self, temp_dir):
        """Should skip records with invalid schema."""
        filepath = temp_dir / "signal_ledger.jsonl"
        records_with_issues = [
            {
                "timestamp": "2026-02-10T09:30:00Z",
                "strategy_id": "MEM_COMBO_GATE_v5",
                # Missing signal_type
                "confidence": 0.85,
                "symbol": "MES",
                "entry_price": 5340.5,
            },
            {
                "timestamp": "2026-02-10T10:15:00Z",
                "strategy_id": "MEM_COMBO_GATE_v5",
                "signal_type": "EXIT",
                "confidence": 0.92,
                "symbol": "MES",
                "entry_price": 5340.5,
            },
        ]
        write_jsonl_file(filepath, records_with_issues)

        records = parse_signal_ledger(str(filepath))

        # Should get 1 valid record (second one), skipping the first
        assert len(records) == 1
        assert records[0].signal_type == "EXIT"

    def test_parse_file_not_found(self):
        """Should raise FileNotFoundError for non-existent file."""
        with pytest.raises(FileNotFoundError):
            parse_signal_ledger("/nonexistent/path/signal_ledger.jsonl")

    def test_parse_multiple_valid_records(self, temp_dir):
        """Should parse multiple valid records correctly."""
        filepath = temp_dir / "signal_ledger.jsonl"
        records_data = [
            {
                "timestamp": f"2026-02-10T{9+i:02d}:00:00Z",
                "strategy_id": f"STRATEGY_{i}",
                "signal_type": "ENTRY",
                "confidence": 0.50 + (i * 0.05),
                "symbol": "MES",
                "entry_price": 5340.5 + i,
            }
            for i in range(10)
        ]
        write_jsonl_file(filepath, records_data)

        records = parse_signal_ledger(str(filepath))

        assert len(records) == 10
        assert records[0].confidence == 0.50
        assert records[9].confidence == 0.95
        assert records[5].strategy_id == "STRATEGY_5"

    def test_parse_large_file_performance(self, temp_dir):
        """Should handle reasonably large files efficiently."""
        filepath = temp_dir / "large_ledger.jsonl"
        large_records = [
            {
                "timestamp": f"2026-02-10T12:00:00Z",
                "strategy_id": f"STRATEGY_{i % 5}",
                "signal_type": "ENTRY" if i % 2 == 0 else "EXIT",
                "confidence": 0.5 + ((i % 100) / 100),
                "symbol": "MES",
                "entry_price": 5340.5 + i,
                "exit_price": 5345.5 + i if i % 2 == 1 else None,
            }
            for i in range(1000)
        ]
        write_jsonl_file(filepath, large_records)

        records = parse_signal_ledger(str(filepath))

        assert len(records) == 1000
        assert records[0].confidence > 0.5
        assert records[-1].confidence < 1.0


# ============================================================================
# Tests: validate_signal_ledger_schema()
# ============================================================================


class TestValidateSignalLedgerSchema:
    """Tests for validate_signal_ledger_schema() validation function."""

    def test_validate_valid_file(self, temp_dir, valid_signal_records):
        """Should return valid=True for valid JSONL file."""
        filepath = temp_dir / "signal_ledger.jsonl"
        write_jsonl_file(filepath, valid_signal_records)

        result = validate_signal_ledger_schema(str(filepath))

        assert result["valid"] is True
        assert result["valid_records"] == 3
        assert result["total_lines"] == 3
        assert len(result["errors"]) == 0

    def test_validate_file_not_found(self):
        """Should return valid=False for non-existent file."""
        result = validate_signal_ledger_schema("/nonexistent/path/signal_ledger.jsonl")

        assert result["valid"] is False
        assert "File not found" in result["message"]
        assert len(result["errors"]) > 0

    def test_validate_empty_file(self, temp_dir):
        """Should return valid=False for empty file."""
        filepath = temp_dir / "empty_ledger.jsonl"
        filepath.write_text("")

        result = validate_signal_ledger_schema(str(filepath))

        # Empty file has no records, so validation fails
        assert result["valid"] is False
        assert result["valid_records"] == 0

    def test_validate_file_with_errors(self, temp_dir):
        """Should report errors for invalid records."""
        filepath = temp_dir / "signal_ledger.jsonl"
        records_with_issues = [
            {
                # Missing timestamp
                "strategy_id": "MEM_COMBO_GATE_v5",
                "signal_type": "ENTRY",
                "confidence": 0.85,
                "symbol": "MES",
                "entry_price": 5340.5,
            },
            {
                "timestamp": "2026-02-10T10:15:00Z",
                "strategy_id": "MEM_COMBO_GATE_v5",
                "signal_type": "EXIT",
                "confidence": 1.5,  # Invalid confidence
                "symbol": "MES",
                "entry_price": 5340.5,
            },
        ]
        write_jsonl_file(filepath, records_with_issues)

        result = validate_signal_ledger_schema(str(filepath))

        assert result["valid"] is False
        assert len(result["errors"]) >= 2

    def test_validate_mixed_valid_invalid(self, temp_dir):
        """Should count valid records even when some are invalid."""
        filepath = temp_dir / "signal_ledger.jsonl"
        records_mixed = [
            {
                "timestamp": "2026-02-10T09:30:00Z",
                "strategy_id": "MEM_COMBO_GATE_v5",
                "signal_type": "ENTRY",
                "confidence": 0.85,
                "symbol": "MES",
                "entry_price": 5340.5,
            },
            {
                "timestamp": "invalid-timestamp",
                "strategy_id": "MEM_COMBO_GATE_v5",
                "signal_type": "ENTRY",
                "confidence": 0.85,
                "symbol": "MES",
                "entry_price": 5340.5,
            },
        ]
        write_jsonl_file(filepath, records_mixed)

        result = validate_signal_ledger_schema(str(filepath))

        assert result["valid_records"] == 1
        assert result["total_lines"] == 2


# ============================================================================
# Tests: SignalRecord Immutability
# ============================================================================


class TestSignalRecordImmutability:
    """Tests for SignalRecord frozen dataclass properties."""

    def test_signalrecord_is_frozen(self):
        """Should not allow modification of SignalRecord fields."""
        record = SignalRecord(
            timestamp="2026-02-10T09:30:00Z",
            strategy_id="MEM_COMBO_GATE_v5",
            signal_type="ENTRY",
            confidence=0.85,
            symbol="MES",
            entry_price=5340.5,
            exit_price=None,
        )

        with pytest.raises(AttributeError):
            record.confidence = 0.90

    def test_signalrecord_hashable(self):
        """Should be hashable (can be used in sets/dicts)."""
        record = SignalRecord(
            timestamp="2026-02-10T09:30:00Z",
            strategy_id="MEM_COMBO_GATE_v5",
            signal_type="ENTRY",
            confidence=0.85,
            symbol="MES",
            entry_price=5340.5,
            exit_price=None,
        )

        # Should be usable in a set
        record_set = {record}
        assert len(record_set) == 1
        assert record in record_set
