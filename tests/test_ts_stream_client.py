#!/usr/bin/env python3
"""
test_ts_stream_client.py - Unit Tests for TradeStation Stream Client

Tests:
1. Chunk reassembly across boundaries
2. Multiple JSON objects per chunk
3. Buffer overflow protection
4. Newline-delimited JSON parsing
"""

import json
import pytest
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ts_stream_client import ChunkedJSONBuffer


class TestChunkedJSONBuffer:
    """Tests for ChunkedJSONBuffer JSON reassembly"""

    def test_single_complete_json(self):
        """Single complete JSON object in one chunk"""
        buffer = ChunkedJSONBuffer()
        obj = {"Symbol": "ES", "Price": 5200.50}
        chunk = json.dumps(obj) + "\n"

        results = list(buffer.add_chunk(chunk))

        assert len(results) == 1
        assert results[0] == obj
        assert buffer.pending_bytes == 0

    def test_multiple_json_per_chunk(self):
        """Multiple complete JSON objects in single chunk"""
        buffer = ChunkedJSONBuffer()
        obj1 = {"Symbol": "ES", "Price": 5200.50}
        obj2 = {"Symbol": "NQ", "Price": 19500.00}
        obj3 = {"Symbol": "CL", "Price": 74.25}
        chunk = json.dumps(obj1) + "\n" + json.dumps(obj2) + "\n" + json.dumps(obj3) + "\n"

        results = list(buffer.add_chunk(chunk))

        assert len(results) == 3
        assert results[0] == obj1
        assert results[1] == obj2
        assert results[2] == obj3
        assert buffer.pending_bytes == 0

    def test_json_split_across_chunks(self):
        """JSON object split across two chunks"""
        buffer = ChunkedJSONBuffer()
        obj = {"Symbol": "ES", "Price": 5200.50, "Volume": 12345}
        full_json = json.dumps(obj) + "\n"

        # Split in middle of JSON
        split_point = len(full_json) // 2
        chunk1 = full_json[:split_point]
        chunk2 = full_json[split_point:]

        results1 = list(buffer.add_chunk(chunk1))
        assert len(results1) == 0  # No complete JSON yet
        assert buffer.pending_bytes > 0

        results2 = list(buffer.add_chunk(chunk2))
        assert len(results2) == 1
        assert results2[0] == obj
        assert buffer.pending_bytes == 0

    def test_json_split_across_three_chunks(self):
        """JSON object split across three chunks"""
        buffer = ChunkedJSONBuffer()
        obj = {"Symbol": "XAUUSD", "Price": 2050.75, "Volume": 999, "Timestamp": "2026-01-27T10:00:00Z"}
        full_json = json.dumps(obj) + "\n"

        # Split into three parts
        p1 = len(full_json) // 3
        p2 = 2 * len(full_json) // 3
        chunks = [full_json[:p1], full_json[p1:p2], full_json[p2:]]

        results = []
        for chunk in chunks:
            results.extend(buffer.add_chunk(chunk))

        assert len(results) == 1
        assert results[0] == obj

    def test_mixed_complete_and_partial(self):
        """Mix of complete objects and partial at chunk boundary"""
        buffer = ChunkedJSONBuffer()
        obj1 = {"Symbol": "ES", "Price": 5200.50}
        obj2 = {"Symbol": "NQ", "Price": 19500.00}

        # First chunk: complete obj1 + partial obj2
        full1 = json.dumps(obj1) + "\n"
        full2 = json.dumps(obj2) + "\n"
        split_point = len(full2) // 2

        chunk1 = full1 + full2[:split_point]
        chunk2 = full2[split_point:]

        results1 = list(buffer.add_chunk(chunk1))
        assert len(results1) == 1
        assert results1[0] == obj1

        results2 = list(buffer.add_chunk(chunk2))
        assert len(results2) == 1
        assert results2[0] == obj2

    def test_empty_lines_ignored(self):
        """Empty lines between JSON objects are ignored"""
        buffer = ChunkedJSONBuffer()
        obj1 = {"Symbol": "ES"}
        obj2 = {"Symbol": "NQ"}
        chunk = json.dumps(obj1) + "\n\n\n" + json.dumps(obj2) + "\n"

        results = list(buffer.add_chunk(chunk))

        assert len(results) == 2
        assert results[0] == obj1
        assert results[1] == obj2

    def test_whitespace_lines_ignored(self):
        """Lines with only whitespace are ignored"""
        buffer = ChunkedJSONBuffer()
        obj = {"Symbol": "ES"}
        chunk = "   \n" + json.dumps(obj) + "\n" + "  \t  \n"

        results = list(buffer.add_chunk(chunk))

        assert len(results) == 1
        assert results[0] == obj

    def test_buffer_overflow_protection(self):
        """Buffer clears on overflow to prevent memory issues"""
        max_size = 100
        buffer = ChunkedJSONBuffer(max_size=max_size)

        # Add chunk larger than max
        large_chunk = "x" * (max_size + 50)
        results = list(buffer.add_chunk(large_chunk))

        # Should clear buffer and return no results
        assert len(results) == 0
        assert buffer.pending_bytes == 0

    def test_buffer_overflow_incremental(self):
        """Buffer clears when accumulated chunks exceed max"""
        max_size = 100
        buffer = ChunkedJSONBuffer(max_size=max_size)

        # Add multiple chunks that together exceed max
        chunk = "x" * 60
        list(buffer.add_chunk(chunk))
        assert buffer.pending_bytes == 60

        list(buffer.add_chunk(chunk))  # Now 120 > 100
        assert buffer.pending_bytes == 0  # Cleared

    def test_invalid_json_logged_and_skipped(self):
        """Invalid JSON lines are skipped without crashing"""
        buffer = ChunkedJSONBuffer()
        obj = {"Symbol": "ES"}
        chunk = "not valid json\n" + json.dumps(obj) + "\n" + "{broken\n"

        results = list(buffer.add_chunk(chunk))

        # Only the valid JSON should be returned
        assert len(results) == 1
        assert results[0] == obj

    def test_clear_method(self):
        """Clear method empties the buffer"""
        buffer = ChunkedJSONBuffer()
        # Consume the generator to populate buffer
        list(buffer.add_chunk("partial json without newline"))
        assert buffer.pending_bytes > 0

        buffer.clear()
        assert buffer.pending_bytes == 0

    def test_nested_json(self):
        """Nested JSON objects are handled correctly"""
        buffer = ChunkedJSONBuffer()
        obj = {
            "Symbol": "ES",
            "Data": {
                "Bid": 5200.25,
                "Ask": 5200.50,
                "Levels": [{"Price": 5200.00, "Size": 100}]
            }
        }
        chunk = json.dumps(obj) + "\n"

        results = list(buffer.add_chunk(chunk))

        assert len(results) == 1
        assert results[0] == obj
        assert results[0]["Data"]["Levels"][0]["Size"] == 100

    def test_unicode_in_json(self):
        """Unicode characters in JSON are handled correctly"""
        buffer = ChunkedJSONBuffer()
        obj = {"Symbol": "ES", "Note": "测试 🚀 データ"}
        chunk = json.dumps(obj, ensure_ascii=False) + "\n"

        results = list(buffer.add_chunk(chunk))

        assert len(results) == 1
        assert results[0]["Note"] == "测试 🚀 データ"

    def test_newline_in_json_string(self):
        """Newlines escaped within JSON strings don't break parsing"""
        buffer = ChunkedJSONBuffer()
        obj = {"Symbol": "ES", "Note": "Line1\nLine2"}
        chunk = json.dumps(obj) + "\n"

        results = list(buffer.add_chunk(chunk))

        assert len(results) == 1
        assert results[0]["Note"] == "Line1\nLine2"

    def test_heartbeat_message(self):
        """TradeStation heartbeat message format"""
        buffer = ChunkedJSONBuffer()
        heartbeat = {"Type": "Heartbeat"}
        chunk = json.dumps(heartbeat) + "\n"

        results = list(buffer.add_chunk(chunk))

        assert len(results) == 1
        assert results[0]["Type"] == "Heartbeat"

    def test_tickbar_message_format(self):
        """TradeStation tickbar message format"""
        buffer = ChunkedJSONBuffer()
        tickbar = {
            "Symbol": "ES",
            "TimeStamp": "2026-01-27T10:00:00.123Z",
            "Open": 5200.00,
            "High": 5200.75,
            "Low": 5199.50,
            "Close": 5200.50,
            "TotalVolume": 1234,
            "TradeCount": 5
        }
        chunk = json.dumps(tickbar) + "\n"

        results = list(buffer.add_chunk(chunk))

        assert len(results) == 1
        assert results[0]["Symbol"] == "ES"
        assert results[0]["Close"] == 5200.50

    def test_rapid_small_chunks(self):
        """Handle many small chunks (simulating byte-by-byte delivery)"""
        buffer = ChunkedJSONBuffer()
        obj = {"Symbol": "ES", "Price": 5200.50}
        full_json = json.dumps(obj) + "\n"

        results = []
        for char in full_json:
            results.extend(buffer.add_chunk(char))

        assert len(results) == 1
        assert results[0] == obj

    def test_empty_chunk(self):
        """Empty chunks don't cause issues"""
        buffer = ChunkedJSONBuffer()
        results = list(buffer.add_chunk(""))
        assert len(results) == 0

        obj = {"Symbol": "ES"}
        chunk = json.dumps(obj) + "\n"
        list(buffer.add_chunk(""))
        results = list(buffer.add_chunk(chunk))
        assert len(results) == 1


class TestChunkedJSONBufferEdgeCases:
    """Edge case tests for ChunkedJSONBuffer"""

    def test_json_with_escaped_quotes(self):
        """JSON containing escaped quotes"""
        buffer = ChunkedJSONBuffer()
        obj = {"Symbol": "ES", "Note": 'He said "hello"'}
        chunk = json.dumps(obj) + "\n"

        results = list(buffer.add_chunk(chunk))
        assert len(results) == 1
        assert '"hello"' in results[0]["Note"]

    def test_json_with_backslashes(self):
        """JSON containing backslashes"""
        buffer = ChunkedJSONBuffer()
        obj = {"Path": "C:\\Users\\test"}
        chunk = json.dumps(obj) + "\n"

        results = list(buffer.add_chunk(chunk))
        assert len(results) == 1
        assert results[0]["Path"] == "C:\\Users\\test"

    def test_very_long_json(self):
        """Very long JSON object within buffer limits"""
        buffer = ChunkedJSONBuffer(max_size=1024 * 1024)  # 1MB
        large_data = "x" * 10000
        obj = {"Symbol": "ES", "Data": large_data}
        chunk = json.dumps(obj) + "\n"

        results = list(buffer.add_chunk(chunk))
        assert len(results) == 1
        assert len(results[0]["Data"]) == 10000

    def test_only_newlines(self):
        """Chunk containing only newlines"""
        buffer = ChunkedJSONBuffer()
        results = list(buffer.add_chunk("\n\n\n"))
        assert len(results) == 0

    def test_json_array_message(self):
        """JSON array (not object) message"""
        buffer = ChunkedJSONBuffer()
        arr = [1, 2, 3, {"nested": True}]
        chunk = json.dumps(arr) + "\n"

        results = list(buffer.add_chunk(chunk))
        assert len(results) == 1
        assert results[0] == arr


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
