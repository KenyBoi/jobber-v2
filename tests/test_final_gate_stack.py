#!/usr/bin/env python3
"""
FINAL GATE STACK UNIT TESTS

Tests for FinalGateStack invariants, including gate ordering.

Key invariant:
- ISS-009: SentimentGate must execute BEFORE MemStructureGate (fail-safe veto ordering).
  Rationale: suppress due to sentiment first, then validate memory structure.
  This prevents expensive structure validation on a trade that sentiment has already vetoed.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from final_gate_stack import FinalGateStack


class TestGateOrderInvariant:
    """Tests for GATE_ORDER structural invariants."""

    def test_sentiment_gate_before_mem_structure_gate(self):
        """ISS-009: SentimentGate must execute before MemStructureGate (fail-safe veto ordering)."""
        gate_order = FinalGateStack.GATE_ORDER

        assert "SentimentGate" in gate_order, "SentimentGate must be registered in GATE_ORDER"
        assert "MemStructureGate" in gate_order, "MemStructureGate must be registered in GATE_ORDER"

        sentiment_idx = gate_order.index("SentimentGate")
        mem_idx = gate_order.index("MemStructureGate")

        assert sentiment_idx < mem_idx, (
            f"ISS-009 violated: SentimentGate (position {sentiment_idx}) must execute "
            f"before MemStructureGate (position {mem_idx})"
        )
