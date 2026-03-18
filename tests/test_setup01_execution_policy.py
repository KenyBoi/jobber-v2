#!/usr/bin/env python3
"""Tests for the Setup-01 execution policy contract."""

import os
import sys

import pytest

if os.environ.get("ALGOTRENDY_ENV") == "production":
    raise RuntimeError("Tests must not run in production environment")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from setup01_execution_policy import (
    DirectionIntent,
    MICRO_FUTURES_EXECUTION_SYMBOLS,
    PositionEffect,
    SETUP01_EXECUTION_POLICY,
    Setup01ExecutionPolicy,
    Setup01ExecutionPolicyResolver,
)


class TestSetup01PolicyContract:
    """Validate immutable policy invariants."""

    def test_policy_requires_broker_first(self):
        with pytest.raises(ValueError, match="broker-first"):
            Setup01ExecutionPolicy(broker_first_required=False)

    def test_policy_requires_broker_confirmation_before_state_change(self):
        with pytest.raises(ValueError, match="broker confirmation"):
            Setup01ExecutionPolicy(broker_confirmation_required_for_state=False)

    def test_policy_requires_micro_execution(self):
        with pytest.raises(ValueError, match="micro-symbol"):
            Setup01ExecutionPolicy(micro_symbol_execution_required=False)

    def test_default_policy_flags(self):
        assert SETUP01_EXECUTION_POLICY.broker_first_required is True
        assert SETUP01_EXECUTION_POLICY.broker_confirmation_required_for_state is True
        assert SETUP01_EXECUTION_POLICY.micro_symbol_execution_required is True


class TestSetup01Resolver:
    """Validate entry, exit, and micro-symbol resolution rules."""

    def setup_method(self):
        self.resolver = Setup01ExecutionPolicyResolver()

    def test_standard_symbol_resolves_to_micro_execution_symbol(self):
        assert self.resolver.resolve_execution_symbol("ES") == "MES"
        assert self.resolver.resolve_execution_symbol("NQ") == "MNQ"
        assert self.resolver.resolve_execution_symbol("GC") == "MGC"
        assert self.resolver.resolve_execution_symbol("CL") == "MCL"
        assert self.resolver.resolve_execution_symbol("RTY") == "M2K"

    def test_micro_symbol_remains_micro_execution_symbol(self):
        for symbol in MICRO_FUTURES_EXECUTION_SYMBOLS:
            assert self.resolver.resolve_execution_symbol(symbol) == symbol

    def test_entry_long_maps_to_buy(self):
        instruction = self.resolver.resolve_entry("NQ", DirectionIntent.LONG, contracts=2)
        assert instruction.normalized_symbol == "NQ"
        assert instruction.execution_symbol == "MNQ"
        assert instruction.side == "BUY"
        assert instruction.contracts == 2.0
        assert instruction.position_effect == PositionEffect.OPEN
        assert instruction.reduce_only is False
        assert instruction.broker_first_required is True

    def test_entry_short_maps_to_sell(self):
        instruction = self.resolver.resolve_entry("MES", "SHORT")
        assert instruction.normalized_symbol == "MES"
        assert instruction.execution_symbol == "MES"
        assert instruction.side == "SELL"
        assert instruction.position_effect == PositionEffect.OPEN
        assert instruction.reduce_only is False

    def test_exit_long_maps_to_sell_reduce_only(self):
        instruction = self.resolver.resolve_exit("ES", "LONG", contracts=1)
        assert instruction.normalized_symbol == "ES"
        assert instruction.execution_symbol == "MES"
        assert instruction.side == "SELL"
        assert instruction.position_effect == PositionEffect.CLOSE
        assert instruction.reduce_only is True

    def test_exit_short_maps_to_buy_reduce_only(self):
        instruction = self.resolver.resolve_exit("MNQ", DirectionIntent.SHORT, contracts=3)
        assert instruction.normalized_symbol == "MNQ"
        assert instruction.execution_symbol == "MNQ"
        assert instruction.side == "BUY"
        assert instruction.position_effect == PositionEffect.CLOSE
        assert instruction.reduce_only is True
        assert instruction.contracts == 3.0

    def test_unknown_symbol_fails_closed(self):
        with pytest.raises(ValueError, match="Unsupported Setup-01 symbol"):
            self.resolver.resolve_execution_symbol("BTC")

    def test_empty_symbol_fails_closed(self):
        with pytest.raises(ValueError, match="Symbol is required"):
            self.resolver.resolve_entry(" ", "LONG")

    def test_invalid_direction_fails_closed(self):
        with pytest.raises(ValueError, match="Unsupported direction"):
            self.resolver.resolve_entry("ES", "FLAT")

    def test_non_positive_contracts_fail_closed(self):
        with pytest.raises(ValueError, match="Contracts must be positive"):
            self.resolver.resolve_entry("ES", "LONG", contracts=0)
