from __future__ import annotations

import re
from datetime import datetime

import pytest

import brokers.ninjatrader.symbol_mapper as nt_symbol_mapper_module
from brokers.ninjatrader.symbol_mapper import NTSymbolMapper, SymbolMappingError


class _FrozenFebruary2026(datetime):
    @classmethod
    def now(cls, tz=None):  # noqa: ANN001
        return cls(2026, 2, 1)


def test_resolve_known_symbol_returns_expected_front_month(monkeypatch) -> None:
    monkeypatch.setattr(nt_symbol_mapper_module, "datetime", _FrozenFebruary2026)

    mapper = NTSymbolMapper()

    assert mapper.resolve("MES") == "MES 03-26"


def test_resolve_unknown_symbol_raises_symbol_mapping_error() -> None:
    mapper = NTSymbolMapper()

    with pytest.raises(SymbolMappingError, match="Unknown symbol: BOGUS"):
        mapper.resolve("BOGUS")


def test_invalidate_cache_forces_symbol_refresh(monkeypatch) -> None:
    mapper = NTSymbolMapper()
    calls: list[str] = []

    def fake_resolve(normalized_symbol: str) -> str:
        calls.append(normalized_symbol)
        return f"{normalized_symbol} 03-26"

    monkeypatch.setattr(mapper, "_resolve_front_month", fake_resolve)

    assert mapper.resolve("MNQ") == "MNQ 03-26"
    assert mapper.resolve("MNQ") == "MNQ 03-26"
    mapper.invalidate_cache("MNQ")
    assert mapper.resolve("MNQ") == "MNQ 03-26"
    assert calls == ["MNQ", "MNQ"]


def test_resolve_supported_symbol_has_contract_shape(monkeypatch) -> None:
    monkeypatch.setattr(nt_symbol_mapper_module, "datetime", _FrozenFebruary2026)

    mapper = NTSymbolMapper()
    result = mapper.resolve("MGC")

    assert re.fullmatch(r"[A-Z0-9]+ \d{2}-\d{2}", result)
    assert result.startswith("MGC ")
