#!/usr/bin/env python3
"""
Tests for risk/stop_sanity.py — Stop-Price Sanity Validation

Covers:
  - Exact boundary passes (min/max distance)
  - One-tick violations fail
  - Wrong-side stops rejected
  - Decimal misalignment rejected
  - Exchange price bounds enforced
  - Disabled config fails closed
  - R-multiple enforcement
  - Unknown symbol rejected
"""

import sys
import pytest

sys.path.insert(0, '/opt/algotrendy')

from risk.stop_sanity import (
    validate_stop_price,
    StopSanityConfig,
    StopValidationResult,
    StopRejectReason,
    get_tick_size,
    get_exchange_bounds,
    _is_tick_aligned,
)


# ── Helpers ──────────────────────────────────────────────────────────────

def _cfg(
    enabled=True,
    min_ticks=2,
    max_ticks=100,
    r_multiple=None,
):
    return StopSanityConfig(
        enabled=enabled,
        min_stop_distance_ticks=min_ticks,
        max_stop_distance_ticks=max_ticks,
        max_stop_r_multiple=r_multiple,
    )


# ── Check 0: Config gate ────────────────────────────────────────────────

class TestConfigGate:

    def test_disabled_config_rejects(self):
        """Disabled stop_sanity config → fail-closed."""
        cfg = _cfg(enabled=False)
        r = validate_stop_price("MES", "BUY", 5000.0, 4999.0, cfg)
        assert not r.valid
        assert r.reason == StopRejectReason.CONFIG_DISABLED.value

    def test_enabled_config_passes_valid(self):
        cfg = _cfg()
        r = validate_stop_price("MES", "BUY", 5000.0, 4999.0, cfg)
        assert r.valid


# ── Check 1: Directional correctness ────────────────────────────────────

class TestDirectionalCorrectness:

    def test_long_stop_below_entry_valid(self):
        cfg = _cfg()
        r = validate_stop_price("MES", "BUY", 5000.0, 4999.0, cfg)
        assert r.valid

    def test_long_stop_above_entry_rejected(self):
        """LONG: stop above entry → WRONG_SIDE."""
        cfg = _cfg()
        r = validate_stop_price("MES", "BUY", 5000.0, 5001.0, cfg)
        assert not r.valid
        assert r.reason == StopRejectReason.WRONG_SIDE.value

    def test_long_stop_at_entry_rejected(self):
        """LONG: stop == entry → WRONG_SIDE."""
        cfg = _cfg()
        r = validate_stop_price("MES", "BUY", 5000.0, 5000.0, cfg)
        assert not r.valid
        assert r.reason == StopRejectReason.WRONG_SIDE.value

    def test_short_stop_above_entry_valid(self):
        cfg = _cfg()
        r = validate_stop_price("MES", "SELL", 5000.0, 5001.0, cfg)
        assert r.valid

    def test_short_stop_below_entry_rejected(self):
        """SHORT: stop below entry → WRONG_SIDE."""
        cfg = _cfg()
        r = validate_stop_price("MES", "SELL", 5000.0, 4999.0, cfg)
        assert not r.valid
        assert r.reason == StopRejectReason.WRONG_SIDE.value

    def test_short_stop_at_entry_rejected(self):
        """SHORT: stop == entry → WRONG_SIDE."""
        cfg = _cfg()
        r = validate_stop_price("MES", "SELL", 5000.0, 5000.0, cfg)
        assert not r.valid
        assert r.reason == StopRejectReason.WRONG_SIDE.value

    def test_invalid_side_rejected(self):
        """Unknown side string → WRONG_SIDE."""
        cfg = _cfg()
        r = validate_stop_price("MES", "LONG", 5000.0, 4999.0, cfg)
        assert not r.valid
        assert r.reason == StopRejectReason.WRONG_SIDE.value


# ── Check 2: Minimum distance ───────────────────────────────────────────

class TestMinDistance:

    def test_exact_min_distance_passes(self):
        """Exactly min_ticks * tick_size distance → valid."""
        # MES tick = 0.25, min_ticks = 2 → min_distance = 0.50
        cfg = _cfg(min_ticks=2)
        r = validate_stop_price("MES", "BUY", 5000.0, 4999.50, cfg)
        assert r.valid

    def test_one_tick_below_min_fails(self):
        """One tick less than minimum → TOO_CLOSE."""
        # min_distance = 0.50, but stop is only 0.25 away
        cfg = _cfg(min_ticks=2)
        r = validate_stop_price("MES", "BUY", 5000.0, 4999.75, cfg)
        assert not r.valid
        assert r.reason == StopRejectReason.TOO_CLOSE.value

    def test_above_min_distance_passes(self):
        """Well above minimum → valid."""
        cfg = _cfg(min_ticks=2)
        r = validate_stop_price("MES", "BUY", 5000.0, 4998.0, cfg)
        assert r.valid


# ── Check 3: Maximum distance ───────────────────────────────────────────

class TestMaxDistance:

    def test_exact_max_distance_passes(self):
        """Exactly max_ticks * tick_size distance → valid."""
        # MES tick = 0.25, max_ticks = 100 → max_distance = 25.0
        cfg = _cfg(max_ticks=100)
        r = validate_stop_price("MES", "BUY", 5000.0, 4975.0, cfg)
        assert r.valid

    def test_one_tick_beyond_max_fails(self):
        """One tick beyond maximum → TOO_FAR."""
        # max_distance = 25.0, but stop is 25.25 away
        cfg = _cfg(max_ticks=100)
        r = validate_stop_price("MES", "BUY", 5000.0, 4974.75, cfg)
        assert not r.valid
        assert r.reason == StopRejectReason.TOO_FAR.value

    def test_r_multiple_pass(self):
        """R-multiple within limit → valid."""
        # entry=5000, stop=4999 → distance=1.0, r = 1/5000 = 0.0002
        cfg = _cfg(r_multiple=0.05)
        r = validate_stop_price("MES", "BUY", 5000.0, 4999.0, cfg)
        assert r.valid

    def test_r_multiple_fail(self):
        """R-multiple exceeds limit → TOO_FAR."""
        # entry=5000, stop=4700 → distance=300, r = 300/5000 = 0.06 > 0.05
        cfg = _cfg(max_ticks=10000, r_multiple=0.05)
        r = validate_stop_price("MES", "BUY", 5000.0, 4700.0, cfg)
        assert not r.valid
        assert r.reason == StopRejectReason.TOO_FAR.value


# ── Check 4: Tick alignment ─────────────────────────────────────────────

class TestTickAlignment:

    def test_aligned_price_passes(self):
        """Price on tick boundary → valid."""
        cfg = _cfg()
        # 4999.0 / 0.25 = 19996.0 — exact
        r = validate_stop_price("MES", "BUY", 5000.0, 4999.0, cfg)
        assert r.valid

    def test_misaligned_price_fails(self):
        """Price NOT on tick boundary → MISALIGNED."""
        cfg = _cfg()
        # 4999.10 / 0.25 = 19996.4 — not integral
        r = validate_stop_price("MES", "BUY", 5000.0, 4999.10, cfg)
        assert not r.valid
        assert r.reason == StopRejectReason.MISALIGNED.value

    def test_cl_tick_alignment(self):
        """CL tick = 0.01. Price on boundary → valid."""
        cfg = _cfg()
        r = validate_stop_price("MCL", "BUY", 75.00, 74.90, cfg)
        assert r.valid

    def test_cl_misaligned(self):
        """CL tick = 0.01. Price 74.905 is not aligned."""
        cfg = _cfg()
        r = validate_stop_price("MCL", "BUY", 75.00, 74.905, cfg)
        assert not r.valid
        assert r.reason == StopRejectReason.MISALIGNED.value

    def test_is_tick_aligned_helper(self):
        assert _is_tick_aligned(5000.0, 0.25)
        assert _is_tick_aligned(5000.25, 0.25)
        assert not _is_tick_aligned(5000.10, 0.25)
        assert _is_tick_aligned(75.01, 0.01)
        assert not _is_tick_aligned(75.005, 0.01)


# ── Check 5: Exchange price bounds ──────────────────────────────────────

class TestExchangeBounds:

    def test_within_bounds_passes(self):
        cfg = _cfg()
        r = validate_stop_price("MES", "BUY", 5000.0, 4999.0, cfg)
        assert r.valid

    def test_below_min_bound_fails(self):
        """Stop below instrument minimum → OUT_OF_BOUNDS."""
        # MES min = 100.0
        cfg = _cfg(max_ticks=100000)
        r = validate_stop_price("MES", "BUY", 200.0, 99.75, cfg)
        assert not r.valid
        assert r.reason == StopRejectReason.OUT_OF_BOUNDS.value

    def test_above_max_bound_fails(self):
        """Stop above instrument maximum → OUT_OF_BOUNDS."""
        # MES max = 50000.0
        cfg = _cfg(max_ticks=100000)
        r = validate_stop_price("MES", "SELL", 49999.0, 50000.25, cfg)
        assert not r.valid
        assert r.reason == StopRejectReason.OUT_OF_BOUNDS.value


# ── Unknown symbol ──────────────────────────────────────────────────────

class TestUnknownSymbol:

    def test_unknown_symbol_rejected(self):
        """Symbol not in TICK_SIZES → UNKNOWN_SYMBOL."""
        cfg = _cfg()
        r = validate_stop_price("FAKE", "BUY", 100.0, 99.0, cfg)
        assert not r.valid
        assert r.reason == StopRejectReason.UNKNOWN_SYMBOL.value


# ── Public accessors ────────────────────────────────────────────────────

class TestAccessors:

    def test_get_tick_size_known(self):
        assert get_tick_size("MES") == 0.25
        assert get_tick_size("MCL") == 0.01
        assert get_tick_size("M2K") == 0.10

    def test_get_tick_size_unknown(self):
        assert get_tick_size("FAKE") is None

    def test_get_exchange_bounds_known(self):
        bounds = get_exchange_bounds("MES")
        assert bounds == (100.0, 50000.0)

    def test_get_exchange_bounds_unknown(self):
        assert get_exchange_bounds("FAKE") is None


# ── Config loading ──────────────────────────────────────────────────────

class TestConfigLoading:

    @pytest.mark.skipif(sys.platform == 'win32', reason='VPS config path not available on Windows')
    def test_load_from_real_config(self):
        """Load from actual futures_globex_config.json."""
        cfg = StopSanityConfig.load_from_config("/opt/algotrendy/futures_globex_config.json")
        assert cfg.enabled is True
        assert cfg.min_stop_distance_ticks == 2
        assert cfg.max_stop_distance_ticks == 100
        assert cfg.max_stop_r_multiple == 0.05

    def test_load_from_missing_file(self):
        """Missing file → disabled config (fail-closed)."""
        cfg = StopSanityConfig.load_from_config("/nonexistent/path.json")
        assert cfg.enabled is False

    def test_load_from_config_no_section(self):
        """Config without stop_sanity section → disabled."""
        import tempfile, json
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump({"version": "1.0"}, f)
            f.flush()
            cfg = StopSanityConfig.load_from_config(f.name)
        assert cfg.enabled is False


# ── StopValidationResult bool behavior ──────────────────────────────────

class TestResultBool:

    def test_valid_result_is_truthy(self):
        r = StopValidationResult(valid=True)
        assert r
        assert bool(r) is True

    def test_invalid_result_is_falsy(self):
        r = StopValidationResult(valid=False, reason="TEST")
        assert not r
        assert bool(r) is False


# ── Multi-instrument validation ─────────────────────────────────────────

class TestMultiInstrument:

    def test_mgc_valid_stop(self):
        """MGC tick = 0.10. Valid stop 2 ticks below."""
        cfg = _cfg(min_ticks=2)
        r = validate_stop_price("MGC", "BUY", 2000.0, 1999.80, cfg)
        assert r.valid

    def test_m2k_valid_stop(self):
        """M2K tick = 0.10. Valid stop 4 ticks above for short."""
        cfg = _cfg(min_ticks=2)
        r = validate_stop_price("M2K", "SELL", 2000.0, 2000.40, cfg)
        assert r.valid

    def test_mnq_valid_stop(self):
        """MNQ tick = 0.25. Valid stop."""
        cfg = _cfg(min_ticks=2)
        r = validate_stop_price("MNQ", "BUY", 18000.0, 17999.0, cfg)
        assert r.valid


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
