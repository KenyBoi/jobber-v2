from __future__ import annotations

import json

from setup01_market_expectancy_ledger import (
    build_market_expectancy_ledger,
    build_market_expectancy_summary,
    write_market_expectancy_outputs,
)


def _symbol_result(
    expectancy: float,
    *,
    trades: int = 100,
    profit_factor: float = 1.2,
    net_pnl_usd: float | None = None,
) -> dict:
    if net_pnl_usd is None:
        net_pnl_usd = round(expectancy * trades, 2)

    return {
        "tp_sl_grid": [
            {
                "direction": "long",
                "tp": 4,
                "sl": 2,
                "trades": trades,
                "wins": 55,
                "losses": 35,
                "flat_exits": 10,
                "win_rate": 0.55,
                "breakeven_wr": 0.3333,
                "gross_pnl_usd": net_pnl_usd + 124.0,
                "commission_usd": 124.0,
                "net_pnl_usd": net_pnl_usd,
                "expectancy_per_trade_usd": expectancy,
                "profit_factor": profit_factor,
            }
        ],
        "autocorrelation": {"regime": "MOMENTUM"},
        "signals": {
            "volume_spike": {"fwd5_favorable_pct": 0.61},
        },
        "top_10_by_expectancy": [],
    }


def test_build_market_expectancy_ledger_ranks_canonical_markets() -> None:
    all_bar_results = {
        100: {
            "MNQ": _symbol_result(2.4, profit_factor=1.4),
            "MES": _symbol_result(-0.3, profit_factor=0.9, net_pnl_usd=-30.0),
            "MGC": _symbol_result(5.1, profit_factor=1.8),
            "M2K": _symbol_result(1.2, profit_factor=1.1),
            "MCL": _symbol_result(0.8, profit_factor=1.05),
        }
    }

    ledger = build_market_expectancy_ledger(all_bar_results, generated_at="2026-03-14T00:00:00+00:00")

    assert [row["market"] for row in ledger] == ["GC", "NQ", "RTY", "CL", "ES"]
    assert [row["rank"] for row in ledger] == [1, 2, 3, 4, 5]
    assert ledger[-1]["expectancy_per_trade_usd"] == -0.3
    assert {row["source_symbol"] for row in ledger} == {"MNQ", "MES", "MGC", "M2K", "MCL"}


def test_build_market_expectancy_ledger_uses_full_grid_not_profitable_subset() -> None:
    all_bar_results = {
        250: {
            "MNQ": _symbol_result(1.0),
            "MES": _symbol_result(-0.5, net_pnl_usd=-50.0),
            "MGC": _symbol_result(0.7),
            "M2K": _symbol_result(0.2),
            "MCL": _symbol_result(-0.1, net_pnl_usd=-10.0),
        }
    }

    ledger = build_market_expectancy_ledger(all_bar_results)
    es_record = next(row for row in ledger if row["market"] == "ES")

    assert es_record["status"] == "ranked"
    assert es_record["rank"] == 5
    assert es_record["expectancy_per_trade_usd"] == -0.5


def test_write_market_expectancy_outputs_persists_jsonl_and_summary(tmp_path) -> None:
    all_bar_results = {
        500: {
            "MNQ": _symbol_result(1.5),
            "MES": _symbol_result(1.1),
            "MGC": _symbol_result(3.2),
            "M2K": _symbol_result(0.9),
            "MCL": _symbol_result(0.4),
        }
    }
    ledger = build_market_expectancy_ledger(all_bar_results)

    ledger_path, summary_path = write_market_expectancy_outputs(ledger, tmp_path)

    lines = ledger_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5

    first_record = json.loads(lines[0])
    assert first_record["market"] == "GC"

    summary = build_market_expectancy_summary(ledger)
    persisted_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert persisted_summary == summary
    assert persisted_summary["bar_sizes"]["500"]["ranked_markets"][0]["market"] == "GC"
