import json
from pathlib import Path

import pytest

from market_ranking_policy import apply_market_ranking_policy, rank_markets


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_apply_market_ranking_policy_selects_top_markets(tmp_path: Path) -> None:
    evidence_path = tmp_path / "market_evidence.json"
    _write_json(
        evidence_path,
        {
            "markets": {
                "MES": {
                    "trade_count": 60,
                    "win_rate_pct": 57.0,
                    "profit_factor": 1.40,
                    "net_pnl": 450.0,
                    "avg_trade_pnl": 7.5,
                    "max_drawdown": 90.0,
                },
                "MNQ": {
                    "trade_count": 75,
                    "win_rate_pct": 61.0,
                    "profit_factor": 1.55,
                    "net_pnl": 620.0,
                    "avg_trade_pnl": 8.1,
                    "max_drawdown": 110.0,
                },
                "MGC": {
                    "trade_count": 55,
                    "win_rate_pct": 49.0,
                    "profit_factor": 1.10,
                    "net_pnl": 180.0,
                    "avg_trade_pnl": 3.5,
                    "max_drawdown": 120.0,
                },
            }
        },
    )

    config_path = tmp_path / "futures_globex_config.json"
    config = {
        "symbols": ["MES", "MNQ", "MGC"],
        "market_ranking_policy": {
            "enabled": True,
            "evidence_path": evidence_path.name,
            "top_n": 2,
            "min_trade_count": 20,
            "min_win_rate_pct": 45.0,
            "min_profit_factor": 1.0,
        },
    }
    _write_json(config_path, config)

    updated = apply_market_ranking_policy(config, config_path=config_path)

    assert updated["symbols"] == ["MNQ", "MES"]
    assert updated["market_ranking_selection"]["selected_symbols"] == ["MNQ", "MES"]
    assert [item["symbol"] for item in updated["market_ranking_selection"]["ranked_markets"]] == [
        "MNQ",
        "MES",
        "MGC",
    ]


def test_rank_markets_filters_disqualified_symbols(tmp_path: Path) -> None:
    evidence_path = tmp_path / "market_evidence.json"
    _write_json(
        evidence_path,
        {
            "markets": {
                "MES": {
                    "trade_count": 12,
                    "win_rate_pct": 65.0,
                    "profit_factor": 1.70,
                    "net_pnl": 500.0,
                    "avg_trade_pnl": 10.0,
                    "max_drawdown": 60.0,
                },
                "MNQ": {
                    "trade_count": 45,
                    "win_rate_pct": 52.0,
                    "profit_factor": 1.15,
                    "net_pnl": 210.0,
                    "avg_trade_pnl": 4.2,
                    "max_drawdown": 80.0,
                },
            }
        },
    )

    ranked = rank_markets(
        evidence_path=evidence_path,
        allowed_symbols=["MES", "MNQ"],
        policy={
            "min_trade_count": 20,
            "min_win_rate_pct": 45.0,
            "min_profit_factor": 1.0,
            "require_positive_net_pnl": True,
        },
    )

    assert [market.symbol for market in ranked] == ["MNQ"]


def test_apply_market_ranking_policy_fails_closed_when_evidence_missing_symbol(
    tmp_path: Path,
) -> None:
    evidence_path = tmp_path / "market_evidence.json"
    _write_json(
        evidence_path,
        {
            "markets": {
                "MES": {
                    "trade_count": 60,
                    "win_rate_pct": 57.0,
                    "profit_factor": 1.40,
                    "net_pnl": 450.0,
                    "avg_trade_pnl": 7.5,
                    "max_drawdown": 90.0,
                }
            }
        },
    )

    config_path = tmp_path / "futures_globex_config.json"
    config = {
        "symbols": ["MES", "MNQ"],
        "market_ranking_policy": {
            "enabled": True,
            "evidence_path": evidence_path.name,
            "top_n": 1,
        },
    }

    with pytest.raises(ValueError, match="missing configured symbols: MNQ"):
        apply_market_ranking_policy(config, config_path=config_path)


def test_apply_market_ranking_policy_is_noop_when_disabled(tmp_path: Path) -> None:
    config_path = tmp_path / "futures_globex_config.json"
    config = {
        "symbols": ["MES", "MNQ"],
        "market_ranking_policy": {
            "enabled": False,
            "evidence_path": "unused.json",
        },
    }

    updated = apply_market_ranking_policy(config, config_path=config_path)

    assert updated["symbols"] == ["MES", "MNQ"]
    assert "market_ranking_selection" not in updated
