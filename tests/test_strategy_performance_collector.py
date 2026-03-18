from strategy_performance_collector import StrategyPerformanceCollector


def test_collect_performance_builds_regime_breakdown_ledger_from_trade_history():
    collector = StrategyPerformanceCollector()
    trade_history = [
        {
            "pnl": 100.0,
            "session_type": "RTH",
            "market_regime": "TREND",
            "exit_price": 5100.0,
        },
        {
            "pnl": -50.0,
            "session_type": "RTH",
            "market_regime": "TREND",
            "exit_price": 5095.0,
        },
        {
            "pnl": 75.0,
            "session_type": "GLOBEX",
            "market_regime": "RANGE",
            "exit_price": 5080.0,
        },
    ]

    snapshot = collector.collect_performance(
        strategy_id="setup_01",
        config_hash="abc123",
        trade_history=trade_history,
        measurement_period_hours=6.0,
    )

    regime_analysis = snapshot.regime_analysis
    assert regime_analysis is not None
    assert regime_analysis["market_totals"]["trade_count"] == 3
    assert regime_analysis["market_totals"]["total_pnl"] == 125.0

    sessions = {entry["session_type"]: entry for entry in regime_analysis["sessions"]}
    assert sessions["RTH"]["trade_count"] == 2
    assert sessions["RTH"]["total_pnl"] == 50.0
    assert sessions["GLOBEX"]["trade_count"] == 1
    assert sessions["GLOBEX"]["total_pnl"] == 75.0

    regimes = {entry["regime_name"]: entry for entry in regime_analysis["regimes"]}
    assert regimes["TREND"]["trade_count"] == 2
    assert regimes["TREND"]["win_rate_pct"] == 50.0
    assert regimes["RANGE"]["trade_count"] == 1
    assert regimes["RANGE"]["total_pnl"] == 75.0

    ledger = {
        (entry["session_type"], entry["regime_name"]): entry
        for entry in regime_analysis["regime_breakdown_ledger"]
    }
    assert ledger[("RTH", "TREND")]["trade_count"] == 2
    assert ledger[("RTH", "TREND")]["total_pnl"] == 50.0
    assert ledger[("GLOBEX", "RANGE")]["trade_count"] == 1
    assert regime_analysis["best_regime"] == "RANGE"
    assert regime_analysis["worst_regime"] == "TREND"


def test_collect_performance_preserves_explicit_regime_breakdown_when_trades_lack_tags():
    collector = StrategyPerformanceCollector()
    trade_history = [
        {"pnl": 25.0, "session_type": "RTH", "exit_price": 5001.0},
        {"pnl": -10.0, "session_type": "GLOBEX", "exit_price": 4998.0},
    ]
    provided_breakdown = {
        "TREND": {
            "trade_count": 8,
            "win_rate_pct": 62.5,
            "total_pnl": 320.0,
            "sessions": {
                "RTH": {"trade_count": 5, "win_rate_pct": 60.0, "total_pnl": 180.0},
                "GLOBEX": {"trade_count": 3, "win_rate_pct": 66.67, "total_pnl": 140.0},
            },
        }
    }

    snapshot = collector.collect_performance(
        strategy_id="setup_01",
        config_hash="abc123",
        trade_history=trade_history,
        regime_breakdown=provided_breakdown,
    )

    regime_analysis = snapshot.regime_analysis
    assert regime_analysis is not None
    assert regime_analysis["market_totals"]["trade_count"] == 2
    assert regime_analysis["provided_regime_breakdown"] == [
        {
            "regime_name": "TREND",
            "trade_count": 8,
            "win_rate_pct": 62.5,
            "total_pnl": 320.0,
            "sessions": [
                {
                    "session_type": "GLOBEX",
                    "trade_count": 3,
                    "win_rate_pct": 66.67,
                    "total_pnl": 140.0,
                },
                {
                    "session_type": "RTH",
                    "trade_count": 5,
                    "win_rate_pct": 60.0,
                    "total_pnl": 180.0,
                },
            ],
        }
    ]
    assert regime_analysis["regimes"][0]["regime_name"] == "UNKNOWN"
