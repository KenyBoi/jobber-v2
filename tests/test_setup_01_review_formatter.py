from reporting.setup_01_review_formatter import Setup01ReviewFormatter


def test_format_bundle_compacts_candidates_and_trade_evidence():
    formatter = Setup01ReviewFormatter()
    bundle = formatter.format_bundle(
        status_snapshot={
            "as_of_utc": "2026-03-14T12:00:00Z",
            "strategies": [
                {
                    "strategy_id": "setup_alpha",
                    "enabled": True,
                    "traded_symbols": ["MNQ"],
                    "open_position": {"status": "closed", "details": None},
                },
                {
                    "strategy_id": "setup_beta",
                    "enabled": False,
                    "traded_symbols": ["MES"],
                    "open_position": {"status": "open", "details": {"quantity": 1}},
                },
            ],
        },
        promotion_evaluation={
            "as_of_utc": "2026-03-14T12:05:00Z",
            "decisions": [
                {
                    "strategy_id": "setup_alpha",
                    "asset_class": "futures",
                    "profile": "RTH",
                    "current_tier": "paper",
                    "recommended_action": "PROMOTE",
                    "confidence": "high",
                    "reasons": ["Positive realized PnL", "Observation window satisfied"],
                    "blocking_factors": [],
                },
                {
                    "strategy_id": "setup_beta",
                    "asset_class": "futures",
                    "profile": "OVERNIGHT",
                    "current_tier": "paper",
                    "recommended_action": "DEMOTE",
                    "confidence": "medium",
                    "reasons": ["Negative realized PnL"],
                    "blocking_factors": ["Forced exit data unavailable"],
                },
            ],
        },
        activation_evaluation={
            "decisions": [
                {
                    "strategy_id": "setup_alpha",
                    "profile": "RTH",
                    "activation_allowed": True,
                    "enforcement_action": "NONE",
                    "reasons": ["Paper mode confirmed"],
                    "blocking_factors": [],
                },
                {
                    "strategy_id": "setup_beta",
                    "profile": "OVERNIGHT",
                    "activation_allowed": False,
                    "enforcement_action": "DEMOTE",
                    "reasons": ["Risk gate violations detected"],
                    "blocking_factors": ["Session loss snapshot unavailable"],
                },
            ]
        },
        executed_trades=[
            {
                "strategy_id": "setup_alpha",
                "session_type": "RTH",
                "symbol": "MNQ",
                "side": "BUY",
                "contracts": 1,
                "pnl": 125.25,
                "exit_timestamp_utc": "2026-03-14T11:00:00Z",
            },
            {
                "strategy_id": "setup_alpha",
                "session_type": "RTH",
                "symbol": "MNQ",
                "side": "SELL",
                "contracts": 1,
                "pnl": 74.75,
                "exit_timestamp_utc": "2026-03-14T12:00:00Z",
            },
            {
                "strategy_id": "setup_beta",
                "session_type": "GLOBEX",
                "symbol": "MES",
                "side": "BUY",
                "contracts": 2,
                "pnl": -55.0,
                "exit_timestamp_utc": "2026-03-14T09:30:00Z",
            },
        ],
    )

    assert bundle["summary"] == {
        "total_candidates": 2,
        "promotion_ready": 1,
        "activation_ready": 1,
        "with_executed_trades": 2,
    }

    first_candidate = bundle["candidates"][0]
    assert first_candidate["strategy_id"] == "setup_alpha"
    assert first_candidate["recommended_action"] == "PROMOTE"
    assert first_candidate["executed_trade_count"] == 2
    assert first_candidate["executed_trade_pnl"] == 200.0
    assert first_candidate["observation_window_hours"] == 1.0
    assert first_candidate["activation_allowed"] is True
    assert "2 executed trades captured" in first_candidate["promotion_evidence"]
    assert "Positive realized PnL" in first_candidate["promotion_evidence"]

    second_candidate = bundle["candidates"][1]
    assert second_candidate["strategy_id"] == "setup_beta"
    assert second_candidate["blocking_factors"] == [
        "Forced exit data unavailable",
        "Session loss snapshot unavailable",
    ]


def test_render_markdown_includes_compact_review_sections():
    formatter = Setup01ReviewFormatter()
    markdown = formatter.render_markdown(
        {
            "as_of_utc": "2026-03-14T12:05:00Z",
            "summary": {
                "total_candidates": 1,
                "promotion_ready": 1,
                "activation_ready": 1,
                "with_executed_trades": 1,
            },
            "candidates": [
                {
                    "strategy_id": "setup_alpha",
                    "profile": "RTH",
                    "recommended_action": "PROMOTE",
                    "confidence": "high",
                    "activation_allowed": True,
                    "enforcement_action": "NONE",
                    "traded_symbols": ["MNQ"],
                    "executed_trade_count": 2,
                    "executed_trade_pnl": 200.0,
                    "observation_window_hours": 1.0,
                    "open_position_status": "closed",
                    "promotion_evidence": [
                        "2 executed trades captured",
                        "realized PnL $200.00",
                    ],
                    "recent_executed_trades": [
                        {
                            "exit_timestamp_utc": "2026-03-14T12:00:00Z",
                            "symbol": "MNQ",
                            "side": "SELL",
                            "contracts": 1,
                            "pnl": 74.75,
                        }
                    ],
                    "blocking_factors": [],
                }
            ],
        }
    )

    assert "# Setup-01 Review Report" in markdown
    assert "- Promotion-ready: 1" in markdown
    assert "### setup_alpha [RTH] - PROMOTE" in markdown
    assert "- Promotion evidence:" in markdown
    assert "2026-03-14T12:00:00Z | MNQ | SELL | 1 contracts | $74.75" in markdown
