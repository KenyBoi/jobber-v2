from session_window_contract import SessionWindowContractError, load_session_window_contract


def test_loads_explicit_session_window_contract():
    contract = load_session_window_contract(
        {
            "session_windows": {
                "timezone": "America/New_York",
                "market_hours": {
                    "start": "09:30",
                    "end": "16:00",
                    "session": "RTH",
                    "label": "cash_session",
                },
                "preferred_trading_windows": [
                    {
                        "window_id": "open_drive",
                        "start": "09:30",
                        "end": "10:15",
                        "session": "RTH",
                        "label": "open_drive",
                        "metadata": {"priority": "high"},
                    }
                ],
            }
        }
    )

    assert contract.source == "explicit"
    assert contract.timezone == "America/New_York"
    assert contract.market_hours.start.strftime("%H:%M") == "09:30"
    assert contract.market_hours.end.strftime("%H:%M") == "16:00"
    assert contract.market_hours.session == "RTH"
    assert len(contract.preferred_trading_windows) == 1
    assert contract.preferred_trading_windows[0].metadata["priority"] == "high"


def test_normalizes_legacy_named_session_windows():
    contract = load_session_window_contract(
        {
            "session_start": "09:30",
            "session_end": "16:00",
            "session_windows": {
                "morning_open": {
                    "time_window": "09:30-10:00",
                    "entry_multiplier": 1.5,
                },
                "pre_lunch": {
                    "time_window": "11:00-12:00",
                    "entry_multiplier": 1.2,
                },
            },
        }
    )

    assert contract.source == "legacy"
    assert contract.market_hours.start.strftime("%H:%M") == "09:30"
    assert contract.market_hours.end.strftime("%H:%M") == "16:00"
    assert [window.window_id for window in contract.preferred_trading_windows] == [
        "morning_open",
        "pre_lunch",
    ]
    assert contract.preferred_trading_windows[0].metadata["entry_multiplier"] == 1.5


def test_normalizes_legacy_market_hours_without_preferred_windows():
    contract = load_session_window_contract(
        {
            "session_mode": "globex_only",
            "session_start": "17:00",
            "session_end": "08:30",
        }
    )

    assert contract.source == "legacy"
    assert contract.market_hours.session == "GLOBEX"
    assert contract.market_hours.start.strftime("%H:%M") == "17:00"
    assert contract.market_hours.end.strftime("%H:%M") == "08:30"
    assert contract.preferred_trading_windows == ()


def test_rejects_invalid_preferred_window_shape():
    try:
        load_session_window_contract(
            {
                "session_start": "09:30",
                "session_end": "16:00",
                "session_windows": {
                    "bad_window": {
                        "time_window": "09:30",
                    }
                },
            }
        )
    except SessionWindowContractError as exc:
        assert "time_window" in str(exc)
    else:
        raise AssertionError("Expected SessionWindowContractError")
