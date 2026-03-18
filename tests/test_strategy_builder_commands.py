import json
from unittest.mock import patch


def _write_registry(tmp_path, strategies):
    payload = {"strategies": strategies}
    (tmp_path / "strategy_registry.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _read_registry(tmp_path):
    return json.loads((tmp_path / "strategy_registry.json").read_text(encoding="utf-8"))


def test_pause_command_updates_registry_and_sets_pending(tmp_path, monkeypatch):
    import websocket_server as ws

    monkeypatch.setattr(ws, "PROJECT_ROOT", tmp_path)
    _write_registry(
        tmp_path,
        strategies=[{"strategy_id": "S1", "status": "PAPER"}],
    )

    with patch("websocket_server.time.time", return_value=1_000.0):
        result = ws._handle_strategy_command({"type": "command", "action": "pause_strategy", "strategy_id": "S1"})
        assert result["ok"] is True

        registry = _read_registry(tmp_path)
        assert registry["strategies"][0]["status"] == "DISABLED"
        assert ws._is_strategy_reload_pending() is True


def test_unknown_strategy_id_fails_closed_and_does_not_set_pending(tmp_path, monkeypatch):
    import websocket_server as ws

    monkeypatch.setattr(ws, "PROJECT_ROOT", tmp_path)
    _write_registry(
        tmp_path,
        strategies=[{"strategy_id": "S1", "status": "PAPER"}],
    )

    with patch("websocket_server.time.time", return_value=2_000.0):
        ws._last_strategy_registry_change_epoch = None
        ws._last_strategy_registry_change_utc = None

        result = ws._handle_strategy_command({"type": "command", "action": "pause_strategy", "strategy_id": "NOPE"})
        assert result["ok"] is False
        assert result["error"] == "unknown_strategy_id"
        assert ws._is_strategy_reload_pending() is False


def test_system_status_payload_sets_loading_true_when_pending(tmp_path, monkeypatch):
    import websocket_server as ws

    monkeypatch.setattr(ws, "PROJECT_ROOT", tmp_path)

    with patch("websocket_server.time.time", return_value=3_000.0):
        ws._note_strategy_registry_change()
        payload = ws.build_system_status_payload(
            broker={},
            futures_runner={"strategies_loading": False},
        )
        assert payload["strategiesLoading"] is True
        assert payload["strategyReloadRequestedUtc"] is not None


def test_system_status_payload_sets_loading_true_from_runner_status_file(tmp_path, monkeypatch):
    import websocket_server as ws

    monkeypatch.setattr(ws, "PROJECT_ROOT", tmp_path)

    # Runner status indicates reload in progress
    (tmp_path / ".futures_runner_status.json").write_text(
        json.dumps({"strategies_loading": True, "last_strategy_reload_utc": "2026-01-01T00:00:00Z"}),
        encoding="utf-8",
    )

    with patch("websocket_server.time.time", return_value=4_000.0):
        ws._last_strategy_registry_change_epoch = None
        payload = ws.build_system_status_payload(broker={})
        assert payload["strategiesLoading"] is True
