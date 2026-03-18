from __future__ import annotations

import importlib
import sys
import types


def test_collect_dispatch_hydrates_token_from_env_file(monkeypatch, tmp_path):
    env_file = tmp_path / ".env.hatchet"
    env_file.write_text("HATCHET_CLIENT_TOKEN=from-file-token\n", encoding="utf-8")
    monkeypatch.delenv("HATCHET_CLIENT_TOKEN", raising=False)
    monkeypatch.setenv("HATCHET_ENV_FILE", str(env_file))

    fake_hatchet_sdk = types.ModuleType("hatchet_sdk")

    class FakeHatchet:
        pass

    fake_hatchet_sdk.Hatchet = FakeHatchet
    monkeypatch.setitem(sys.modules, "hatchet_sdk", fake_hatchet_sdk)
    sys.modules.pop("workflows.collect_dispatch", None)

    module = importlib.import_module("workflows.collect_dispatch")
    module = importlib.reload(module)

    assert module.os.environ["HATCHET_CLIENT_TOKEN"] == "from-file-token"


def test_collect_dispatch_env_file_overrides_stale_shell_token(monkeypatch, tmp_path):
    env_file = tmp_path / ".env.hatchet"
    env_file.write_text("HATCHET_CLIENT_TOKEN=from-file-token\n", encoding="utf-8")
    monkeypatch.setenv("HATCHET_CLIENT_TOKEN", "stale-shell-token")
    monkeypatch.setenv("HATCHET_ENV_FILE", str(env_file))

    fake_hatchet_sdk = types.ModuleType("hatchet_sdk")

    class FakeHatchet:
        pass

    fake_hatchet_sdk.Hatchet = FakeHatchet
    monkeypatch.setitem(sys.modules, "hatchet_sdk", fake_hatchet_sdk)
    sys.modules.pop("workflows.collect_dispatch", None)

    module = importlib.import_module("workflows.collect_dispatch")
    module = importlib.reload(module)

    assert module.os.environ["HATCHET_CLIENT_TOKEN"] == "from-file-token"
