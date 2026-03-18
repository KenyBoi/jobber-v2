from __future__ import annotations

import importlib
import json
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
from strategies.strategy_builder_v1.pattern_backtester import ExitRules, PatternBacktest
from strategies.strategy_builder_v1.pattern_definer import Condition, EntryType, Pattern
from strategies.strategy_builder_v1.profitability_analyzer import PatternScore


def _write_tick_parquet(root: Path, symbol: str) -> None:
    symbol_dir = root / "ticks" / symbol
    symbol_dir.mkdir(parents=True, exist_ok=True)

    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=80, freq="min")
    prices = [15000.0 + ((index % 7) - 3) * 0.25 + (index * 0.05) for index in range(len(timestamps))]
    frame = pd.DataFrame(
        {
            "timestamp_utc": timestamps,
            "symbol": symbol,
            "price": prices,
            "size": [5 + (index % 3) for index in range(len(timestamps))],
            "provider": ["test"] * len(timestamps),
        }
    )
    frame.to_parquet(symbol_dir / "2026-01-01.parquet", index=False)


def _write_bar_parquet(root: Path, symbol: str, timeframe: str = "1m") -> None:
    symbol_dir = root / "historical_bars" / symbol / timeframe
    symbol_dir.mkdir(parents=True, exist_ok=True)

    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=80, freq="min")
    prices = [15000.0 + ((index % 7) - 3) * 0.25 + (index * 0.05) for index in range(len(timestamps))]
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": prices,
            "high": [price + 0.5 for price in prices],
            "low": [price - 0.5 for price in prices],
            "close": [price + 0.25 for price in prices],
            "volume": [50 + (index % 5) for index in range(len(timestamps))],
        }
    )
    frame.to_parquet(symbol_dir / "2026-01.parquet", index=False)


def _bootstrap_canonical_root(root: Path) -> None:
    (root / "strategies").mkdir(parents=True, exist_ok=True)
    (root / "ledgers").mkdir(parents=True, exist_ok=True)
    (root / "metrics").mkdir(parents=True, exist_ok=True)
    (root / "strategy_registry.json").write_text(
        json.dumps({"registry_version": "2.0.0", "strategies": []}, indent=2),
        encoding="utf-8",
    )


def _approved_score() -> PatternScore:
    pattern = Pattern(
        conditions=[Condition("close", ">", value=100.0)],
        entry_side=EntryType.LONG,
        name="Close Above 100",
    )
    backtest = PatternBacktest(
        pattern=pattern,
        win_rate=0.72,
        profit_factor=1.8,
        avg_win=4.5,
        avg_loss=-2.0,
        sample_size=12,
        total_pnl=18.0,
        optimal_exit_rules=ExitRules(6.0, 3.0, 9),
    )
    return PatternScore(
        pattern_backtest=backtest,
        win_rate=0.72,
        profit_factor=1.8,
        expectancy=2.1,
        rank=1,
        approved=True,
    )


def test_strategy_builder_auto_seed_from_datahub(tmp_path, monkeypatch):
    _bootstrap_canonical_root(tmp_path)
    _write_tick_parquet(tmp_path, "NQ")

    monkeypatch.setenv("ALGOTRENDY_ROOT", str(tmp_path))
    monkeypatch.setenv("TICK_OUTPUT_DIR", str(tmp_path / "ticks"))

    cli_module = importlib.import_module("strategies.strategy_builder_v1.cli")

    output_dir = tmp_path / "results"
    exit_code = cli_module.main(
        [
            "--datahub-symbol",
            "NQ",
            "--datahub-root",
            str(tmp_path / "ticks"),
            "--datahub-timeframe",
            "1m",
            "--datahub-days",
            "1",
            "--pattern-complexity",
            "simple",
            "--min-winrate",
            "0",
            "--min-sample",
            "1",
            "--output-dir",
            str(output_dir),
            "--auto-seed-approved",
            "--auto-seed-limit",
            "2",
        ]
    )

    assert exit_code == 0

    metadata = json.loads((output_dir / "analysis_metadata.json").read_text(encoding="utf-8"))
    assert metadata["datahub_mode"] is True
    assert metadata["auto_seed_enabled"] is True
    assert metadata["auto_seeded_count"] >= 1

    seeded_ids = metadata["auto_seeded_strategy_ids"]
    assert seeded_ids

    registry = json.loads((tmp_path / "strategy_registry.json").read_text(encoding="utf-8"))
    registry_ids = {entry["strategy_id"] for entry in registry["strategies"]}
    assert set(seeded_ids).issubset(registry_ids)

    for strategy_id in seeded_ids:
        strategy_file = tmp_path / "strategies" / f"{strategy_id}.py"
        assert strategy_file.exists()

    seeding_log = (tmp_path / "ledgers" / "strategy_seeding_events.jsonl").read_text(encoding="utf-8")
    for strategy_id in seeded_ids:
        assert strategy_id in seeding_log


def test_run_canonical_strategy_build_script(tmp_path, monkeypatch):
    _bootstrap_canonical_root(tmp_path)
    _write_tick_parquet(tmp_path, "NQ")

    monkeypatch.setenv("ALGOTRENDY_ROOT", str(tmp_path))
    monkeypatch.setenv("TICK_OUTPUT_DIR", str(tmp_path / "ticks"))

    tool_module = importlib.import_module("tools.run_canonical_strategy_build")

    exit_code = tool_module.main(
        [
            "--symbols",
            "NQ",
            "--datahub-root",
            str(tmp_path / "ticks"),
            "--days",
            "1",
            "--pattern-complexity",
            "simple",
            "--min-winrate",
            "0",
            "--min-sample",
            "1",
            "--output-root",
            str(tmp_path / "pipeline-out"),
            "--auto-seed-approved",
            "--auto-seed-limit",
            "1",
        ]
    )

    assert exit_code == 0
    metadata_path = tmp_path / "pipeline-out" / "NQ" / "analysis_metadata.json"
    assert metadata_path.exists()


def test_run_canonical_strategy_build_script_with_historical_bars_root(tmp_path, monkeypatch):
    _bootstrap_canonical_root(tmp_path)
    _write_bar_parquet(tmp_path, "NQ")

    monkeypatch.setenv("ALGOTRENDY_ROOT", str(tmp_path))

    tool_module = importlib.import_module("tools.run_canonical_strategy_build")

    exit_code = tool_module.main(
        [
            "--symbols",
            "NQ",
            "--datahub-root",
            str(tmp_path / "historical_bars"),
            "--days",
            "1",
            "--pattern-complexity",
            "simple",
            "--min-winrate",
            "0",
            "--min-sample",
            "1",
            "--output-root",
            str(tmp_path / "pipeline-bars-out"),
            "--auto-seed-approved",
            "--auto-seed-limit",
            "1",
        ]
    )

    assert exit_code == 0
    metadata_path = tmp_path / "pipeline-bars-out" / "NQ" / "analysis_metadata.json"
    assert metadata_path.exists()
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["input_source"].startswith("datahub:bars:NQ:1m")
    assert metadata["analysis_symbol"] == "NQ"
    assert metadata["execution_symbol"] == "MNQ"

    registry = json.loads((tmp_path / "strategy_registry.json").read_text(encoding="utf-8"))
    assert registry["strategies"]
    assert all(entry["target_symbol"] == "MNQ" for entry in registry["strategies"])


def test_canonical_builder_defaults_to_full_size_analysis_symbols():
    tool_module = importlib.import_module("tools.run_canonical_strategy_build")
    parser = tool_module.create_parser()
    args = parser.parse_args([])
    assert args.symbols == "NQ,CL,GC,ES"


def test_strategy_builder_cli_defaults_to_nq_for_file_mode():
    cli_module = importlib.import_module("strategies.strategy_builder_v1.cli")
    parser = cli_module.create_parser()
    args = parser.parse_args(["--file", "sample.csv"])
    assert args.symbol == "NQ"


def test_auto_seed_persists_setup_01_bundle(tmp_path, monkeypatch):
    _bootstrap_canonical_root(tmp_path)
    _write_tick_parquet(tmp_path, "NQ")

    monkeypatch.setenv("ALGOTRENDY_ROOT", str(tmp_path))
    monkeypatch.setenv("TICK_OUTPUT_DIR", str(tmp_path / "ticks"))

    tool_module = importlib.import_module("tools.run_canonical_strategy_build")
    exit_code = tool_module.main(
        [
            "--symbols",
            "NQ",
            "--datahub-root",
            str(tmp_path / "ticks"),
            "--days",
            "1",
            "--pattern-complexity",
            "simple",
            "--min-winrate",
            "0",
            "--min-sample",
            "1",
            "--output-root",
            str(tmp_path / "pipeline-setup-out"),
            "--auto-seed-approved",
            "--auto-seed-limit",
            "1",
        ]
    )

    assert exit_code == 0

    registry = json.loads((tmp_path / "strategy_registry.json").read_text(encoding="utf-8"))
    seeded_entry = registry["strategies"][0]
    setup_01 = seeded_entry["seeding_factory_metadata"]["setup_01"]

    assert sorted(setup_01.keys()) == ["contract", "execution", "invalidation", "risk", "session"]
    assert setup_01["contract"]["setup_version"] == "setup-01"
    assert setup_01["execution"]["target_symbol"] == seeded_entry["target_symbol"]
    assert setup_01["risk"]["risk_model"] == seeded_entry["risk_model"]
    assert setup_01["session"]["required_regimes"] == ["CANONICAL_DATAHUB"]


def test_generated_seed_strategy_exposes_setup_01_constant(tmp_path, monkeypatch):
    _bootstrap_canonical_root(tmp_path)
    _write_tick_parquet(tmp_path, "NQ")

    monkeypatch.setenv("ALGOTRENDY_ROOT", str(tmp_path))
    monkeypatch.setenv("TICK_OUTPUT_DIR", str(tmp_path / "ticks"))

    tool_module = importlib.import_module("tools.run_canonical_strategy_build")
    exit_code = tool_module.main(
        [
            "--symbols",
            "NQ",
            "--datahub-root",
            str(tmp_path / "ticks"),
            "--days",
            "1",
            "--pattern-complexity",
            "simple",
            "--min-winrate",
            "0",
            "--min-sample",
            "1",
            "--output-root",
            str(tmp_path / "pipeline-setup-const-out"),
            "--auto-seed-approved",
            "--auto-seed-limit",
            "1",
        ]
    )

    assert exit_code == 0

    registry = json.loads((tmp_path / "strategy_registry.json").read_text(encoding="utf-8"))
    seeded_entry = registry["strategies"][0]
    strategy_file = tmp_path / seeded_entry["module_path"]
    strategy_code = strategy_file.read_text(encoding="utf-8")

    assert "SETUP_01 =" in strategy_code
    assert '"setup_version": "setup-01"' in strategy_code


def test_assemble_lightweight_wiring_merges_descriptor_registry_and_seed_spec():
    bridge_module = importlib.import_module("strategies.strategy_builder_v1.algotrendy_seed_bridge")

    assemblies = bridge_module.assemble_lightweight_wiring(
        [_approved_score()],
        symbol="NQ",
        timeframe="5m",
        datahub_days=3,
        source_label="datahub:test",
        seeded_at="2026-03-14T00:00:00+00:00",
    )

    assert len(assemblies) == 1
    assembly = assemblies[0]

    assert assembly.descriptor["analysis_symbol"] == "NQ"
    assert assembly.descriptor["execution_symbol"] == "MNQ"
    assert assembly.descriptor["timeframe"] == "5m"
    assert assembly.registry_entry["strategy_id"] == assembly.strategy_id
    assert assembly.registry_entry["module_path"] == f"strategies/{assembly.strategy_id}.py"
    assert assembly.registry_entry["target_symbol"] == "MNQ"
    assert assembly.registry_entry["execution_broker"] == "tradestation"
    assert assembly.seed_spec.strategy_id == assembly.strategy_id
    assert assembly.seeded is False


def test_auto_seed_native_strategies_returns_wiring_assemblies_with_seed_status():
    bridge_module = importlib.import_module("strategies.strategy_builder_v1.algotrendy_seed_bridge")

    factory = Mock()
    factory.register_external_batch.return_value = []

    result = bridge_module.auto_seed_native_strategies(
        [_approved_score()],
        symbol="NQ",
        timeframe="5m",
        datahub_days=2,
        source_label="datahub:test",
        factory=factory,
    )

    assert len(result.wiring_assemblies) == 1
    assert result.attempted_strategy_ids == [result.wiring_assemblies[0].strategy_id]
    assert result.seeded_strategy_ids == []
    assert result.wiring_assemblies[0].seeded is False
    factory.register_external_batch.assert_called_once()
