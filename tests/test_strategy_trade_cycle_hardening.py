from __future__ import annotations

import ast
import importlib
import json
import sys
import types
from pathlib import Path
from unittest.mock import Mock, patch

from strategy_dynamic_loader import DynamicStrategyLoader
from strategy_template_instantiator import (
    compute_strategy_fingerprint,
    generate_strategy_file,
)


def _valid_hypothesis() -> dict[str, object]:
    return {
        "strategy_id": "support_bounce_nq_v20260309_1234",
        "hypothesis": "Buy support bounces after a shallow pullback.",
        "entry_type": "support_bounce",
        "required_regimes": ["RANGE"],
        "expected_trades_per_day": 1,
        "domain": "futures",
        "target_symbol": "NQ",
        "risk_model": "bar_count",
        "timeframe_minutes": 5,
    }


def _generated_strategy_class(code: str, strategy_id: str):
    namespace: dict[str, object] = {}
    exec(code, namespace)
    class_name = "".join(word.capitalize() for word in strategy_id.split("_"))
    return namespace[class_name]


def _load_seed_factory_module(monkeypatch) -> types.ModuleType:
    fake_fcntl = types.SimpleNamespace(
        LOCK_EX=1,
        LOCK_SH=2,
        LOCK_UN=8,
        flock=lambda *_args, **_kwargs: None,
    )
    monkeypatch.setitem(sys.modules, "fcntl", fake_fcntl)
    sys.modules.pop("seeding_atomicity_rollback", None)
    sys.modules.pop("strategy_seed_factory_v2", None)

    rollback_module = importlib.import_module("seeding_atomicity_rollback")
    importlib.reload(rollback_module)
    seed_factory_module = importlib.import_module("strategy_seed_factory_v2")
    return importlib.reload(seed_factory_module)


def test_generate_strategy_file_escapes_freeform_hypothesis() -> None:
    hypothesis = _valid_hypothesis()
    hypothesis["hypothesis"] = 'Safe text """\nraise RuntimeError("pwned")\n#'

    code = generate_strategy_file(hypothesis)

    ast.parse(code)
    assert '#   raise RuntimeError("pwned")' in code
    assert 'HYPOTHESIS = "Safe text \\"\\"\\"\\nraise RuntimeError(\\"pwned\\")\\n#"' in code
    assert '\nraise RuntimeError("pwned")\n' not in code


def test_compute_strategy_fingerprint_is_deterministic() -> None:
    hypothesis = _valid_hypothesis()
    code = generate_strategy_file(hypothesis)

    first = compute_strategy_fingerprint(hypothesis, code)
    second = compute_strategy_fingerprint(dict(hypothesis), code)

    assert first == second
    assert len(first) == 64


def test_validate_registry_entry_accepts_real_repo_style_paths(tmp_path: Path) -> None:
    strategies_dir = tmp_path / "strategies"
    strategies_dir.mkdir()
    (strategies_dir / "sample_strategy.py").write_text("class SampleStrategy:\n    pass\n", encoding="utf-8")
    (tmp_path / "ema_always_in_strategy.py").write_text(
        "class EmaAlwaysInStrategy:\n    pass\n",
        encoding="utf-8",
    )

    loader = DynamicStrategyLoader(context=None, config={}, symbols=["NQ"], project_root=tmp_path)

    nested_entry = {
        "strategy_id": "sample_strategy",
        "class_name": "SampleStrategy",
        "module_path": "strategies/sample_strategy.py",
        "status": "paper",
        "trade_domain": "futures",
        "execution_broker": "tradestation",
    }
    root_entry = {
        "strategy_id": "ema_always_in",
        "class_name": "EmaAlwaysInStrategy",
        "module_path": "ema_always_in_strategy.py",
        "status": "inactive",
        "trade_domain": "agnostic",
        "execution_broker": "agnostic",
    }

    assert loader.validate_registry_entry(nested_entry) is None
    assert loader.validate_registry_entry(root_entry) is None


def test_validate_registry_entry_rejects_path_traversal(tmp_path: Path) -> None:
    loader = DynamicStrategyLoader(context=None, config={}, symbols=["NQ"], project_root=tmp_path)
    entry = {
        "strategy_id": "bad_strategy",
        "class_name": "BadStrategy",
        "module_path": "../outside.py",
        "status": "paper",
        "trade_domain": "futures",
        "execution_broker": "tradestation",
    }

    error = loader.validate_registry_entry(entry)

    assert error is not None
    assert "traversal" in error.lower() or "escapes project root" in error.lower()


def test_atomic_contract_rolls_back_on_step_failure(monkeypatch) -> None:
    seed_factory_module = _load_seed_factory_module(monkeypatch)
    contract = seed_factory_module.AtomicSeedingContract(Mock())
    hypothesis = _valid_hypothesis()

    with patch.object(contract, "_step1_write_strategy_file", return_value=True), patch.object(
        contract,
        "_step2_test_import",
        return_value=False,
    ), patch.object(contract.rollback, "execute", return_value=True) as rollback_execute:
        success, strategy_id, failure_reason = contract.execute_seeding_transaction(hypothesis)

    assert success is False
    assert strategy_id == hypothesis["strategy_id"]
    assert failure_reason == "Import test failed"
    rollback_execute.assert_called_once()
    assert contract.strategy_health.state == seed_factory_module.StrategySeedingState.FAILED


def test_step1_records_code_fingerprint_before_later_steps(monkeypatch, tmp_path: Path) -> None:
    seed_factory_module = _load_seed_factory_module(monkeypatch)
    factory = Mock()
    factory.strategies_dir = tmp_path / "strategies"
    factory.strategies_dir.mkdir()

    hypothesis = _valid_hypothesis()
    contract = seed_factory_module.AtomicSeedingContract(factory)
    contract.strategy_id = str(hypothesis["strategy_id"])
    contract.strategy_health = seed_factory_module.StrategyHealth(
        strategy_id=contract.strategy_id,
        state=seed_factory_module.StrategySeedingState.CREATING,
    )

    assert contract._step1_write_strategy_file(hypothesis) is True
    assert len(str(hypothesis["code_fingerprint"])) == 64
    assert contract.file_path is not None
    assert contract.file_path.exists()
    assert contract.rollback.actions[-1].action_type == seed_factory_module.RollbackActionType.DELETE_FILE


def test_external_strategy_registration_exports_setup01_contract(monkeypatch, tmp_path: Path) -> None:
    seed_factory_module = _load_seed_factory_module(monkeypatch)
    project_root = tmp_path / "repo"
    strategies_dir = project_root / "strategies"
    ledgers_dir = project_root / "ledgers"
    strategies_dir.mkdir(parents=True)
    ledgers_dir.mkdir(parents=True)
    registry_path = project_root / "strategy_registry.json"
    registry_path.write_text('{"registry_version": "2.0.0", "strategies": []}', encoding="utf-8")

    factory = seed_factory_module.StrategySeedFactory(registry_path=registry_path)
    spec = seed_factory_module.SeedableStrategySpec(
        strategy_id="pattern_seed_setup01",
        class_name="PatternSeedSetup01",
        code=(
            "class PatternSeedSetup01:\n"
            "    def generate_intent(self):\n"
            "        return None\n"
        ),
        description="Known-good seed setup exported for downstream ML filters.",
        entry_type="pattern_discovery_long",
        domain="futures",
        target_symbol="MNQ",
        risk_model="bar_count",
        timeframe_minutes=1,
        expected_trades_per_day=4,
        required_regimes=["CANONICAL_DATAHUB"],
        source_label="datahub:ticks:MNQ:1m [2026-03-05.parquet..2026-03-09.parquet]",
        source_metadata={
            "pattern_name": "Opening drive continuation",
            "rank": 1,
            "win_rate": 0.77,
            "profit_factor": 2.31,
            "expectancy": 0.44,
            "sample_size": 22,
            "entry_side": "LONG",
            "signal_symbol": "MNQ",
            "execution_symbol": "MNQ",
            "optimal_take_profit_ticks": 8.0,
            "optimal_stop_loss_ticks": 4.0,
            "optimal_max_hold_bars": 12,
            "conditions": [{"column": "close", "operator": ">", "value": "vwap"}],
        },
    )

    success, strategy_id, failure_reason = factory._register_external_strategy(spec)

    assert success is True
    assert strategy_id == spec.strategy_id
    assert failure_reason is None

    contract_path = project_root / "ledgers" / "feature_exports" / "setup-01" / f"{spec.strategy_id}.contract.json"
    records_path = project_root / "ledgers" / "feature_exports" / "setup-01" / f"{spec.strategy_id}.records.jsonl"
    assert contract_path.exists()
    assert records_path.exists()

    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    assert contract["export_name"] == "setup-01"
    assert contract["seed_setup"]["strategy_id"] == spec.strategy_id
    assert contract["artifacts"]["records_path"] == (
        f"ledgers/feature_exports/setup-01/{spec.strategy_id}.records.jsonl"
    )
    assert "win_rate" in contract["schema"]["feature_fields"]

    records = [
        json.loads(line)
        for line in records_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 1
    assert records[0]["label"] == 1
    assert records[0]["strategy_id"] == spec.strategy_id
    assert records[0]["condition_count"] == 1

    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    entry = registry["strategies"][0]
    feature_export = entry["seeding_factory_metadata"]["feature_export_contract"]
    assert feature_export["contract_path"] == (
        f"ledgers/feature_exports/setup-01/{spec.strategy_id}.contract.json"
    )
    assert feature_export["records_path"] == (
        f"ledgers/feature_exports/setup-01/{spec.strategy_id}.records.jsonl"
    )


def test_external_strategy_registration_rolls_back_setup01_export_on_registry_failure(
    monkeypatch, tmp_path: Path
) -> None:
    seed_factory_module = _load_seed_factory_module(monkeypatch)
    project_root = tmp_path / "repo"
    strategies_dir = project_root / "strategies"
    ledgers_dir = project_root / "ledgers"
    strategies_dir.mkdir(parents=True)
    ledgers_dir.mkdir(parents=True)
    registry_path = project_root / "strategy_registry.json"
    registry_path.write_text('{"registry_version": "2.0.0", "strategies": []}', encoding="utf-8")

    factory = seed_factory_module.StrategySeedFactory(registry_path=registry_path)
    spec = seed_factory_module.SeedableStrategySpec(
        strategy_id="pattern_seed_setup01_rollback",
        class_name="PatternSeedSetup01Rollback",
        code=(
            "class PatternSeedSetup01Rollback:\n"
            "    def generate_intent(self):\n"
            "        return None\n"
        ),
        description="Rollback coverage for setup-01 export artifacts.",
        entry_type="pattern_discovery_long",
        domain="futures",
        target_symbol="MNQ",
        risk_model="bar_count",
        timeframe_minutes=1,
        expected_trades_per_day=4,
        required_regimes=["CANONICAL_DATAHUB"],
        source_label="datahub:ticks:MNQ:1m [2026-03-05.parquet..2026-03-09.parquet]",
        source_metadata={"conditions": []},
    )

    with patch.object(factory, "_add_registry_entry_atomic", side_effect=OSError("disk full")):
        success, strategy_id, failure_reason = factory._register_external_strategy(spec)

    assert success is False
    assert strategy_id == spec.strategy_id
    assert failure_reason == "disk full"
    assert not (strategies_dir / f"{spec.strategy_id}.py").exists()
    assert not (
        project_root / "ledgers" / "feature_exports" / "setup-01" / f"{spec.strategy_id}.contract.json"
    ).exists()
    assert not (
        project_root / "ledgers" / "feature_exports" / "setup-01" / f"{spec.strategy_id}.records.jsonl"
    ).exists()


def test_external_registry_entry_marks_supported_runner_compatibility(monkeypatch) -> None:
    seed_factory_module = _load_seed_factory_module(monkeypatch)
    factory = object.__new__(seed_factory_module.StrategySeedFactory)
    factory._relative_project_path = lambda path: str(path).replace("\\", "/")

    spec = seed_factory_module.SeedableStrategySpec(
        strategy_id="setup01_seeded_strategy",
        class_name="Setup01SeededStrategy",
        code="class Setup01SeededStrategy:\n    pass\n",
        description="Setup-01 seeded lightweight strategy",
        entry_type="pattern_discovery_long",
        domain="futures",
        target_symbol="MNQ",
        risk_model="bar_count",
        timeframe_minutes=1,
        expected_trades_per_day=3,
        source_label="setup01:assembly",
        source_metadata={"execution_symbol": "MNQ"},
    )

    entry = factory._build_external_registry_entry(
        spec,
        code_fingerprint="abc123",
        feature_export_contract_path=Path("ledgers/feature_exports/setup-01/setup01_seeded_strategy.contract.json"),
        feature_export_records_path=Path("ledgers/feature_exports/setup-01/setup01_seeded_strategy.records.jsonl"),
    )

    assert entry["target_symbol"] == "MNQ"
    assert entry["execution_broker"] == "tradestation"
    assert entry["execution_style"] == "signal-only"
    feature_export = entry["seeding_factory_metadata"]["feature_export_contract"]
    assert feature_export == {
        "export_name": "setup-01",
        "contract_version": 1,
        "contract_path": "ledgers/feature_exports/setup-01/setup01_seeded_strategy.contract.json",
        "records_path": "ledgers/feature_exports/setup-01/setup01_seeded_strategy.records.jsonl",
    }


def test_support_bounce_setup_fails_closed_without_structure_levels() -> None:
    hypothesis = _valid_hypothesis()
    code = generate_strategy_file(hypothesis)
    strategy_cls = _generated_strategy_class(code, str(hypothesis["strategy_id"]))
    strategy = strategy_cls()

    intent = strategy.generate_intent(
        "NQ",
        [
            [0.0, 0.0, 100.0, 0.0, 101.0],
            [0.0, 0.0, 100.5, 0.0, 101.5],
        ],
    )

    assert intent is None
    assert strategy.pending_setup is None
    assert strategy.position == "FLAT"


def test_support_bounce_setup_invalidates_when_pullback_breaks_structure() -> None:
    hypothesis = _valid_hypothesis()
    code = generate_strategy_file(hypothesis)
    strategy_cls = _generated_strategy_class(code, str(hypothesis["strategy_id"]))
    strategy = strategy_cls()

    arm_intent = strategy.generate_intent(
        "NQ",
        [
            [0.0, 0.0, 101.5, 0.0, 102.0, 1.0, 100.0, 101.0],
            [0.0, 0.0, 101.0, 0.0, 101.4, 1.0, 100.0, 101.0],
        ],
    )
    assert arm_intent is None
    assert strategy.pending_setup == {"midband": 100.0, "trigger_support": 101.0}

    invalidated_intent = strategy.generate_intent(
        "NQ",
        [
            [0.0, 0.0, 101.0, 0.0, 101.4, 1.0, 100.0, 101.0],
            [0.0, 0.0, 99.8, 0.0, 100.9, 1.0, 100.0, 101.0],
        ],
    )

    assert invalidated_intent is None
    assert strategy.pending_setup is None
    assert strategy.position == "FLAT"


def test_support_bounce_setup_emits_buy_after_valid_reclaim() -> None:
    hypothesis = _valid_hypothesis()
    code = generate_strategy_file(hypothesis)
    strategy_cls = _generated_strategy_class(code, str(hypothesis["strategy_id"]))
    strategy = strategy_cls()

    strategy.generate_intent(
        "NQ",
        [
            [0.0, 0.0, 101.5, 0.0, 102.0, 1.0, 100.0, 101.0],
            [0.0, 0.0, 101.0, 0.0, 101.4, 1.0, 100.0, 101.0],
        ],
    )

    intent = strategy.generate_intent(
        "NQ",
        [
            [0.0, 0.0, 101.0, 0.0, 101.4, 1.0, 100.0, 101.0],
            [0.0, 0.0, 101.1, 0.0, 101.8, 1.0, 100.0, 101.0],
        ],
    )

    assert intent is not None
    assert intent.side == "BUY"
    assert intent.symbol == "NQ"
    assert strategy.pending_setup is None
    assert strategy.position == "OPEN"
