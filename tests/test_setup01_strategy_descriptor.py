import json
from pathlib import Path


def test_setup01_strategy_descriptor_present_and_stable():
    registry_path = Path(__file__).resolve().parents[1] / "strategy_registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))

    entry = next(
        (strategy for strategy in registry["strategies"] if strategy["strategy_id"] == "setup_01"),
        None,
    )

    assert entry is not None
    assert entry["class_name"] == "Setup01Strategy"
    assert entry["module_path"] == "strategies/setup_01.py"
    assert entry["status"] == "inactive"
    assert entry["trade_domain"] == "agnostic"
    assert entry["execution_broker"] == "agnostic"
    assert entry["descriptor_metadata"]["seed_name"] == "Setup-01"
    assert entry["descriptor_metadata"]["surface_kind"] == "named_seed_strategy"
    assert entry["descriptor_metadata"]["implementation_status"] == "descriptor_only"
