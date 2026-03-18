from __future__ import annotations

import importlib


def test_live_scorer_imports_through_legacy_shared_package() -> None:
    module = importlib.import_module("ledgers.confidence.live_scorer")

    assert module.LiveMEMScorer.__name__ == "LiveMEMScorer"


def test_shared_scoring_config_module_is_importable() -> None:
    module = importlib.import_module("shared.scoring_config")

    assert callable(module.get_scoring_config)


def test_legacy_scripts_template_matching_imports_resolve() -> None:
    module = importlib.import_module("scripts.template_matching.a2a_integration")

    assert callable(module.on_task_complete_safe)


def test_a2a_sprint_activities_imports_with_ai_ml_compat() -> None:
    module = importlib.import_module("workflows.a2a_sprint_activities")

    assert hasattr(module, "_COMPRESSION_AVAILABLE")


def test_legacy_risk_stop_sanity_imports_resolve() -> None:
    module = importlib.import_module("risk.stop_sanity")

    assert callable(module.get_tick_size)


def test_legacy_orchestrator_package_imports_resolve() -> None:
    module = importlib.import_module("orchestrator")

    assert module.OrchestrationState.IDLE.name == "IDLE"


def test_legacy_translator_package_imports_resolve() -> None:
    module = importlib.import_module("translator")

    assert module.TranslatorCapability.GET_POSITIONS.name == "GET_POSITIONS"


def test_instrument_catalog_loads_from_repo_root_config() -> None:
    module = importlib.import_module("shared.instrument_catalog")

    module.reload_catalog()

    assert module.get_tick_size("MES") == 0.25
