#!/usr/bin/env python3
"""
Leakage Guard — CI test for MEM v5 training safety.

Ensures no forbidden (lookahead) features can sneak into training data.
Run as: python tests/test_leakage_guard.py
Or via pytest: pytest tests/test_leakage_guard.py -v

Tests:
  1. Forbidden feature names never appear in training feature lists
  2. v5 model feature importance contains no forbidden features
  3. Training AUC stays below the leakage canary threshold (0.85)
  4. No future-looking columns in the enrichment module
"""

import json
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Forbidden features — any of these in a training pipeline = DATA LEAKAGE
# ---------------------------------------------------------------------------

FORBIDDEN_FEATURES = frozenset({
    # P&L / outcome
    "pnl", "pnl_net", "pnl_norm", "profit", "loss", "return",
    "is_winner", "is_win", "win", "outcome", "label",
    # Exit-time information
    "exit_price", "exit_reason", "exit_timestamp_utc", "exit_fill_price",
    "exit_order_id", "exit_slippage",
    # Post-entry price tracking
    "max_price_seen", "min_price_seen", "current_price",
    "max_favorable_excursion", "max_adverse_excursion",
    "mfe", "mae",
    # Duration (requires exit time)
    "hold_duration_secs", "hold_duration", "duration",
    # Protection outcomes
    "protection_status", "protection_placed_utc",
    "stop_order_id", "target_order_id",
    # Exit group outcomes
    "exit_group_id", "exit_group_type", "exit_retry_count",
    "exit_last_retry_utc",
})

# Extra patterns that indicate leakage even with prefixes/suffixes
FORBIDDEN_SUBSTRINGS = [
    "pnl", "profit", "loss_ratio", "win_rate", "sharpe",
    "exit_fill", "exit_order",
]


def test_v5_model_no_forbidden_features():
    """v5 model feature importance must not contain forbidden features."""
    metrics_path = Path(__file__).parent.parent / "ledgers" / "confidence" / "v5" / "v5_training_metrics.json"
    if not metrics_path.exists():
        # Also check VPS-relative path
        metrics_path = Path("/opt/algotrendy/ledgers/confidence/v5/v5_training_metrics.json")

    if not metrics_path.exists():
        print("SKIP: v5_training_metrics.json not found")
        return

    metrics = json.loads(metrics_path.read_text())
    feature_importance = metrics.get("feature_importance", {})
    feature_names = set(feature_importance.keys())

    violations = feature_names & FORBIDDEN_FEATURES
    assert not violations, (
        f"LEAKAGE DETECTED: v5 model uses forbidden features: {violations}"
    )

    # Check substrings
    substr_violations = []
    for feat in feature_names:
        feat_lower = feat.lower()
        for substr in FORBIDDEN_SUBSTRINGS:
            if substr in feat_lower:
                substr_violations.append(f"{feat} (contains '{substr}')")

    assert not substr_violations, (
        f"LEAKAGE DETECTED: v5 model features contain forbidden substrings: {substr_violations}"
    )
    print(f"  PASS: {len(feature_names)} features checked, no leakage")


def test_v5_auc_below_canary_threshold():
    """v5 CV AUC must be below 0.85 (canary for leakage)."""
    metrics_path = Path(__file__).parent.parent / "ledgers" / "confidence" / "v5" / "v5_training_metrics.json"
    if not metrics_path.exists():
        metrics_path = Path("/opt/algotrendy/ledgers/confidence/v5/v5_training_metrics.json")

    if not metrics_path.exists():
        print("SKIP: v5_training_metrics.json not found")
        return

    metrics = json.loads(metrics_path.read_text())
    cv_metrics = metrics.get("cv_metrics", {})
    auc = cv_metrics.get("auc_mean")

    assert auc is not None, "No CV AUC found in metrics"
    assert auc < 0.85, (
        f"LEAKAGE CANARY: CV AUC = {auc:.4f} >= 0.85 threshold. "
        f"This is suspiciously high and likely indicates data leakage."
    )
    print(f"  PASS: CV AUC = {auc:.4f} (below 0.85 canary)")


def test_enrichment_module_no_forbidden_imports():
    """entry_enrichment.py must not import or reference forbidden features."""
    enrichment_path = Path(__file__).parent.parent / "entry_enrichment.py"
    if not enrichment_path.exists():
        enrichment_path = Path("/opt/algotrendy/entry_enrichment.py")

    if not enrichment_path.exists():
        print("SKIP: entry_enrichment.py not found")
        return

    source = enrichment_path.read_text().lower()

    # Check that enrichment module doesn't reference exit-time data
    forbidden_in_enrichment = [
        "exit_price", "exit_reason", "exit_timestamp",
        "pnl", "hold_duration", "max_price_seen",
        "max_favorable_excursion", "max_adverse_excursion",
    ]

    violations = [f for f in forbidden_in_enrichment if f in source]
    assert not violations, (
        f"LEAKAGE DETECTED: entry_enrichment.py references forbidden terms: {violations}"
    )
    print(f"  PASS: entry_enrichment.py clean of forbidden references")


def test_trainer_forbidden_feature_list():
    """train_v5_catboost.py must have FORBIDDEN_FEATURES constant."""
    trainer_path = Path(__file__).parent.parent / "train_v5_catboost.py"
    if not trainer_path.exists():
        trainer_path = Path("/opt/algotrendy/train_v5_catboost.py")

    if not trainer_path.exists():
        print("SKIP: train_v5_catboost.py not found")
        return

    source = trainer_path.read_text()

    assert "FORBIDDEN_FEATURES" in source, (
        "train_v5_catboost.py must define FORBIDDEN_FEATURES set"
    )
    assert "pnl" in source.lower(), (
        "train_v5_catboost.py FORBIDDEN_FEATURES must include 'pnl'"
    )
    print("  PASS: train_v5_catboost.py has FORBIDDEN_FEATURES guard")


def test_no_v4_leaky_model_in_production():
    """v4 leaky model artifacts must NOT exist in the production path."""
    production_path = Path("/opt/algotrendy/ledgers/confidence")
    if not production_path.exists():
        production_path = Path(__file__).parent.parent / "ledgers" / "confidence"

    if not production_path.exists():
        print("SKIP: confidence directory not found")
        return

    leaky_files = [
        "train_v4_gradient_boosting.py",
        "enhanced_model.pt",
        "hierarchical_pipeline.py",
    ]

    found_leaky = [f for f in leaky_files if (production_path / f).exists()]
    assert not found_leaky, (
        f"LEAKY V4 ARTIFACTS in production path: {found_leaky}. "
        f"These must be quarantined!"
    )
    print(f"  PASS: No v4 leaky artifacts in production path")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def main():
    tests = [
        test_v5_model_no_forbidden_features,
        test_v5_auc_below_canary_threshold,
        test_enrichment_module_no_forbidden_imports,
        test_trainer_forbidden_feature_list,
        test_no_v4_leaky_model_in_production,
    ]

    passed = 0
    failed = 0

    for test in tests:
        name = test.__name__
        try:
            test()
            passed += 1
            print(f"  OK: {name}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL: {name}")
            print(f"    {e}")
        except Exception as e:
            failed += 1
            print(f"  ERROR: {name}")
            print(f"    {e}")

    print(f"\n{'='*60}")
    print(f"Leakage Guard: {passed} passed, {failed} failed")
    print(f"{'='*60}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
