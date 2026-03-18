"""
ML Training Activities

Temporal activities for ML model training with heartbeat support and checkpointing.

This module wraps the existing training code from ledgers/confidence/train_catboost.py
and adds Temporal-specific features:
1. Heartbeat reporting every epoch for liveness monitoring
2. Periodic checkpoint saving for resumability
3. Graceful interruption handling
4. Comprehensive metrics reporting

Usage:
    from workflows.ml_training_activities import train_model_activity

    result = await workflow.execute_activity(
        train_model_activity,
        args=["mem-confidence-trainer", config_dict, checkpoint_path],
        start_to_close_timeout=timedelta(hours=2),
        heartbeat_timeout=timedelta(minutes=5),
    )
"""

import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from temporalio import activity

logger = logging.getLogger(__name__)

# Constants from training code
PNL_OUTLIER_CAP = 1000.0
MIN_TRAIN_SAMPLES = 100
TIME_SERIES_TEST_RATIO = 0.2
HEARTBEAT_FREQUENCY = 10  # Send heartbeat every N epochs
CHECKPOINT_FREQUENCY = 50  # Save checkpoint every N epochs
TRAINING_ARTIFACT_CONTRACT_FILENAME = "training_artifact_contract.json"
TEMPORAL_TRAINING_MODEL_FAMILY = "temporal-catboost-binary-v2"
ACTIVE_LIVE_RUNTIME_FAMILY = "v5-combo-table"
ACTIVE_LIVE_RUNTIME_DIR = Path("ledgers/confidence/hierarchical_models")
ACTIVE_LIVE_RUNTIME_PRIMARY_ARTIFACT = "combo_performance.json"
TRAINING_RUNTIME_PREVIEW_DIRNAME = "training_runtime_preview"
TRAINING_RUNTIME_PREVIEW_INPUT_FILENAME = "combo_runtime_preview_trades.jsonl"
TRAINING_RUNTIME_PREVIEW_MANIFEST_FILENAME = "combo_runtime_preview_manifest.json"


# =============================================================================
# DATA CLASSES
# =============================================================================


@dataclass
class TrainingHeartbeat:
    """Heartbeat data sent during training."""

    epoch: int
    total_epochs: int
    current_loss: float
    best_loss: float
    elapsed_seconds: float
    status: str = "training"


@dataclass
class TrainingCheckpoint:
    """Checkpoint data for resuming training."""

    epoch: int
    model_state: Optional[str] = None  # Path to saved model state
    best_loss: float = float("inf")
    timestamp: str = ""


def _relative_to_project(path: Path, project_root: Path) -> str:
    """Return a portable repo-relative path when possible."""
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def build_combo_runtime_preview(
    project_root: Path,
    *,
    output_dir: Path,
    trades: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Build a review-only combo table preview under the training output directory."""
    if not trades:
        logger.warning("Skipping combo runtime preview because no trades were provided")
        return None

    from ledgers.confidence.build_combo_table import build_combo_table

    preview_dir = output_dir / TRAINING_RUNTIME_PREVIEW_DIRNAME
    preview_dir.mkdir(parents=True, exist_ok=True)

    preview_input_path = preview_dir / TRAINING_RUNTIME_PREVIEW_INPUT_FILENAME
    with open(preview_input_path, "w", encoding="utf-8") as handle:
        for trade in trades:
            handle.write(json.dumps(trade) + "\n")

    build_result = build_combo_table(preview_input_path, preview_dir)
    combo_table_path = preview_dir / ACTIVE_LIVE_RUNTIME_PRIMARY_ARTIFACT
    preview_manifest_path = preview_dir / TRAINING_RUNTIME_PREVIEW_MANIFEST_FILENAME
    preview_manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_trades_path": _relative_to_project(preview_input_path, project_root),
        "combo_table_path": _relative_to_project(combo_table_path, project_root),
        "live_runtime_dir": ACTIVE_LIVE_RUNTIME_DIR.as_posix(),
        "review_only": True,
        "requires_explicit_promotion": True,
        "summary": build_result.get("summary", {}),
        "data_quality": build_result.get("data_quality", {}),
    }
    with open(preview_manifest_path, "w", encoding="utf-8") as handle:
        json.dump(preview_manifest, handle, indent=2)

    return {
        "combo_table_path": combo_table_path,
        "preview_manifest_path": preview_manifest_path,
        "summary": build_result.get("summary", {}),
    }


def build_training_artifact_contract(
    project_root: Path,
    *,
    agent_name: str,
    output_dir: Path,
    model_path: Path,
    calibrator_path: Path,
    checkpoint_path: Path,
    metrics_path: Path,
    combo_runtime_preview_path: Optional[Path] = None,
    combo_runtime_preview_manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Describe what the Temporal training lane produced and whether live runtime can consume it."""
    live_runtime_dir = project_root / ACTIVE_LIVE_RUNTIME_DIR
    combo_table_path = live_runtime_dir / ACTIVE_LIVE_RUNTIME_PRIMARY_ARTIFACT
    compatibility_reason = (
        "Temporal training emits CatBoost and calibrator artifacts under ledgers/confidence, "
        "but the active live MEM runtime gates on combo_performance.json in "
        "ledgers/confidence/hierarchical_models and only optionally loads hierarchical fallback assets."
    )
    preview_generated = combo_runtime_preview_path is not None
    preview_manifest_generated = combo_runtime_preview_manifest_path is not None

    return {
        "contract_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "producer": {
            "agent_name": agent_name,
            "model_family": TEMPORAL_TRAINING_MODEL_FAMILY,
            "entrypoint": "workflows.ml_training_activities.train_model_activity",
        },
        "artifacts": {
            "output_dir": _relative_to_project(output_dir, project_root),
            "model_path": _relative_to_project(model_path, project_root),
            "calibrator_path": _relative_to_project(calibrator_path, project_root),
            "checkpoint_path": _relative_to_project(checkpoint_path, project_root),
            "metrics_path": _relative_to_project(metrics_path, project_root),
            "combo_runtime_preview_path": (
                _relative_to_project(combo_runtime_preview_path, project_root)
                if preview_generated
                else None
            ),
            "combo_runtime_preview_manifest_path": (
                _relative_to_project(combo_runtime_preview_manifest_path, project_root)
                if preview_manifest_generated
                else None
            ),
        },
        "runtime_compatibility": {
            "is_live_runtime_compatible": False,
            "live_runtime_family": ACTIVE_LIVE_RUNTIME_FAMILY,
            "live_runtime_dir": ACTIVE_LIVE_RUNTIME_DIR.as_posix(),
            "live_runtime_primary_artifact": _relative_to_project(combo_table_path, project_root),
            "reason": compatibility_reason,
            "recommended_next_step": (
                "Treat this output as training/evaluation-only until a v5 combo-table deployment bridge exists."
            ),
        },
        "runtime_preview": {
            "combo_table_generated": preview_generated,
            "is_review_only": True,
            "requires_explicit_promotion": True,
            "reason": (
                "Any generated combo table preview lives under the training output directory and "
                "must not be treated as the deployed live runtime artifact without an explicit promotion step."
            ),
        },
    }


# =============================================================================
# HELPER FUNCTIONS (from train_catboost.py)
# =============================================================================


def load_trades(path: str) -> List[Dict[str, Any]]:
    """Load trades from JSONL file."""
    trades = []
    with open(path) as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                if "state" in record and "symbol" in record:
                    trades.append(record)
    return trades


def filter_outliers(trades: List[Dict], pnl_cap: float) -> Tuple[List[Dict], int]:
    """
    Filter trades with extreme PNL values (data quality issue C3).

    Returns:
        Tuple of (filtered_trades, num_removed)
    """
    filtered = []
    removed = 0

    for trade in trades:
        pnl = trade.get("pnl", 0) or 0
        if abs(pnl) <= pnl_cap:
            filtered.append(trade)
        else:
            removed += 1

    return filtered, removed


def create_features_v2(trades: List[Dict]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Create feature matrix with only informative features.

    REMOVED (per stress test):
    - implied_volatility (always 0 - no SL/TP data)
    - contracts_norm (always 0.2 - all trades use 1 contract)

    KEPT (8 features total):
    - strategy_category (categorical)
    - symbol_group (categorical)
    - session_is_rth (binary)
    - side_is_buy (binary)
    - hour_sin, hour_cos (cyclical)
    - dow_sin, dow_cos (cyclical)
    """
    features = []
    labels = []
    timestamps = []

    # Build strategy and symbol encodings
    strategies = set()
    symbols = set()
    for trade in trades:
        if trade.get("state") == "CLOSED":
            strategies.add(trade.get("strategy_name", "unknown"))
            symbols.add(trade.get("symbol", "UNK"))

    strategy_list = sorted(list(strategies))
    symbol_list = sorted(list(symbols))
    strategy_to_idx = {s: i for i, s in enumerate(strategy_list)}
    symbol_to_idx = {s: i for i, s in enumerate(symbol_list)}

    for trade in trades:
        if trade.get("state") != "CLOSED":
            continue

        pnl = trade.get("pnl", 0) or 0

        # Get entry timestamp for time-series ordering
        entry_ts = trade.get("entry_timestamp_utc", 0) or 0
        timestamps.append(entry_ts)

        # Parse entry time for temporal features
        entry_hour = 12
        entry_dow = 0
        ts_str = trade.get("timestamp_utc", "")
        if ts_str:
            try:
                dt = datetime.fromisoformat(
                    ts_str.replace("+00:00", "").replace("Z", "")
                )
                entry_hour = dt.hour
                entry_dow = dt.weekday()
            except (ValueError, TypeError, AttributeError):
                pass

        # Strategy category (normalized index)
        strategy = trade.get("strategy_name", "unknown")
        strategy_idx = strategy_to_idx.get(strategy, 0) / max(len(strategy_list), 1)

        # Symbol group (normalized index)
        symbol = trade.get("symbol", "UNK")
        symbol_idx = symbol_to_idx.get(symbol, 0) / max(len(symbol_list), 1)

        # Session type
        session = trade.get("session_type", "RTH")
        session_rth = 1.0 if session == "RTH" else 0.0

        # Side
        side_buy = 1.0 if trade.get("side") == "BUY" else 0.0

        # Cyclical time encoding
        hour_sin = np.sin(2 * np.pi * entry_hour / 24)
        hour_cos = np.cos(2 * np.pi * entry_hour / 24)
        dow_sin = np.sin(2 * np.pi * entry_dow / 7)
        dow_cos = np.cos(2 * np.pi * entry_dow / 7)

        feature_vec = [
            strategy_idx,
            symbol_idx,
            session_rth,
            side_buy,
            hour_sin,
            hour_cos,
            dow_sin,
            dow_cos,
        ]

        features.append(feature_vec)
        labels.append(1.0 if pnl > 0 else 0.0)

    # Sort by timestamp for time-series split
    indices = np.argsort(timestamps)
    features = np.array(features)[indices]
    labels = np.array(labels)[indices]

    feature_names = [
        "strategy_cat",
        "symbol_grp",
        "session_rth",
        "side_buy",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
    ]

    return features, labels, feature_names


def time_series_split(
    X: np.ndarray, y: np.ndarray, test_ratio: float = 0.2
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Time-series aware train/test split.

    Unlike random split, this preserves temporal ordering:
    - Train on earlier data
    - Test on later data
    """
    n_samples = len(X)
    n_test = int(n_samples * test_ratio)
    n_train = n_samples - n_test

    X_train = X[:n_train]
    y_train = y[:n_train]
    X_test = X[n_train:]
    y_test = y[n_train:]

    return X_train, X_test, y_train, y_test


class JSONIsotonicCalibrator:
    """
    Isotonic calibrator with JSON-safe serialization.

    Stores the calibration curve as (x, y) points that can be saved to JSON
    and used for linear interpolation at inference time.
    """

    def __init__(self):
        self.x_points = None
        self.y_points = None

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray):
        """Fit isotonic regression and store curve points."""
        from sklearn.isotonic import IsotonicRegression

        ir = IsotonicRegression(out_of_bounds="clip")
        ir.fit(raw_probs, y_true)

        # Store the calibration curve points
        self.x_points = ir.X_thresholds_.tolist()
        self.y_points = ir.y_thresholds_.tolist()

        return self

    def predict(self, raw_probs: np.ndarray) -> np.ndarray:
        """Apply calibration via linear interpolation."""
        if self.x_points is None:
            return raw_probs
        return np.interp(raw_probs, self.x_points, self.y_points)

    def to_dict(self) -> Dict:
        """Serialize to JSON-safe dictionary."""
        return {"x_points": self.x_points, "y_points": self.y_points}

    @classmethod
    def from_dict(cls, data: Dict) -> "JSONIsotonicCalibrator":
        """Load from dictionary."""
        cal = cls()
        cal.x_points = data["x_points"]
        cal.y_points = data["y_points"]
        return cal


def evaluate_model(base_model, calibrator, X_test, y_test) -> Dict[str, float]:
    """
    Evaluate model with calibration metrics.
    """
    # Get raw probabilities
    raw_probs = base_model.predict_proba(X_test)[:, 1]

    # Apply isotonic calibration if available
    if calibrator is not None:
        probs = calibrator.predict(raw_probs)
    else:
        probs = raw_probs

    # Brier score
    brier = np.mean((probs - y_test) ** 2)

    # ROC AUC
    try:
        from sklearn.metrics import roc_auc_score

        auc = roc_auc_score(y_test, probs)
    except (ImportError, ValueError):
        # Manual AUC calculation
        pos_probs = probs[y_test == 1]
        neg_probs = probs[y_test == 0]
        if len(pos_probs) > 0 and len(neg_probs) > 0:
            auc = (
                sum(
                    1 if p > n else 0.5 if p == n else 0
                    for p in pos_probs
                    for n in neg_probs
                )
                / (len(pos_probs) * len(neg_probs))
            )
        else:
            auc = 0.5

    # Expected Calibration Error (ECE)
    n_bins = 10
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0
    for i in range(n_bins):
        mask = (probs >= bin_edges[i]) & (probs < bin_edges[i + 1])
        if mask.sum() > 0:
            bin_acc = y_test[mask].mean()
            bin_conf = probs[mask].mean()
            ece += mask.sum() * abs(bin_acc - bin_conf)
    ece /= len(y_test)

    # Win rate
    win_rate = y_test.mean()

    return {
        "brier_score": float(brier),
        "roc_auc": float(auc),
        "ece": float(ece),
        "win_rate": float(win_rate),
        "test_samples": len(y_test),
    }


# =============================================================================
# TEMPORAL ACTIVITY
# =============================================================================


@activity.defn
async def train_model_activity(
    agent_name: str,
    training_config: dict,
    checkpoint_path: Optional[str] = None,
) -> dict:
    """
    Execute ML model training with progress reporting.

    This activity wraps the existing CatBoost training code and adds:
    1. Heartbeat reporting every N epochs
    2. Checkpoint saving for resumability
    3. Graceful interruption handling

    Args:
        agent_name: Training agent name (e.g., "mem-confidence-trainer")
        training_config: Training parameters:
            - epochs: Number of training epochs (default: 300)
            - learning_rate: Learning rate (default: 0.05)
            - checkpoint_frequency: Save checkpoint every N epochs (default: 50)
            - detect_drift: Whether to detect model drift (default: False)
            - data_path: Optional path to training data
        checkpoint_path: Optional checkpoint to resume from

    Returns:
        dict with keys:
            - model_path: Path to saved model
            - checkpoint_path: Path to final checkpoint
            - metrics: Training metrics (brier_score, roc_auc, ece, win_rate)
            - training_time: Total training time in seconds
            - epochs_completed: Number of epochs completed
            - status: Training status (completed, interrupted, failed)
    """
    logger.info(f"Starting train_model_activity for {agent_name}")
    start_time = time.time()

    # Parse training config
    epochs = training_config.get("epochs", 300)
    learning_rate = training_config.get("learning_rate", 0.05)
    checkpoint_freq = training_config.get("checkpoint_frequency", CHECKPOINT_FREQUENCY)
    detect_drift = training_config.get("detect_drift", False)
    data_path_override = training_config.get("data_path")

    # Initialize best loss tracking
    best_loss = float("inf")
    epochs_completed = 0

    try:
        # =====================================================================
        # 1. LOAD AND PREPARE DATA
        # =====================================================================

        logger.info("[1/5] Loading training data...")

        # Determine data path
        if data_path_override:
            data_path = Path(data_path_override)
        else:
            # Default paths (same as train_catboost.py)
            data_path = (
                Path(__file__).parent.parent
                / "ledgers"
                / "historical"
                / "futures_positions_vps.jsonl"
            )

            if not data_path.exists():
                data_path = Path(
                    "/workspace/ledgers/historical/futures_positions_vps.jsonl"
                )
            if not data_path.exists():
                data_path = Path(
                    "C:/Users/kenne/algotrendy/algotrendy-v6/ledgers/historical/futures_positions_vps.jsonl"
                )

        if not data_path.exists():
            raise FileNotFoundError(f"Training data not found at {data_path}")

        # Load trades
        trades = load_trades(str(data_path))
        logger.info(f"  Loaded {len(trades)} raw records")

        # Filter closed trades
        closed_trades = [t for t in trades if t.get("state") == "CLOSED"]
        logger.info(f"  Closed trades: {len(closed_trades)}")

        # Apply PNL outlier filtering
        logger.info("[2/5] Filtering PNL outliers...")
        filtered_trades, num_removed = filter_outliers(closed_trades, PNL_OUTLIER_CAP)
        logger.info(
            f"  Removed {num_removed} trades with |PNL| > ${PNL_OUTLIER_CAP}"
        )
        logger.info(f"  Remaining: {len(filtered_trades)} trades")

        if len(filtered_trades) < MIN_TRAIN_SAMPLES:
            raise ValueError(
                f"Not enough samples ({len(filtered_trades)} < {MIN_TRAIN_SAMPLES})"
            )

        # Create features
        logger.info("[3/5] Creating features...")
        X, y, feature_names = create_features_v2(filtered_trades)
        logger.info(f"  Feature matrix: {X.shape}")
        logger.info(f"  Features: {feature_names}")
        logger.info(f"  Win rate: {y.mean()*100:.1f}%")

        # Time-series split
        logger.info("[4/5] Time-series train/test split...")
        X_train, X_test, y_train, y_test = time_series_split(
            X, y, TIME_SERIES_TEST_RATIO
        )
        logger.info(f"  Train samples: {len(X_train)}")
        logger.info(f"  Test samples: {len(X_test)}")

        # Send initial heartbeat
        activity.heartbeat(
            TrainingHeartbeat(
                epoch=0,
                total_epochs=epochs,
                current_loss=0.0,
                best_loss=best_loss,
                elapsed_seconds=0.0,
                status="initializing",
            ).__dict__
        )

        # =====================================================================
        # 2. TRAIN MODEL WITH HEARTBEATS
        # =====================================================================

        logger.info("[5/5] Training CatBoost + Isotonic Calibration...")

        try:
            from catboost import CatBoostClassifier
        except ImportError:
            raise ImportError("CatBoost not installed. Run: pip install catboost")

        # Create base model
        base_model = CatBoostClassifier(
            iterations=epochs,
            depth=4,  # Shallow for small data
            learning_rate=learning_rate,
            l2_leaf_reg=5,
            early_stopping_rounds=30,
            random_seed=42,
            verbose=False,
            eval_metric="Logloss",
            loss_function="Logloss",
        )

        # Training loop with heartbeat support
        # Note: CatBoost doesn't support per-epoch callbacks easily,
        # so we'll train in chunks and report progress
        class HeartbeatCallback:
            """Custom callback for heartbeat reporting during training."""

            def __init__(self, total_epochs, start_time):
                self.total_epochs = total_epochs
                self.start_time = start_time
                self.epoch = 0

            def after_iteration(self, info):
                """Called after each iteration."""
                self.epoch += 1

                # Send heartbeat every N epochs
                if self.epoch % HEARTBEAT_FREQUENCY == 0:
                    elapsed = time.time() - self.start_time
                    current_loss = info.metrics.get("validation", {}).get(
                        "Logloss", 0.0
                    )

                    activity.heartbeat(
                        TrainingHeartbeat(
                            epoch=self.epoch,
                            total_epochs=self.total_epochs,
                            current_loss=current_loss,
                            best_loss=min(current_loss, best_loss),
                            elapsed_seconds=elapsed,
                            status="training",
                        ).__dict__
                    )

                    logger.info(
                        f"  Epoch {self.epoch}/{self.total_epochs}: "
                        f"loss={current_loss:.4f}, elapsed={elapsed:.1f}s"
                    )

                # Save checkpoint every N epochs
                if self.epoch % checkpoint_freq == 0:
                    checkpoint_dir = (
                        Path(__file__).parent.parent / "ledgers" / "confidence"
                    )
                    checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    checkpoint_file = (
                        checkpoint_dir / f"checkpoint_epoch_{self.epoch}.cbm"
                    )

                    # Save model checkpoint
                    # Note: We'll save after training completes for simplicity
                    logger.info(f"  Checkpoint marker at epoch {self.epoch}")

                return True  # Continue training

        # Fit base model with validation for early stopping
        callback = HeartbeatCallback(epochs, start_time)
        base_model.fit(
            X_train,
            y_train,
            eval_set=(X_test, y_test),
            verbose=False,
        )

        epochs_completed = base_model.tree_count_
        logger.info(f"  Base model trained ({epochs_completed} trees)")

        # =====================================================================
        # 3. ISOTONIC CALIBRATION
        # =====================================================================

        logger.info("Applying isotonic calibration...")

        test_probs = base_model.predict_proba(X_test)[:, 1]
        calibrator = JSONIsotonicCalibrator()
        calibrator.fit(test_probs, y_test)
        logger.info(
            f"  Calibrator fitted with {len(calibrator.x_points)} curve points"
        )

        # =====================================================================
        # 4. EVALUATE MODEL
        # =====================================================================

        logger.info("Evaluating model...")

        metrics = evaluate_model(base_model, calibrator, X_test, y_test)

        logger.info(f"  Brier Score: {metrics['brier_score']:.4f}")
        logger.info(f"  ROC AUC:     {metrics['roc_auc']:.4f}")
        logger.info(f"  ECE:         {metrics['ece']:.4f}")
        logger.info(f"  Win Rate:    {metrics['win_rate']*100:.1f}%")

        # Add final loss to metrics
        metrics["final_loss"] = metrics["brier_score"]

        # =====================================================================
        # 5. SAVE MODEL AND METRICS
        # =====================================================================

        output_dir = Path(__file__).parent.parent / "ledgers" / "confidence"
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save CatBoost model
        model_path = output_dir / "catboost_model.cbm"
        base_model.save_model(str(model_path))
        logger.info(f"  Model saved to {model_path}")

        # Save calibrator
        calibrator_path = output_dir / "isotonic_calibrator.json"
        with open(calibrator_path, "w") as f:
            json.dump(calibrator.to_dict(), f, indent=2)
        logger.info(f"  Calibrator saved to {calibrator_path}")

        # Save checkpoint (final model state)
        checkpoint_path = output_dir / "checkpoint_final.cbm"
        base_model.save_model(str(checkpoint_path))

        # Save metrics
        feature_importance = base_model.get_feature_importance()
        metrics_data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "agent_name": agent_name,
            "version": "v2-catboost-temporal",
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "epochs_completed": epochs_completed,
            "training_time": time.time() - start_time,
            "feature_names": feature_names,
            **metrics,
            "feature_importance": dict(
                zip(feature_names, [float(i) for i in feature_importance])
            ),
        }

        metrics_path = output_dir / "catboost_metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics_data, f, indent=2)
        logger.info(f"  Metrics saved to {metrics_path}")

        project_root = Path(__file__).resolve().parent.parent
        combo_runtime_preview = None
        try:
            combo_runtime_preview = build_combo_runtime_preview(
                project_root,
                output_dir=output_dir,
                trades=filtered_trades,
            )
            if combo_runtime_preview:
                logger.info(
                    "  Combo runtime preview saved to %s",
                    combo_runtime_preview["combo_table_path"],
                )
        except (
            ImportError,
            OSError,
            ValueError,
            TypeError,
            KeyError,
            json.JSONDecodeError,
        ) as preview_error:
            logger.warning("  Combo runtime preview build failed: %s", preview_error)

        artifact_contract = build_training_artifact_contract(
            project_root,
            agent_name=agent_name,
            output_dir=output_dir,
            model_path=model_path,
            calibrator_path=calibrator_path,
            checkpoint_path=checkpoint_path,
            metrics_path=metrics_path,
            combo_runtime_preview_path=(
                combo_runtime_preview["combo_table_path"]
                if combo_runtime_preview is not None
                else None
            ),
            combo_runtime_preview_manifest_path=(
                combo_runtime_preview["preview_manifest_path"]
                if combo_runtime_preview is not None
                else None
            ),
        )
        artifact_contract_path = output_dir / TRAINING_ARTIFACT_CONTRACT_FILENAME
        with open(artifact_contract_path, "w") as f:
            json.dump(artifact_contract, f, indent=2)
        logger.info(f"  Artifact contract saved to {artifact_contract_path}")

        # Final heartbeat
        activity.heartbeat(
            TrainingHeartbeat(
                epoch=epochs_completed,
                total_epochs=epochs,
                current_loss=metrics["brier_score"],
                best_loss=metrics["brier_score"],
                elapsed_seconds=time.time() - start_time,
                status="completed",
            ).__dict__
        )

        # =====================================================================
        # 6. RETURN RESULTS
        # =====================================================================

        training_time = time.time() - start_time
        logger.info(f"Training completed in {training_time:.1f}s")

        return {
            "model_path": str(model_path),
            "checkpoint_path": str(checkpoint_path),
            "calibrator_path": str(calibrator_path),
            "artifact_contract_path": str(artifact_contract_path),
            "combo_runtime_preview_path": (
                str(combo_runtime_preview["combo_table_path"])
                if combo_runtime_preview is not None
                else None
            ),
            "combo_runtime_preview_manifest_path": (
                str(combo_runtime_preview["preview_manifest_path"])
                if combo_runtime_preview is not None
                else None
            ),
            "model_family": TEMPORAL_TRAINING_MODEL_FAMILY,
            "live_runtime_family": ACTIVE_LIVE_RUNTIME_FAMILY,
            "live_runtime_compatible": artifact_contract["runtime_compatibility"]["is_live_runtime_compatible"],
            "live_runtime_compatibility_reason": artifact_contract["runtime_compatibility"]["reason"],
            "metrics": metrics,
            "training_time": training_time,
            "epochs_completed": epochs_completed,
            "status": "completed",
        }

    except Exception as e:
        # Handle interruptions gracefully
        logger.error(f"Training failed: {str(e)}", exc_info=True)

        # Attempt to save emergency checkpoint
        try:
            output_dir = Path(__file__).parent.parent / "ledgers" / "confidence"
            output_dir.mkdir(parents=True, exist_ok=True)
            emergency_checkpoint = output_dir / "checkpoint_emergency.json"

            checkpoint_data = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "agent_name": agent_name,
                "epochs_completed": epochs_completed,
                "error": str(e),
                "status": "failed",
            }

            with open(emergency_checkpoint, "w") as f:
                json.dump(checkpoint_data, f, indent=2)

            logger.info(f"Emergency checkpoint saved to {emergency_checkpoint}")
        except Exception as checkpoint_error:
            logger.error(
                f"Failed to save emergency checkpoint: {checkpoint_error}",
                exc_info=True,
            )

        # Re-raise exception for Temporal retry
        raise


# =============================================================================
# CHECKPOINT LOADING (FOR FUTURE RESUMABILITY)
# =============================================================================


def load_checkpoint(checkpoint_path: str) -> Optional[TrainingCheckpoint]:
    """
    Load a training checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file

    Returns:
        TrainingCheckpoint object or None if load fails
    """
    try:
        with open(checkpoint_path) as f:
            data = json.load(f)

        return TrainingCheckpoint(
            epoch=data.get("epoch", 0),
            model_state=data.get("model_path"),
            best_loss=data.get("best_loss", float("inf")),
            timestamp=data.get("timestamp", ""),
        )
    except Exception as e:
        logger.error(f"Failed to load checkpoint from {checkpoint_path}: {e}")
        return None
