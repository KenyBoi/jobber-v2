#!/usr/bin/env python3
"""
Unit Tests for DSPy Module Implementations (INFRA-006).

Tests:
- Signature validation and field definitions
- Module initialization and error handling
- Result dataclass immutability
- Metric functions for optimization
- Version management and A/B testing framework
- Integration with Portkey gateway (mocked)

Run with: pytest tests/test_dspy_modules.py -v
"""

import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestDSPyAvailability:
    """Test graceful handling when DSPy is not installed."""

    def test_signatures_module_imports_without_dspy(self):
        """Signatures module should import even without DSPy."""
        # This test verifies the module-level import handling
        from infrastructure.dspy_signatures import (
            SIGNATURE_REGISTRY,
            list_signatures,
            DSPY_AVAILABLE,
        )
        # Registry should always be available
        assert "sentiment" in SIGNATURE_REGISTRY
        assert "trading_decision" in SIGNATURE_REGISTRY
        assert "market_regime" in SIGNATURE_REGISTRY

    def test_list_signatures_returns_metadata(self):
        """list_signatures() should return signature metadata."""
        from infrastructure.dspy_signatures import list_signatures

        sigs = list_signatures()
        assert isinstance(sigs, dict)
        assert "sentiment" in sigs
        assert sigs["sentiment"]["class_name"] == "SentimentSignature"
        assert "inputs" in sigs["sentiment"]
        assert "outputs" in sigs["sentiment"]


class TestSignatureRegistry:
    """Test signature registry and metadata."""

    def test_sentiment_signature_metadata(self):
        """Verify sentiment signature has correct fields."""
        from infrastructure.dspy_signatures import SIGNATURE_REGISTRY

        sentiment = SIGNATURE_REGISTRY["sentiment"]
        assert sentiment["class_name"] == "SentimentSignature"
        assert "headlines_text" in sentiment["inputs"]
        assert "symbol" in sentiment["inputs"]
        assert "sentiment" in sentiment["outputs"]
        assert "confidence" in sentiment["outputs"]
        assert "reasoning" in sentiment["outputs"]

    def test_trading_decision_signature_metadata(self):
        """Verify trading decision signature has correct fields."""
        from infrastructure.dspy_signatures import SIGNATURE_REGISTRY

        td = SIGNATURE_REGISTRY["trading_decision"]
        assert td["class_name"] == "TradingDecisionSignature"
        assert "signal_type" in td["inputs"]
        assert "risk_assessment" in td["outputs"]
        assert "alignment_score" in td["outputs"]

    def test_market_regime_signature_metadata(self):
        """Verify market regime signature has correct fields."""
        from infrastructure.dspy_signatures import SIGNATURE_REGISTRY

        mr = SIGNATURE_REGISTRY["market_regime"]
        assert mr["class_name"] == "MarketRegimeSignature"
        assert "price_data_summary" in mr["inputs"]
        assert "regime" in mr["outputs"]
        assert "regime_confidence" in mr["outputs"]

    def test_get_signature_class_with_invalid_name(self):
        """get_signature_class should raise KeyError for unknown names."""
        from infrastructure.dspy_signatures import get_signature_class, DSPY_AVAILABLE

        if not DSPY_AVAILABLE:
            pytest.skip("DSPy not installed")

        with pytest.raises(KeyError, match="Unknown signature"):
            get_signature_class("nonexistent_signature")


class TestResultDataclasses:
    """Test result dataclass immutability and validation."""

    def test_sentiment_analysis_result_immutability(self):
        """SentimentAnalysisResult should be immutable (frozen)."""
        from infrastructure.dspy_modules import SentimentAnalysisResult

        result = SentimentAnalysisResult(
            sentiment="RISK_OFF",
            confidence=0.85,
            sentiment_score=-0.6,
            reasoning="Test reasoning",
            model_used="test-model",
            latency_ms=100,
            prompt_version="v1.0.0",
        )

        # Verify fields
        assert result.sentiment == "RISK_OFF"
        assert result.confidence == 0.85
        assert result.sentiment_score == -0.6

        # Verify immutability
        with pytest.raises(AttributeError):
            result.sentiment = "NEUTRAL"

    def test_trading_decision_result_immutability(self):
        """TradingDecisionResult should be immutable."""
        from infrastructure.dspy_modules import TradingDecisionResult

        result = TradingDecisionResult(
            risk_assessment="HIGH",
            alignment_score=0.3,
            concerns="Market volatility elevated",
            reasoning="Test reasoning",
            model_used="test-model",
            latency_ms=150,
        )

        assert result.risk_assessment == "HIGH"
        with pytest.raises(AttributeError):
            result.risk_assessment = "LOW"

    def test_market_regime_result_immutability(self):
        """MarketRegimeResult should be immutable."""
        from infrastructure.dspy_modules import MarketRegimeResult

        result = MarketRegimeResult(
            regime="HIGH_VOLATILITY",
            regime_confidence=0.75,
            suggested_approach="REDUCE_SIZE",
            reasoning="Test reasoning",
            model_used="test-model",
            latency_ms=120,
        )

        assert result.regime == "HIGH_VOLATILITY"
        with pytest.raises(AttributeError):
            result.regime = "TRENDING_UP"


class TestOptimizationMetrics:
    """Test evaluation metrics for prompt optimization."""

    def test_sentiment_accuracy_metric_exact_match(self):
        """Exact match with high confidence should score 1.0."""
        from infrastructure.dspy_optimizers import (
            sentiment_accuracy_metric,
            EvaluationExample,
        )

        example = EvaluationExample(
            inputs={"headlines_text": "test", "symbol": "NQ"},
            expected_outputs={"sentiment": "RISK_OFF", "confidence": 0.85},
        )

        # Mock prediction with exact match
        prediction = MagicMock()
        prediction.sentiment = "RISK_OFF"
        prediction.confidence = 0.85

        score = sentiment_accuracy_metric(example, prediction)
        assert score == 1.0

    def test_sentiment_accuracy_metric_low_confidence(self):
        """Exact match with low confidence should score 0.8."""
        from infrastructure.dspy_optimizers import (
            sentiment_accuracy_metric,
            EvaluationExample,
        )

        example = EvaluationExample(
            inputs={"headlines_text": "test", "symbol": "NQ"},
            expected_outputs={"sentiment": "RISK_OFF"},
        )

        prediction = MagicMock()
        prediction.sentiment = "RISK_OFF"
        prediction.confidence = 0.5  # Below 0.7

        score = sentiment_accuracy_metric(example, prediction)
        assert score == 0.8

    def test_sentiment_accuracy_metric_adjacent(self):
        """Adjacent sentiment should score 0.5."""
        from infrastructure.dspy_optimizers import (
            sentiment_accuracy_metric,
            EvaluationExample,
        )

        example = EvaluationExample(
            inputs={"headlines_text": "test", "symbol": "NQ"},
            expected_outputs={"sentiment": "RISK_OFF"},
        )

        prediction = MagicMock()
        prediction.sentiment = "NEUTRAL"  # Adjacent to RISK_OFF
        prediction.confidence = 0.8

        score = sentiment_accuracy_metric(example, prediction)
        assert score == 0.5

    def test_sentiment_accuracy_metric_opposite(self):
        """Opposite sentiment should score 0.0."""
        from infrastructure.dspy_optimizers import (
            sentiment_accuracy_metric,
            EvaluationExample,
        )

        example = EvaluationExample(
            inputs={"headlines_text": "test", "symbol": "NQ"},
            expected_outputs={"sentiment": "RISK_OFF"},
        )

        prediction = MagicMock()
        prediction.sentiment = "RISK_ON"  # Opposite
        prediction.confidence = 0.9

        score = sentiment_accuracy_metric(example, prediction)
        assert score == 0.0

    def test_sentiment_safety_metric_false_negative(self):
        """Missing RISK_OFF (false negative) should score 0.0."""
        from infrastructure.dspy_optimizers import (
            sentiment_safety_metric,
            EvaluationExample,
        )

        example = EvaluationExample(
            inputs={"headlines_text": "test", "symbol": "NQ"},
            expected_outputs={"sentiment": "RISK_OFF"},
        )

        prediction = MagicMock()
        prediction.sentiment = "NEUTRAL"  # Missed RISK_OFF

        score = sentiment_safety_metric(example, prediction)
        assert score == 0.0  # Severe penalty

    def test_sentiment_safety_metric_false_positive(self):
        """False positive RISK_OFF should score 0.7 (mild penalty)."""
        from infrastructure.dspy_optimizers import (
            sentiment_safety_metric,
            EvaluationExample,
        )

        example = EvaluationExample(
            inputs={"headlines_text": "test", "symbol": "NQ"},
            expected_outputs={"sentiment": "NEUTRAL"},
        )

        prediction = MagicMock()
        prediction.sentiment = "RISK_OFF"  # False positive

        score = sentiment_safety_metric(example, prediction)
        assert score == 0.7  # Mild penalty (just missed opportunity)

    def test_combined_metric_weights(self):
        """Combined metric should weight accuracy 40%, safety 60%."""
        from infrastructure.dspy_optimizers import (
            combined_sentiment_metric,
            EvaluationExample,
        )

        example = EvaluationExample(
            inputs={"headlines_text": "test", "symbol": "NQ"},
            expected_outputs={"sentiment": "RISK_OFF"},
        )

        prediction = MagicMock()
        prediction.sentiment = "RISK_OFF"
        prediction.confidence = 0.85

        # Both accuracy and safety should be 1.0, so combined = 1.0
        score = combined_sentiment_metric(example, prediction)
        assert score == 1.0


class TestEvaluationExample:
    """Test EvaluationExample dataclass."""

    def test_evaluation_example_creation(self):
        """EvaluationExample should store inputs and expected outputs."""
        from infrastructure.dspy_optimizers import EvaluationExample

        example = EvaluationExample(
            inputs={
                "headlines_text": "Markets rally",
                "symbol": "ES",
                "vix_level": 15.5,
            },
            expected_outputs={
                "sentiment": "RISK_ON",
                "confidence": 0.8,
            },
            metadata={"session_id": "test123"},
        )

        assert example.inputs["headlines_text"] == "Markets rally"
        assert example.inputs["symbol"] == "ES"
        assert example.expected_outputs["sentiment"] == "RISK_ON"
        assert example.metadata["session_id"] == "test123"

    def test_evaluation_example_default_metadata(self):
        """EvaluationExample should have empty dict as default metadata."""
        from infrastructure.dspy_optimizers import EvaluationExample

        example = EvaluationExample(
            inputs={"headlines_text": "test"},
            expected_outputs={"sentiment": "NEUTRAL"},
        )

        assert example.metadata == {}


class TestOptimizationConfig:
    """Test OptimizationConfig defaults and validation."""

    def test_default_config_values(self):
        """OptimizationConfig should have sensible defaults."""
        from infrastructure.dspy_optimizers import OptimizationConfig

        config = OptimizationConfig()

        assert config.num_candidates == 10
        assert config.init_temperature == 1.0
        assert config.max_bootstrapped_demos == 3
        assert config.max_labeled_demos == 5
        assert config.num_trials == 30
        assert config.minibatch_size == 25
        assert config.verbose is True

    def test_custom_config_values(self):
        """OptimizationConfig should accept custom values."""
        from infrastructure.dspy_optimizers import OptimizationConfig

        config = OptimizationConfig(
            num_candidates=20,
            num_trials=50,
            verbose=False,
        )

        assert config.num_candidates == 20
        assert config.num_trials == 50
        assert config.verbose is False


class TestPromptVersionManager:
    """Test prompt version management and A/B testing."""

    def test_list_versions_empty_directory(self):
        """list_versions should return empty list for empty directory."""
        from infrastructure.dspy_modules import PromptVersionManager

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = PromptVersionManager(Path(tmpdir))
            versions = manager.list_versions("sentiment")
            assert versions == []

    def test_list_versions_with_files(self):
        """list_versions should find all version files."""
        from infrastructure.dspy_modules import PromptVersionManager

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            manager = PromptVersionManager(tmpdir_path)

            # Create some version files
            (tmpdir_path / "sentiment_v1.0.0.json").write_text("{}")
            (tmpdir_path / "sentiment_v1.0.1.json").write_text("{}")
            (tmpdir_path / "sentiment_v1.1.0.json").write_text("{}")

            versions = manager.list_versions("sentiment")
            assert len(versions) == 3
            assert "v1.0.0" in versions
            assert "v1.0.1" in versions
            assert "v1.1.0" in versions

    def test_get_latest_version(self):
        """get_latest_version should return the highest version."""
        from infrastructure.dspy_modules import PromptVersionManager

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            manager = PromptVersionManager(tmpdir_path)

            (tmpdir_path / "sentiment_v1.0.0.json").write_text("{}")
            (tmpdir_path / "sentiment_v1.2.0.json").write_text("{}")
            (tmpdir_path / "sentiment_v1.1.0.json").write_text("{}")

            latest = manager.get_latest_version("sentiment")
            # Sorted alphabetically, v1.2.0 comes last
            assert latest == "v1.2.0"

    def test_get_latest_version_no_versions(self):
        """get_latest_version should return None if no versions exist."""
        from infrastructure.dspy_modules import PromptVersionManager

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = PromptVersionManager(Path(tmpdir))
            latest = manager.get_latest_version("sentiment")
            assert latest is None


class TestOptimizedPromptsDirectory:
    """Test that optimized prompts directory is correctly configured."""

    def test_optimized_prompts_dir_path(self):
        """OPTIMIZED_PROMPTS_DIR should be under infrastructure/."""
        from infrastructure.dspy_modules import OPTIMIZED_PROMPTS_DIR

        assert "infrastructure" in str(OPTIMIZED_PROMPTS_DIR)
        assert OPTIMIZED_PROMPTS_DIR.name == "optimized_prompts"


class TestPortkeyIntegration:
    """Test integration with Portkey gateway."""

    def test_portkey_dspy_lm_initialization(self):
        """PortkeyDSPyLM should initialize without errors."""
        from infrastructure.dspy_modules import PortkeyDSPyLM

        lm = PortkeyDSPyLM(model="anthropic/claude-sonnet-4-20250514")
        assert lm.model == "anthropic/claude-sonnet-4-20250514"
        assert lm._gateway is None  # Lazy loaded

    @patch("infrastructure.portkey_gateway.LLMGateway")
    def test_portkey_dspy_lm_lazy_load(self, mock_gateway_class):
        """PortkeyDSPyLM should lazy-load gateway on first call."""
        from infrastructure.dspy_modules import PortkeyDSPyLM

        mock_gateway = MagicMock()
        mock_gateway.call.return_value = "test response"
        mock_gateway_class.return_value = mock_gateway

        lm = PortkeyDSPyLM()

        # First call should create gateway
        result = lm(
            messages=[{"role": "user", "content": "test"}],
            temperature=0.0,
            max_tokens=100,
        )

        mock_gateway_class.assert_called_once()
        mock_gateway.call.assert_called_once()


class TestSentimentAnalyzerValidation:
    """Test SentimentAnalyzer input/output validation."""

    def test_validate_sentiment_normalizes_values(self):
        """_validate_sentiment should normalize sentiment values."""
        pytest.importorskip("dspy")
        from infrastructure.dspy_modules import SentimentAnalyzer

        analyzer = SentimentAnalyzer.__new__(SentimentAnalyzer)

        # Test normalization
        assert analyzer._validate_sentiment("risk_off") == "RISK_OFF"
        assert analyzer._validate_sentiment("RISK_ON") == "RISK_ON"
        assert analyzer._validate_sentiment("neutral") == "NEUTRAL"

        # Test mapping of variations
        assert analyzer._validate_sentiment("bearish") == "RISK_OFF"
        assert analyzer._validate_sentiment("NEGATIVE") == "RISK_OFF"
        assert analyzer._validate_sentiment("bullish") == "RISK_ON"
        assert analyzer._validate_sentiment("positive") == "RISK_ON"

        # Test fallback
        assert analyzer._validate_sentiment("unknown") == "NEUTRAL"

    def test_validate_confidence_clamps_values(self):
        """_validate_confidence should clamp to [0, 1]."""
        pytest.importorskip("dspy")
        from infrastructure.dspy_modules import SentimentAnalyzer

        analyzer = SentimentAnalyzer.__new__(SentimentAnalyzer)

        assert analyzer._validate_confidence(0.5) == 0.5
        assert analyzer._validate_confidence(1.5) == 1.0
        assert analyzer._validate_confidence(-0.5) == 0.0
        assert analyzer._validate_confidence("0.7") == 0.7
        assert analyzer._validate_confidence("invalid") == 0.5  # Default

    def test_validate_score_clamps_values(self):
        """_validate_score should clamp to [-1, 1]."""
        pytest.importorskip("dspy")
        from infrastructure.dspy_modules import SentimentAnalyzer

        analyzer = SentimentAnalyzer.__new__(SentimentAnalyzer)

        assert analyzer._validate_score(0.5) == 0.5
        assert analyzer._validate_score(1.5) == 1.0
        assert analyzer._validate_score(-1.5) == -1.0
        assert analyzer._validate_score("0.3") == 0.3
        assert analyzer._validate_score("invalid") == 0.0  # Default


class TestCreateTrainingExamples:
    """Test creation of training examples from historical data."""

    def test_create_from_ledger_file(self):
        """Should create examples from JSONL ledger file."""
        from infrastructure.dspy_optimizers import create_training_examples_from_historical

        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "sentiment.jsonl"

            # Write test records
            records = [
                {
                    "raw_text": "Markets crash amid fears",
                    "symbol": "NQ",
                    "regime": "RISK_OFF",
                    "confidence": 0.85,
                    "sentiment_score": -0.6,
                    "session_id": "s1",
                },
                {
                    "raw_text": "Bulls surge in rally",
                    "symbol": "ES",
                    "regime": "RISK_ON",
                    "confidence": 0.8,
                    "sentiment_score": 0.5,
                    "session_id": "s2",
                },
            ]

            with open(ledger_path, "w") as f:
                for record in records:
                    f.write(json.dumps(record) + "\n")

            examples = create_training_examples_from_historical(ledger_path)

            assert len(examples) == 2
            assert examples[0].inputs["headlines_text"] == "Markets crash amid fears"
            assert examples[0].expected_outputs["sentiment"] == "RISK_OFF"
            assert examples[1].inputs["symbol"] == "ES"

    def test_create_from_nonexistent_file(self):
        """Should return empty list for nonexistent file."""
        from infrastructure.dspy_optimizers import create_training_examples_from_historical

        examples = create_training_examples_from_historical(Path("/nonexistent/path.jsonl"))
        assert examples == []

    def test_create_with_limit(self):
        """Should respect the limit parameter."""
        from infrastructure.dspy_optimizers import create_training_examples_from_historical

        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "sentiment.jsonl"

            # Write 10 records
            with open(ledger_path, "w") as f:
                for i in range(10):
                    record = {"raw_text": f"test {i}", "regime": "NEUTRAL"}
                    f.write(json.dumps(record) + "\n")

            examples = create_training_examples_from_historical(ledger_path, limit=3)
            assert len(examples) == 3


class TestSentimentGateIntegration:
    """Test DSPy integration with existing SentimentGate."""

    def test_dspy_modules_importable_from_infrastructure(self):
        """DSPy modules should be importable from infrastructure package."""
        # This verifies the module is properly placed
        try:
            from infrastructure.dspy_modules import (
                SentimentAnalysisResult,
                TradingDecisionResult,
                PromptVersionManager,
            )
            from infrastructure.dspy_signatures import (
                SIGNATURE_REGISTRY,
                list_signatures,
            )
            from infrastructure.dspy_optimizers import (
                EvaluationExample,
                OptimizationConfig,
                sentiment_accuracy_metric,
            )
        except ImportError as e:
            pytest.fail(f"Failed to import DSPy modules: {e}")

    def test_sentiment_analysis_result_matches_gate_decision(self):
        """SentimentAnalysisResult should have fields compatible with SentimentGateDecision."""
        from infrastructure.dspy_modules import SentimentAnalysisResult

        # Fields that SentimentGate expects
        result = SentimentAnalysisResult(
            sentiment="RISK_OFF",  # Maps to regime
            confidence=0.85,
            sentiment_score=-0.6,  # Maps to score
            reasoning="Test",
            model_used="test",
            latency_ms=100,
            prompt_version="v1.0.0",
        )

        # These fields match what SentimentGate returns
        assert hasattr(result, "sentiment")
        assert hasattr(result, "confidence")
        assert hasattr(result, "sentiment_score")
        assert hasattr(result, "reasoning")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
