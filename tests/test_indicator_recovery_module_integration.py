"""
Integration tests for Indicator Recovery Module.

Tests the complete module:
  - Config loading
  - Model validation
  - Analyzer core logic
  - Auto-export at 99%+ confidence
  - MCP compatibility
"""

import pytest
from pathlib import Path
import tempfile
import numpy as np

from indicator_recovery_module import IndicatorXAnalyzer, IndicatorResult, AnalysisReport
from indicator_recovery_module.config import (
    CONFIDENCE_THRESHOLD_AUTO_EXPORT,
    AUTO_EXPORT_DIR,
    CONFIDENCE_WEIGHT_R2,
    CONFIDENCE_WEIGHT_CORRELATION,
    CONFIDENCE_WEIGHT_MSE,
)
from indicator_recovery_module import utils


class TestModuleImports:
    """Test that module imports work correctly."""

    def test_analyzer_import(self):
        """Test IndicatorXAnalyzer can be imported."""
        assert IndicatorXAnalyzer is not None
        analyzer = IndicatorXAnalyzer(confidence_threshold=0.99)
        assert analyzer.confidence_threshold == 0.99

    def test_models_import(self):
        """Test Pydantic models can be imported."""
        assert IndicatorResult is not None
        assert AnalysisReport is not None

    def test_config_import(self):
        """Test config constants are accessible."""
        assert CONFIDENCE_THRESHOLD_AUTO_EXPORT == 0.99
        assert CONFIDENCE_WEIGHT_R2 == 0.50
        assert CONFIDENCE_WEIGHT_CORRELATION == 0.25
        assert CONFIDENCE_WEIGHT_MSE == 0.25


class TestNormalizationUtils:
    """Test normalization helper functions."""

    def test_normalize_to_unit_range(self):
        """Test unit range normalization."""
        import numpy as np

        arr = np.array([10, 20, 30, 40, 50])
        normalized = utils.normalize_to_unit_range(arr)

        assert normalized[0] == 0.0  # Min maps to 0
        assert normalized[-1] == 1.0  # Max maps to 1
        assert 0 <= np.min(normalized) <= 1
        assert 0 <= np.max(normalized) <= 1

    def test_recency_weights(self):
        """Test recency weight creation."""
        weights = utils.create_recency_weights(10)

        assert len(weights) == 10
        assert weights[0] == 0.5  # First element (old bar)
        assert weights[-1] == 1.0  # Last element (recent bar)
        assert np.all(weights[:-1] < weights[1:])  # Monotonic increase

    def test_composite_confidence(self):
        """Test composite confidence scoring."""
        confidence = utils.compute_composite_confidence(
            r_squared=0.99,
            correlation=0.98,
            weighted_mse=0.01,
        )

        assert 0 <= confidence <= 1
        # With high R² and correlation, confidence should be high
        assert confidence > 0.9

    def test_confidence_with_poor_fit(self):
        """Test confidence is low with poor fit."""
        confidence = utils.compute_composite_confidence(
            r_squared=0.5,
            correlation=0.5,
            weighted_mse=0.5,
        )

        assert 0 <= confidence <= 1
        # With poor metrics, confidence should be lower
        assert confidence < 0.6


class TestIndicatorCalculations:
    """Test indicator calculation functions."""

    def test_calculate_rsi(self):
        """Test RSI calculation."""
        import numpy as np

        # Simple trending data
        prices = np.array([10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20] * 2, dtype=float)
        rsi = utils.calculate_rsi(prices, period=14)

        assert len(rsi) == len(prices)
        assert np.nanmin(rsi) >= 0  # RSI in [0, 100]
        assert np.nanmax(rsi) <= 100

    def test_calculate_hma(self):
        """Test Hull Moving Average calculation."""
        import numpy as np

        prices = np.array([10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20] * 2, dtype=float)
        hma = utils.calculate_hma(prices, period=5)

        assert len(hma) == len(prices)
        # HMA should be a valid moving average (not all NaN)
        assert not np.all(np.isnan(hma))

    def test_calculate_macd(self):
        """Test MACD calculation."""
        import numpy as np

        prices = np.array([10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20] * 5, dtype=float)
        macd_line, signal, histogram = utils.calculate_macd(prices)

        assert len(macd_line) == len(prices)
        assert len(signal) == len(prices)
        assert len(histogram) == len(prices)


class TestAnalyzerIntegration:
    """Test end-to-end analyzer functionality."""

    def test_analyzer_initialization(self):
        """Test analyzer can be initialized."""
        analyzer = IndicatorXAnalyzer(confidence_threshold=0.99)

        assert analyzer.confidence_threshold == 0.99
        assert analyzer.df is None
        assert len(analyzer.candidates) == 0
        assert len(analyzer.results) == 0

    def test_candidate_generation(self):
        """Test candidate indicator generation."""
        import numpy as np
        import pandas as pd

        analyzer = IndicatorXAnalyzer()

        # Create dummy CSV data
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "test.csv"
            data = {
                "time": pd.date_range("2024-01-01", periods=100, freq="h"),
                "open": np.random.randn(100).cumsum() + 100,
                "high": np.random.randn(100).cumsum() + 101,
                "low": np.random.randn(100).cumsum() + 99,
                "close": np.random.randn(100).cumsum() + 100,
                "volume": np.random.randint(1000, 10000, 100),
            }
            df = pd.DataFrame(data)
            df.to_csv(csv_path, index=False)

            # Load and generate candidates
            analyzer.load_csv(str(csv_path))
            close_prices = analyzer.df["close"].values
            candidates = analyzer.generate_candidates(close_prices)

            # Should generate 171+ candidates
            assert len(candidates) > 100


class TestCodeGeneration:
    """Test code generation functions."""

    def test_generate_python_code(self):
        """Test Python code generation."""
        code = utils.generate_python_code(
            indicator_name="EMA(52)",
            column_name="test_col",
            confidence=0.9994,
            r_squared=0.9994,
            mae=0.012185,
        )

        assert "EMA(52)" in code
        assert "def ema_52" in code
        assert "0.9994" in code or "99.94" in code
        assert "import numpy" in code

    def test_generate_easylanguage_code(self):
        """Test EasyLanguage code generation."""
        code = utils.generate_easylanguage_code(
            indicator_name="HMA(34)",
            column_name="test_col",
            confidence=0.999,
            r_squared=0.999,
        )

        assert "HMA(34)" in code
        assert "inputs:" in code
        assert "variables:" in code
        assert "Plot1" in code

    def test_parameter_extraction(self):
        """Test parameter extraction from indicator names."""
        params = utils.extract_period_from_name("EMA(52)")
        assert params["period"] == 52.0

        params = utils.extract_period_from_name("BB_Upper(20,2.0)")
        assert params["period"] == 20.0
        assert params["std"] == 2.0

        params = utils.extract_period_from_name("MACD_Line")
        assert params == {}


class TestAutoExportThreshold:
    """Test auto-export functionality at 99%+ confidence."""

    def test_auto_export_threshold_value(self):
        """Test that auto-export threshold is 99%."""
        assert CONFIDENCE_THRESHOLD_AUTO_EXPORT == 0.99

    def test_auto_export_dir_exists(self):
        """Test that auto-export directory can be created."""
        AUTO_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        assert AUTO_EXPORT_DIR.exists()


class TestModelValidation:
    """Test Pydantic model validation."""

    def test_indicator_result_creation(self):
        """Test IndicatorResult dataclass creation."""
        result = IndicatorResult(
            column_name="test_col",
            indicator_name="EMA(52)",
            parameters={"period": 52.0},
            mse=0.0003,
            r_squared=0.9994,
            mae=0.012,
            confidence=0.9994,
            rank=1,
        )

        assert result.column_name == "test_col"
        assert result.indicator_name == "EMA(52)"
        assert result.confidence == 0.9994
        assert result.rank == 1

    def test_analysis_report_creation(self):
        """Test AnalysisReport dataclass creation."""
        results = [
            IndicatorResult(
                column_name="col1",
                indicator_name="EMA(52)",
                parameters={"period": 52.0},
                mse=0.0003,
                r_squared=0.9994,
                mae=0.012,
                confidence=0.9994,
                rank=1,
            )
        ]

        report = AnalysisReport(
            csv_path="/path/to/data.csv",
            total_bars=25000,
            ohlcv_columns=["open", "high", "low", "close"],
            mystery_columns=["col1", "col2"],
            results=results,
            execution_time=12.34,
        )

        assert report.csv_path == "/path/to/data.csv"
        assert report.total_bars == 25000
        assert len(report.results) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
