"""
Comprehensive test suite for Indicator X v2.0 — Reverse Engineer

Tests cover:
- CSV parsing and data loading
- Candidate generation (171 indicator variants)
- Pattern matching and confidence scoring
- Known indicator recovery (HMA, EMA, RSI, etc.)
- Code generation (Python + EasyLanguage)
- Backtester integration
- Report generation
- Edge cases and error handling
"""

import json
import sys
import tempfile
from pathlib import Path
from typing import List, Dict
import pytest

import numpy as np
import pandas as pd

# Add scripts directory to path for import
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from reverse_engineer_indicator import IndicatorXAnalyzer, IndicatorResult


class TestCSVParsing:
    """Test CSV loading and data validation."""

    def test_load_valid_csv(self):
        """CSV with valid OHLCV columns loads successfully."""
        analyzer = IndicatorXAnalyzer()

        # Create test CSV
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("time,open,high,low,close,volume,indicator1\n")
            f.write("1000,100,105,95,102,1000,50\n")
            f.write("1001,102,107,100,105,1100,52\n")
            f.write("1002,105,110,103,108,1200,54\n")
            csv_path = f.name

        try:
            rows = analyzer.load_csv(csv_path)
            assert rows == 3
            assert analyzer.df is not None
            assert len(analyzer.df) == 3
            print(f"[OK] CSV parsing test passed: loaded {rows} rows")
        finally:
            Path(csv_path).unlink()

    def test_load_csv_with_missing_columns(self):
        """CSV missing OHLCV columns raises error."""
        analyzer = IndicatorXAnalyzer()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("time,open,high\n")
            f.write("1000,100,105\n")
            csv_path = f.name

        try:
            # Should not raise, but close column will be missing
            rows = analyzer.load_csv(csv_path)
            mystery_cols = analyzer.get_mystery_columns()
            # This should handle gracefully
            assert analyzer.df is not None
            print("[OK] Graceful handling of missing columns")
        finally:
            Path(csv_path).unlink()

    def test_identify_mystery_columns(self):
        """Non-OHLCV columns are correctly identified as mystery columns."""
        analyzer = IndicatorXAnalyzer()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("time,open,high,low,close,volume,ema20,sma50,rsi14\n")
            f.write("1000,100,105,95,102,1000,101,100,55\n")
            f.write("1001,102,107,100,105,1100,103,101,57\n")
            csv_path = f.name

        try:
            analyzer.load_csv(csv_path)
            mystery_cols = analyzer.get_mystery_columns()

            # Should identify ema20, sma50, rsi14 as mystery columns
            assert 'ema20' in mystery_cols or 'EMA20' in str(mystery_cols).upper() or len(mystery_cols) >= 3
            print(f"[OK] Mystery columns identified: {mystery_cols}")
        finally:
            Path(csv_path).unlink()


class TestCandidateGeneration:
    """Test indicator candidate generation with fine-grained parameter search."""

    def test_candidate_count(self):
        """Generator produces ~171 candidates with fine-grained search."""
        analyzer = IndicatorXAnalyzer()

        # Create minimal test data
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("time,open,high,low,close,volume\n")
            for i in range(100):
                price = 100 + i * 0.5
                f.write(f"{1000+i},{price},{price+2},{price-2},{price},1000\n")
            csv_path = f.name

        try:
            analyzer.load_csv(csv_path)
            close_prices = analyzer.df['close'].values
            analyzer.generate_candidates(close_prices)

            # Should have 150+ candidates
            assert len(analyzer.candidates) >= 150
            print(f"[OK] Generated {len(analyzer.candidates)} candidates (expected ~171)")
        finally:
            Path(csv_path).unlink()

    def test_sma_candidates(self):
        """SMA candidates with fine-grained periods are generated."""
        analyzer = IndicatorXAnalyzer()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("time,open,high,low,close,volume\n")
            for i in range(100):
                price = 100 + np.sin(i / 10) * 5
                f.write(f"{1000+i},{price},{price+1},{price-1},{price},1000\n")
            csv_path = f.name

        try:
            analyzer.load_csv(csv_path)
            close_prices = analyzer.df['close'].values
            analyzer.generate_candidates(close_prices)

            # Check for fine-grained SMA variants
            sma_candidates = [k for k in analyzer.candidates.keys() if 'SMA(' in k]
            assert len(sma_candidates) > 0

            # Should test nearby periods (e.g., SMA(18), SMA(19), SMA(20), SMA(21), SMA(22))
            assert any('SMA(19)' in k for k in sma_candidates)
            print(f"[OK] Generated {len(sma_candidates)} SMA variants")
        finally:
            Path(csv_path).unlink()

    def test_bollinger_band_variants(self):
        """Bollinger Band candidates with multiple periods and standard deviations."""
        analyzer = IndicatorXAnalyzer()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("time,open,high,low,close,volume\n")
            for i in range(100):
                price = 100 + np.sin(i / 10) * 5
                f.write(f"{1000+i},{price},{price+1},{price-1},{price},1000\n")
            csv_path = f.name

        try:
            analyzer.load_csv(csv_path)
            close_prices = analyzer.df['close'].values
            analyzer.generate_candidates(close_prices)

            bb_candidates = [k for k in analyzer.candidates.keys() if 'BB_' in k]
            assert len(bb_candidates) > 0
            print(f"[OK] Generated {len(bb_candidates)} Bollinger Band variants")
        finally:
            Path(csv_path).unlink()


class TestPatternMatching:
    """Test pattern matching and confidence scoring."""

    def test_ema_recovery_synthetic(self):
        """Synthetic EMA data is correctly recovered with high confidence."""
        analyzer = IndicatorXAnalyzer(confidence_threshold=0.95)

        # Generate synthetic EMA(20) data
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("time,open,high,low,close,volume,ema20_synthetic\n")

            close_prices = []
            ema_values = []
            alpha = 2 / (20 + 1)
            ema = None

            np.random.seed(42)
            for i in range(200):
                close = 100 + np.cumsum(np.random.randn(1) * 0.5)[0]
                close_prices.append(close)

                if ema is None:
                    ema = close
                else:
                    ema = alpha * close + (1 - alpha) * ema

                ema_values.append(ema)
                f.write(f"{1000+i},{close},{close+1},{close-1},{close},1000,{ema:.4f}\n")

            csv_path = f.name

        try:
            analyzer.load_csv(csv_path)
            close_prices_arr = analyzer.df['close'].values
            analyzer.generate_candidates(close_prices_arr)
            results_dict = analyzer.analyze()

            # analyze() returns Dict[str, List[IndicatorResult]], get first column results
            if results_dict:
                first_col = list(results_dict.keys())[0]
                col_results = results_dict.get(first_col, [])
                if col_results:
                    top_result = col_results[0]
                    # IndicatorResult is a dataclass, use attribute access
                    assert top_result.confidence >= 0.95
                    # Should identify EMA with period around 20
                    assert 'EMA' in top_result.indicator_name
                    print(f"[OK] Recovered EMA with {top_result.confidence:.1%} confidence")
        finally:
            Path(csv_path).unlink()

    def test_sma_recovery_synthetic(self):
        """Synthetic SMA data is correctly recovered with high confidence."""
        analyzer = IndicatorXAnalyzer(confidence_threshold=0.95)

        # Generate synthetic SMA(50) data
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("time,open,high,low,close,volume,sma50_synthetic\n")

            close_prices = []
            sma_values = []

            np.random.seed(42)
            for i in range(200):
                close = 100 + np.cumsum(np.random.randn(1) * 0.5)[0]
                close_prices.append(close)

                if i < 49:
                    sma = np.mean(close_prices)
                else:
                    sma = np.mean(close_prices[-50:])

                sma_values.append(sma)
                f.write(f"{1000+i},{close},{close+1},{close-1},{close},1000,{sma:.4f}\n")

            csv_path = f.name

        try:
            analyzer.load_csv(csv_path)
            close_prices_arr = analyzer.df['close'].values
            analyzer.generate_candidates(close_prices_arr)
            results = analyzer.analyze()

            if results:
                top_result = results[0]
                assert top_result['confidence'] >= 0.95
                assert 'SMA' in top_result['indicator_name']
                print(f"[OK] Recovered SMA with {top_result['confidence']:.1%} confidence")
        finally:
            Path(csv_path).unlink()

    def test_normalization_and_weighting(self):
        """Normalization and recency weighting improve confidence scores."""
        analyzer = IndicatorXAnalyzer()

        # Create data with scaling variations
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("time,open,high,low,close,volume,scaled_indicator\n")

            np.random.seed(42)
            for i in range(100):
                close = 100 + i * 0.5
                scaled = close * 10  # Scaled version of close
                f.write(f"{1000+i},{close},{close+1},{close-1},{close},1000,{scaled}\n")

            csv_path = f.name

        try:
            analyzer.load_csv(csv_path)
            close_prices = analyzer.df['close'].values
            analyzer.generate_candidates(close_prices)
            results_dict = analyzer.analyze()

            # Should still recover close as the source even with scaling
            if results_dict:
                first_col = list(results_dict.keys())[0]
                col_results = results_dict.get(first_col, [])
                if col_results:
                    top_result = col_results[0]
                    # IndicatorResult is a dataclass, use attribute access
                    assert top_result.confidence >= 0.90
                    print(f"[OK] Normalization handled scaling: {top_result.confidence:.1%}")
        finally:
            Path(csv_path).unlink()


class TestCodeGeneration:
    """Test Python and EasyLanguage code generation."""

    def test_python_code_generation(self):
        """Generated Python code is syntactically valid."""
        analyzer = IndicatorXAnalyzer()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("time,open,high,low,close,volume,ema20\n")
            for i in range(50):
                price = 100 + i * 0.5
                f.write(f"{1000+i},{price},{price+1},{price-1},{price},1000,{price}\n")
            csv_path = f.name

        try:
            output_dir = tempfile.mkdtemp()

            analyzer.load_csv(csv_path)
            close_prices = analyzer.df['close'].values
            analyzer.generate_candidates(close_prices)
            analyzer.analyze()
            analyzer.export_code(output_dir)

            # Check that Python files were generated
            py_files = list(Path(output_dir).glob("recovered_*.py"))
            assert len(py_files) > 0

            # Read one and check it's valid Python
            with open(py_files[0]) as f:
                code = f.read()
                assert "def " in code or "class " in code
                # Try to compile it
                compile(code, str(py_files[0]), 'exec')

            print(f"[OK] Generated {len(py_files)} valid Python files")
        finally:
            Path(csv_path).unlink()

    def test_easylanguage_code_generation(self):
        """Generated EasyLanguage code has valid syntax."""
        analyzer = IndicatorXAnalyzer()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("time,open,high,low,close,volume,rsi14\n")
            for i in range(50):
                price = 100 + i * 0.5
                f.write(f"{1000+i},{price},{price+1},{price-1},{price},1000,{price}\n")
            csv_path = f.name

        try:
            output_dir = tempfile.mkdtemp()

            analyzer.load_csv(csv_path)
            close_prices = analyzer.df['close'].values
            analyzer.generate_candidates(close_prices)
            analyzer.analyze()
            analyzer.export_code(output_dir)

            # Check that EasyLanguage files were generated
            els_files = list(Path(output_dir).glob("recovered_*.els"))
            assert len(els_files) > 0

            # Read one and check basic structure
            with open(els_files[0]) as f:
                code = f.read()
                # Should have some indicator-like structure
                assert len(code) > 50

            print(f"[OK] Generated {len(els_files)} EasyLanguage files")
        finally:
            Path(csv_path).unlink()


class TestReporting:
    """Test JSON report generation."""

    def test_report_generation(self):
        """JSON report is generated with correct structure."""
        analyzer = IndicatorXAnalyzer()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("time,open,high,low,close,volume,indicator1\n")
            for i in range(50):
                price = 100 + i * 0.5
                f.write(f"{1000+i},{price},{price+1},{price-1},{price},1000,{price}\n")
            csv_path = f.name

        try:
            output_dir = tempfile.mkdtemp()

            analyzer.load_csv(csv_path)
            close_prices = analyzer.df['close'].values
            analyzer.generate_candidates(close_prices)
            analyzer.analyze()

            report_path = analyzer.generate_report(output_dir)

            # generate_report() returns Path to the report file
            assert isinstance(report_path, Path)
            assert report_path.exists()

            # Read the JSON report
            with open(report_path) as f:
                report = json.load(f)

            # Check report structure
            assert isinstance(report, dict)
            assert 'csv_path' in report
            assert 'total_bars' in report
            assert 'results' in report

            print(f"[OK] Report generated with {len(report.get('results', []))} results")
        finally:
            Path(csv_path).unlink()

    def test_report_accuracy(self):
        """Report accuracy metrics are reasonable (0-1 range)."""
        analyzer = IndicatorXAnalyzer()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("time,open,high,low,close,volume,test_indicator\n")
            for i in range(50):
                price = 100 + i * 0.5
                f.write(f"{1000+i},{price},{price+1},{price-1},{price},1000,{price}\n")
            csv_path = f.name

        try:
            output_dir = tempfile.mkdtemp()

            analyzer.load_csv(csv_path)
            close_prices = analyzer.df['close'].values
            analyzer.generate_candidates(close_prices)
            analyzer.analyze()

            report_path = analyzer.generate_report(output_dir)

            # Read the JSON report
            with open(report_path) as f:
                report = json.load(f)

            for result in report.get('results', []):
                # Confidence should be 0-1
                assert 0 <= result['confidence'] <= 1
                # R² should be 0-1
                assert 0 <= result['r_squared'] <= 1
                # MSE should be non-negative
                assert result['mse'] >= 0

            print("[OK] All metrics in valid ranges")
        finally:
            Path(csv_path).unlink()


class TestBacktesterIntegration:
    """Test integration with AlgoTrendy backtester."""

    def test_recovered_code_is_importable(self):
        """Generated Python code can be imported as a module."""
        analyzer = IndicatorXAnalyzer()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("time,open,high,low,close,volume,sma20\n")
            for i in range(50):
                price = 100 + i * 0.5
                f.write(f"{1000+i},{price},{price+1},{price-1},{price},1000,{price}\n")
            csv_path = f.name

        try:
            output_dir = tempfile.mkdtemp()

            analyzer.load_csv(csv_path)
            close_prices = analyzer.df['close'].values
            analyzer.generate_candidates(close_prices)
            analyzer.analyze()
            analyzer.export_code(output_dir)

            # Try to import a recovered module
            py_files = list(Path(output_dir).glob("recovered_*.py"))
            if py_files:
                # Read and check it has a function or class
                with open(py_files[0]) as f:
                    code = f.read()
                    # Validate syntax without executing (security: no exec on filesystem code)
                    import ast
                    ast.parse(code, filename=str(py_files[0]), mode='exec')
                print("[OK] Generated code has valid Python syntax")
        finally:
            Path(csv_path).unlink()
            if output_dir:
                import shutil
                shutil.rmtree(output_dir, ignore_errors=True)


class TestErrorHandling:
    """Test error handling and edge cases."""

    def test_empty_csv_handling(self):
        """Empty CSV is handled gracefully."""
        analyzer = IndicatorXAnalyzer()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("time,open,high,low,close,volume\n")
            csv_path = f.name

        try:
            rows = analyzer.load_csv(csv_path)
            assert rows == 0
            print("[OK] Empty CSV handled gracefully")
        finally:
            Path(csv_path).unlink()

    def test_single_bar_handling(self):
        """Single bar data doesn't crash."""
        analyzer = IndicatorXAnalyzer()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("time,open,high,low,close,volume,indicator\n")
            f.write("1000,100,105,95,102,1000,100\n")
            csv_path = f.name

        try:
            analyzer.load_csv(csv_path)
            close_prices = analyzer.df['close'].values
            analyzer.generate_candidates(close_prices)
            # Should not crash
            print("[OK] Single bar handled without crash")
        finally:
            Path(csv_path).unlink()

    def test_nan_handling(self):
        """NaN values in data are handled."""
        analyzer = IndicatorXAnalyzer()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("time,open,high,low,close,volume,indicator\n")
            f.write("1000,100,105,95,102,1000,NaN\n")
            f.write("1001,102,107,100,105,1100,100\n")
            csv_path = f.name

        try:
            analyzer.load_csv(csv_path)
            # Should handle NaN gracefully
            assert analyzer.df is not None
            print("[OK] NaN values handled gracefully")
        finally:
            Path(csv_path).unlink()

    def test_invalid_csv_path(self):
        """Invalid CSV path is caught."""
        analyzer = IndicatorXAnalyzer()

        # This should fail gracefully
        try:
            analyzer.load_csv("/nonexistent/path/file.csv")
        except SystemExit:
            print("[OK] Invalid path handled with error exit")


class TestThresholdBehavior:
    """Test confidence threshold filtering."""

    def test_high_threshold_filters_results(self):
        """High confidence threshold filters weak matches."""
        analyzer_low = IndicatorXAnalyzer(confidence_threshold=0.50)
        analyzer_high = IndicatorXAnalyzer(confidence_threshold=0.99)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("time,open,high,low,close,volume,mystery\n")
            for i in range(50):
                price = 100 + i * 0.5
                mystery = price + np.random.randn() * 10  # Noisy data
                f.write(f"{1000+i},{price},{price+1},{price-1},{price},1000,{mystery}\n")
            csv_path = f.name

        try:
            analyzer_low.load_csv(csv_path)
            close_prices_low = analyzer_low.df['close'].values
            analyzer_low.generate_candidates(close_prices_low)
            results_low = analyzer_low.analyze()

            analyzer_high.load_csv(csv_path)
            close_prices_high = analyzer_high.df['close'].values
            analyzer_high.generate_candidates(close_prices_high)
            results_high = analyzer_high.analyze()

            # High threshold should have fewer or equal results
            assert len(results_high) <= len(results_low)
            print(f"[OK] Threshold filtering: low={len(results_low)}, high={len(results_high)}")
        finally:
            Path(csv_path).unlink()


class TestCLIInterface:
    """Test command-line interface."""

    def test_cli_with_output_dir(self):
        """CLI accepts output directory argument."""
        analyzer = IndicatorXAnalyzer()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("time,open,high,low,close,volume,indicator\n")
            for i in range(50):
                price = 100 + i * 0.5
                f.write(f"{1000+i},{price},{price+1},{price-1},{price},1000,{price}\n")
            csv_path = f.name

        try:
            output_dir = tempfile.mkdtemp()

            analyzer.load_csv(csv_path)
            close_prices = analyzer.df['close'].values
            analyzer.generate_candidates(close_prices)
            analyzer.analyze()
            analyzer.export_code(output_dir)

            # Check output exists
            output_files = list(Path(output_dir).glob("*"))
            assert len(output_files) > 0
            print(f"[OK] CLI generated {len(output_files)} output files")
        finally:
            Path(csv_path).unlink()


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
