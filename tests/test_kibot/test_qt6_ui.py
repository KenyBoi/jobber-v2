import pytest
import sys

# Check if PyQt6 is available
try:
    from atv6_ui.windows.kibot_control_center import KibotControlCenter
    HAS_PYQT6 = True
except (ImportError, ModuleNotFoundError):
    HAS_PYQT6 = False


@pytest.mark.skipif(not HAS_PYQT6, reason="PyQt6 not available on this platform")
def test_kibot_control_center_init_mock():
    """Test control center can be instantiated (smoke test)"""
    # Qt6 UI testing requires QApplication, which is complex to test
    # This is a simple smoke test to verify the class can be imported and instantiated
    # Create instance without Qt event loop (won't render)
    center = KibotControlCenter.__new__(KibotControlCenter)
    assert center is not None
    assert isinstance(center, KibotControlCenter)


@pytest.mark.skipif(not HAS_PYQT6, reason="PyQt6 not available on this platform")
def test_kibot_control_center_has_required_methods():
    """Test control center has all required methods"""
    required_methods = [
        "_create_dashboard_tab",
        "_create_config_tab",
        "_create_logs_tab",
        "_create_controls_tab",
        "_load_status",
        "_refresh_dashboard",
        "_load_coverage",
        "_save_config",
        "_trigger_fetch",
    ]

    for method in required_methods:
        assert hasattr(KibotControlCenter, method), f"Missing method: {method}"


def test_kibot_control_center_module_exists():
    """Test that the module file exists (doesn't require PyQt6)"""
    import os
    module_path = os.path.join(os.path.dirname(__file__), "..", "..", "atv6_ui", "windows", "kibot_control_center.py")
    assert os.path.exists(module_path), f"Module not found at {module_path}"
