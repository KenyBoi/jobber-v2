"""
Pytest Configuration File

Sets up Python path and test fixtures for the AlgoTrendy test suite.
Handles the ai-ml directory naming issue by creating module aliases.
"""

import sys
import os
from pathlib import Path
import importlib.util

# Get the root directory (algotrendy-v6)
root_dir = Path(__file__).parent.parent

# Add root and ai-ml/agent_builder to path so relative imports work
sys.path.insert(0, str(root_dir))
sys.path.insert(0, str(root_dir / "ai-ml" / "agent_builder"))
