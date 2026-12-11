import shutil
import subprocess
from pathlib import Path

import pytest

HARNESS = Path(__file__).with_name("dashboard_app_harness.mjs")


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_expanded_episode_survives_dashboard_refresh():
    result = subprocess.run(
        ["node", str(HARNESS)], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stdout + result.stderr
