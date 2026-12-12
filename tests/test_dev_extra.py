"""The documented dev install must run the whole suite, bridge tests included."""

import tomllib
from pathlib import Path


def test_dev_extra_installs_websockets_for_bridge_tests():
    # tests/test_eliza_bridge.py importorskips without websockets, and both
    # CONTRIBUTING (`pip install -e ".[dev]" && pytest`) and CI install only
    # the dev extra -- so the dev extra has to carry websockets, or the 9
    # bridge tests silently never run.
    pyproject = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text())
    extras = pyproject["project"]["optional-dependencies"]
    assert any(dep.startswith("websockets") for dep in extras["dev"])
