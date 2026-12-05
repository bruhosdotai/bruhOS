"""An unknown --brain must fail like an unknown --body: a clean argparse
usage error (exit 2), not an uncaught ValueError traceback (exit 1).

Regression: `bruhos run ... --brain nosuchbrain` and the `eval` equivalent
both dumped a full traceback from `make_planner`, while `--body` already
rejects bad values with `invalid choice`. The valid brain names are the
six `make_planner` accepts.
"""

import subprocess
import sys

import pytest

VALID_BRAINS = ("rules", "openai", "qwen_vl", "lfm3_omni", "groot_s2", "lerobot_policy")


def _cli(*argv):
    return subprocess.run(
        [sys.executable, "-m", "bruhos.cli", *argv],
        capture_output=True, text=True, timeout=60,
    )


@pytest.mark.parametrize("subcommand", ["run", "eval"])
def test_unknown_brain_is_usage_error_not_traceback(subcommand):
    argv = [subcommand, "--brain", "nosuchbrain"]
    if subcommand == "run":
        argv.insert(1, "Wave hello.")
    proc = _cli(*argv)
    assert proc.returncode == 2
    assert "invalid choice" in proc.stderr
    assert "Traceback" not in proc.stderr


@pytest.mark.parametrize("brain", VALID_BRAINS)
def test_known_brains_still_listed(brain):
    # --help lists every brain make_planner accepts; a full run would need a model.
    proc = _cli("run", "--help")
    assert proc.returncode == 0
    assert brain in proc.stdout
