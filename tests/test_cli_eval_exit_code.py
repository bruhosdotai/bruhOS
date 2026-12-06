"""`bruhos eval` must exit non-zero when any prompt fails.

Regression test for the CLI returning 0 unconditionally: the `bruhos eval`
step in CI could never fail on an eval regression, unlike `bruhos run`
(exit 1 on failure) and `bruhos verify` (exit 2 on tamper).
"""

from types import SimpleNamespace

import bruhos.cli as cli
from bruhos.brain import make_planner
from bruhos.brain.base import Planner


class _NoPlanPlanner(Planner):
    name = "no-plan-stub"

    def plan(self, instruction, obs, catalog):
        return []


def _namespace():
    return SimpleNamespace(brain=None, config=None, fall_prob=0.0, seed=0)


def test_eval_exits_nonzero_when_prompts_fail(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_brain", lambda name, cfg: _NoPlanPlanner())
    assert cli.cmd_eval(_namespace()) == 1
    assert "FAIL" in capsys.readouterr().out


def test_eval_exits_zero_when_all_prompts_pass(monkeypatch):
    monkeypatch.setattr(cli, "_brain", lambda name, cfg: make_planner("rules"))
    assert cli.cmd_eval(_namespace()) == 0
