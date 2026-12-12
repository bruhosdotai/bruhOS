"""`fall_prob` is a probability, so values outside [0, 1] are meaningless.

`SimBody(fall_prob=5)` was accepted silently and fell on every locomotion
step (`rng.random() < 5` is always True); `fall_prob=nan` silently never
fell. The same bad values reached the simulator through `bruhos run/eval
--fall-prob`. Both layers now reject them: `SimBody` raises `ValueError`
for library callers, and the CLI reports a usage error (exit 2).
"""
import math

import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.cli import main
from bruhos.eval import run_eval
from bruhos.sim.kinematic import SimBody


def test_sim_body_rejects_out_of_range_fall_prob():
    for bad in (-0.1, 1.5, 5.0, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="fall_prob must be between 0 and 1"):
            SimBody(fall_prob=bad)


def test_sim_body_accepts_probability_bounds():
    assert SimBody(fall_prob=0.0).fall_prob == 0.0
    assert SimBody(fall_prob=1.0).fall_prob == 1.0
    assert SimBody(fall_prob=0.05).fall_prob == 0.05


def test_run_eval_rejects_out_of_range_fall_prob():
    with pytest.raises(ValueError, match="fall_prob must be between 0 and 1"):
        run_eval(RulesPlanner, fall_prob=2.0, seed=1)


def test_cli_run_rejects_out_of_range_fall_prob(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for bad in ("1.5", "-0.1", "nan"):
        with pytest.raises(SystemExit) as exc:
            main(["run", "Wave hello.", "--fall-prob", bad])
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "fall_prob must be between 0 and 1" in err
        assert "Traceback" not in err


def test_cli_eval_rejects_out_of_range_fall_prob(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["eval", "--fall-prob", "5"])
    assert exc.value.code == 2
    assert "fall_prob must be between 0 and 1" in capsys.readouterr().err


def test_cli_run_accepts_fall_prob_one(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # fall_prob=1 falls on the first locomotion step; the run still
    # completes (fall recovery is part of the sim), it just cannot succeed
    # the same way — the point is the value is accepted, not rejected.
    assert main(["run", "Wave hello.", "--fall-prob", "1"]) in (0, 1)
