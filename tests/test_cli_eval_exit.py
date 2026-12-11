import argparse
from types import SimpleNamespace

from bruhos import cli


def _result(passed):
    return SimpleNamespace(
        text="Wave hello.", passed=passed, end_reason="done", plan=["wave"],
        falls=0, recovered=0, failed_checks=[] if passed else ["success"],
    )


def _run_eval_with(monkeypatch, results):
    report = SimpleNamespace(results=results, summary=lambda: {"prompts": len(results)})
    monkeypatch.setattr("bruhos.eval.run_eval", lambda make_brain, **kw: report)
    args = argparse.Namespace(config=None, brain=None, fall_prob=0.0, seed=0)
    return cli.cmd_eval(args)


def test_eval_exits_zero_when_every_prompt_passes(monkeypatch):
    assert _run_eval_with(monkeypatch, [_result(True), _result(True)]) == 0


def test_eval_exits_nonzero_when_a_prompt_fails(monkeypatch):
    assert _run_eval_with(monkeypatch, [_result(True), _result(False)]) == 1
