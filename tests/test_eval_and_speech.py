import tomllib
from pathlib import Path

import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.eval import load_prompts, run_eval
from bruhos.speech import SpeechConfig

ROOT = Path(__file__).resolve().parents[1]


def test_prompt_set_is_20_english_prompts():
    prompts = load_prompts()
    assert len(prompts) == 20
    assert all(p["text"].isascii() for p in prompts)


def test_rules_baseline_on_sim():
    r = run_eval(RulesPlanner)
    assert len(r.results) == 20
    assert r.completion_rate == 1.0, [x for x in r.results if not x.passed]


def test_recovery_reported_separately():
    r = run_eval(RulesPlanner, fall_prob=0.05, seed=1)
    s = r.summary()
    assert s["falls"] > 0 and s["recovery_rate"] is not None
    assert 0 <= s["completion_rate"] <= 1


def test_eval_cli_fails_when_a_prompt_fails(monkeypatch, capsys):
    from types import SimpleNamespace

    import bruhos.eval as eval_mod
    from bruhos.cli import main

    failing = SimpleNamespace(
        results=[SimpleNamespace(text="wave", passed=False, end_reason="no plan",
                                 plan=[], falls=0, failed_checks=["success"])],
        summary=lambda: {"completion_rate": 0.0})
    monkeypatch.setattr(eval_mod, "run_eval", lambda *a, **k: failing)
    assert main(["eval"]) == 1
    passing = SimpleNamespace(
        results=[SimpleNamespace(text="wave", passed=True, end_reason="completed",
                                 plan=["wave"], falls=0, failed_checks=[])],
        summary=lambda: {"completion_rate": 1.0})
    monkeypatch.setattr(eval_mod, "run_eval", lambda *a, **k: passing)
    assert main(["eval"]) == 0

def test_english_is_default():
    assert SpeechConfig().language == "en"


def test_chinese_asr_default_is_refused():
    with pytest.raises(ValueError):
        SpeechConfig(language="zh")


@pytest.mark.parametrize("cfg", sorted((ROOT / "configs").glob("*.toml")))
def test_shipped_configs_are_english(cfg):
    with open(cfg, "rb") as f:
        speech = tomllib.load(f)["speech"]
    SpeechConfig(**speech)
    assert speech["language"] == "en"
