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


def test_unknown_expectation_fails_its_prompt_not_the_eval():
    # One prompt with a typo'd `expect` kind ("bogus:x") used to abort the
    # whole eval with ValueError, so the prompts before and after it never
    # ran and no report came back at all. An expectation the checker does
    # not understand can never hold, so that prompt fails -- and is listed
    # as unmet, so the typo stays visible -- while the rest of the eval
    # still runs and reports.
    prompts = [
        {"text": "Wave hello.", "expect": ["success"]},
        {"text": "Wave hello.", "expect": ["bogus:x"]},
        {"text": "Wave hello.", "expect": ["success"]},
    ]
    r = run_eval(RulesPlanner, prompts=prompts)
    assert [x.passed for x in r.results] == [True, False, True]
    assert r.results[1].failed_checks == ["bogus:x"]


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
