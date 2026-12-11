import tomllib
from pathlib import Path

import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.eval import load_prompts, run_eval
from bruhos.schemas import Observation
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


@pytest.mark.parametrize("text,plan", [
    ("Walk to the box instead of the red block.", ["walk_toward(target=box)"]),
    ("Look at the box instead of the red block.", ["look_at(target=box)"]),
    ("Instead of the red block, pick up the blue block.",
     ["walk_toward(target=blue_block)", "grab()"]),
    ("Wave instead of kicking the ball.", ["wave()"]),
    ("Instead of kicking the ball, wave.", ["wave()"]),
    ("Pick up the blue block instead of the red block.",
     ["walk_toward(target=blue_block)", "grab()"]),
    ("Walk to the red block.", ["walk_toward(target=red_block)"]),
    ("Stop instead of waving.", ["stop()"]),
    ("Instead of waving, stop.", ["stop()"]),
])
def test_instead_of_plans_the_chosen_half_not_the_rejected_one(text, plan):
    calls = RulesPlanner().plan(text, Observation(t=0, frame=1), [])
    assert [str(c) for c in calls] == plan
