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


@pytest.mark.parametrize("instruction,foot", [
    ("Kick the ball with your right foot to the left.", "right"),
    ("Kick the ball with your left foot to the right.", "left"),
    ("Kick the ball with your left foot.", "left"),
    ("Kick the ball to the left.", "left"),
    ("Kick the ball.", "right"),
    ("Kick the ball with your right foot, not your left foot.", "right"),
    ("Kick the ball with your left foot, not your right foot.", "left"),
    ("Kick the ball with your right foot then your left foot.", "right"),
    ("Kick the ball, never with your left foot.", "right"),
])
def test_kick_direction_does_not_override_the_named_foot(instruction, foot):
    plan = RulesPlanner().plan(instruction, Observation(0, 0), [])
    assert plan[-1].skill == "kick"
    assert plan[-1].args["foot"] == foot
