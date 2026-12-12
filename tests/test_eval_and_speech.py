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


def test_rules_do_not_execute_someone_or_everyone_instructions():
    planner = RulesPlanner()
    obs = Observation(t=0.0, frame=0)
    for text in ("Someone wave hello.", "Somebody should kick the ball.",
                 "Anyone pick up the red block.", "Everyone wave hello.",
                 "Everybody put the red block in the box.", "All of you wave hello.",
                 "Hey everyone, wave hello.", "Hi somebody, kick the ball.",
                 "Everyone, wave hello.", "Anyone, please pick up the red block.",
                 "Someone must wave.", "Someone has to wave.",
                 "Someone get up."):
        assert planner.plan(text, obs, []) == [], text
    # Direct commands, a group stop, and a someone-clause before a direct
    # command still plan as before.
    assert [c.skill for c in planner.plan("Wave hello.", obs, [])] == ["wave"]
    assert [c.skill for c in planner.plan("Everyone stop.", obs, [])] == ["stop"]
    assert [c.skill for c in planner.plan("Someone is at the door, wave hello.", obs, [])] == ["wave"]
