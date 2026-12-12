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


@pytest.mark.parametrize("text", [
    "Take the red block to the box.",
    "Get the red block into the box.",
    "Take the red one to the bin.",
])
def test_rules_take_get_deliver_to_box(text):
    from bruhos.runtime import Runtime
    from bruhos.sim.kinematic import SimBody

    body = SimBody()
    ep = Runtime(body, RulesPlanner()).run(text)
    assert ep.success, ep.end_reason
    assert "in_box:red_block" in body.world.events


@pytest.mark.parametrize("text", ["Take the red block.", "Get the red block."])
def test_rules_take_get_without_box_still_pick_up(text):
    from bruhos.sim.kinematic import SimBody

    plan = RulesPlanner().plan(text, SimBody().observe(), [])
    assert [c.skill for c in plan] == ["walk_toward", "grab"]


def test_rules_take_it_to_box_while_holding_releases():
    from bruhos.sim.kinematic import SimBody

    obs = SimBody().observe()
    obs.holding = "red_block"
    plan = RulesPlanner().plan("Take it to the box.", obs, [])
    assert [c.skill for c in plan] == ["walk_toward", "release"]
