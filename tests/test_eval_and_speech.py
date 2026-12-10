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


@pytest.mark.parametrize("bad", ["false", "no", "0", 1, [False]])
def test_quoted_false_allow_non_english_does_not_waive_english_first(bad):
    # A quoted TOML boolean (allow_non_english = "false") is a truthy string:
    # writing "false" must not opt out of the English-first guard.
    with pytest.raises(ValueError, match="allow_non_english"):
        SpeechConfig(language="id", allow_non_english=bad)


@pytest.mark.parametrize("section", ["camera", "imu"])
@pytest.mark.parametrize("bad", ["false", "no", "0", 1])
def test_quoted_false_tonypi_enabled_is_rejected_before_hardware(section, bad):
    # [camera] enabled = "false" is a truthy string, so the camera/IMU would
    # be opened despite the operator explicitly disabling it. Reject the
    # misconfiguration at load, before the SDK or any device is touched.
    from bruhos.body.tonypi import TonyPiBody

    with pytest.raises(ValueError, match=rf"\[{section}\] enabled"):
        TonyPiBody({section: {"enabled": bad}})
