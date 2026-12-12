"""Quoted "false" config switches must not switch things on.

TOML config reaches these switches as-is: ``enabled = "false"`` is a
non-empty string, hence truthy, so truthiness checks ran the camera/IMU the
operator disabled, and ``allow_non_english = "false"`` waived the
English-first guard. Non-bool values are rejected at load instead.
"""

import pytest

from bruhos.body.tonypi import TonyPiBody, _enabled
from bruhos.speech import SpeechConfig

NON_BOOLS = ["false", "true", "no", 0, 1, None]


@pytest.mark.parametrize("section", ["camera", "imu"])
@pytest.mark.parametrize("value", NON_BOOLS)
def test_sensor_enabled_rejects_non_bools(section, value):
    with pytest.raises(ValueError, match=rf"\[{section}\] enabled"):
        _enabled({section: {"enabled": value}}, section)


@pytest.mark.parametrize("section", ["camera", "imu"])
def test_sensor_enabled_accepts_bools_and_default(section):
    assert _enabled({section: {"enabled": True}}, section) is True
    assert _enabled({section: {"enabled": False}}, section) is False
    assert _enabled({}, section) is True


@pytest.mark.parametrize("cfg", [
    {"camera": {"enabled": "false"}},
    {"imu": {"enabled": "false"}},
])
def test_tonypi_rejects_quoted_false_before_hardware(cfg):
    # ValueError (not the SDK ImportError) proves validation runs first.
    with pytest.raises(ValueError, match="enabled must be true or false"):
        TonyPiBody(cfg)


@pytest.mark.parametrize("value", NON_BOOLS)
def test_allow_non_english_rejects_non_bools(value):
    with pytest.raises(ValueError, match="allow_non_english"):
        SpeechConfig(language="id", allow_non_english=value)


def test_allow_non_english_bools_unchanged():
    assert SpeechConfig(language="id", allow_non_english=True).language == "id"
    assert SpeechConfig().allow_non_english is False
    with pytest.raises(ValueError, match="English-first"):
        SpeechConfig(language="id", allow_non_english=False)
