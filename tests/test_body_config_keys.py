"""Unknown keys in body config sections must not be silently ignored.

The bodies read their config with ``.get(key, default)``, so a typo'd key
(``[camera] enable = false``, ``[imu] fall_degree = 30``,
``[walk] heartbeat = 0.1``) used to load fine while the operator's setting
was dropped and the default ran instead — including a camera the operator
meant to disable. Reject unknown keys at load, before any SDK, device or
socket is touched, the same way unknown [actions] primitives are rejected.
"""

import pytest

from bruhos.body.eliza_bridge import ElizaBridgeBody
from bruhos.body.tonypi import TonyPiBody


@pytest.mark.parametrize("cfg", [
    {"camera": {"enable": False}},          # meant enabled = false: camera stayed on
    {"imu": {"fall_degree": 30.0}},          # meant fall_deg: default threshold ran
    {"body": {"turn_step": 10.0}},           # meant turn_step_deg
    {"perception": {"hsvv": {}}},            # meant hsv
])
def test_tonypi_unknown_config_key_is_rejected_before_hardware(cfg):
    with pytest.raises(ValueError, match="unknown"):
        TonyPiBody(cfg)


@pytest.mark.parametrize("cfg", [
    {"walk": {"heartbeat": 0.1}},            # meant heartbeat_s
    {"body": {"urls": "ws://127.0.0.1:9100"}},  # meant url
])
def test_eliza_unknown_config_key_is_rejected_before_connect(cfg):
    with pytest.raises(ValueError, match="unknown"):
        ElizaBridgeBody(cfg)


def test_known_keys_and_unread_sections_pass():
    from bruhos.body.base import reject_unknown_config_keys

    # Every key the shipped configs use, plus sections the other body /
    # the CLI reads from the same file, must not be rejected.
    reject_unknown_config_keys(
        {"body": {"name": "tonypi", "sdk_path": "/x", "action_path": "/y",
                  "turn_step_deg": 15.0},
         "camera": {"enabled": True, "device": 0, "width": 640, "height": 480,
                    "hfov_deg": 62.0},
         "imu": {"enabled": True, "bus": 1, "address": "0x68",
                 "fall_deg": 55.0, "forward_sign": 1},
         "perception": {"hsv": {}},
         "speech": {"language": "en"}, "brain": {"name": "rules"}},
        {"body": {"name", "sdk_path", "action_path", "turn_step_deg"},
         "camera": {"enabled", "device", "width", "height", "hfov_deg"},
         "imu": {"enabled", "bus", "address", "fall_deg", "forward_sign"},
         "perception": {"hsv"}},
    )
