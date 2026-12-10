"""A TonyPi camera that stops delivering frames must not look like an empty room.

``observe()`` used to swallow a failed ``cap.read()`` and return an observation
with no objects and no line -- indistinguishable from a genuinely empty scene
(or from the camera being disabled in config). Skills then scanned and walked
against that fabricated empty world instead of failing. A camera that is
enabled but cannot deliver a frame is a hardware failure, like an IMU read
error, and must surface as one.
"""

import sys
import types

import pytest

from bruhos.body.tonypi import TonyPiBody
from bruhos.schemas import LineReading


class _FakeCap:
    def __init__(self):
        self.result = (True, object())

    def isOpened(self):
        return True

    def set(self, *_args):
        return True

    def read(self):
        return self.result

    def release(self):
        pass


def _body(monkeypatch, camera_enabled=True):
    cap = _FakeCap()
    fake_cv2 = types.SimpleNamespace(
        VideoCapture=lambda _device: cap,
        CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4,
    )
    fake_sdk = types.SimpleNamespace(runActionGroup=lambda *_a, **_kw: None)
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setitem(sys.modules, "ActionGroupControl", fake_sdk)
    body = TonyPiBody({
        "body": {},
        "actions": {},
        "camera": {"enabled": camera_enabled, "device": 0},
        "imu": {"enabled": False},
    })
    if camera_enabled:
        # The detector/line reader need real OpenCV image ops; stub them so the
        # test pins observe()'s handling of the capture itself.
        body.detector = types.SimpleNamespace(detect=lambda _frame: [])
        body.line = types.SimpleNamespace(read=lambda _frame: LineReading())
    return body, cap


@pytest.mark.parametrize("result", [(False, None), (True, None)])
def test_failed_camera_read_raises_instead_of_empty_observation(monkeypatch, result):
    body, cap = _body(monkeypatch)
    cap.result = result
    with pytest.raises(RuntimeError, match="camera frame read failed"):
        body.observe()


def test_successful_camera_read_still_observes(monkeypatch):
    body, _cap = _body(monkeypatch)
    obs = body.observe()
    assert obs.objects == [] and not obs.imu.fallen


def test_disabled_camera_still_observes_without_frames(monkeypatch):
    body, _cap = _body(monkeypatch, camera_enabled=False)
    obs = body.observe()
    assert obs.objects == [] and not obs.line.visible
