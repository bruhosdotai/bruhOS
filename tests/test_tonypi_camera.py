import sys
from types import SimpleNamespace

import pytest

from bruhos.body import tonypi


class FakeCapture:
    def __init__(self, opened):
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        return self.opened

    def read(self):
        return (False, None)

    def release(self):
        self.released = True


def _body(monkeypatch, capture):
    fake_cv2 = SimpleNamespace(
        VideoCapture=lambda device: capture,
        CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setattr(tonypi, "_load_agc", lambda sdk_path: object())
    cfg = {"camera": {"enabled": True, "device": 7}, "imu": {"enabled": False}}
    return tonypi.TonyPiBody(cfg)


def test_unopened_camera_fails_at_construction(monkeypatch):
    capture = FakeCapture(opened=False)
    with pytest.raises(RuntimeError, match="camera device 7 did not open"):
        _body(monkeypatch, capture)
    assert capture.released


def test_opened_camera_constructs_and_closes(monkeypatch):
    capture = FakeCapture(opened=True)
    body = _body(monkeypatch, capture)
    assert body.cap is capture
    body.close()
    assert capture.released
