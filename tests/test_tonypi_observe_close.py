"""A closed TonyPi body must not keep reporting a fabricated observation.

``close()`` releases the camera and IMU, but ``observe()`` ignored that:
with the sensors gone it fell through to an empty scene and a default
upright ``Imu()`` -- state that was never measured, indistinguishable from
a real observation of a standing robot with nothing in view. Fail instead,
like a disconnected bridge body does.
"""

import pytest

import bruhos.body.tonypi as tonypi
from bruhos.body.tonypi import TonyPiBody


def _body(monkeypatch):
    monkeypatch.setattr(tonypi, "_load_agc", lambda sdk_path: object())
    cfg = {
        "body": {"name": "tonypi"},
        "camera": {"enabled": False},
        "imu": {"enabled": False},
    }
    return TonyPiBody(cfg)


def test_observe_before_close_reports_the_configured_sensors(monkeypatch):
    body = _body(monkeypatch)
    obs = body.observe()
    assert obs.objects == []
    assert not obs.imu.fallen


def test_observe_after_close_raises_instead_of_inventing_an_upright_robot(monkeypatch):
    body = _body(monkeypatch)
    body.close()
    with pytest.raises(RuntimeError, match="closed"):
        body.observe()


def test_observe_raises_if_close_happens_during_camera_read(monkeypatch):
    # Check-then-use race: close() landing mid-observe (here re-entrantly
    # from the camera read, the same interleaving another thread could
    # produce) must not let observe() return a fabricated observation.
    body = _body(monkeypatch)

    class ClosingCamera:
        def read(self):
            body.close()
            return False, None

        def release(self):
            pass

    body.cap = ClosingCamera()
    with pytest.raises(RuntimeError, match="closed"):
        body.observe()
