"""A closed TonyPi body must not move the robot again.

ElizaBridgeBody already refuses act() after close(); TonyPiBody released the
camera/IMU but left act() (and halt()'s stand group) fully live, so a stale
reference could still run action groups on the hardware after shutdown.
"""

import time

import bruhos.body.tonypi as tonypi
from bruhos.body.tonypi import TonyPiBody


class FakeAGC:
    def __init__(self):
        self.groups = []
        self.stops = 0

    def runActionGroup(self, group, **kwargs):
        self.groups.append(group)

    def stopAction(self):
        self.stops += 1


class FakeSensor:
    def __init__(self):
        self.releases = 0

    def release(self):
        self.releases += 1

    def close(self):
        self.releases += 1


def _body(monkeypatch):
    agc = FakeAGC()
    monkeypatch.setattr(tonypi, "_load_agc", lambda sdk_path: agc)
    cfg = {
        "body": {"name": "tonypi"},
        "actions": {"stand": "stand_grp", "forward": "fwd_grp"},
        "camera": {"enabled": False},
        "imu": {"enabled": False},
    }
    return TonyPiBody(cfg), agc


def test_act_after_close_does_not_run_action_group(monkeypatch):
    body, agc = _body(monkeypatch)
    assert body.act("forward") is True
    body.close()
    agc.groups.clear()
    assert body.act("forward") is False
    assert agc.groups == []


def test_resume_does_not_resurrect_a_closed_body(monkeypatch):
    body, agc = _body(monkeypatch)
    body.close()
    body.resume()
    assert body.act("forward") is False
    assert agc.groups == []


def test_halt_after_close_does_not_run_stand_group(monkeypatch):
    body, agc = _body(monkeypatch)
    body.close()
    body.halt()
    time.sleep(0.2)  # halt() runs the stand group on a thread
    assert agc.groups == []


def test_close_releases_sensors_once(monkeypatch):
    body, _ = _body(monkeypatch)
    cap, imu = FakeSensor(), FakeSensor()
    body.cap, body.imu = cap, imu
    body.close()
    body.close()
    assert cap.releases == 1
    assert imu.releases == 1
