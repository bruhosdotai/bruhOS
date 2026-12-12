"""A closed TonyPi body must not keep moving the robot.

``close()`` releases the camera and IMU, but ``act()`` ignored that: the
action-group SDK handle stays live, so a primitive after ``close()`` ran on
the real robot -- blind, with no fall detection -- and reported success.
``halt()`` after ``close()`` likewise spawned the stand action group, and
``resume()`` cleared the halt as if the body were usable again. The Eliza
bridge body already refuses every primitive once closed; TonyPi must too.
Stopping (``halt()``'s stop call) stays allowed: it only stops motion.
"""

import bruhos.body.tonypi as tonypi
from bruhos.body.tonypi import TonyPiBody


class _FakeAGC:
    """Records action-group calls instead of driving servos."""

    def __init__(self):
        self.groups = []
        self.stops = 0

    def runActionGroup(self, group, **kw):
        self.groups.append(group)

    def stopAction(self):
        self.stops += 1


def _body(monkeypatch):
    agc = _FakeAGC()
    monkeypatch.setattr(tonypi, "_load_agc", lambda sdk_path: agc)
    cfg = {
        "body": {"name": "tonypi"},
        "camera": {"enabled": False},
        "imu": {"enabled": False},
        "actions": {"forward": "walk_forward", "stand": "stand_group", "grab": "grab_group"},
    }
    return TonyPiBody(cfg), agc


def test_act_before_close_runs_the_action_group(monkeypatch):
    body, agc = _body(monkeypatch)
    assert body.act("forward") is True
    assert agc.groups == ["walk_forward"]


def test_act_after_close_refuses_instead_of_moving_blind(monkeypatch):
    body, agc = _body(monkeypatch)
    body.close()
    assert body.act("forward") is False
    assert body.act("grab") is False
    assert body.holding is None
    assert agc.groups == []


def test_halt_after_close_stops_but_does_not_run_the_stand_group(monkeypatch):
    body, agc = _body(monkeypatch)
    body.close()
    body.halt()
    assert agc.stops == 1
    assert agc.groups == []


def test_resume_after_close_does_not_resurrect_the_body(monkeypatch):
    body, agc = _body(monkeypatch)
    body.close()
    body.halt()
    body.resume()
    assert body._halted.is_set()
    assert body.act("forward") is False
    assert agc.groups == []


def test_close_releases_the_sensors_once(monkeypatch):
    body, _agc = _body(monkeypatch)

    class _FakeSensor:
        def __init__(self):
            self.releases = 0

        def release(self):
            self.releases += 1

        def close(self):
            self.releases += 1

    body.cap, body.imu = _FakeSensor(), _FakeSensor()
    body.close()
    body.close()
    assert body.cap.releases == 1
    assert body.imu.releases == 1
