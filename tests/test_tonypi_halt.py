import threading
import time

import bruhos.body.tonypi as tonypi
from bruhos.body.tonypi import TonyPiBody


class FakeAGC:
    def __init__(self):
        self.calls = []
        self._lock = threading.Lock()

    def stopAction(self):
        with self._lock:
            self.calls.append("stop")

    def runActionGroup(self, group):
        with self._lock:
            self.calls.append(group)


def _body(monkeypatch):
    agc = FakeAGC()
    monkeypatch.setattr(tonypi, "_load_agc", lambda sdk_path: agc)
    body = TonyPiBody({
        "body": {},
        "actions": {"stand": "stand"},
        "camera": {"enabled": False},
        "imu": {"enabled": False},
    })
    return body, agc


def _wait_for(agc, call, count=1):
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if agc.calls.count(call) >= count:
            return
        time.sleep(0.01)
    raise AssertionError(f"{call!r} x{count} never ran; calls={agc.calls}")


def test_repeated_halt_runs_the_stand_group_once(monkeypatch):
    body, agc = _body(monkeypatch)
    body.halt()
    _wait_for(agc, "stand")
    body.halt()
    body.halt()
    time.sleep(0.1)
    assert agc.calls == ["stop", "stand"]


def test_halt_after_resume_stands_again(monkeypatch):
    body, agc = _body(monkeypatch)
    body.halt()
    _wait_for(agc, "stand")
    body.resume()
    body.halt()
    _wait_for(agc, "stand", count=2)
    assert agc.calls == ["stop", "stand", "stop", "stand"]
