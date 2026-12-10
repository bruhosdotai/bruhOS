"""TonyPi halt(): the recovery stand group must not run concurrently with another action group.

``act()`` serializes ``runActionGroup`` under ``_lock`` because the Hiwonder SDK drives one
set of servos. ``halt()`` spawned its stand group on a bare thread without that lock, so an
e-stop during a primitive (or a second halt, or resume+act while the stand pose was still
playing) ran two action groups at once on the same servos.
"""

import threading
import time
from unittest.mock import patch

from bruhos.body.tonypi import TonyPiBody

CFG = {"body": {}, "camera": {"enabled": False}, "imu": {"enabled": False},
       "actions": {"stand": "stand_grp", "forward": "fwd_grp"}}


class BlockingAGC:
    """SDK stand-in: every group blocks until released; records peak concurrency."""

    def __init__(self):
        self.started = []
        self.finished = []
        self.release = threading.Event()
        self.first_started = threading.Event()
        self._mu = threading.Lock()
        self._active = 0
        self.peak = 0

    def runActionGroup(self, group, **kwargs):
        with self._mu:
            self.started.append(group)
            self._active += 1
            self.peak = max(self.peak, self._active)
        self.first_started.set()
        self.release.wait(5)
        with self._mu:
            self._active -= 1
            self.finished.append(group)

    def stopAction(self):
        pass


def _body(agc):
    with patch("bruhos.body.tonypi._load_agc", return_value=agc):
        return TonyPiBody(CFG)


def test_halt_stand_waits_for_the_running_action_group():
    agc = BlockingAGC()
    body = _body(agc)
    act = threading.Thread(target=body.act, args=("forward",))
    act.start()
    assert agc.first_started.wait(2)

    body.halt()  # must return promptly (preempt), but not start stand concurrently
    time.sleep(0.3)
    assert agc.started == ["fwd_grp"], f"stand overlapped the running group: {agc.started}"

    agc.release.set()
    act.join(2)
    deadline = time.monotonic() + 2
    while agc.finished != ["fwd_grp", "stand_grp"] and time.monotonic() < deadline:
        time.sleep(0.01)
    assert agc.finished == ["fwd_grp", "stand_grp"]
    assert agc.peak == 1
