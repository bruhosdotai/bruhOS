"""TonyPi body tests with a fake Hiwonder SDK (no hardware)."""

import threading

from bruhos.body.tonypi import TonyPiBody


class _FakeAGC:
    """Records action-group calls; ``go_forward`` blocks until released."""

    def __init__(self):
        self.entered = []
        self.active = 0
        self.max_active = 0
        self.forward_started = threading.Event()
        self.release_forward = threading.Event()
        self.stand_started = threading.Event()
        self._lock = threading.Lock()

    def runActionGroup(self, group, **kw):
        with self._lock:
            self.entered.append(group)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        if group == "go_forward":
            self.forward_started.set()
            self.release_forward.wait(5)
        if group == "stand":
            self.stand_started.set()
        with self._lock:
            self.active -= 1

    def stopAction(self):
        pass


def test_halt_stand_group_never_runs_concurrently_with_a_primitive():
    body = TonyPiBody.__new__(TonyPiBody)
    body.actions = {"forward": "go_forward", "stand": "stand"}
    body.agc = _FakeAGC()
    body.action_path = None
    body._lock = threading.Lock()
    body._halted = threading.Event()
    body.holding = None

    act = threading.Thread(target=body.act, args=("forward",), daemon=True)
    act.start()
    assert body.agc.forward_started.wait(2)

    # Runtime.stop() calls halt() from another thread while act() is still
    # inside the SDK. The stand group must wait for the primitive to leave
    # the SDK instead of driving the servos at the same time.
    body.halt()
    assert not body.agc.stand_started.wait(0.3)

    body.agc.release_forward.set()
    act.join(2)
    assert body.agc.stand_started.wait(2)
    assert body.agc.entered == ["go_forward", "stand"]
    assert body.agc.max_active == 1


def test_queued_stand_is_skipped_if_resumed_before_lock_is_free():
    body = TonyPiBody.__new__(TonyPiBody)
    body.actions = {"forward": "go_forward", "stand": "stand"}
    body.agc = _FakeAGC()
    body.action_path = None
    body._lock = threading.Lock()
    body._halted = threading.Event()
    body.holding = None

    act = threading.Thread(target=body.act, args=("forward",), daemon=True)
    act.start()
    assert body.agc.forward_started.wait(2)

    # halt() queues the stand group behind the in-flight primitive, but
    # resume() happens before the primitive leaves the SDK. The queued
    # stand must not run stale after the resume.
    body.halt()
    body.resume()
    body.agc.release_forward.set()
    act.join(2)

    assert not body.agc.stand_started.wait(0.5)
    assert body.agc.entered == ["go_forward"]
