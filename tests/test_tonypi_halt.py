"""`TonyPiBody.halt()` must not raise when the SDK stop call fails.

Failing-test-first for a reproduced defect: `halt()` calls the SDK's
``stopAction`` (or ``stop_action_group``) unguarded, so a hardware failure
there (a serial glitch, an SDK error, ...) escapes through
``Runtime.stop()`` and kills the caller. The concrete caller is
``cmd_run``'s ``KeyboardInterrupt`` handler, which calls ``rt.stop()`` and
expects a clean exit 130 -- instead the user gets a traceback on Ctrl-C.
The ``Body`` contract is "stop motion immediately", and the other bodies
already hold that line: the sim just sets a flag and the eliza bridge
converts send failures to ``BridgeError`` (see #364, whose own comment
notes "halt() crashes too"). ``halt()`` is best-effort by nature -- the
``_halted`` flag is already set before the SDK call, so motion is stopped
logically either way -- and a failing stop call must not also prevent the
recovery-pose thread from starting.
"""

import threading

from bruhos.body.tonypi import TonyPiBody


class FakeAGC:
    """Stands in for the Hiwonder ActionGroupControl SDK."""

    def __init__(self, stop_raises=None):
        self.calls: list[tuple[str, dict]] = []
        self.done = threading.Event()
        self.stop_raises = stop_raises

    def runActionGroup(self, group, **kw):
        self.calls.append((group, kw))
        self.done.set()

    def stopAction(self):
        if self.stop_raises is not None:
            raise self.stop_raises


def _body(agc, action_path=None):
    body = TonyPiBody.__new__(TonyPiBody)
    body._halted = threading.Event()
    body._lock = threading.Lock()
    body.actions = {"stand": "stand"}
    body.action_path = action_path
    body.agc = agc
    body.holding = None
    body.frame = 0
    body.name = "tonypi"
    body.turn_step_deg = 15.0
    return body


def test_halt_does_not_raise_when_stop_action_fails():
    # A serial glitch while stopping must not turn a Ctrl-C into a traceback:
    # halt() is best-effort, the _halted flag is already set.
    body = _body(FakeAGC(stop_raises=RuntimeError("serial glitch")))
    body.halt()  # must not raise
    assert body._halted.is_set()
    # The recovery-pose thread must still have been started.
    assert body.agc.done.wait(2.0)
    assert body.agc.calls == [("stand", {})]


def test_halt_does_not_raise_without_any_stop_method():
    # An SDK with neither stopAction nor stop_action_group halts fine today;
    # pin it so the best-effort rewrite does not regress it.
    class NoStopAGC:
        def __init__(self):
            self.calls: list[tuple[str, dict]] = []
            self.done = threading.Event()

        def runActionGroup(self, group, **kw):
            self.calls.append((group, kw))
            self.done.set()

    body = _body(NoStopAGC())
    body.halt()  # must not raise
    assert body._halted.is_set()
