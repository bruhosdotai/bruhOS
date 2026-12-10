"""One Runtime drives one body: a second run() must not interleave skills with a live episode.

``stop()`` is meant to be called from another thread while ``run()`` executes, but nothing
stopped a second ``run()`` from starting on the same Runtime. Both episodes then share the
body, the SkillContext and the stop latch: their primitives interleave on the physical robot
(the bodies only serialize individual primitives, not whole skills), and one episode's stop
halts the other. The second call must fail fast instead, and sequential runs must keep working.
"""

import threading

import pytest

from bruhos.brain.base import Planner
from bruhos.runtime import Runtime
from bruhos.schemas import SkillCall
from bruhos.sim.kinematic import SimBody


class BlockingPlanner(Planner):
    """Blocks inside plan() for the first instruction until released."""

    name = "blocking"

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def plan(self, instruction, obs, catalog):
        if instruction == "first":
            self.entered.set()
            assert self.release.wait(5), "test never released the first plan"
        return [SkillCall("wave")]


def test_second_run_is_rejected_while_an_episode_is_live():
    body = SimBody()
    brain = BlockingPlanner()
    rt = Runtime(body, brain)
    first = {}
    worker = threading.Thread(
        target=lambda: first.setdefault("ep", rt.run("first")), daemon=True)
    worker.start()
    try:
        assert brain.entered.wait(5), "first episode never reached planning"
        with pytest.raises(RuntimeError, match="already running"):
            rt.run("second")
        # The rejected call must not have driven the body.
        assert body.world.events == []
    finally:
        brain.release.set()
        worker.join(5)
    assert not worker.is_alive()
    assert first["ep"].success
    assert body.world.events == ["wave"]
    # Sequential reuse still works after the live episode finishes.
    assert rt.run("third").success
    assert body.world.events == ["wave", "wave"]
