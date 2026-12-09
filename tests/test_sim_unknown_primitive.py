"""`SimBody.act` on an unknown primitive must return False, not raise.

Failing-test-first for a reproduced defect: the `Body.act` contract is
"Returns False if the body could not run it", and both hardware bodies
honour it (`TonyPiBody.act` returns False when no action group is mapped,
`ElizaBridgeBody.act` returns False via `_play` when no group is mapped).
`SimBody.act` instead does a bare `getattr(self, f"_p_{primitive}")()`, so
any primitive without a handler — a typo, a skill name like "stand_up" or
"kick" passed where a primitive was expected, or a future primitive the sim
does not implement yet — raises `AttributeError` out of the control loop
instead of reporting "could not run it".

A raising `act` is exactly what the runtime guards against elsewhere
(#383: a raising skill must fail the skill, not kill the episode), and the
sim is the one body that can still raise from `act` itself.
"""

from bruhos.sim.kinematic import SimBody


def test_unknown_primitive_returns_false():
    body = SimBody()
    assert body.act("dance") is False


def test_skill_names_are_not_primitives():
    # "stand_up" and "kick" are skill names; the primitives are
    # stand_up_front / stand_up_back and kick_left / kick_right.
    body = SimBody()
    assert body.act("stand_up") is False
    assert body.act("kick") is False


def test_unknown_primitive_consumes_no_time_step():
    body = SimBody()
    t0 = body.t
    assert body.act("dance") is False
    assert body.t == t0


def test_known_primitives_still_work():
    body = SimBody()
    assert body.act("forward") is True
    assert (body.world.x, body.world.y) != (0.0, 0.0)
    assert body.act("turn_left") is True
    assert body.act("stand_up_front") is False  # not fallen: no recovery to run
    assert body.act("grab") is False  # nothing in reach
