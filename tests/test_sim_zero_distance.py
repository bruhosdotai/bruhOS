"""An object at zero distance from the robot has no bearing.

``World.relative`` computed the bearing with ``atan2(0, 0) == 0`` and then
subtracted the heading, so an object sitting exactly on the robot reported a
bearing of ``-heading``. At heading 90 that is -90 deg: outside the camera
FOV and outside every reach cone, so the object was invisible to ``observe``
and ungrabbable even though it was at the robot's feet. That state is
reachable in normal play: a fall while holding drops the load exactly at the
robot's position (``act`` copies the robot's coordinates onto the object).
"""

from bruhos.sim.kinematic import SimBody, World, WorldObject


def test_object_at_zero_distance_reports_zero_bearing():
    world = World(objects=[WorldObject("block", "red", 0.0, 0.0)],
                  x=0.0, y=0.0, heading_deg=90.0)
    assert world.relative(world.objects[0]) == (0.0, 0.0)


def test_object_at_zero_distance_is_visible_and_grabbable():
    body = SimBody(World(objects=[WorldObject("block", "red", 0.0, 0.0)],
                         x=0.0, y=0.0, heading_deg=90.0))
    assert [o.name for o in body.observe().objects] == ["red_block"]
    assert body.act("grab") is True
    assert body.world.holding.name == "red_block"


def test_fall_drops_load_at_robot_feet_and_it_can_be_regrabbed():
    world = World(objects=[WorldObject("block", "red", 0.0, 0.0)],
                  x=0.0, y=0.0, heading_deg=0.0)
    body = SimBody(world, falls_at={7})
    assert body.act("grab") is True
    for _ in range(6):
        body.act("turn_left")
    assert world.heading_deg == 90.0
    assert body.act("forward") is True  # falls here; load drops at (0, 0)
    assert world.fallen and world.holding is None
    assert (world.objects[0].x, world.objects[0].y) == (world.x, world.y)
    assert body.act("stand_up_front") or body.act("stand_up_back")
    assert not world.fallen
    assert [o.name for o in body.observe().objects] == ["red_block"]
    assert body.act("grab") is True
    assert world.holding.name == "red_block"
