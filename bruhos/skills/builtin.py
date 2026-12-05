"""v0.1 whitelist: look_at detect walk_toward follow_line grab release kick wave stand_up stop."""

from __future__ import annotations

from bruhos.schemas import Observation, Outcome, Status
from .registry import Arg, SkillContext, SkillSpec, skill

AIM_DEG = 8.0
WALK_AIM_DEG = 12.0
LINE_DEADBAND = 0.2


def _fallen(obs: Observation) -> Outcome | None:
    if obs.imu.fallen:
        return Outcome(Status.FALLEN, "fall detected", {"fell_forward": obs.imu.fell_forward})
    return None


def _scan(ctx: SkillContext, target: str) -> tuple[Outcome | None, Observation]:
    """Turn in place until ``target`` is in view. One full revolution at most."""
    obs = ctx.body.observe()
    turns = int(360 / ctx.body.turn_step_deg)
    for _ in range(turns):
        if (f := _fallen(obs)):
            return f, obs
        if obs.find(target):
            return None, obs
        if ctx.should_stop():
            return Outcome(Status.STOPPED, "stop requested"), obs
        if not ctx.body.act("turn_left"):
            return Outcome(Status.FAILED, "body could not run turn_left"), obs
        obs = ctx.body.observe()
    if (f := _fallen(obs)):
        return f, obs
    if obs.find(target):
        return None, obs
    return Outcome(Status.FAILED, f"{target} not found after full scan"), obs


@skill(SkillSpec("look_at", "Turn in place until the target is in view.", [Arg("target", "object to look at")], "look"))
def look_at(ctx: SkillContext, args: dict) -> Outcome:
    target = args["target"]
    obs = ctx.body.observe()
    if (f := _fallen(obs)):
        return f
    if obs.find(target):
        return Outcome(Status.OK, f"already looking at {target}")
    f, obs = _scan(ctx, target)
    if f:
        return f
    for _ in range(ctx.max_steps):
        if (f := _fallen(obs)):
            return f
        if ctx.should_stop():
            return Outcome(Status.STOPPED, "stop requested")
        d = obs.find(target)
        if d is None:
            return Outcome(Status.FAILED, f"lost {target}")
        if abs(d.bearing_deg) <= AIM_DEG:
            return Outcome(Status.OK, f"looking at {target}")
        prim = "turn_left" if d.bearing_deg > 0 else "turn_right"
        if not ctx.body.act(prim):
            return Outcome(Status.FAILED, f"body could not run {prim}")
        obs = ctx.body.observe()
    return Outcome(Status.FAILED, "aim timeout")


@skill(SkillSpec("detect", "Scan for an object and report whether it is present.", [Arg("target", "object to look for")], "look"))
def detect(ctx: SkillContext, args: dict) -> Outcome:
    target = args["target"]
    obs = ctx.body.observe()
    if (f := _fallen(obs)):
        return f
    if obs.find(target):
        return Outcome(Status.OK, f"{target} in view")
    f, obs = _scan(ctx, target)
    if f:
        return f
    return Outcome(Status.OK, f"{target} in view")


@skill(SkillSpec("walk_toward", "Walk toward a visible target until close.", [Arg("target", "object to walk toward")], "walk"))
def walk_toward(ctx: SkillContext, args: dict) -> Outcome:
    target = args["target"]
    obs = ctx.body.observe()
    if (f := _fallen(obs)):
        return f
    if not obs.find(target):
        f, obs = _scan(ctx, target)
        if f:
            return f
    if ctx.should_stop():
        return Outcome(Status.STOPPED, "stop requested")
    if (f := _fallen(obs)):
        return f
    d = obs.find(target)
    if d is None:
        return Outcome(Status.FAILED, f"lost {target}")
    for _ in range(ctx.max_steps):
        if ctx.should_stop():
            return Outcome(Status.STOPPED, "stop requested")
        if (f := _fallen(obs)):
            return f
        if d.distance_m is not None and d.distance_m < ctx.stop_distance_m:
            return Outcome(Status.OK, f"reached {target}")
        if abs(d.bearing_deg) > WALK_AIM_DEG:
            prim = "turn_left" if d.bearing_deg > 0 else "turn_right"
        else:
            prim = "forward"
        if not ctx.body.act(prim):
            return Outcome(Status.FAILED, f"body could not run {prim}")
        obs = ctx.body.observe()
        if ctx.should_stop():
            return Outcome(Status.STOPPED, "stop requested")
        if (f := _fallen(obs)):
            return f
        d = obs.find(target)
        if d is None:
            return Outcome(Status.FAILED, f"lost {target}")
        if d.distance_m is not None and d.distance_m < ctx.stop_distance_m:
            return Outcome(Status.OK, f"reached {target}")
    return Outcome(Status.FAILED, "walk timeout")


@skill(SkillSpec("follow_line", "Follow a visible line for the requested number of steps.", [Arg("steps", "number of forward steps to take")], "walk"))
def follow_line(ctx: SkillContext, args: dict) -> Outcome:
    steps = args.get("steps", 20)
    if steps <= 0:
        return Outcome(Status.FAILED, "steps must be positive")
    obs = ctx.body.observe()
    if (f := _fallen(obs)):
        return f
    if not obs.line.visible:
        return Outcome(Status.FAILED, "no line in view")
    done = 0
    while done < steps:
        if ctx.should_stop():
            return Outcome(Status.STOPPED, "stop requested")
        if (f := _fallen(obs)):
            return f
        if not obs.line.visible:
            return Outcome(Status.FAILED, "lost the line")
        if obs.line.offset > LINE_DEADBAND:
            prim = "turn_right"
        elif obs.line.offset < -LINE_DEADBAND:
            prim = "turn_left"
        else:
            prim = "forward"
        if not ctx.body.act(prim):
            return Outcome(Status.FAILED, f"body could not run {prim}")
        if prim == "forward":
            done += 1
        obs = ctx.body.observe()
        if ctx.should_stop():
            return Outcome(Status.STOPPED, "stop requested")
        if (f := _fallen(obs)):
            return f
        if not obs.line.visible:
            return Outcome(Status.FAILED, "lost the line")
    return Outcome(Status.OK, f"followed {steps} steps")


@skill(SkillSpec("grab", "Grab the object in reach.", [], "manipulate"))
def grab(ctx: SkillContext, args: dict) -> Outcome:
    obs = ctx.body.observe()
    if (f := _fallen(obs)):
        return f
    if not ctx.body.act("grab"):
        return _fallen(obs) or Outcome(Status.FAILED, "nothing in reach" if not obs.holding else "hand full", {"holding": obs.holding})
    obs = ctx.body.observe()
    if (f := _fallen(obs)):
        return f
    return Outcome(Status.OK, "grabbed")


@skill(SkillSpec("release", "Release whatever is held.", [], "manipulate"))
def release(ctx: SkillContext, args: dict) -> Outcome:
    obs = ctx.body.observe()
    if (f := _fallen(obs)):
        return f
    if not ctx.body.act("release"):
        return Outcome(Status.FAILED, "nothing held")
    obs = ctx.body.observe()
    if (f := _fallen(obs)):
        return f
    return Outcome(Status.OK, "released")


@skill(SkillSpec("kick", "Kick forward.", [], "manipulate"))
def kick(ctx: SkillContext, args: dict) -> Outcome:
    obs = ctx.body.observe()
    if (f := _fallen(obs)):
        return f
    if not ctx.body.act("kick"):
        return Outcome(Status.FAILED, "body could not run kick")
    obs = ctx.body.observe()
    if (f := _fallen(obs)):
        return f
    return Outcome(Status.OK, "kicked")


@skill(SkillSpec("wave", "Wave.", [], "manipulate"))
def wave(ctx: SkillContext, args: dict) -> Outcome:
    obs = ctx.body.observe()
    if (f := _fallen(obs)):
        return f
    if not ctx.body.act("wave"):
        return Outcome(Status.FAILED, "body could not run wave")
    obs = ctx.body.observe()
    if (f := _fallen(obs)):
        return f
    return Outcome(Status.OK, "waved")


@skill(SkillSpec("stand_up", "Stand up after a fall.", [], "recover"))
def stand_up(ctx: SkillContext, args: dict) -> Outcome:
    obs = ctx.body.observe()
    if not obs.imu.fallen:
        return Outcome(Status.OK, "already standing")
    if ctx.should_stop():
        return Outcome(Status.STOPPED, "stop requested")
    for _ in range(3):
        ctx.body.act("stand")
        obs = ctx.body.observe()
        if not obs.imu.fallen:
            return Outcome(Status.OK, "stood up")
        if ctx.should_stop():
            return Outcome(Status.STOPPED, "stop requested")
    return Outcome(Status.FAILED, "could not stand")


@skill(SkillSpec("stop", "Stop the current skill.", [], "control"))
def stop(ctx: SkillContext, args: dict) -> Outcome:
    ctx.request_stop()
    return Outcome(Status.OK, "stop requested")
