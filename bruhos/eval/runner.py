"""Run the English prompt set against the kinematic sim and score it.

Completion rate and fall-recovery rate are reported separately: a run that falls, gets up and
finishes counts as completed *and* as a recovery.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from bruhos.brain.base import Planner
from bruhos.runtime import Runtime, RuntimeConfig
from bruhos.schemas import Episode
from bruhos.sim.kinematic import SimBody, World

PROMPTS = Path(__file__).with_name("prompts_en.toml")
NEAR_M = 0.15
FACING_DEG = 8.0


def load_prompts(path: str | Path = PROMPTS) -> list[dict[str, Any]]:
    with open(path, "rb") as f:
        prompts = tomllib.load(f)["prompt"]
    for i, p in enumerate(prompts):
        if isinstance(p, dict):
            validate_world_overrides(p.get("world", {}), f"prompt {i}", p.get("text", "?"))
    return prompts


# Scalar World fields a prompt's [world] table may override, by the type the
# runner needs them to be. Unknown keys are another PR's territory (#121);
# this only checks the values of keys the runner understands.
WORLD_NUMBERS = ("x", "y", "heading_deg", "line_m")
WORLD_BOOLS = ("fallen",)
WORLD_OPTIONAL_BOOLS = ("fell_forward",)


def validate_world_overrides(world: Any, where: str, text: str) -> None:
    """Reject a [world] override whose value has the wrong type, before any episode runs.

    The runner applies overrides with plain ``setattr`` onto the World, so a
    wrong-typed value is never caught at load: ``line_m = "0.6"`` (a TOML
    string where a number belongs) crashes the whole eval with ``TypeError``
    inside ``observe()`` the first time the robot looks at the line,
    ``heading_deg`` / ``x`` strings crash the same way on the first movement,
    and ``fell_forward = "false"`` (a truthy string that ``is`` neither
    ``True`` nor ``False``) silently runs a scene the robot can never stand
    up from, so the prompt fails as "recovery budget exhausted" with no hint
    that the config is at fault. A bad value must fail here, naming the
    prompt and the field, while no episode has run yet.
    """
    if not isinstance(world, dict):
        raise ValueError(f"{where} ({text!r}) world must be a table")
    for key, value in world.items():
        if key in WORLD_NUMBERS:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{where} ({text!r}) world.{key} must be a finite number, got {value!r}")
        elif key in WORLD_BOOLS:
            if not isinstance(value, bool):
                raise ValueError(f"{where} ({text!r}) world.{key} must be true or false, got {value!r}")
        elif key in WORLD_OPTIONAL_BOOLS:
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{where} ({text!r}) world.{key} must be true or false, got {value!r}")


def check(expect: str, ep: Episode, world: World) -> bool:
    kind, _, arg = expect.partition(":")
    if kind == "event":
        return arg in world.events
    if kind == "holding":
        return world.holding is not None and world.holding.name == arg
    if kind in {"near", "facing"}:
        o = world.get(arg)
        if o is None:
            return False
        dist, bearing = world.relative(o)
        return ep.success and (dist <= NEAR_M if kind == "near" else abs(bearing) <= FACING_DEG)
    if kind == "success":
        return ep.success
    if kind == "stopped":
        return ep.end_reason == "stopped" and ep.success
    if kind == "no_plan":
        return not ep.plan and ep.end_reason == "no plan for instruction"
    raise ValueError(f"unknown expectation {expect!r}")


@dataclass
class PromptResult:
    text: str
    passed: bool
    end_reason: str
    plan: list[str]
    falls: int
    recovered: int
    failed_checks: list[str] = field(default_factory=list)


@dataclass
class EvalReport:
    brain: str
    fall_prob: float
    seed: int
    results: list[PromptResult]

    @property
    def completion_rate(self) -> float:
        return sum(r.passed for r in self.results) / len(self.results) if self.results else 0.0

    @property
    def falls(self) -> int:
        return sum(r.falls for r in self.results)

    @property
    def recovered(self) -> int:
        return sum(r.recovered for r in self.results)

    @property
    def recovery_rate(self) -> float | None:
        return self.recovered / self.falls if self.falls else None

    def summary(self) -> dict[str, Any]:
        return {
            "brain": self.brain, "fall_prob": self.fall_prob, "seed": self.seed,
            "prompts": len(self.results), "passed": sum(r.passed for r in self.results),
            "completion_rate": round(self.completion_rate, 3),
            "falls": self.falls, "recovered": self.recovered,
            "recovery_rate": None if self.recovery_rate is None else round(self.recovery_rate, 3),
        }


def run_eval(make_brain: Callable[[], Planner], fall_prob: float = 0.0, seed: int = 0,
             prompts: list[dict[str, Any]] | None = None) -> EvalReport:
    prompts = prompts or load_prompts()
    for i, p in enumerate(prompts):
        if isinstance(p, dict):
            validate_world_overrides(p.get("world", {}), f"prompt {i}", p.get("text", "?"))
    results = []
    for i, p in enumerate(prompts):
        overrides = dict(p.get("world", {}))
        world = World.tabletop(line_m=overrides.pop("line_m", 0.0))
        for k, v in overrides.items():
            setattr(world, k, v)
        body = SimBody(world, fall_prob=fall_prob, seed=seed * 1000 + i)
        brain = make_brain()
        ep = Runtime(body, brain, config=RuntimeConfig()).run(p["text"])
        failed = [e for e in p["expect"] if not check(e, ep, world)]
        recovered = sum(1 for s in ep.steps if s.kind == "recovery" and s.outcome["status"] == "ok")
        initial_fall = 1 if p.get("world", {}).get("fallen") else 0
        results.append(PromptResult(p["text"], not failed, ep.end_reason,
                                    [f"{c['skill']}" for c in ep.plan], ep.falls + initial_fall, recovered, failed))
    return EvalReport(brain=make_brain().name, fall_prob=fall_prob, seed=seed, results=results)
