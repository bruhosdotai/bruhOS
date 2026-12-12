"""Offline English planner. No model, no network — the baseline every other brain is compared to."""

from __future__ import annotations

import re
from typing import Any

from bruhos.brain.base import Planner
from bruhos.schemas import Observation, SkillCall

COLORS = {"red", "blue", "green", "yellow", "black", "white", "orange", "purple"}
NOUNS = {"block": "block", "cube": "block", "brick": "block", "box": "box", "bin": "box",
         "basket": "box", "ball": "ball", "line": "line"}


def _target(text: str) -> str | None:
    words = re.findall(r"[a-z]+", text.lower())
    color = next((w for w in words if w in COLORS), None)
    nouns = [NOUNS[w] for w in words if w in NOUNS]
    noun = next((n for n in nouns if n != "box"), "box" if "box" in nouns else None)
    if color and noun:
        return f"{color}_{noun}"
    return color or noun


def _c(skill: str, **args: Any) -> SkillCall:
    return SkillCall(skill, args)


class RulesPlanner(Planner):
    name = "rules"
    version = "rules-0.1"

    def plan(self, instruction: str, obs: Observation, catalog: list[dict[str, Any]]) -> list[SkillCall]:
        s = " " + re.sub(r"[^a-z ]+", " ", instruction.lower()) + " "
        has = lambda *ws: any(f" {w} " in s or (" " in w and w in s) for w in ws)

        if has("stop", "halt", "freeze"):
            return [_c("stop")]

        # A why-question ("Why would you drop it?", "Why do you wave?")
        # asks for a reason, not for the robot to do it now; the bare verb
        # in it is not a command. Anchored at the start and requiring an
        # action verb after the auxiliary + subject, so a suggestion
        # ("Why don't you wave?" / "Why not drop it?") and a trailing aside
        # ("Wave, why are you waiting?") still plan. After stop so "Why
        # would you stop?" still halts, before stand-up so "Why will you
        # stand up?" is not obeyed. Progressive "-ing" forms included so
        # "Why are you dropping it?" is covered explicitly too.
        if re.match(r"\s*why (?:do|does|did|will|would|can|could|should|must|"
                    r"are|is|was|were) (?:i|you|we|one|he|she|they) "
                    r"(?:(?:going to|gonna|about to|want to|wants to|"
                    r"need to|needs to) )?"
                    r"(?:wave|kick|grab|drop|release|put|place|bring|move|"
                    r"carry|throw|pick|take|get|hold|follow|walk|go|come|"
                    r"approach|look|face|turn|find|search|detect|see|stand|"
                    r"greet|waving|kicking|grabbing|dropping|releasing|"
                    r"putting|placing|bringing|moving|carrying|throwing|"
                    r"picking|taking|getting|holding|following|walking|"
                    r"going|coming|approaching|looking|facing|turning|"
                    r"finding|searching|detecting|seeing|standing|"
                    r"greeting)\b", s):
            return []
        if has("stand up", "get up", "get back up"):
            return [_c("stand_up")]

        into_box = re.search(r"\b(in|into|inside|to)\s+(the\s+)?(box|bin|basket)\b", s)
        if has("put", "place", "drop", "bring", "move", "carry", "throw") and into_box:
            obj = _target(s[: into_box.start()])
            if obj in (None, "line") or has(" it "):
                if obs.holding:
                    return [_c("walk_toward", target="box"), _c("release")]
                obj = obj if obj not in (None, "line") else "block"
            return [_c("detect", target=obj), _c("walk_toward", target=obj), _c("grab"),
                    _c("walk_toward", target="box"), _c("release")]

        if has("kick"):
            foot = "left" if has("left") else "right"
            if has("ball"):
                return [_c("walk_toward", target=_target(s) or "ball", stop_distance_m=0.12), _c("kick", foot=foot)]
            return [_c("kick", foot=foot)]
        if has("follow"):
            return [_c("follow_line")]
        if has("wave", "hello", "hi", "greet", "say hi"):
            return [_c("wave")]
        if has("drop", "release", "let go", "open your hand"):
            return [_c("release")]

        obj = _target(s)
        if has("pick up", "grab", "take", "get", "hold") and obj:
            return [_c("walk_toward", target=obj), _c("grab")]
        if has("walk", "go", "come", "approach", "move") and obj:
            return [_c("walk_toward", target=obj)]
        if has("look", "face", "turn") and obj:
            return [_c("look_at", target=obj)]
        if has("find", "where", "locate", "search", "detect", "see") and obj:
            return [_c("detect", target=obj)]
        if has("what do you see", "look around", "what s around", "scan"):
            return [_c("detect")]
        return []
