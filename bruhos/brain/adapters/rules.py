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


_INTENTS = (
    ("delivery", r"\b(?:put|place|drop|bring|move|carry|throw)\b.*"
                 r"\b(?:in|into|inside|to)\s+(?:the\s+)?(?:box|bin|basket)\b"),
    ("kick", r"\bkick\b"),
    ("follow", r"\bfollow\b"),
    ("wave", r"\b(?:wave|hello|greet)\b|\bsay hi\b"),
    ("release", r"\b(?:drop|release)\b|\blet go\b"),
    ("pickup", r"\bpick\b.*\bup\b|\b(?:grab|take|get|hold)\b"),
    ("walk", r"\b(?:walk|go|come|approach|move)\b"),
    ("look", r"\b(?:look|face|turn)\b"),
    ("find", r"\b(?:find|where|locate|search|detect|see)\b"),
)


def _intent(clause: str) -> str | None:
    return next((name for name, pat in _INTENTS if re.search(pat, clause)), None)


def _is_compound(s: str) -> bool:
    """Two actions joined by "and"/"then" that no single branch covers.

    The planner matches one intent branch, so "wave and then pick up
    the red block" planned only the wave (and "pick up the red block
    and then wave" also planned only the wave, the wave branch running
    first) and the episode reported success with half the instruction
    dropped. Sequences a branch already covers in full are not
    compound here: walk-to + pick-up is the pickup plan, pick-up +
    put-in-box is the delivery plan, and find/look + walk is covered
    by walk_toward's own scan. A split "pick it up" is not covered --
    the pickup branch matches only the literal "pick up".
    """
    parts = re.split(r"\b(and then|then|and)\b", s)
    clauses = [(parts[i], parts[i - 1] if i else "")
               for i in range(0, len(parts), 2)]
    for (first, _), (second, joiner) in zip(clauses, clauses[1:]):
        a, b = _intent(first), _intent(second)
        if a is None:
            continue
        if b is None:
            # Elliptical second half: "walk to the red block and then
            # to the blue block" -- a new target with no verb.
            if "then" in joiner and _target(second) not in (None, _target(first)):
                return True
            continue
        if a == b:
            if _target(first) and _target(second) \
                    and _target(first) != _target(second):
                return True
            continue
        if (a, b) in (("walk", "pickup"), ("find", "pickup")) \
                and not re.search(r"\bpick\s+(?:it|that|them)\s+up\b", second):
            continue
        if (a, b) in (("pickup", "delivery"), ("find", "walk"),
                      ("look", "walk")):
            continue
        return True
    return False


class RulesPlanner(Planner):
    name = "rules"
    version = "rules-0.1"

    def plan(self, instruction: str, obs: Observation, catalog: list[dict[str, Any]]) -> list[SkillCall]:
        s = " " + re.sub(r"[^a-z ]+", " ", instruction.lower()) + " "
        has = lambda *ws: any(f" {w} " in s or (" " in w and w in s) for w in ws)

        if has("stop", "halt", "freeze"):
            return [_c("stop")]
        if has("stand up", "get up", "get back up"):
            return [_c("stand_up")]
        if _is_compound(s):
            return []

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
