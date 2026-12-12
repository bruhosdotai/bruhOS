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
    # An excluded object ("a block that is not red", "any block except the
    # red one", "the box, not the red block") names what to avoid, so its
    # color/noun must not become the target.
    excluded: set[int] = set()
    i = 0
    while i < len(words):
        if words[i] in ("not", "except", "never"):
            step = 1
        elif words[i] == "but" and any(w in ("any", "anything") for w in words[:i]):
            # "any block but the red one": bare "but" after any/anything.
            step = 1
        elif words[i:i + 2] in (["other", "than"], ["anything", "but"], ["rather", "than"]):
            step = 2
        elif (words[i] in ("don", "isn", "aren", "doesn", "can", "won", "hasn",
                           "haven", "wasn", "weren", "couldn", "shouldn", "wouldn")
              and words[i + 1:i + 2] == ["t"]):
            # n't contractions tokenize as e.g. isn + t ("isn't red").
            step = 2
        else:
            i += 1
            continue
        j = i + step
        # "except for the red one", "do not grab the red block, grab the
        # blue one": a filler/verb between the marker and the excluded
        # object does not make that object the target.
        while j < len(words) and words[j] in ("for", "to", "grab", "pick", "up", "take",
                                              "get", "hold", "kick", "walk", "go", "find",
                                              "look", "face", "turn", "approach", "come"):
            j += 1
        while j < len(words) and words[j] in ("the", "a", "an", "any"):
            j += 1
        while True:
            while j < len(words) and words[j] in ("the", "a", "an", "any"):
                j += 1
            if j < len(words) and words[j] in COLORS:
                excluded.add(j)
                j += 1
            if j < len(words) and words[j] in NOUNS:
                excluded.add(j)
                j += 1
            # "not red or blue": the exclusion continues over "or".
            if j < len(words) and words[j] == "or":
                j += 1
                continue
            break
        i = max(j, i + step)
    kept = [w for k, w in enumerate(words) if k not in excluded]
    color = next((w for w in kept if w in COLORS), None)
    nouns = [NOUNS[w] for w in kept if w in NOUNS]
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
