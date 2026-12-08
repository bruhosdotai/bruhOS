"""Unbalanced parentheses in planner shorthand must be rejected, not silently
absorbed into an argument value (e.g. ``walk_toward(red_block))`` used to
parse as target ``"red_block)"``, which no detection ever matches)."""

import pytest

from bruhos.brain.base import parse_plan
from bruhos.schemas import SkillCall, parse_call

POS = {"walk_toward": "target", "kick": "foot"}


@pytest.mark.parametrize("text", [
    "walk_toward(red_block))",
    "walk_toward((red_block)",
    "kick(foot=left))",
    "kick((foot=left)",
    "walk_toward(red_block",
])
def test_unbalanced_parens_rejected(text):
    with pytest.raises(ValueError):
        parse_call(text, POS)


def test_unbalanced_parens_rejected_via_parse_plan():
    assert len(parse_plan('[{"skill": "walk_toward", "args": {}}]')) == 1  # dict form unaffected
    with pytest.raises(ValueError):
        parse_plan('["walk_toward(red_block))"]')


@pytest.mark.parametrize("text,expected", [
    ("walk_toward(red_block)", SkillCall("walk_toward", {"target": "red_block"})),
    ("kick(foot=left)", SkillCall("kick", {"foot": "left"})),
    ("walk_toward ( red_block )", SkillCall("walk_toward", {"target": "red_block"})),
    ("detect", SkillCall("detect", {})),
])
def test_balanced_parens_still_parse(text, expected):
    assert parse_call(text, POS) == expected
