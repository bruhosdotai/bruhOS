"""A blank brain name is a misconfiguration, not a request for the rules brain."""

import pytest

from bruhos.cli import _brain


@pytest.mark.parametrize("name,cfg", [
    ("", {}),
    ("   ", {}),
    (None, {"brain": {"name": ""}}),
    (None, {"brain": {"name": "  "}}),
    (None, {"brain": {"name": False}}),
    (None, {"brain": {"name": 0}}),
])
def test_blank_brain_name_is_not_silently_defaulted(name, cfg):
    with pytest.raises(ValueError, match="brain name"):
        _brain(name, cfg)


def test_absent_brain_name_still_defaults_to_rules():
    assert _brain(None, {}).name == "rules"
    assert _brain(None, {"brain": {}}).name == "rules"


def test_named_and_padded_brain_names_still_work():
    assert _brain("rules", {}).name == "rules"
    assert _brain(None, {"brain": {"name": " rules "}}).name == "rules"
    # An explicit --brain still wins over the configured name.
    assert _brain("rules", {"brain": {"name": "openai"}}).name == "rules"
