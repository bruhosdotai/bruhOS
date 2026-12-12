"""The rules planner takes no settings; make_planner must not drop them silently.

Every other planner rejects an unknown [brain] key through its __init__
signature, but the rules branch ignored **cfg entirely: a config with
name = "rules" plus base_url/model (the commented lfm3_omni example in
configs/tonypi.toml, with only the endpoint uncommented) ran the offline
rules brain while the operator believed a model endpoint was in use.
"""

import pytest

from bruhos.brain import make_planner


def test_rules_planner_without_settings_still_builds():
    assert make_planner("rules").name == "rules"


@pytest.mark.parametrize("cfg", [
    {"base_url": "http://127.0.0.1:8080/v1"},
    {"model": "lfm3-omni"},
    {"modle": "typo"},
    {"base_url": "http://127.0.0.1:8080/v1", "model": "lfm3-omni"},
])
def test_rules_planner_rejects_settings_instead_of_ignoring_them(cfg):
    with pytest.raises(TypeError, match="rules planner takes no settings"):
        make_planner("rules", **cfg)


def test_rejection_names_the_offending_settings():
    with pytest.raises(TypeError, match="base_url, model"):
        make_planner("rules", model="m", base_url="http://127.0.0.1:8080/v1")
