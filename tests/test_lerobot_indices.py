"""LeRobot frame indices must be non-negative ints, as declared in LEROBOT_FEATURES.

episode_index/start_index were copied into frames unchecked, so a negative,
fractional, boolean, NaN/inf or string index silently produced frames whose
episode_index/index violate the declared int64 dtype (and the non-negative
index convention of the LeRobot dataset layout) instead of failing fast.
"""

import math

import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.sim.kinematic import SimBody
from bruhos.trace import to_lerobot_frames


def _episode():
    return Runtime(SimBody(), RulesPlanner()).run("Put the red one in the box.")


@pytest.mark.parametrize("bad", [-1, 1.5, True, math.nan, math.inf, "3", None])
def test_invalid_episode_index_rejected(bad):
    with pytest.raises(ValueError):
        to_lerobot_frames(_episode(), episode_index=bad)


@pytest.mark.parametrize("bad", [-5, 2.5, False, math.nan, math.inf, "0", None])
def test_invalid_start_index_rejected(bad):
    with pytest.raises(ValueError):
        to_lerobot_frames(_episode(), start_index=bad)


def test_valid_indices_still_offset_frames():
    frames = to_lerobot_frames(_episode(), episode_index=3, start_index=10)
    assert [f["episode_index"] for f in frames] == [3] * len(frames)
    assert [f["index"] for f in frames] == list(range(10, 10 + len(frames)))
