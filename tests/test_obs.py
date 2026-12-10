import math

from bruhos.schemas import Detection, Observation


def test_find_skips_zero_or_nonfinite_confidence():
    ghost = Detection("block", "red", bearing_deg=0.0, distance_m=0.2, confidence=0.0)
    nan_ghost = Detection("block", "red", bearing_deg=1.0, distance_m=0.25, confidence=math.nan)
    real = Detection("block", "red", bearing_deg=5.0, distance_m=0.3, confidence=0.9)
    obs = Observation(t=0.0, frame=1, objects=[ghost, nan_ghost, real])
    assert obs.find("red_block") is real
    assert Observation(t=0.0, frame=1, objects=[ghost]).find("red_block") is None


def test_find_treats_nonfinite_distance_as_unknown():
    nan_hit = Detection("block", "red", bearing_deg=0.0, distance_m=math.nan, confidence=0.9)
    real = Detection("block", "red", bearing_deg=5.0, distance_m=0.3, confidence=0.9)
    assert Observation(t=0.0, frame=1, objects=[nan_hit, real]).find("red_block") is real
    assert Observation(t=0.0, frame=1, objects=[real, nan_hit]).find("red_block") is real
