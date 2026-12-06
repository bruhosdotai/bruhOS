"""ColorBlobDetector shape labels: a round blob is a ball, a square one a block.

Regression test: the detector used to label every blob "block", so a yellow
ball on the table was reported as "yellow_block" and Observation.find()
never matched "yellow_ball" / "ball" on hardware (the sim labels the same
ball "ball", and the eval prompts ask for it).
"""

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from bruhos.body.perception import ColorBlobDetector
from bruhos.schemas import Observation

YELLOW = (0, 255, 255)  # BGR yellow, inside the detector's yellow HSV range
RED = (0, 0, 255)  # BGR red, inside the detector's red HSV range


def make_frame(draw):
    frame = np.full((480, 640, 3), (30, 30, 30), np.uint8)
    draw(frame)
    return frame


def detect_one(draw):
    return ColorBlobDetector().detect(make_frame(draw))


def test_yellow_circle_is_a_ball():
    dets = detect_one(lambda f: cv2.circle(f, (200, 200), 60, YELLOW, -1))
    assert [d.name for d in dets] == ["yellow_ball"]


def test_red_square_stays_a_block():
    dets = detect_one(lambda f: cv2.rectangle(f, (400, 140), (520, 260), RED, -1))
    assert [d.name for d in dets] == ["red_block"]


def test_small_yellow_circle_is_still_a_ball():
    # Near the min-area edge (r=10, area ~318 vs min_area_px 300): circularity
    # measures ~0.86, just above the 0.84 threshold.
    dets = detect_one(lambda f: cv2.circle(f, (200, 200), 10, YELLOW, -1))
    assert [d.name for d in dets] == ["yellow_ball"]


def test_rotated_square_stays_a_block():
    pts = np.array([[460, 140], [520, 200], [460, 260], [400, 200]], np.int32)
    dets = detect_one(lambda f: cv2.fillPoly(f, [pts], RED))
    assert [d.name for d in dets] == ["red_block"]


def test_observation_finds_the_ball_by_name():
    dets = detect_one(lambda f: cv2.circle(f, (200, 200), 60, YELLOW, -1))
    obs = Observation(t=0.0, frame=1, objects=dets)
    assert obs.find("yellow_ball") is not None
    assert obs.find("ball") is not None
    assert obs.find("yellow_block") is None


def test_circularity_threshold_sits_between_shapes():
    # Probe numbers (synthetic frames through the real pipeline):
    # circles 0.86-0.90, squares/rectangles 0.71-0.82.
    assert 0.82 < ColorBlobDetector().ball_circularity < 0.86
