"""ColorBlobDetector HSV config: a malformed [perception].hsv range from TOML must
fail at construction, not crash detect() mid-run with a cryptic OpenCV error."""

import math

import numpy as np
import pytest

from bruhos.body.perception import ColorBlobDetector


MALFORMED = [
    {"red": [((0, 120, 70),)]},                       # range missing hi
    {"red": "garbage"},                                # string instead of ranges
    {"red": [(("a", "b", "c"), ("d", "e", "f"))]},     # non-numeric bounds
    {"red": [((0, 120), (10, 255))]},                  # bound with 2 channels
    {"red": []},                                        # color with no ranges
    {"red": [((0, 120, 70), (10, 255, 255)), "oops"]},  # stray entry
    {"red": [((0, 120, 70), (10, 255, True))]},        # bool is not a number
    {"red": [((0, 120, math.nan), (10, 255, 255))]},   # non-finite bound
    {"red": [((0, 120, 70), (10, 255, math.inf))]},    # non-finite bound
    {"red": [((190, 120, 70), (200, 255, 255))]},      # H outside 0..180
    {"red": [((0, 120, 70), (10, 300, 255))]},         # S outside 0..255
    {"red": [((5, 120, 70), (0, 255, 255))]},          # lo H above hi H
    {"red": [((0, 200, 70), (10, 100, 255))]},         # lo S above hi S
    "not-a-dict",                                       # hsv itself not a dict
]


@pytest.mark.parametrize("hsv", MALFORMED)
def test_malformed_hsv_rejected_at_construction(hsv):
    with pytest.raises(ValueError):
        ColorBlobDetector(hsv=hsv)


def test_valid_hsv_accepted():
    ColorBlobDetector()  # defaults
    ColorBlobDetector(hsv={"red": [((0, 120, 70), (10, 255, 255))]})
    ColorBlobDetector(hsv={})  # no colors configured: detector disabled, explicit choice
    ColorBlobDetector(hsv={"red": [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (180, 255, 255))]})


def test_detect_still_finds_blob_with_valid_hsv():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[100:200, 100:200] = (0, 0, 255)  # BGR red block, 100x100 px
    detections = ColorBlobDetector().detect(frame)
    assert len(detections) == 1
    assert detections[0].color == "red"
    assert detections[0].distance_m is not None and detections[0].distance_m > 0


def test_detect_blank_frame_returns_no_detections():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    assert ColorBlobDetector().detect(frame) == []
