"""Perception geometry config: an impossible camera or line band fails at
startup instead of inverting bearings/distances or reading the wrong rows."""

import math

import pytest

from bruhos.body.perception import CameraModel, LineDetector


def test_camera_rejects_impossible_geometry():
    for kw in ({"width": 0}, {"height": -480}, {"hfov_deg": 0}, {"hfov_deg": 180},
               {"hfov_deg": 200}, {"hfov_deg": math.nan}, {"width": True}):
        with pytest.raises(ValueError):
            CameraModel(**kw)


def test_camera_bearing_and_distance_signs():
    cam = CameraModel()
    assert cam.bearing(480) < 0          # right of centre reads right
    assert cam.distance(100, 0.04) > 0
    assert cam.distance(math.inf, 0.04) is None
    assert cam.distance(100, math.nan) is None
    assert cam.distance(100, -0.04) is None


def test_line_detector_rejects_impossible_band_and_threshold():
    for kw in ({"band": 0}, {"band": 1.5}, {"band": -0.5}, {"band": math.nan},
               {"threshold": -1}, {"threshold": 256}, {"threshold": True}):
        with pytest.raises(ValueError):
            LineDetector(**kw)
    LineDetector(band=1.0, threshold=255)
