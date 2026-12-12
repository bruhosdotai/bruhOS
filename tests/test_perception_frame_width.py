"""Bearing/distance must use the actual frame width, not the configured one.

TonyPi asks the camera for the configured size, but a camera may deliver a
different resolution anyway. The detector then read pixel coordinates from,
say, a 1280-wide frame through a 640-wide pinhole model: an object dead
centre of the frame reported a ~-31 degree bearing (hard right) and half its
real distance, so look_at/walk_toward steered away from a centred target.
"""

import math
import sys
import types

from bruhos.body.perception import CameraModel, ColorBlobDetector


def test_centre_of_frame_is_zero_bearing_at_any_frame_width():
    cam = CameraModel(width=640, height=480, hfov_deg=62.0)
    assert cam.bearing(320) == 0.0                 # configured width, unchanged
    assert cam.bearing(640, frame_width=1280) == 0.0
    assert cam.bearing(160, frame_width=320) == 0.0


def test_distance_scales_with_frame_width():
    cam = CameraModel(width=640, height=480, hfov_deg=62.0)
    # Same angular size: 80 px in a 1280 frame == 40 px in a 640 frame.
    assert cam.distance(80, 0.04, frame_width=1280) == cam.distance(40, 0.04)


class _Mask:
    def __ior__(self, other):
        return self


def _fake_cv2_numpy(monkeypatch):
    """Minimal cv2/numpy stand-ins: one red blob centred in a 1280-wide frame."""
    cv2 = types.SimpleNamespace(
        COLOR_BGR2HSV=1, MORPH_OPEN=2, RETR_EXTERNAL=3, CHAIN_APPROX_SIMPLE=4,
        GaussianBlur=lambda frame, k, s: frame,
        cvtColor=lambda frame, code: frame,
        inRange=lambda hsv, lo, hi: _Mask(),
        morphologyEx=lambda mask, op, kernel: mask,
        findContours=lambda mask, mode, method: ([object()], None),
        contourArea=lambda c: 6400.0,
        boundingRect=lambda c: (600, 200, 80, 80),   # centre x=640 of 1280
    )
    np = types.SimpleNamespace(
        uint8="uint8",
        zeros=lambda shape, dtype: _Mask(),
        ones=lambda shape, dtype: _Mask(),
        array=lambda v: v,
    )
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    monkeypatch.setitem(sys.modules, "numpy", np)


def test_detector_reads_pixels_in_the_delivered_frame(monkeypatch):
    _fake_cv2_numpy(monkeypatch)
    detector = ColorBlobDetector(camera=CameraModel(width=640, height=480, hfov_deg=62.0),
                                 hsv={"red": [((0, 0, 0), (1, 1, 1))]})
    frame = types.SimpleNamespace(shape=(480, 1280, 3))
    (det,) = detector.detect(frame)
    assert det.bearing_deg == 0.0                  # dead centre, not hard right
    focal = 640 / math.tan(math.radians(31.0))
    assert det.distance_m == round(0.04 * focal / 80, 3)
