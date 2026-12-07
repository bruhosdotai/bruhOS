"""CameraModel must fail fast on degenerate geometry.

hfov_deg=0 makes tan(0)=0, so focal_px divides by zero (and bearing() /
distance() crash with it) the first time a frame is processed — a config
typo in configs/*.toml only surfaces mid-run on the robot. width=0 makes
focal_px 0.0, so bearing() divides by zero. Construction must reject the
degenerate values with a clear ValueError instead.
"""

import pytest

from bruhos.body.perception import CameraModel


def test_zero_hfov_rejected_at_construction():
    with pytest.raises(ValueError):
        CameraModel(hfov_deg=0)


def test_negative_hfov_rejected_at_construction():
    with pytest.raises(ValueError):
        CameraModel(hfov_deg=-10)


def test_hfov_at_or_above_180_rejected_at_construction():
    with pytest.raises(ValueError):
        CameraModel(hfov_deg=180)


def test_zero_width_rejected_at_construction():
    with pytest.raises(ValueError):
        CameraModel(width=0)


def test_zero_height_rejected_at_construction():
    with pytest.raises(ValueError):
        CameraModel(height=0)


def test_nan_width_rejected_at_construction():
    # nan <= 0 is False, so a bare positivity check lets NaN through and
    # focal_px/bearing() silently return NaN instead of failing fast.
    with pytest.raises(ValueError):
        CameraModel(width=float("nan"))


def test_nan_height_rejected_at_construction():
    with pytest.raises(ValueError):
        CameraModel(height=float("nan"))


def test_valid_geometry_unchanged():
    model = CameraModel(640, 480, 62.0)
    assert model.focal_px > 0
    assert model.bearing(320.0) == pytest.approx(0.0)
    assert model.distance(100, 0.04) is not None
