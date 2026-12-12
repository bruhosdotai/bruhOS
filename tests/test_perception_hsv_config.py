"""HSV calibration from operator config must fail at load, not inside detect().

On main a malformed [perception] hsv either crashed observe() (non-dict /
wrong-shaped ranges, via .items()/np.array in detect) or silently blinded
the robot: an inverted range (lo > hi) or a hue past OpenCV's 0..180 gamut
produces an empty mask forever, so that color is simply never seen and
every skill targeting it scans and fails with nothing pointing at config.
"""

import math

import pytest

from bruhos.body.perception import DEFAULT_HSV, ColorBlobDetector


def test_default_and_toml_shaped_calibration_construct():
    ColorBlobDetector()
    # TOML has no tuples: configs/*.toml hsv arrives as nested lists.
    ColorBlobDetector(hsv={"red": [[[0, 120, 70], [10, 255, 255]],
                                   [[170, 120, 70], [180, 255, 255]]]})
    ColorBlobDetector(hsv=DEFAULT_HSV)


@pytest.mark.parametrize("hsv", [
    {},                                                     # no colors at all
    [("red", [((0, 120, 70), (10, 255, 255))])],            # not a mapping
    {"red": []},                                            # no ranges
    {"red": [(0, 120, 70)]},                                # range is not a pair
    {"red": [((0, 120), (10, 255, 255))]},                  # lo is not H,S,V
    {"red": [((10, 120, 70), (0, 255, 255))]},              # inverted hue
    {"red": [((0, 200, 70), (10, 100, 255))]},              # inverted saturation
    {"red": [((0, 120, 70), (190, 255, 255))]},             # hue past OpenCV gamut
    {"red": [((0, 120, 70), (10, 256, 255))]},              # saturation past gamut
    {"red": [((-1, 120, 70), (10, 255, 255))]},             # negative bound
    {"red": [((0, 120, math.nan), (10, 255, 255))]},        # NaN bound
    {"red": [((0, 120, True), (10, 255, 255))]},            # bool is not a bound
    {"": [((0, 120, 70), (10, 255, 255))]},                 # unnamed color
])
def test_malformed_hsv_is_rejected_at_load(hsv):
    with pytest.raises(ValueError, match="hsv"):
        ColorBlobDetector(hsv=hsv)


@pytest.mark.parametrize("kw", [
    {"size_m": 0}, {"size_m": -0.04}, {"size_m": math.inf}, {"size_m": True},
    {"min_area_px": -1}, {"min_area_px": math.nan},
])
def test_impossible_detector_geometry_is_rejected(kw):
    # size_m <= 0 made every distance <= 0, so walk_toward reported
    # "reached" without moving; a negative min_area admits noise blobs.
    with pytest.raises(ValueError):
        ColorBlobDetector(**kw)
