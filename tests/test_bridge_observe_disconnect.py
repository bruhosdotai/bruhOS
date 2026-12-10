"""A disconnected eliza bridge must not keep reporting its last telemetry as current.

``act()`` already refuses to move once the reader thread has set ``_closed``,
but ``observe()`` ignored the flag and replayed the frozen telemetry/entities
forever: upright IMU, objects still in view, holding unchanged. Skills then
planned and scanned against a fabricated present -- and a fall after the
disconnect could never be seen. Fail like a dead camera instead of certifying
stale state.
"""

import threading

import pytest

from bruhos.body.eliza_bridge import BridgeError, ElizaBridgeBody


def _body():
    body = ElizaBridgeBody.__new__(ElizaBridgeBody)
    body._closed = threading.Event()
    body._telemetry = {"imu_roll": 0.0, "imu_pitch": 0.0}
    body._entities = [{"label": "red block", "x": 0.5, "y": 0.0}]
    body.frame = 0
    body.fall_deg = 55.0
    body.forward_sign = 1
    body.holding = None
    return body


def test_observe_while_connected_reports_telemetry():
    obs = _body().observe()
    assert not obs.imu.fallen
    assert [o.name for o in obs.objects] == ["red_block"]


def test_observe_after_disconnect_raises_instead_of_replaying_stale_telemetry():
    body = _body()
    body._closed.set()  # reader thread exited: socket dropped or close() called
    with pytest.raises(BridgeError, match="closed"):
        body.observe()
