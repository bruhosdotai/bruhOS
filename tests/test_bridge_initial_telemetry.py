"""observe() must not invent an upright IMU before the first telemetry.basic.

The bridge body starts with empty telemetry, so a bridge that answers
profile.describe before its first telemetry event (or sends telemetry on a
slower cadence than commands) made observe() report pitch/roll 0 and
fallen=False for a robot that may already be on the floor. The runtime's
initial-fall recovery and every skill's fall check trust that reading.
Fail closed until the first telemetry.basic arrives, like a disconnect.
"""
import json
import threading
import time

import pytest

pytest.importorskip("websockets")
from websockets.sync.server import serve  # noqa: E402

from bruhos.body.eliza_bridge import BridgeError, ElizaBridgeBody  # noqa: E402


def test_observe_before_first_telemetry_fails_closed():
    release_telemetry = threading.Event()

    def handle(ws):
        ws.send(json.dumps({"type": "event", "event": "session.hello", "data": {}}))
        for raw in ws:
            msg = json.loads(raw)
            data = {"profile": {"actions": {"groups": {}}}} \
                if msg["command"] == "profile.describe" else {}
            ws.send(json.dumps({"type": "response", "request_id": msg["request_id"],
                                "ok": True, "data": data}))
            if msg["command"] == "profile.describe":
                # Telemetry lags the command channel; the robot is fallen.
                release_telemetry.wait(5)
                ws.send(json.dumps({"type": "event", "event": "telemetry.basic",
                                    "data": {"imu_roll": 0.0, "imu_pitch": 0.9}}))

    with serve(handle, "127.0.0.1", 0) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        body = ElizaBridgeBody({
            "body": {"url": f"ws://127.0.0.1:{server.socket.getsockname()[1]}",
                     "fall_deg": 28.0},
            "actions": {},
        })
        try:
            with pytest.raises(BridgeError, match="telemetry"):
                body.observe()
            release_telemetry.set()
            deadline = time.monotonic() + 2
            while True:
                try:
                    obs = body.observe()
                    break
                except BridgeError:
                    if time.monotonic() > deadline:
                        raise
                    time.sleep(0.01)
            assert obs.imu.fallen and obs.imu.fell_forward
        finally:
            release_telemetry.set()
            body.close()
