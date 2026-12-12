from bruhos.body.tonypi import TonyPiBody
from bruhos.schemas import Imu


class _FallenImu:
    def read(self):
        return Imu(fallen=True)


def test_observe_clears_holding_when_fallen():
    body = TonyPiBody.__new__(TonyPiBody)
    body.frame = 0
    body.cap = None
    body.detector = None
    body.line = None
    body.imu = _FallenImu()
    body.holding = "object"
    obs = body.observe()
    assert obs.imu.fallen
    assert obs.holding is None
    assert body.holding is None
