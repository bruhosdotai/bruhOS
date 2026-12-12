"""MPU6050 tilt must be reported in the robot frame for both board mountings."""

from bruhos.body.imu import ACCEL_SCALE, ACCEL_XOUT_H, MPU6050


class FakeBus:
    def __init__(self, accel_g):
        self.raw = [round(a * ACCEL_SCALE) for a in accel_g]

    def read_i2c_block_data(self, addr, reg, n):
        v = self.raw[(reg - ACCEL_XOUT_H) // 2] & 0xFFFF
        return [v >> 8, v & 0xFF]


def _read(accel_g, forward_sign):
    imu = MPU6050.__new__(MPU6050)
    imu.bus, imu.addr = FakeBus(accel_g), 0x68
    imu.fall_deg, imu.forward_sign = 55.0, forward_sign
    return imu.read()


def test_reversed_mounting_reports_same_roll_and_pitch():
    # Physical tilt roll=+30, pitch=+20. A board mounted reversed (yaw 180)
    # reads the same tilt with sensor x/y negated and forward_sign=-1.
    normal = _read((-0.364, 0.500, 0.866), forward_sign=1)
    reversed_ = _read((0.364, -0.500, 0.866), forward_sign=-1)
    assert (normal.roll_deg, normal.pitch_deg) == (30.0, 20.0)
    assert (reversed_.roll_deg, reversed_.pitch_deg) == (30.0, 20.0)


def test_reversed_mounting_sideways_fall_keeps_roll_sign():
    # Lying on its left side: roll=+80 either way round.
    normal = _read((0.0, 0.985, 0.174), forward_sign=1)
    reversed_ = _read((0.0, -0.985, 0.174), forward_sign=-1)
    assert normal.fallen and reversed_.fallen
    assert normal.roll_deg == reversed_.roll_deg
    assert abs(normal.roll_deg - 80.0) < 0.1
