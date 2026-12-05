from bruhos.body.imu import ACCEL_XOUT_H, MPU6050


class _FakeBus:
    def __init__(self, words):
        self.words = words

    def read_i2c_block_data(self, addr, reg, length):
        v = self.words[(reg - ACCEL_XOUT_H) // 2] & 0xFFFF
        return [v >> 8, v & 0xFF]


def _imu(words):
    # Bypass __init__: it opens real I2C hardware via smbus2.
    imu = MPU6050.__new__(MPU6050)
    imu.bus, imu.addr = _FakeBus(words), 0x68
    imu.fall_deg, imu.forward_sign = 55.0, 1
    return imu


def test_zero_accelerometer_vector_is_fallen_not_upright():
    reading = _imu([0, 0, 0]).read()
    assert reading.fallen


def test_upright_gravity_vector_is_not_fallen():
    reading = _imu([0, 0, 16384]).read()          # az = +1g
    assert (reading.roll_deg, reading.pitch_deg, reading.fallen) == (0.0, 0.0, False)


def test_sideways_gravity_vector_is_still_fallen():
    reading = _imu([0, 16384, 0]).read()          # ay = +1g: roll 90 degrees
    assert reading.roll_deg == 90.0 and reading.fallen
