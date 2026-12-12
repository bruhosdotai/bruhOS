import sys
from types import SimpleNamespace

from bruhos.body.imu import MPU6050


class FakeBus:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int, int]] = []
        self.snapshots = [
            [0x00, 0x00, 0x00, 0x00, 0x40, 0x00],
            [0x40, 0x00, 0x00, 0x00, 0x00, 0x00],
        ]

    def write_byte_data(self, addr: int, reg: int, value: int) -> None:
        pass

    def read_i2c_block_data(self, addr: int, reg: int, length: int) -> list[int]:
        self.calls.append((addr, reg, length))
        snapshot = self.snapshots[min(len(self.calls) - 1, 1)]
        offset = reg - 0x3B
        return snapshot[offset : offset + length]


def test_read_uses_one_snapshot_for_all_axes(monkeypatch) -> None:
    bus = FakeBus()
    monkeypatch.setitem(
        sys.modules, "smbus2", SimpleNamespace(SMBus=lambda bus_number: bus)
    )
    reading = MPU6050().read()
    assert reading.roll_deg == 0.0
    assert reading.pitch_deg == 0.0
    assert reading.fallen is False
    assert bus.calls == [(0x68, 0x3B, 6)]
