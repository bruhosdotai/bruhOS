"""Body interface. Skills are written once against these primitives and run on sim or hardware."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any

from bruhos.schemas import Observation

PRIMITIVES = (
    "stand",
    "forward",
    "turn_left",
    "turn_right",
    "grab",
    "release",
    "kick_left",
    "kick_right",
    "wave",
    "stand_up_front",
    "stand_up_back",
)


class Body(ABC):
    name: str = "body"
    turn_step_deg: float = 15.0

    @abstractmethod
    def observe(self) -> Observation:
        """Compressed observation of the current state. Never raw video."""

    @abstractmethod
    def act(self, primitive: str) -> bool:
        """Run one primitive to completion. Returns False if the body could not run it."""

    @abstractmethod
    def halt(self) -> None:
        """Stop motion immediately. Must be safe to call from any thread."""

    def close(self) -> None:
        pass


def parse_i2c_address(value: Any) -> int:
    """Validate a configured ``[imu]`` I2C address.

    Accepts the same spellings the old ``int(str(value), 0)`` parse did
    (``"0x68"``, ``104``, ``0x68`` as an int), but a malformed hex string
    used to crash body load with a bare ``ValueError`` traceback, and an
    address outside the 7-bit I2C range (``0x100``, ``-1``) was passed
    straight to the bus. Fail at load with a clear message instead.
    """
    try:
        address = int(str(value), 0)
    except (TypeError, ValueError):
        raise ValueError(
            f"[imu] address must be an I2C address like \"0x68\", got {value!r}"
        )
    if not 0 <= address <= 0x7F:
        raise ValueError(
            f"[imu] address must be a 7-bit I2C address (0x00-0x7f), got {value!r}"
        )
    return address
