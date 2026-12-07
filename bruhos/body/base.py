"""Body interface. Skills are written once against these primitives and run on sim or hardware."""

from __future__ import annotations

from abc import ABC, abstractmethod

from bruhos.schemas import Observation


def parse_forward_sign(value) -> int:
    """Validate a ``forward_sign`` config value.

    Only ``1`` and ``-1`` are meaningful: the sign flips the pitch axis when
    the IMU board is mounted reversed. ``0`` silently kills pitch-based fall
    detection (``MPU6050.read`` multiplies pitch by it, so pitch is always
    0), ``2``/``-2`` double the pitch (falls trigger at half the tilt), and
    ``int()`` truncation turns ``0.5`` into ``0``. Reject everything else
    at load instead of misreporting falls.
    """
    if isinstance(value, bool) or value is None:
        raise ValueError("[body] forward_sign must be 1 or -1")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("[body] forward_sign must be 1 or -1") from None
    if number not in (1.0, -1.0):
        raise ValueError("[body] forward_sign must be 1 or -1")
    return int(number)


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
