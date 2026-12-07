"""Body interface. Skills are written once against these primitives and run on sim or hardware."""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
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


def parse_fall_deg(value: Any) -> float:
    """Validate a configured ``fall_deg``: the tilt angle that counts as fallen.

    ``fallen`` is ``abs(pitch) > fall_deg or abs(roll) > fall_deg`` where pitch
    and roll come from ``atan2``, so they always lie in [-180, 180]: a
    non-finite, zero/negative, or >= 180 threshold silently disables fall
    detection (NaN or >= 180 never trigger; <= 0 triggers on any nonzero
    tilt), and a non-numeric value crashes body load with a bare ``float()``
    traceback instead. Booleans are not numbers here either.
    """
    try:
        number = float(value) if not isinstance(value, bool) else math.nan
    except (TypeError, ValueError, OverflowError):
        number = math.nan
    if not math.isfinite(number) or number <= 0 or number >= 180:
        raise ValueError(
            f"[body] fall_deg must be a finite number greater than 0 and less than 180, got {value!r}"
        )
    return number
