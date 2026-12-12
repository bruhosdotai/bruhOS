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


def validate_turn_step_deg(value: Any) -> float:
    """A turn primitive must rotate a positive, finite amount within one revolution.

    ``_scan`` divides 360 by this value: 0 or NaN crashes the skill, and a
    negative, infinite or >360 step silently turns zero times while reporting
    that a full scan found nothing.
    """
    if isinstance(value, bool):
        raise ValueError(f"turn_step_deg must be a number in (0, 360], got {value!r}")
    try:
        step = float(value)
    except (TypeError, ValueError) as e:
        raise ValueError(f"turn_step_deg must be a number in (0, 360], got {value!r}") from e
    if not math.isfinite(step) or not 0 < step <= 360:
        raise ValueError(f"turn_step_deg must be a number in (0, 360], got {value!r}")
    return step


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
