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


def parse_walk_number(value: Any, field: str) -> float:
    """Validate one eliza ``[walk]`` numeric setting.

    The bridge receives these numbers as JSON, so a setting must be a
    finite number: a non-numeric value crashes body load with a bare
    ``float()``/``int()`` traceback instead, and NaN/Inf load fine but
    serialize as ``NaN``/``Infinity`` — invalid JSON the bridge cannot
    parse — so every motion command then fails with a misleading
    "no response from bridge". Booleans are not numbers here either.
    """
    try:
        number = float(value) if not isinstance(value, bool) else math.nan
    except (TypeError, ValueError, OverflowError):
        number = math.nan
    if not math.isfinite(number):
        raise ValueError(f"[walk] {field} must be a finite number, got {value!r}")
    return number
