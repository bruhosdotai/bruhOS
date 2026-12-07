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


def parse_positive_number(value: Any, field: str, maximum: float | None = None) -> float:
    """Validate one ``[body]`` numeric setting that must be a finite number > 0.

    ``turn_step_deg`` divides 360 in the skill scan loop (``_scan``), so a
    zero value crashes every scan skill with ZeroDivisionError, NaN crashes
    with ValueError from ``int(nan)``, and a negative or infinite value
    silently turns zero times yet reports "not found after full scan".
    A non-numeric value crashes body load with a bare ``float()`` traceback
    instead. Booleans are not numbers here either. When ``maximum`` is
    given, values above it are also rejected: a step larger than a full
    revolution (``turn_step_deg`` > 360) makes ``int(360 / step)`` zero, so
    ``_scan`` turns zero times yet still reports "not found after full
    scan" — the same silent failure this validation removes for the
    negative/infinite cases.
    """
    try:
        number = float(value) if not isinstance(value, bool) else math.nan
    except (TypeError, ValueError, OverflowError):
        number = math.nan
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"[body] {field} must be a finite number greater than 0, got {value!r}")
    if maximum is not None and number > maximum:
        raise ValueError(
            f"[body] {field} must be a finite number greater than 0 and at most {maximum:g}, "
            f"got {value!r}"
        )
    return number
