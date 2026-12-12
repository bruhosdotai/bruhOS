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


def parse_timeout_s(value: Any) -> float:
    """Validate a configured ``timeout_s``: one bridge round-trip's wait.

    Every ``_send`` waits up to ``timeout_s`` for the bridge's reply, so the
    timeout must be a finite number of seconds greater than zero: 0, a
    negative, or NaN makes ``Event.wait`` return immediately and every
    command fail with a misleading "no response from bridge"; a non-numeric
    value crashes body load with a bare ``float()`` traceback instead.
    """
    try:
        timeout = float(value) if not isinstance(value, bool) else math.nan
    except (TypeError, ValueError, OverflowError):
        timeout = math.nan
    if not (math.isfinite(timeout) and timeout > 0.0):
        raise ValueError(
            f"timeout_s must be a positive finite number of seconds, got {value!r}"
        )
    return timeout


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
