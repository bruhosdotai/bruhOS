"""Body interface. Skills are written once against these primitives and run on sim or hardware."""

from __future__ import annotations

from abc import ABC, abstractmethod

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


def reject_unknown_config_keys(cfg: dict, known: dict[str, set[str]]) -> None:
    """Reject typo'd keys in the config sections a body reads.

    Bodies read config with ``.get(key, default)``, so an unknown key would
    otherwise be silently ignored while the default runs instead of the
    operator's setting (``[camera] enable = false`` leaving the camera on).
    Sections not in ``known`` belong to the CLI or the other body and are
    left alone; a non-table section is left to the caller's own handling.
    """
    for section, keys in known.items():
        value = cfg.get(section, {})
        if not isinstance(value, dict):
            continue
        unknown = sorted(set(value) - keys)
        if unknown:
            raise ValueError(f"unknown key(s) in [{section}]: {unknown} "
                             f"(valid: {', '.join(sorted(keys))})")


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
