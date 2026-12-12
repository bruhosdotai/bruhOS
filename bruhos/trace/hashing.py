"""Canonical JSON + SHA-256 step hashes + Merkle trace_root."""

from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any

from bruhos.schemas import Episode, Step


def canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def step_hash(step: Step, prev: str) -> str:
    """Each step commits to the previous one, so reordering or deleting steps changes the root."""
    return sha256_hex(prev.encode() + canonical(step.body()))


def merkle_root(leaves: list[str]) -> str:
    if not leaves:
        return sha256_hex(b"")
    level = [bytes.fromhex(h) for h in leaves]
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [hashlib.sha256(level[i] + level[i + 1]).digest() for i in range(0, len(level), 2)]
    return level[0].hex()


def _compute_step_hashes(ep: Episode) -> tuple[list[str], str]:
    prev = sha256_hex(canonical({"episode_id": ep.episode_id, "instruction": ep.instruction,
                                 "skillpack_hash": ep.skillpack_hash}))
    hashes: list[str] = []
    for s in ep.steps:
        h = step_hash(s, prev)
        hashes.append(h)
        prev = h
    return hashes, merkle_root(hashes)


def seal(ep: Episode) -> str:
    """Fill step hashes and the episode trace_root. Returns trace_root."""
    hashes, root = _compute_step_hashes(ep)
    for s, h in zip(ep.steps, hashes):
        s.hash = h
    ep.trace_root = root
    return ep.trace_root


def verify_episode(ep: Episode) -> bool:
    expected_hashes, expected_root = _compute_step_hashes(ep)
    if not isinstance(ep.trace_root, str) or not hmac.compare_digest(expected_root, ep.trace_root):
        return False
    return all(
        isinstance(s.hash, str) and hmac.compare_digest(exp, s.hash)
        for s, exp in zip(ep.steps, expected_hashes)
    )
