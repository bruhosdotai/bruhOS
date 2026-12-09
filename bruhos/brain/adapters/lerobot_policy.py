"""LeRobot policy-service adapter — interface in v0.1.

Talks to a policy server over HTTP: ``POST {url}`` with ``{"instruction", "observation"}`` and
expects skill JSON back (``{"plan": [...]}``). Policies that emit continuous actions are for arms
(v0.3, SO-ARM101 / NexArm) and are rejected here by the shared guard.
"""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlsplit

from bruhos.brain.base import Planner, parse_plan
from bruhos.schemas import Observation, SkillCall

from .openai import Transport, http_post


def _endpoint_label(url: str) -> str:
    """Scheme/host/port/path only: ``version`` lands in the episode header,
    which traces persist and the IPFS/chain sinks publish, so URL userinfo
    and query/fragment (the only credential channel this adapter has) must
    never ride along."""
    u = urlsplit(url)
    host = u.hostname or ""
    if ":" in host:                     # IPv6 literal
        host = f"[{host}]"
    try:
        port = f":{u.port}" if u.port else ""
    except ValueError:                  # invalid port in the configured URL
        port = ""
    return f"{u.scheme}://{host}{port}{u.path}" if u.scheme else host


class LeRobotPolicyPlanner(Planner):
    name = "lerobot_policy"

    def __init__(self, url: str = "http://127.0.0.1:8100/plan", timeout: float = 10.0,
                 transport: Transport | None = None):
        self.url = url
        self.timeout = timeout
        self.transport = transport or http_post
        self.version = f"lerobot_policy:{_endpoint_label(url)}"

    def plan(self, instruction: str, obs: Observation, catalog: list[dict[str, Any]]) -> list[SkillCall]:
        body = json.dumps({"instruction": instruction, "observation": obs.to_dict(), "skills": catalog}).encode()
        raw = self.transport(self.url, {"Content-Type": "application/json"}, body, self.timeout)
        return parse_plan(raw)
