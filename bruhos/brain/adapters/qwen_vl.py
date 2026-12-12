"""Qwen-VL planner served locally, e.g. ``vllm serve Qwen/Qwen2.5-VL-7B-Instruct``.

Same schema as the OpenAI adapter; optionally attaches one camera frame as an image part.
The observation JSON stays the primary input — the frame is context, not the control signal.
"""

from __future__ import annotations

import base64
import json
from typing import Any, Callable

from bruhos.schemas import Observation

from .openai import OpenAICompatPlanner


def frame_data_url(frame: bytes) -> str:
    if frame.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif frame.startswith(b"RIFF") and frame[8:12] == b"WEBP":
        mime = "image/webp"
    elif frame.startswith((b"GIF87a", b"GIF89a")):
        mime = "image/gif"
    else:
        mime = "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(frame).decode()


class QwenVLPlanner(OpenAICompatPlanner):
    name = "qwen_vl"

    def __init__(self, base_url: str = "http://127.0.0.1:8000/v1", model: str = "Qwen/Qwen2.5-VL-7B-Instruct",
                 api_key: str = "EMPTY", frame_provider: Callable[[], bytes | None] | None = None, **kw: Any):
        super().__init__(base_url=base_url, model=model, api_key=api_key, **kw)
        self.frame_provider = frame_provider

    def user_content(self, instruction: str, obs: Observation) -> Any:
        text = json.dumps({"instruction": instruction, "observation": obs.to_dict()})
        jpeg = self.frame_provider() if self.frame_provider else None
        if not jpeg:
            return text
        return [{"type": "image_url", "image_url": {"url": frame_data_url(jpeg)}},
                {"type": "text", "text": text}]
        
