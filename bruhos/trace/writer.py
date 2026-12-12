"""Local trace layout: ``<root>/<episode_id>/episode.json`` + ``steps.jsonl``."""

from __future__ import annotations

import json
import os
from pathlib import Path

from bruhos.schemas import Episode, Step


class TraceWriter:
    def __init__(self, root: str | Path = "traces"):
        self.root = Path(root)

    def write(self, ep: Episode) -> Path:
        d = self.root / ep.episode_id
        # A linked episode directory (or linked trace file inside a real one)
        # would redirect the writes outside the trace root, truncating
        # whatever steps.jsonl/episode.json the link points at. The dashboard
        # already refuses to read linked traces; refuse to write them too.
        # The root itself may be a link: that is the operator's own choice.
        is_junction = getattr(os.path, "isjunction", lambda p: False)
        if d.is_symlink() or is_junction(d):
            raise ValueError(f"refusing to write trace through linked episode directory: {d}")
        d.mkdir(parents=True, exist_ok=True)
        for name in ("steps.jsonl", "episode.json"):
            target = d / name
            # A hardlink is neither symlink nor junction, but opening it "w"
            # truncates the shared inode just the same: refuse nlink > 1.
            if target.is_symlink() or is_junction(target) or \
                    (target.exists() and target.stat().st_nlink > 1):
                raise ValueError(f"refusing to write trace through linked file: {target}")
        with (d / "steps.jsonl").open("w") as f:
            for s in ep.steps:
                f.write(json.dumps(s.to_dict(), sort_keys=True) + "\n")
        (d / "episode.json").write_text(json.dumps(ep.header(), indent=2, sort_keys=True) + "\n")
        return d


def load_episode(path: str | Path) -> Episode:
    d = Path(path)
    h = json.loads((d / "episode.json").read_text())
    steps = []
    with (d / "steps.jsonl").open() as f:
        for line in f:
            s = json.loads(line)
            steps.append(Step(index=s["index"], t=s["t"], call=s["call"], outcome=s["outcome"],
                              obs_before=s["obs_before"], obs_after=s["obs_after"],
                              kind=s["kind"], hash=s["hash"]))
    return Episode(
        episode_id=h["episode_id"], instruction=h["instruction"], brain=h["brain"], body=h["body"],
        started_at=h["started_at"], plan=h["plan"], steps=steps, success=h["success"],
        recoveries=h["recoveries"], falls=h["falls"], ended_at=h["ended_at"], end_reason=h["end_reason"],
        skillpack_hash=h["skillpack_hash"], brain_version=h["brain_version"], trace_root=h["trace_root"],
    )
