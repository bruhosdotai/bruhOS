"""Local trace layout: ``<root>/<episode_id>/episode.json`` + ``steps.jsonl``."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

from bruhos.schemas import Episode, Step


class TraceWriter:
    def __init__(self, root: str | Path = "traces"):
        self.root = Path(root)

    def write(self, ep: Episode) -> Path:
        # Serialize everything before touching disk, then replace each file
        # atomically (tmp file in the same directory + os.replace). A write
        # that fails or is interrupted partway -- disk full, process killed,
        # power cut on the robot -- must not truncate a sealed trace that is
        # already on disk, and readers (dashboard, verify) must never see a
        # half-written steps.jsonl or episode.json. The header is replaced
        # last: it is the marker readers scan for, so a new episode only
        # becomes visible once its steps are complete. On a rewrite of an
        # already-sealed episode the old pair is first renamed aside --
        # header first -- so an interruption between the two replaces leaves
        # no episode.json at all (visibly incomplete, skipped by readers)
        # instead of new steps under the old header, and a failure that
        # surfaces as an exception rolls the old pair back into place.
        steps = "".join(json.dumps(s.to_dict(), sort_keys=True) + "\n" for s in ep.steps)
        header = json.dumps(ep.header(), indent=2, sort_keys=True) + "\n"
        d = self.root / ep.episode_id
        d.mkdir(parents=True, exist_ok=True)
        tmps: list[tuple[Path, Path]] = []
        backups: list[tuple[Path, Path]] = []
        replaced: list[Path] = []
        try:
            for name, text in (("steps.jsonl", steps), ("episode.json", header)):
                tmp = d / f".{name}.{uuid.uuid4().hex}.tmp"
                tmps.append((tmp, d / name))
                with tmp.open("w") as f:
                    f.write(text)
                    f.flush()
                    os.fsync(f.fileno())
            for name in ("episode.json", "steps.jsonl"):
                dest = d / name
                if dest.exists():
                    bak = d / f".{name}.{uuid.uuid4().hex}.bak"
                    os.replace(dest, bak)
                    backups.append((bak, dest))
            for tmp, dest in tmps:
                os.replace(tmp, dest)
                replaced.append(dest)
            tmps.clear()
        except BaseException:
            backed = {dest for _, dest in backups}
            for dest in replaced:
                if dest not in backed:
                    dest.unlink(missing_ok=True)
            for bak, dest in backups:
                try:
                    os.replace(bak, dest)
                except OSError:
                    pass  # leave the backup in place for manual recovery
            raise
        finally:
            for tmp, _ in tmps:
                tmp.unlink(missing_ok=True)
        for bak, _ in backups:
            bak.unlink(missing_ok=True)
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
