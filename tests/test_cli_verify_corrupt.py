"""`bruhos verify` / `bruhos lerobot` on a corrupt trace must report a clean error, not a traceback.

Failing-test-first for a reproduced defect: both commands call
``load_episode`` (and ``lerobot`` also converts the frames) with no guard,
so a trace directory that is missing a file, has a truncated ``episode.json``
or a non-JSON ``steps.jsonl`` dumps a ``FileNotFoundError`` / ``KeyError`` /
``JSONDecodeError`` traceback and exits 1. ``verify`` already has a clean
failure contract -- exit 2 for a trace that cannot be trusted ("TAMPERED")
-- and a trace that cannot even be loaded deserves the same clean exit
instead of a traceback. ``lerobot`` returns 2 for the same reason.
A valid trace still verifies (0) and still exports (0), and a tampered
trace still reports TAMPERED with exit 2.
"""

import json

import pytest

from bruhos.cli import main
from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.sim.kinematic import SimBody
from bruhos.trace import LocalSink


def _good_trace(tmp_path):
    ep = Runtime(SimBody(), RulesPlanner()).run("Wave hello.")
    return LocalSink(tmp_path).emit(ep)["path"]


def _broken_trace(tmp_path, name, episode_text, steps_text):
    d = tmp_path / name
    d.mkdir()
    if episode_text is not None:
        (d / "episode.json").write_text(episode_text)
    if steps_text is not None:
        (d / "steps.jsonl").write_text(steps_text)
    return d


HEADER = json.dumps({
    "episode_id": "x", "instruction": "Wave hello.", "brain": "rules", "body": "sim",
    "started_at": 1.0, "plan": [], "success": True, "recoveries": 0, "falls": 0,
    "ended_at": 2.0, "end_reason": "completed", "skillpack_hash": "",
    "brain_version": "rules-0.1", "trace_root": "",
})


@pytest.mark.parametrize("episode_text,steps_text", [
    (None, None),                       # missing files entirely
    ("{}", None),                       # header missing every required key
    (HEADER, None),                     # steps.jsonl missing
    (HEADER, "not json\n"),             # steps.jsonl is not JSON
    ("not json", "[]\n"),               # episode.json is not JSON
    (HEADER, "{}\n"),                   # step missing every required key
])
def test_verify_corrupt_trace_is_a_clean_error_not_a_traceback(tmp_path, capsys, episode_text, steps_text):
    d = _broken_trace(tmp_path, "broken", episode_text, steps_text)
    assert main(["verify", str(d)]) == 2
    out = capsys.readouterr()
    assert "bruhos: error:" in out.err
    assert "Traceback" not in out.err
    assert "Traceback" not in out.out


@pytest.mark.parametrize("episode_text,steps_text", [
    (None, None),
    ("{}", None),
    (HEADER, "not json\n"),
    (HEADER, "{}\n"),
])
def test_lerobot_corrupt_trace_is_a_clean_error_not_a_traceback(tmp_path, capsys, episode_text, steps_text):
    d = _broken_trace(tmp_path, "broken", episode_text, steps_text)
    assert main(["lerobot", str(d)]) == 2
    out = capsys.readouterr()
    assert "bruhos: error:" in out.err
    assert "Traceback" not in out.err
    assert "Traceback" not in out.out


def test_verify_missing_directory_is_a_clean_error(tmp_path, capsys):
    assert main(["verify", str(tmp_path / "no-such-trace")]) == 2
    out = capsys.readouterr()
    assert "bruhos: error:" in out.err
    assert "Traceback" not in out.err


def test_verify_and_lerobot_still_work_on_a_good_trace(tmp_path, capsys):
    d = _good_trace(tmp_path)
    assert main(["verify", d]) == 0
    assert "OK" in capsys.readouterr().out
    assert main(["lerobot", d]) == 0
    assert json.loads(capsys.readouterr().out)["frames"]


def test_verify_tampered_trace_still_reports_tampered(tmp_path, capsys):
    d = _good_trace(tmp_path)
    steps = tmp_path / d.split("/")[-1] / "steps.jsonl"
    records = steps.read_text().splitlines()
    record = json.loads(records[0])
    record["outcome"]["detail"] = "changed"
    records[0] = json.dumps(record)
    steps.write_text("\n".join(records) + "\n")
    assert main(["verify", d]) == 2
    assert "TAMPERED" in capsys.readouterr().out
