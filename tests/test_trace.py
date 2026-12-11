import copy

import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.schemas import Episode
from bruhos.sim.kinematic import SimBody
from bruhos.trace import (ChainSink, LEROBOT_FEATURES, LocalSink, load_episode, merkle_root,
                          to_lerobot_frames, verify_episode)
from bruhos.trace.hashing import seal, sha256_hex


def _episode():
    return Runtime(SimBody(), RulesPlanner()).run("Put the red one in the box.")


def test_every_episode_has_a_root_and_verifies():
    ep = _episode()
    assert len(ep.trace_root) == 64 and all(s.hash for s in ep.steps)
    assert verify_episode(ep)


def test_roundtrip_and_tamper_detection(tmp_path):
    ep = _episode()
    d = LocalSink(tmp_path).emit(ep)["path"]
    loaded = load_episode(d)
    assert verify_episode(loaded) and loaded.trace_root == ep.trace_root
    loaded.steps[2].outcome["status"] = "failed"
    assert not verify_episode(loaded)


@pytest.mark.parametrize("field,value", [
    ("success", False), ("end_reason", "tampered"), ("brain", "evil"), ("body", "evil"),
    ("brain_version", "evil"), ("falls", 99), ("recoveries", 99),
    ("started_at", 0.0), ("ended_at", 0.0), ("plan", [{"skill": "kick", "args": {}}]),
])
def test_header_tamper_detection(field, value):
    # The header is what the dashboard and ChainSink report (success, end_reason, ...),
    # so flipping any of it after sealing must break verification, not just step edits.
    ep = _episode()
    assert ep.success and verify_episode(ep)
    tampered = copy.deepcopy(ep)
    setattr(tampered, field, value)
    assert not verify_episode(tampered)


def test_zero_step_episode_root_commits_to_header():
    # A no-plan episode has no steps; its root must not be the bare empty hash,
    # or success/end_reason can be rewritten freely and still verify.
    ep = Episode(episode_id="e1", instruction="Wave", brain="rules", body="sim",
                 started_at=1.0, success=False, end_reason="no plan for instruction")
    root = seal(ep)
    assert root != sha256_hex(b"") and verify_episode(ep)
    ep.success, ep.end_reason = True, "completed"
    assert not verify_episode(ep)


def test_reorder_changes_root():
    ep = _episode()
    leaves = [s.hash for s in ep.steps]
    assert merkle_root(leaves) != merkle_root(leaves[::-1])


def test_chain_payload_has_hashes_not_video():
    ep = _episode()
    p = ChainSink.anchor_payload(ep)
    assert p["trace_root"] == "0x" + ep.trace_root
    assert p["skillpack_hash"].startswith("sha256:")
    assert set(p) == {"episode_id", "trace_root", "skillpack_hash", "brain_version", "success", "n_steps"}


def test_lerobot_frames_match_features():
    ep = _episode()
    frames = to_lerobot_frames(ep, episode_index=3)
    assert len(frames) == len(ep.steps)
    for i, f in enumerate(frames):
        assert len(f["observation.state"]) == LEROBOT_FEATURES["observation.state"]["shape"][0]
        assert len(f["action"]) == LEROBOT_FEATURES["action"]["shape"][0]
        assert f["frame_index"] == i and f["episode_index"] == 3 and f["task"] == ep.instruction
    assert frames[-1]["next.done"] and frames[-1]["next.success"]
