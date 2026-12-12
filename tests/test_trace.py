import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.sim.kinematic import SimBody
from bruhos.trace import (ChainSink, LEROBOT_FEATURES, LocalSink, load_episode, merkle_root,
                          to_lerobot_frames, verify_episode)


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


def test_failed_rewrite_keeps_the_sealed_trace_on_disk(tmp_path):
    ep = _episode()
    d = LocalSink(tmp_path).emit(ep)["path"]
    assert verify_episode(load_episode(d))
    # A rewrite that fails partway (unserializable step here; disk-full or a
    # kill mid-write on the robot are the same shape) must not truncate the
    # sealed trace that is already on disk.
    ep.steps[2].outcome = {"bad": {1, 2}}
    with pytest.raises(TypeError):
        LocalSink(tmp_path).emit(ep)
    loaded = load_episode(d)
    assert verify_episode(loaded) and len(loaded.steps) == len(ep.steps)
    assert not list(tmp_path.rglob("*.tmp"))


def test_interrupted_rewrite_never_leaves_new_steps_under_old_header(tmp_path, monkeypatch):
    import os

    import bruhos.trace.writer as writer

    ep = _episode()
    d = LocalSink(tmp_path).emit(ep)["path"]
    old_outcome = dict(ep.steps[2].outcome)
    # A serializable change, so the rewrite gets past serialization and the
    # failure lands between the two replaces -- the window where new steps
    # would otherwise sit under the old sealed header.
    ep.steps[2].outcome = {**old_outcome, "status": "rewritten"}
    real_replace = os.replace

    def fail_header_replace(src, dst):
        if str(dst).endswith("episode.json") and str(src).endswith(".tmp"):
            raise OSError("simulated kill between replaces")
        return real_replace(src, dst)

    monkeypatch.setattr(writer.os, "replace", fail_header_replace)
    with pytest.raises(OSError):
        LocalSink(tmp_path).emit(ep)
    monkeypatch.undo()
    loaded = load_episode(d)
    assert verify_episode(loaded) and loaded.steps[2].outcome == old_outcome
    assert not list(tmp_path.rglob("*.tmp")) and not list(tmp_path.rglob("*.bak"))
