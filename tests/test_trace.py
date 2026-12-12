import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.sim.kinematic import SimBody
from bruhos.trace import (ChainSink, LEROBOT_FEATURES, LocalSink, TraceWriter, load_episode,
                          merkle_root, to_lerobot_frames, verify_episode)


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


def _symlink(link, target, is_dir=False):
    try:
        link.symlink_to(target, target_is_directory=is_dir)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not available on this platform")


def test_writer_refuses_a_linked_episode_directory(tmp_path):
    ep = _episode()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "steps.jsonl").write_text("sentinel\n")
    root = tmp_path / "traces"
    root.mkdir()
    _symlink(root / ep.episode_id, outside, is_dir=True)
    with pytest.raises(ValueError, match="linked episode directory"):
        TraceWriter(root).write(ep)
    assert (outside / "steps.jsonl").read_text() == "sentinel\n"
    assert not (outside / "episode.json").exists()


@pytest.mark.parametrize("name", ["steps.jsonl", "episode.json"])
def test_writer_refuses_a_linked_trace_file(tmp_path, name):
    ep = _episode()
    d = tmp_path / ep.episode_id
    d.mkdir()
    victim = tmp_path / "victim"
    victim.write_text("sentinel\n")
    _symlink(d / name, victim)
    with pytest.raises(ValueError, match="linked file"):
        TraceWriter(tmp_path).write(ep)
    assert victim.read_text() == "sentinel\n"
    other = "episode.json" if name == "steps.jsonl" else "steps.jsonl"
    assert not (d / other).exists()


@pytest.mark.parametrize("name", ["steps.jsonl", "episode.json"])
def test_writer_refuses_a_hardlinked_trace_file(tmp_path, name):
    import os
    ep = _episode()
    d = tmp_path / ep.episode_id
    d.mkdir()
    victim = tmp_path / "victim"
    victim.write_text("sentinel\n")
    try:
        os.link(victim, d / name)
    except (OSError, NotImplementedError):
        pytest.skip("hardlinks not available on this platform")
    with pytest.raises(ValueError, match="linked file"):
        TraceWriter(tmp_path).write(ep)
    assert victim.read_text() == "sentinel\n"
    other = "episode.json" if name == "steps.jsonl" else "steps.jsonl"
    assert not (d / other).exists()
