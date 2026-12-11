import urllib.request

import pytest

from bruhos.brain.adapters.rules import RulesPlanner
from bruhos.runtime import Runtime
from bruhos.sim.kinematic import SimBody
from bruhos.trace import (ChainSink, IpfsSink, LEROBOT_FEATURES, LocalSink, load_episode, merkle_root,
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


class _FakeKuboResponse:
    """Minimal urlopen stand-in: read(n) returns at most n bytes, like a real response."""

    def __init__(self, data: bytes):
        self._data = data

    def read(self, n=-1):
        return self._data if n < 0 else self._data[:n]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _fake_urlopen(data: bytes):
    def fake(req, timeout=None):
        return _FakeKuboResponse(data)
    return fake


def test_ipfs_sink_accepts_normal_kubo_reply(monkeypatch):
    # Control case: a tiny Kubo `add` reply still yields its CID (issue #392).
    monkeypatch.setattr(urllib.request, "urlopen",
                        _fake_urlopen(b'{"Hash": "bafytest", "Name": "ep.json", "Bytes": 1}'))
    assert IpfsSink().emit(_episode()) == {"cid": "bafytest"}


def test_ipfs_sink_rejects_oversized_kubo_reply(monkeypatch):
    # A broken or hostile Kubo endpoint must not stream unbounded bytes into the
    # robot process's RAM; the sink fails with ValueError instead (issue #392).
    # 1 MiB cap, mirroring the brain transport's MAX_RESPONSE_BYTES guard.
    padded = b'{"Hash": "bafytest"}' + b" " * ((1 << 20) + 2)
    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen(padded))
    with pytest.raises(ValueError, match="larger than"):
        IpfsSink().emit(_episode())
