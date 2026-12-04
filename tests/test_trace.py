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


def test_close_drains_then_stops_the_worker():
    import threading

    from bruhos.trace import SinkDispatcher
    from bruhos.trace.sinks import Sink

    done = threading.Event()

    class SlowSink(Sink):
        name = "slow"

        def emit(self, ep):
            done.wait(5)
            return {"path": "x"}

    d = SinkDispatcher([SlowSink()])
    ep = _episode()
    d.submit(ep)
    closer = threading.Thread(target=d.close)
    closer.start()
    done.set()                       # the queued episode is still delivered
    closer.join(5)
    assert not closer.is_alive()     # close returned once the queue drained
    assert not d._t.is_alive()       # and the worker thread has stopped
    assert d.receipts == [(ep.episode_id, "slow", {"path": "x"})]
    assert d.flush(0)                # the queue accounting is balanced
    d.close()                        # a second close is a no-op


def test_submit_after_close_is_refused_not_dropped():
    import pytest

    from bruhos.trace import SinkDispatcher

    d = SinkDispatcher([LocalSink(".")])
    d.close()
    with pytest.raises(RuntimeError, match="closed"):
        d.submit(_episode())
    assert d.receipts == []


def test_no_submit_is_lost_when_it_races_close():
    import threading
    import time

    from bruhos.trace import SinkDispatcher
    from bruhos.trace.sinks import Sink

    class CountingSink(Sink):
        name = "counting"

        def __init__(self):
            self.got = 0

        def emit(self, ep):
            self.got += 1
            return {"ok": True}

    ep = _episode()
    # On the pre-fix code this lost an accepted episode on the first round:
    # submit() checked _closed, then close() enqueued the sentinel before
    # the episode's put() landed, so the episode sat behind the sentinel
    # forever. The lock makes check-and-enqueue atomic with close, so an
    # accepted submit is always ahead of the sentinel (emitted) or refused.
    for _ in range(20):
        sink = CountingSink()
        d = SinkDispatcher([sink])
        accepted = [0]
        stop = threading.Event()

        def submitter():
            while not stop.is_set():
                try:
                    d.submit(ep)
                    accepted[0] += 1
                except RuntimeError:
                    return

        t = threading.Thread(target=submitter)
        t.start()
        time.sleep(0.0005)
        d.close()
        stop.set()
        t.join(10)
        d._t.join(5)
        assert sink.got == accepted[0]
