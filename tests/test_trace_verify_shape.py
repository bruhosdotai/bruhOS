"""verify_episode rejects re-sealed traces the runtime could not have written.

The hash chain only proves internal consistency of the bytes: an episode
whose steps are indexed [5, 5], or carry a kind outside the schema, sealed
and verified True -- and to_lerobot_frames then silently dropped the
unknown-kind step from the export.
"""

from bruhos.schemas import Episode, Step
from bruhos.trace import to_lerobot_frames, verify_episode
from bruhos.trace.hashing import seal


def _episode(steps):
    ep = Episode(episode_id="x", instruction="wave", brain="rules", body="sim",
                 started_at=0.0, steps=steps)
    seal(ep)
    return ep


def _step(index, kind="skill"):
    return Step(index=index, t=0.0, kind=kind,
                call={"skill": "wave", "args": {}},
                outcome={"status": "ok", "detail": "", "data": {}},
                obs_before={}, obs_after={})


def test_well_formed_trace_still_verifies():
    ep = _episode([_step(0), _step(1, "stop")])
    assert verify_episode(ep)
    assert len(to_lerobot_frames(ep)) == 2


def test_duplicate_step_index_does_not_verify():
    assert not verify_episode(_episode([_step(5), _step(5)]))


def test_out_of_order_step_index_does_not_verify():
    assert not verify_episode(_episode([_step(1), _step(0)]))


def test_unknown_step_kind_does_not_verify():
    ep = _episode([_step(0), _step(1, "bogus")])
    assert not verify_episode(ep)
    # The export drops the bogus step, which is why verification must not
    # vouch for the trace in the first place.
    assert len(to_lerobot_frames(ep)) == 1


def test_non_integer_step_index_does_not_verify():
    assert not verify_episode(_episode([_step(True)]))
