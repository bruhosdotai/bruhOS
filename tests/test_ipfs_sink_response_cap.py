"""IpfsSink must bound the Kubo response it reads into memory.

Kubo's ``add`` reply is a tiny JSON object (``{"Hash": ..., "Name": ...,
"Bytes": ...}``), but ``emit`` used a bare ``r.read()``: a broken or hostile
endpoint could stream an unbounded body into the robot process's RAM. The
sink runs on a background thread precisely so a failing sink cannot take
down the runtime, yet an out-of-memory kill is not an exception the
dispatcher can catch. The brain transport already caps its response
(``MAX_RESPONSE_BYTES`` in ``bruhos/brain/adapters/openai.py``); the trace
sink must do the same.
"""

import io
import json

import pytest

from bruhos.schemas import Episode
from bruhos.trace import IpfsSink
from bruhos.trace import sinks


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def _episode():
    return Episode(episode_id="ep-1", instruction="Wave hello.", brain="rules",
                   body="sim", started_at=0.0)


def _emit_with_response(monkeypatch, body: bytes):
    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        return _Response(body)

    monkeypatch.setattr(sinks.urllib.request, "urlopen", fake_urlopen)
    return IpfsSink(api="http://127.0.0.1:5001").emit(_episode()), seen


def test_normal_kubo_reply_still_maps_to_cid(monkeypatch):
    receipt, seen = _emit_with_response(
        monkeypatch, json.dumps({"Hash": "bafytestcid", "Name": "ep-1.json",
                                 "Bytes": "123"}).encode())
    assert receipt == {"cid": "bafytestcid"}
    assert seen["url"].endswith("/api/v0/add?pin=true&cid-version=1")


def test_oversized_kubo_reply_is_refused_not_read_wholesale(monkeypatch):
    # A valid-JSON reply padded past the cap: before the fix emit() read it
    # all and happily returned the CID.
    body = json.dumps({"Hash": "bafytestcid",
                       "pad": "x" * ((1 << 20) + 1)}).encode()
    with pytest.raises(ValueError, match="larger than"):
        _emit_with_response(monkeypatch, body)
