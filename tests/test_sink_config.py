"""Sink settings must fail at construction, not inside emit().

SinkDispatcher swallows emit() exceptions into error receipts, so a bad
sink setting that only surfaces there means the episode is silently never
saved/pinned/anchored. A blank IpfsSink api built the relative URL
"/api/v0/add...", a query-bearing api appended the path after the query,
api=123 crashed with AttributeError naming no setting, LocalSink("") wrote
into the working directory (Path("") == "."), and ChainSink(submit="...")
raised TypeError only when an episode was anchored.
"""

import pytest
from pathlib import Path

from bruhos.trace import ChainSink, IpfsSink, LocalSink


@pytest.mark.parametrize("api", ["", "   ", "///", None, 123, "127.0.0.1:5001",
                                 "ftp://127.0.0.1:5001", "http://127.0.0.1:5001?x=1",
                                 "http://127.0.0.1:5001#frag", "http:///api",
                                 "http://127.0.0.1:99999", "http://127.0.0.1:abc"])
def test_ipfs_sink_rejects_unusable_api(api):
    with pytest.raises(ValueError, match="IpfsSink api"):
        IpfsSink(api=api)


def test_ipfs_sink_api_is_stripped():
    assert IpfsSink(api=" http://127.0.0.1:5001/ ").api == "http://127.0.0.1:5001"
    assert IpfsSink().api == "http://127.0.0.1:5001"


@pytest.mark.parametrize("root", ["", "   ", ".", Path(""), Path("."), None, 123])
def test_local_sink_rejects_blank_or_non_path_root(root):
    with pytest.raises(ValueError, match="LocalSink root"):
        LocalSink(root)


def test_local_sink_accepts_path(tmp_path):
    assert LocalSink(tmp_path).writer.root == tmp_path


@pytest.mark.parametrize("submit", ["https://chain.example", 0, False, 123])
def test_chain_sink_rejects_non_callable_submit(submit):
    with pytest.raises(ValueError, match="ChainSink submit"):
        ChainSink(submit=submit)


def test_chain_sink_accepts_callable_and_none():
    assert ChainSink().submit is None
    fn = lambda payload: "0xtx"  # noqa: E731
    assert ChainSink(submit=fn).submit is fn
