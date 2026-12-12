"""`bruhos run` must validate the brain before opening the body.

Opening a body can grab hardware (TonyPi camera/IMU, eliza bridge socket)
and starting the sink dispatcher spawns a thread. If the brain config is
invalid, cmd_run used to raise after both, leaving the body unclosed.
"""
import argparse
import threading

import pytest

from bruhos import cli


def test_invalid_brain_does_not_open_body(monkeypatch, tmp_path):
    created = []

    class FakeBody:
        name = "fake"

        def close(self):
            created.append("closed")

    def fake_body(*args):
        created.append("opened")
        return FakeBody()

    def bad_brain(*args):
        raise ValueError("unknown brain 'bogus'")

    monkeypatch.setattr(cli, "_body", fake_body)
    monkeypatch.setattr(cli, "_brain", bad_brain)
    args = argparse.Namespace(
        config=None, body="tonypi", brain="bogus", traces=str(tmp_path),
        fall_prob=0.0, seed=0, instruction="Wave hello.",
    )
    before = {t.name for t in threading.enumerate()}
    with pytest.raises(ValueError, match="unknown brain"):
        cli.cmd_run(args)
    assert created == []  # hardware body never opened for an invalid brain
    assert "bruhos-sinks" not in {t.name for t in threading.enumerate()} - before
