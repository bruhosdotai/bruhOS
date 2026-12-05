"""A scalar body config section must be a usage error, not a crash.

`_body` hands the whole config to `TonyPiBody` / `ElizaBridgeBody`, which
read their sections with `.get(...)` / a dict merge — so a scalar value
(`body = "tonypi"`, `actions = "stand"`, `camera = "x"`, ...) raised an
`AttributeError` / `TypeError` traceback from inside the constructor and
exited 1. The repo's own configs set all of these as tables, so a scalar
is a typo and deserves the same clean usage error (exit 2) as any other
config mistake. The guard runs in `_body` before any hardware is
touched, so a bad section is refused without importing the SDK, opening
a camera, or connecting to a bridge.
"""
import pytest

from bruhos.cli import _body, main


def _run(tmp_path, config_text, body):
    cfg = tmp_path / "bad.toml"
    cfg.write_text(config_text)
    return ["run", "Wave hello.", "--config", str(cfg), "--body", body,
            "--traces", str(tmp_path / "tr")]


@pytest.mark.parametrize("section, bad_value", [
    ("body", '"tonypi"'),
    ("actions", '"stand"'),
    ("actions", '["stand"]'),
    ("camera", '"x"'),
    ("perception", '"x"'),
    ("imu", '"x"'),
])
def test_scalar_tonypi_section_is_usage_error(tmp_path, capsys, section, bad_value):
    with pytest.raises(SystemExit) as exc:
        main(_run(tmp_path, f"{section} = {bad_value}\n", "tonypi"))
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert f"bruhos: error: [{section}] section must be a table" in err
    assert "Traceback" not in err


@pytest.mark.parametrize("section, bad_value", [
    ("body", '"eliza-ainex"'),
    ("walk", "5"),
    ("actions", '"stand"'),
])
def test_scalar_eliza_section_is_usage_error(tmp_path, capsys, section, bad_value):
    with pytest.raises(SystemExit) as exc:
        main(_run(tmp_path, f"{section} = {bad_value}\n", "eliza"))
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert f"bruhos: error: [{section}] section must be a table" in err
    assert "Traceback" not in err


def test_sim_body_ignores_body_sections(tmp_path, capsys):
    # The sim body never reads the body sections, so junk there still runs.
    assert main(_run(tmp_path, 'body = "tonypi"\nactions = "stand"\n', "sim")) == 0
    assert '"success": true' in capsys.readouterr().out


def test_valid_body_table_passes_guard(monkeypatch):
    # A valid table must reach the body constructor untouched; the stub
    # stands in for the hardware constructor (no SDK / camera / bridge here).
    seen = {}

    class StubBody:
        def __init__(self, cfg):
            seen["cfg"] = cfg

        def close(self):
            pass

    monkeypatch.setattr("bruhos.body.tonypi.TonyPiBody", StubBody)
    body = _body("tonypi", {"body": {"name": "tonypi"},
                            "actions": {"stand": "stand"}}, 0.0, 0)
    assert isinstance(body, StubBody)
    assert seen["cfg"]["body"]["name"] == "tonypi"
    assert seen["cfg"]["actions"]["stand"] == "stand"
