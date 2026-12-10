"""A scalar [brain] section must be a usage error, not a crash.

`_brain` does ``dict(cfg.get("brain", {}))``, so writing the natural
shorthand ``brain = "rules"`` (instead of a ``[brain]`` table with
``name = "rules"``) raised ``ValueError: dictionary update sequence
element #0 has length 1`` as a traceback and exited 1; ``brain = 5``
raised ``TypeError`` the same way, and ``brain = [["name", "rules"]]``
was silently accepted as a table. Every shipped config sets ``[brain]``
as a table, so a non-table value is a typo and deserves the same clean
usage error (exit 2) as the other config sections. Both entry points
that build a planner (``run`` and ``eval``) go through ``_brain``.
"""
import pytest

from bruhos.cli import _brain, main


def _run(tmp_path, config_text):
    cfg = tmp_path / "bad.toml"
    cfg.write_text(config_text)
    return ["run", "Wave hello.", "--config", str(cfg),
            "--traces", str(tmp_path / "tr")]


@pytest.mark.parametrize("bad_value", [
    '"rules"',
    "5",
    "true",
    '["rules"]',
    '[["name", "rules"]]',
])
def test_scalar_brain_section_is_usage_error(tmp_path, capsys, bad_value):
    with pytest.raises(SystemExit) as exc:
        main(_run(tmp_path, f"brain = {bad_value}\n"))
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "bruhos: error: [brain] section must be a table" in err
    assert "Traceback" not in err


def test_scalar_brain_section_is_usage_error_on_eval(tmp_path, capsys):
    cfg = tmp_path / "bad.toml"
    cfg.write_text('brain = "rules"\n')
    with pytest.raises(SystemExit) as exc:
        main(["eval", "--config", str(cfg)])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "bruhos: error: [brain] section must be a table" in err
    assert "Traceback" not in err


def test_valid_brain_table_still_builds_planner():
    planner = _brain(None, {"brain": {"name": "rules"}})
    assert planner is not None


def test_missing_brain_section_still_defaults_to_rules():
    planner = _brain(None, {})
    assert planner is not None
