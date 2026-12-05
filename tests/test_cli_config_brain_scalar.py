"""A scalar brain value in a config file must be a usage error, not a crash.

`brain = "nope"` at the top level made `dict(cfg.get("brain", {}))` raise
`ValueError`, and `brain = 123` raised `TypeError` — both before the
unknown-brain guard in `_brain` could run. A scalar `[brain]` section is a
config typo and deserves the same clean usage error (exit 2) as any other
config brain mistake.
"""
import pytest

from bruhos.cli import main


def _scalar_brain_config(tmp_path, value):
    cfg = tmp_path / "scalarbrain.toml"
    cfg.write_text(f"brain = {value}\n")
    return cfg


def test_config_brain_scalar_string_run_is_usage_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["run", "Wave hello.", "--config", str(_scalar_brain_config(tmp_path, '"nope"'))])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "bruhos: error: [brain] section must be a table, got 'nope'" in err
    assert "Traceback" not in err


def test_config_brain_scalar_string_eval_is_usage_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["eval", "--config", str(_scalar_brain_config(tmp_path, '"nope"'))])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "bruhos: error: [brain] section must be a table" in err
    assert "Traceback" not in err


def test_config_brain_scalar_number_eval_is_usage_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["eval", "--config", str(_scalar_brain_config(tmp_path, "123"))])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "bruhos: error: [brain] section must be a table, got 123" in err
    assert "Traceback" not in err
