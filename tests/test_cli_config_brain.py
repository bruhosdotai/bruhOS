"""A typo'd brain name in a config file must be a usage error, not a crash.

`--brain` is guarded by argparse choices, but `[brain] name = ...` in a
`--config` file reached `make_planner` unchecked and raised a `ValueError`
traceback. The repo's own configs (`configs/tonypi.toml`,
`configs/tonypi_pro.toml`, `configs/eliza_ainex.toml`) all set `[brain]
name`, so a typo there is a realistic user error and deserves the same
clean usage error (exit 2) as a CLI typo.
"""
import pytest

from bruhos.cli import main


def _bad_brain_config(tmp_path):
    cfg = tmp_path / "badbrain.toml"
    cfg.write_text('[brain]\nname = "nope"\n')
    return cfg


def test_config_brain_typo_run_is_usage_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["run", "Wave hello.", "--config", str(_bad_brain_config(tmp_path))])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "bruhos: error: unknown brain 'nope'" in err
    assert "Traceback" not in err


def test_config_brain_typo_eval_is_usage_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["eval", "--config", str(_bad_brain_config(tmp_path))])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "bruhos: error: unknown brain 'nope'" in err
    assert "Traceback" not in err


def test_config_brain_valid_still_works(tmp_path, monkeypatch):
    cfg = tmp_path / "ok.toml"
    cfg.write_text('[brain]\nname = "rules"\n')
    monkeypatch.chdir(tmp_path)
    assert main(["run", "Wave hello.", "--config", str(cfg)]) == 0
