"""`bruhos run/eval --config` must report a bad config file as a usage error.

A missing `--config` path raised `FileNotFoundError` out of `_load_config`
and a malformed TOML file raised `tomllib.TOMLDecodeError`, both with a full
traceback. The user mistyped a path or broke a file, so the CLI should say
so on stderr and exit 2 like any other argparse usage error.
"""
import pytest

from bruhos.cli import main


def test_missing_config_run_is_usage_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["run", "Wave hello.", "--config", str(tmp_path / "nope.toml")])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "bruhos: error: cannot read config" in err
    assert "nope.toml" in err
    assert "Traceback" not in err


def test_malformed_config_run_is_usage_error(tmp_path, monkeypatch, capsys):
    bad = tmp_path / "bad.toml"
    bad.write_text("not = valid toml [\n")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["run", "Wave hello.", "--config", str(bad)])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "bruhos: error: invalid config" in err
    assert "bad.toml" in err
    assert "Traceback" not in err


def test_invalid_utf8_config_run_is_usage_error(tmp_path, monkeypatch, capsys):
    bad = tmp_path / "badutf8.toml"
    bad.write_bytes(b"\xff\xfe not utf-8\n")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["run", "Wave hello.", "--config", str(bad)])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "bruhos: error: invalid config" in err
    assert "badutf8.toml" in err
    assert "Traceback" not in err


def test_missing_config_eval_is_usage_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["eval", "--config", str(tmp_path / "nope.toml")])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "bruhos: error: cannot read config" in err
    assert "Traceback" not in err


def test_valid_config_run_still_works(tmp_path, monkeypatch):
    cfg = tmp_path / "ok.toml"
    cfg.write_text('[brain]\nname = "rules"\n')
    monkeypatch.chdir(tmp_path)
    assert main(["run", "Wave hello.", "--config", str(cfg)]) == 0
