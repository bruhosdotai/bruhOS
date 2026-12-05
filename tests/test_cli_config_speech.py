"""A bad [speech] section in a config file must be a usage error, not a crash.

`bruhos run` constructs `SpeechConfig(**cfg.get("speech", {}))` to validate
the section, but nothing guarded it: a scalar value (`speech = "en"`),
a typo'd key (`[speech] bogus_key = 1`), or a refused language
(`language = "fr"` without `allow_non_english`) all dumped a
`TypeError` / `ValueError` traceback and exited 1. The repo's own configs
do not set `[speech]`, but any user adding one and typoing it deserves the
same clean usage error (exit 2) as any other config mistake.
"""
import pytest

from bruhos.cli import main


def _run(tmp_path, config_text, extra=None):
    cfg = tmp_path / "bad.toml"
    cfg.write_text(config_text)
    args = ["run", "Wave hello.", "--config", str(cfg),
            "--traces", str(tmp_path / "tr")]
    if extra:
        args += extra
    return args


@pytest.mark.parametrize("bad_value", ['"en"', "123", '["en"]'])
def test_scalar_speech_section_is_usage_error(tmp_path, capsys, bad_value):
    with pytest.raises(SystemExit) as exc:
        main(_run(tmp_path, f"speech = {bad_value}\n"))
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "bruhos: error: [speech] section must be a table" in err
    assert "Traceback" not in err


def test_unknown_speech_key_is_usage_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main(_run(tmp_path, '[speech]\nbogus_key = 1\n'))
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "bruhos: error: invalid [speech] config" in err
    assert "bogus_key" in err
    assert "Traceback" not in err


def test_refused_speech_language_is_usage_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main(_run(tmp_path, '[speech]\nlanguage = "fr"\n'))
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "bruhos: error: invalid [speech] config" in err
    assert "fr" in err
    assert "Traceback" not in err


def test_valid_speech_config_still_runs(tmp_path, capsys):
    assert main(_run(tmp_path,
                     '[speech]\nlanguage = "en"\ntts_voice = "en-us"\n')) == 0
    out = capsys.readouterr().out
    assert '"success": true' in out
