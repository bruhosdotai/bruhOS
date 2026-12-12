"""A bad [trace] section in a config file must be a usage error, not a crash.

`bruhos run` built its trace sink straight from the config with
`cfg.get("trace", {}).get("root", "traces")`, but nothing guarded the
section: a scalar value (`trace = "traces"`) raised an `AttributeError`
traceback (`'str' object has no attribute 'get'`), and a non-string root
(`[trace] root = 123`) reached `pathlib` inside `TraceWriter` and raised a
`TypeError` traceback. Both are realistic config typos and deserve the same
clean usage error (exit 2) as any other config mistake.
"""
from pathlib import Path

import pytest

from bruhos.cli import main


def _run(tmp_path, config_text, extra=None):
    cfg = tmp_path / "bad.toml"
    cfg.write_text(config_text)
    args = ["run", "Wave hello.", "--config", str(cfg)]
    if extra:
        args += extra
    return args


@pytest.mark.parametrize("bad_value", ['"traces"', "123", '["traces"]'])
def test_scalar_trace_section_is_usage_error(tmp_path, capsys, bad_value):
    with pytest.raises(SystemExit) as exc:
        main(_run(tmp_path, f"trace = {bad_value}\n"))
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "bruhos: error: [trace] section must be a table" in err
    assert "Traceback" not in err


@pytest.mark.parametrize("bad_root", ["123", '["traces"]', "true"])
def test_non_string_trace_root_is_usage_error(tmp_path, capsys, bad_root):
    with pytest.raises(SystemExit) as exc:
        main(_run(tmp_path, f"[trace]\nroot = {bad_root}\n"))
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "bruhos: error: [trace] root must be a string" in err
    assert "Traceback" not in err


def test_valid_trace_root_still_runs(tmp_path, capsys):
    root = tmp_path / "my-traces"
    assert main(_run(tmp_path, f'[trace]\nroot = "{root}"\n')) == 0
    out = capsys.readouterr().out
    assert '"success": true' in out
    assert (root).exists()
    assert list(root.iterdir()), "expected a trace episode under the custom root"


@pytest.mark.parametrize("bad_value", ['"traces"', "123", '["traces"]'])
def test_cli_traces_override_wins_over_bad_trace_section(tmp_path, capsys, bad_value):
    """An explicit --traces root wins over a malformed [trace] section.

    Before this fix, the section guard ran first and a config typo
    (``trace = "traces"``) exited 2 even when --traces was given
    explicitly. The CLI override is now honoured and the section is
    never read in that case.
    """
    root = tmp_path / "cli-traces"
    assert main(_run(tmp_path, f"trace = {bad_value}\n", ["--traces", str(root)])) == 0
    out = capsys.readouterr().out
    assert '"success": true' in out
    assert root.exists()
    assert list(root.iterdir()), "expected a trace episode under the CLI root"
