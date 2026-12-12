"""Explicit blank --config/--traces must fail, not silently use defaults.

`_load_config("")` returned {} (every default: sim body, rules brain), and
`a.traces or cfg...` let `--traces ""` fall through to the configured or
default root while a blank/false [trace] root scattered episodes into the
working directory. Only an absent value may take a default.
"""

import pytest

from bruhos.cli import _load_config, _traces_root, main


@pytest.mark.parametrize("path", ["", "   ", False, 0])
def test_blank_config_path_is_rejected(path):
    with pytest.raises(ValueError, match="--config"):
        _load_config(path)


def test_absent_and_real_config_still_work(tmp_path):
    assert _load_config(None) == {}
    cfg = tmp_path / "c.toml"
    cfg.write_text('[brain]\nname = "rules"\n')
    assert _load_config(str(cfg)) == {"brain": {"name": "rules"}}


@pytest.mark.parametrize("traces", ["", "   ", False])
def test_blank_traces_flag_is_rejected(traces):
    with pytest.raises(ValueError, match="trace root"):
        _traces_root(traces, {"trace": {"root": "cfgroot"}})


@pytest.mark.parametrize("root", ["", "   ", False, 123])
def test_blank_configured_trace_root_is_rejected(root):
    with pytest.raises(ValueError, match="trace root"):
        _traces_root(None, {"trace": {"root": root}})


def test_trace_root_defaults_and_override():
    assert _traces_root(None, {}) == "traces"
    assert _traces_root(None, {"trace": {"root": "cfgroot"}}) == "cfgroot"
    assert _traces_root("flagroot", {"trace": {"root": "cfgroot"}}) == "flagroot"


def test_blank_paths_fail_through_main(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="--config"):
        main(["run", "Wave hello.", "--config", ""])
    with pytest.raises(ValueError, match="trace root"):
        main(["run", "Wave hello.", "--traces", ""])
    with pytest.raises(ValueError, match="trace root"):
        main(["dashboard", "--traces", ""])


@pytest.mark.parametrize("section", [False, "traces", 123, ["root"]])
def test_scalar_trace_section_is_rejected(section):
    # trace = false used to raise AttributeError from .get on the scalar.
    with pytest.raises(ValueError, match=r"\[trace\] must be a table"):
        _traces_root(None, {"trace": section})


def test_dashboard_absent_traces_matches_serve_default():
    # cmd_dashboard passes _traces_root(a.traces, {}); with no --traces the
    # argparse default ("traces") and serve()'s own default must agree.
    import inspect

    from bruhos.dashboard import serve

    assert inspect.signature(serve).parameters["root"].default == "traces"
    assert _traces_root(None, {}) == "traces"
    assert _traces_root("traces", {}) == "traces"
