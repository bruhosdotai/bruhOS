"""An unknown key in [brain] must be a usage error, not a crash.

`_brain` passes every key under `[brain]` (besides `name`) straight to
`make_planner`, and every non-rules planner takes explicit `__init__`
params, so a typo'd key (`modle`, `baseurl`) raised a `TypeError`
traceback from the adapter constructor and exited 1 — even though the
brain name itself was valid. The repo's own configs set `[brain]` keys
(`base_url`, `model` in configs/tonypi_pro.toml), so a typo there is
realistic and deserves the same clean usage error (exit 2) as any other
config mistake.
"""
from pathlib import Path

import pytest

from bruhos.brain.adapters.openai import OpenAICompatPlanner
from bruhos.brain.adapters.qwen_vl import QwenVLPlanner
from bruhos.cli import _brain, main

ROOT = Path(__file__).resolve().parents[1]


def _run(tmp_path, config_text, extra=None):
    cfg = tmp_path / "bad.toml"
    cfg.write_text(config_text)
    args = ["run", "Wave hello.", "--config", str(cfg),
            "--traces", str(tmp_path / "tr")]
    if extra:
        args += extra
    return args


@pytest.mark.parametrize("brain, bad_key", [
    ("openai", 'modle = "gpt-4o-mini"'),
    ("qwen_vl", 'baseurl = "http://127.0.0.1:8000/v1"'),
    ("lfm3_omni", 'modle = "m"'),
    ("groot_s2", 'model = "m"'),
    ("lerobot_policy", 'urll = "http://127.0.0.1:8100/plan"'),
])
def test_unknown_brain_key_is_usage_error(tmp_path, capsys, brain, bad_key):
    with pytest.raises(SystemExit) as exc:
        main(_run(tmp_path, f'[brain]\nname = "{brain}"\n{bad_key}\n'))
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "bruhos: error: invalid [brain] setting" in err
    assert "Traceback" not in err


def test_unknown_brain_key_is_usage_error_on_eval(tmp_path, capsys):
    cfg = tmp_path / "bad.toml"
    cfg.write_text('[brain]\nname = "openai"\nmodle = "gpt-4o-mini"\n')
    with pytest.raises(SystemExit) as exc:
        main(["eval", "--config", str(cfg)])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "bruhos: error: invalid [brain] setting" in err
    assert "modle" in err
    assert "Traceback" not in err


def test_valid_brain_keys_still_build():
    planner = _brain(None, {"brain": {"name": "openai", "model": "gpt-4o-mini",
                                      "base_url": "https://api.openai.com/v1"}})
    assert isinstance(planner, OpenAICompatPlanner)
    assert planner.model == "gpt-4o-mini"
    planner = _brain(None, {"brain": {"name": "qwen_vl", "model": "m",
                                      "base_url": "http://127.0.0.1:8000/v1"}})
    assert isinstance(planner, QwenVLPlanner)


def test_shipped_configs_still_build_their_brains():
    import tomllib

    for path in sorted((ROOT / "configs").glob("*.toml")):
        with open(path, "rb") as f:
            cfg = tomllib.load(f)
        assert _brain(None, cfg) is not None, path.name
