import json

import pytest

from bruhos.cli import main


def _config(tmp_path, text):
    path = tmp_path / "config.toml"
    path.write_text(text)
    return str(path)


def test_hardware_config_without_body_is_not_silently_simulated(tmp_path):
    cfg = _config(tmp_path, '[body]\nname = "tonypi"\n')
    traces = tmp_path / "traces"
    with pytest.raises(SystemExit, match="--body"):
        main(["run", "Wave hello.", "--config", cfg, "--traces", str(traces)])
    assert not list(traces.glob("*/episode.json"))


def test_hardware_config_with_explicit_sim_dry_run(tmp_path):
    cfg = _config(tmp_path, '[body]\nname = "tonypi_pro"\n')
    traces = tmp_path / "traces"
    assert main(["run", "Wave hello.", "--config", cfg, "--body", "sim",
                 "--traces", str(traces)]) == 0
    episode = json.loads(next(traces.glob("*/episode.json")).read_text())
    assert episode["body"] == "sim" and episode["success"]


def test_no_config_still_defaults_to_sim(tmp_path):
    assert main(["run", "Wave hello.", "--traces", str(tmp_path / "traces")]) == 0


def test_sim_body_config_without_body_flag(tmp_path):
    cfg = _config(tmp_path, '[body]\nname = "sim"\n')
    assert main(["run", "Wave hello.", "--config", cfg,
                 "--traces", str(tmp_path / "traces")]) == 0


def test_brain_only_config_without_body_flag(tmp_path):
    cfg = _config(tmp_path, '[brain]\nname = "rules"\n')
    assert main(["run", "Wave hello.", "--config", cfg,
                 "--traces", str(tmp_path / "traces")]) == 0
