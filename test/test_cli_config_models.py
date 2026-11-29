"""A config file reproduces ``evaluate`` and ``abuse-test`` runs (models stubbed, nothing is trained)."""

import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("deepxde")

from battery_pinn import inference, synthetic
from battery_pinn.cli import main


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    train, held_out = synthetic.generate_train_and_held_out(n_batteries=2, n_held_out=1, cycles_per_battery=2)
    train.to_csv(tmp_path / "train.csv", index=False)
    held_out.to_csv(tmp_path / "held_out.csv", index=False)
    for seed in (0, 1):
        (tmp_path / f"battery_pinn_model_seed{seed}.pt").write_bytes(b"")
    monkeypatch.setattr(inference, "DigitalTwin", lambda path: path)
    monkeypatch.setattr(
        inference,
        "evaluate",
        lambda twin, df: {"mae_c": 1.5, "rmse_c": 2.0, "per_battery_mae_c": {"B1": 1.25}},
    )
    verdict = {"verdict": "SAFE", "criterion": "none", "core_temp_max_c": 40.0, "sei_min": 0.9, "threshold": 0.5}
    monkeypatch.setattr(inference, "abuse_test", lambda twin, df: dict(verdict))
    monkeypatch.setattr(inference, "plot_abuse_test", lambda results, path: None)
    return tmp_path


def write_config(directory, text):
    cfg = directory / "run.toml"
    cfg.write_text(text)
    return cfg


def test_abuse_test_config_reproduces_the_same_run_as_flags(workdir, capsys):
    flags = ["abuse-test", "--checkpoints", str(workdir), "--data", str(workdir / "train.csv")]
    main(flags)
    from_flags = capsys.readouterr().out
    summary_flags = json.loads((workdir / "abuse_test_summary.json").read_text())
    (workdir / "abuse_test_summary.json").unlink()

    # as_posix(): backslashes in a Windows path would be read as TOML escape sequences.
    cfg = write_config(
        workdir,
        f'[abuse-test]\ncheckpoints = "{workdir.as_posix()}"\ndata = "{(workdir / "train.csv").as_posix()}"\n',
    )
    main(["abuse-test", "--config", str(cfg)])
    assert capsys.readouterr().out == from_flags
    assert json.loads((workdir / "abuse_test_summary.json").read_text()) == summary_flags


def test_evaluate_config_reproduces_the_same_run_as_flags(workdir, capsys):
    flags = [
        "evaluate",
        "--checkpoints",
        str(workdir),
        "--data",
        str(workdir / "train.csv"),
        "--held-out-data",
        str(workdir / "held_out.csv"),
        "--no-battery-check",
    ]
    main(flags)
    from_flags = capsys.readouterr().out
    assert "train MAE 1.50 C" in from_flags

    cfg = write_config(
        workdir,
        f'[evaluate]\ncheckpoints = "{workdir.as_posix()}"\ndata = "{(workdir / "train.csv").as_posix()}"\n'
        f'held-out-data = "{(workdir / "held_out.csv").as_posix()}"\nno-battery-check = true\n',
    )
    main(["evaluate", "--config", str(cfg)])
    assert capsys.readouterr().out == from_flags
