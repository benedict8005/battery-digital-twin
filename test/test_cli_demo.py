"""``demo`` chains the other commands; run the chain with the models stubbed so nothing is trained."""

import os

import pytest

pytest.importorskip("torch")
pytest.importorskip("deepxde")

from battery_pinn import config, inference, training
from battery_pinn.cli import main


@pytest.fixture
def train_calls(monkeypatch):
    """Replace training and inference; return the list of calls made to ``train_ensemble``."""
    calls = []

    def fake_train(df, seeds, out_dir, **kwargs):
        calls.append({"rows": len(df), "seeds": list(seeds), **kwargs})
        os.makedirs(out_dir, exist_ok=True)
        for seed in seeds:
            with open(os.path.join(out_dir, f"battery_pinn_model_seed{seed}.pt"), "wb"):
                pass

    verdict = {"verdict": "SAFE", "criterion": "none", "core_temp_max_c": 40.0, "sei_min": 0.9, "threshold": 0.5}
    monkeypatch.setattr(training, "train_ensemble", fake_train)
    monkeypatch.setattr(inference, "DigitalTwin", lambda path: path)
    monkeypatch.setattr(
        inference,
        "evaluate",
        lambda twin, df: {"mae_c": 1.5, "rmse_c": 2.0, "per_battery_mae_c": {"B1": 1.25}},
    )
    monkeypatch.setattr(inference, "abuse_test", lambda twin, df: dict(verdict))
    monkeypatch.setattr(inference, "plot_abuse_test", lambda results, path: None)
    return calls


def test_demo_runs_every_step(tmp_path, train_calls, capsys):
    main(["demo", "--workdir", str(tmp_path), "--seeds", "0", "1", "--iterations", "5"])

    assert (tmp_path / "data" / "train.csv").is_file()
    assert (tmp_path / "data" / "held_out.csv").is_file()
    assert (tmp_path / config.DEFAULT_ARTIFACTS_DIR / "abuse_test_summary.json").is_file()
    [call] = train_calls
    assert call["seeds"] == [0, 1]
    assert call["iterations"] == 5
    out = capsys.readouterr().out
    assert "train MAE 1.50 C" in out
    assert "seed0: SAFE" in out
