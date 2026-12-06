"""A config file hands ``train`` the same arguments as the equivalent flags (training is stubbed)."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("deepxde")

from battery_pinn import synthetic, training
from battery_pinn.cli import main


@pytest.fixture
def train_csv(tmp_path):
    train, _ = synthetic.generate_train_and_held_out(n_batteries=2, n_held_out=1, cycles_per_battery=2)
    path = tmp_path / "train.csv"
    train.to_csv(path, index=False)
    return path


@pytest.fixture
def calls(monkeypatch):
    recorded = []

    def fake_train(df, seeds, out_dir, **kwargs):
        recorded.append({"data": df.to_csv(index=False), "seeds": list(seeds), "out": out_dir, **kwargs})

    monkeypatch.setattr(training, "train_ensemble", fake_train)
    return recorded


# (flags, the same settings as TOML lines); every option of ``train`` appears in one of the cases.
CASES = {
    "defaults": ([], ""),
    "numbers": (
        "--seeds 5 6 --iterations 11 --lbfgs-iterations 3 --num-domain 40 --num-boundary 12 --num-initial 4 "
        "--anchor-subset 25 --a-sei-init-spread 1.5 --display-every 2 --device cpu".split(),
        "seeds = [5, 6]\niterations = 11\nlbfgs-iterations = 3\nnum-domain = 40\nnum-boundary = 12\n"
        "num-initial = 4\nanchor-subset = 25\na-sei-init-spread = 1.5\ndisplay-every = 2\ndevice = 'cpu'\n",
    ),
    "switches": (
        "--anchor-subset all --log-a-sei-init 8.5 --fix-log-a-sei 9.0 --newton-cooling --learn-thermal".split(),
        "anchor-subset = 'all'\nlog-a-sei-init = 8.5\nfix-log-a-sei = 9.0\nnewton-cooling = true\n"
        "learn-thermal = true\n",
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_train_config_passes_the_same_arguments_as_flags(case, tmp_path, train_csv, calls):
    flags, lines = CASES[case]
    out = tmp_path / "artifacts"
    main(["train", "--data", str(train_csv), "--out", str(out), *flags])

    cfg = tmp_path / "run.toml"
    cfg.write_text(f"[train]\ndata = '{train_csv}'\nout = '{out}'\n{lines}")
    main(["train", "--config", str(cfg)])

    from_flags, from_config = calls
    assert from_config == from_flags


def test_train_flag_wins_over_the_config_file(tmp_path, train_csv, calls):
    cfg = tmp_path / "run.toml"
    cfg.write_text(f"[train]\ndata = '{train_csv}'\niterations = 11\nseeds = [5]\n")
    main(["train", "--config", str(cfg), "--iterations", "12"])

    [call] = calls
    assert call["iterations"] == 12
    assert call["seeds"] == [5]
