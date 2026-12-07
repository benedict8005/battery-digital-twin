"""Pins the status lines the training code prints, so moving them to the logger cannot change their text.

A tiny real run (a few Adam steps, no L-BFGS) on the synthetic fixture; numbers are masked because only the
wording and order of the lines are pinned.
"""

import re

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("deepxde")

from battery_pinn import synthetic  # noqa: E402
from battery_pinn.training import train_ensemble  # noqa: E402

OWN_PREFIXES = (
    "=== Training seed",
    "Training on",
    "Physics options",
    "Observation points",
    "Final weighted loss terms",
    "Dominant term",
    "Seed ",
    "A_sei identifiability",
    "  final log10",
    "  initial log10",
)

SEED_BLOCK = [
    "=== Training seed N (N/N), logN(A_sei) init N ===",
    "Training on cpu",
    "Physics options: newton_cooling=True, learn_thermal=False, fix_log_a_sei=None",
    "Observation points: N; used as anchors / data fit: N (anchor subset, seed N)",
    "Final weighted loss terms: pde_thermal=N, pde_sei=N, ic_T=N, ic_c=N, observe_T=N",
    "Dominant term: X (N% of the total)",
    "Seed N: A_sei=N (logN N, started N), train MAE ~N C",
]


def masked(text):
    """Our own status lines with every number replaced by N, the dominant term by X and the verdict dropped."""
    lines = []
    for line in text.splitlines():
        if not line.startswith(OWN_PREFIXES):
            continue
        line = re.sub(r"\d+(?:\.\d+)?(?:e[+-]?\d+)?", "N", line)
        line = re.sub(r"^Dominant term: \w+", "Dominant term: X", line)
        line = re.sub(r"^(A_sei identifiability \(N seeds\):).*", r"\1", line)
        lines.append(line)
    return lines


@pytest.fixture(scope="module")
def train_df():
    df, _ = synthetic.generate_train_and_held_out(n_batteries=3, n_held_out=0, cycles_per_battery=2)
    return df


def test_training_status_lines_are_pinned(train_df, tmp_path, capsys):
    train_ensemble(
        train_df,
        [0, 1],
        str(tmp_path),
        a_sei_init_spread=0.2,
        iterations=4,
        lbfgs_iterations=0,
        num_domain=20,
        num_boundary=5,
        num_initial=20,
        num_test=10,
        device="cpu",
        newton_cooling=True,
        anchor_subset=30,
        display_every=2,
    )
    out = capsys.readouterr().out
    assert masked(out) == [
        *SEED_BLOCK,
        *SEED_BLOCK,
        "A_sei identifiability (N seeds):",
        "  final logN(A_sei): mean N, std N, range [N, N]",
        "  initial logN(A_sei): range [N, N]",
    ]
