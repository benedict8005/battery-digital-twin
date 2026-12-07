"""Values in a config file pass the same checks as the text given to the matching flag (no PyTorch needed)."""

import pytest

from battery_pinn.cli import EXIT_USAGE, build_parser, main
from battery_pinn.cli_config import apply_config


def parse(tmp_path, command, body):
    cfg = tmp_path / "run.toml"
    cfg.write_text(f"[{command}]\n{body}\n")
    parser = build_parser()
    apply_config(parser, str(cfg))
    return parser.parse_args([command])


@pytest.mark.parametrize(
    "command, body, flags",
    [
        ("train", "anchor-subset = 50", ["--anchor-subset", "50"]),
        ("train", 'anchor-subset = "all"', ["--anchor-subset", "all"]),
        ("train", 'seeds = [3, "4"]', ["--seeds", "3", "4"]),
        ("train", "fix-log-a-sei = 9", ["--fix-log-a-sei", "9"]),
        ("prepare-data", "min-capacity-fraction = 1", ["--min-capacity-fraction", "1"]),
        ("prepare-data", 'min-capacity-fraction = "none"', ["--min-capacity-fraction", "none"]),
        ("simulate", 'current = "3"', ["--current", "3"]),
        ("simulate", "newton-cooling = false", []),
        ("convert-mat", 'batteries = ["B0005"]', ["--batteries", "B0005"]),
    ],
)
def test_accepted_values_parse_like_the_flag(tmp_path, command, body, flags):
    from_config = vars(parse(tmp_path, command, body))
    from_flags = vars(build_parser().parse_args([command, *flags]))
    from_config.pop("config")
    from_flags.pop("config")
    # repr also tells 3 apart from 3.0
    assert {k: repr(v) for k, v in from_config.items() if k != "func"} == {
        k: repr(v) for k, v in from_flags.items() if k != "func"
    }


@pytest.mark.parametrize(
    "command, body, message",
    [
        ("train", "anchor-subset = -5", "must be a positive number of points or 'all'"),
        ("train", 'anchor-subset = "some"', "invalid _anchor_subset value"),
        ("prepare-data", "min-capacity-fraction = 2.0", "must be in (0, 1] or 'none'"),
        ("train", "iterations = 1.5", "invalid int value: 1.5"),
        ("train", "iterations = true", "expected a single value"),
        ("train", "iterations = [1, 2]", "expected a single value"),
        ("train", "seeds = 3", "expected a non-empty list"),
        ("train", "seeds = []", "expected a non-empty list"),
        ("train", 'seeds = [1, "two"]', "invalid int value: 'two'"),
        ("train", "data = 5", "expected text"),
        ("train", "device = 1", "expected text"),
        ("simulate", 'newton-cooling = "false"', "expected true or false"),
        ("simulate", "quiet = 1", "expected true or false"),
    ],
)
def test_rejected_values_exit_with_the_usage_code(tmp_path, capsys, command, body, message):
    cfg = tmp_path / "bad.toml"
    cfg.write_text(f"[{command}]\n{body}\n")
    with pytest.raises(SystemExit) as exc:
        main([command, "--config", str(cfg)])
    assert exc.value.code == EXIT_USAGE
    err = capsys.readouterr().err
    assert message in err and str(cfg) in err and f"[{command}] {body.split(' =')[0]}" in err
    assert "Traceback" not in err


def test_yaml_null_is_rejected(tmp_path, capsys):
    pytest.importorskip("yaml")
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("prepare-data:\n  min-capacity-fraction: null\n")
    with pytest.raises(SystemExit) as exc:
        main(["prepare-data", "--config", str(cfg)])
    assert exc.value.code == EXIT_USAGE
    assert "expected a single value, got None" in capsys.readouterr().err
