"""The tutorial page of the documentation agrees with the command line it describes.

Nothing is trained. The data commands on the page are run and their output compared; the training,
evaluation and abuse-test commands are only parsed and compared with the settings ``demo`` uses.
"""

from __future__ import annotations

import argparse
import doctest
import re
import shlex
import textwrap
from pathlib import Path

import pytest

from battery_pinn import cli, config
from battery_pinn.cli_config import apply_config

PAGE = Path(__file__).resolve().parents[1] / "docs" / "tutorial.rst"
TEXT = PAGE.read_text(encoding="utf-8")
PROMPT = "$ python -m battery_pinn "


def _blocks(language: str) -> list[str]:
    """The contents of every ``code-block`` of one language, without their indentation."""
    found = re.findall(rf"^\.\. code-block:: {language}\n\n((?:   .*\n|\n)+)", TEXT, flags=re.MULTILINE)
    return [textwrap.dedent(block).strip() for block in found]


def _console_examples() -> list[tuple[list[str], str]]:
    """Each console block as (arguments after ``python -m battery_pinn``, output shown)."""
    examples = []
    for block in _blocks("console"):
        command, _, output = block.partition("\n")
        assert command.startswith(PROMPT), command
        examples.append((shlex.split(command.removeprefix(PROMPT)), output))
    return examples


EXAMPLES = _console_examples()


def _arguments(command: str) -> list[str]:
    """The arguments of the first example on the page that runs ``command``."""
    return next(args for args, _ in EXAMPLES if args[0] == command)


def test_python_examples_run_as_shown() -> None:
    result = doctest.testfile(str(PAGE), module_relative=False, encoding="utf-8")
    assert result.attempted > 0
    assert result.failed == 0


def test_page_covers_every_step_of_the_demo_in_order() -> None:
    commands = [args[0] for args, _ in EXAMPLES]
    assert commands == ["generate-data", "inspect-data", "train", "evaluate", "abuse-test", "train"]


def test_data_commands_print_what_the_page_shows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    with_output = [(args, output) for args, output in EXAMPLES if output]
    assert [args[0] for args, _ in with_output] == ["generate-data", "inspect-data"]
    for args, expected in with_output:
        cli.main(args)
        captured = capsys.readouterr()
        # Status lines go to stderr, results to stdout; a terminal shows both.
        assert (captured.err + captured.out).replace("\\", "/").strip() == expected


def test_commands_use_the_same_settings_as_demo(monkeypatch: pytest.MonkeyPatch) -> None:
    steps = {
        "generate-data": "_cmd_generate",
        "train": "_cmd_train",
        "evaluate": "_cmd_evaluate",
        "abuse-test": "_cmd_abuse",
    }
    demo: dict[str, argparse.Namespace] = {}
    for command, function in steps.items():
        monkeypatch.setattr(cli, function, lambda args, command=command: demo.update({command: args}))
    cli.main(["demo"])
    assert list(demo) == list(steps)

    # The page keeps its tables in another folder, and --no-battery-check makes the battery list unused.
    ignored = {"data", "held_out_data", "out", "checkpoints", "held_out_batteries"}
    for command, demo_args in demo.items():
        page_args = vars(cli.build_parser().parse_args(_arguments(command)))
        expected = {k: v for k, v in vars(demo_args).items() if k not in ignored}
        assert {k: page_args[k] for k in expected} == expected, command


def test_later_steps_read_what_earlier_steps_write() -> None:
    def parse(command: str) -> argparse.Namespace:
        return cli.build_parser().parse_args(_arguments(command))

    data = parse("generate-data").out
    train, evaluate, abuse = parse("train"), parse("evaluate"), parse("abuse-test")
    assert train.data == evaluate.data == abuse.data == f"{data}/{config.TRAIN_FILE}"
    assert evaluate.held_out_data == f"{data}/{config.HELD_OUT_FILE}"
    assert evaluate.checkpoints == abuse.checkpoints == train.out


def test_config_file_gives_the_same_settings_as_the_flags(tmp_path: Path) -> None:
    [toml] = _blocks("toml")
    path = tmp_path / "tutorial.toml"
    path.write_text(toml, encoding="utf-8")
    parser = cli.build_parser()
    apply_config(parser, str(path))
    from_file = vars(parser.parse_args(["train"]))
    from_flags = vars(cli.build_parser().parse_args(_arguments("train")))
    assert from_file == from_flags


def test_facts_about_the_abuse_test_match_the_config() -> None:
    assert f"up to {config.AMBIENT_TRAINED_MAX_C:.0f} °C counts" in TEXT
    assert "from {:.0f}, {:.0f} and {:.0f} °C in turn".format(*config.AMBIENT_GROUPS_C) in TEXT
