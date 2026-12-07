"""``status_logger``: progress lines that print with no logging setup and obey ``-v`` / ``-q`` (no PyTorch needed)."""

import logging

import pytest

from battery_pinn.logging_setup import LOGGER_NAME, configure_logging, status_logger


@pytest.fixture(autouse=True)
def restore_package_logger():
    package = logging.getLogger(LOGGER_NAME)
    handlers, level, propagate = list(package.handlers), package.level, package.propagate
    package.handlers, package.level, package.propagate = [], logging.NOTSET, True
    yield
    package.handlers, package.level, package.propagate = handlers, level, propagate


def test_prints_to_stdout_without_any_setup(capsys):
    status_logger("demo").info("hello %s", "world")
    captured = capsys.readouterr()
    assert captured.out == "hello world\n" and captured.err == ""


def test_calling_it_twice_does_not_duplicate_lines(capsys):
    status_logger("demo")
    status_logger("demo").info("once")
    assert capsys.readouterr().out == "once\n"


def test_quiet_hides_info_but_keeps_warnings(capsys):
    configure_logging(quiet=True)
    log = status_logger("demo")
    log.info("progress")
    log.warning("careful")
    assert capsys.readouterr().out == "careful\n"


def test_verbose_and_default_show_info(capsys):
    for kwargs in ({}, {"verbose": True}):
        configure_logging(**kwargs)
        status_logger("demo").info("progress")
    assert capsys.readouterr().out == "progress\nprogress\n"


def test_application_handlers_on_the_root_logger_do_not_duplicate_lines(capsys):
    seen = []

    class Collect(logging.Handler):
        def emit(self, record):
            seen.append(record.getMessage())

    root = logging.getLogger()
    handler = Collect(level=logging.DEBUG)
    root.addHandler(handler)
    try:
        status_logger("demo").info("shown once")
    finally:
        root.removeHandler(handler)
    assert capsys.readouterr().out == "shown once\n"
    assert seen == []


def test_level_set_by_the_application_is_honoured(capsys):
    logging.getLogger(LOGGER_NAME).setLevel(logging.WARNING)
    log = status_logger("demo")
    log.info("hidden")
    log.warning("shown")
    assert capsys.readouterr().out == "shown\n"


def test_a_reloaded_module_does_not_add_a_second_handler(capsys):
    import importlib

    from battery_pinn import logging_setup

    status_logger("demo")
    reloaded = importlib.reload(logging_setup)
    reloaded.status_logger("demo").info("once")
    assert capsys.readouterr().out == "once\n"
