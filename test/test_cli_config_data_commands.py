"""A ``--config`` file reproduces ``convert-mat`` and ``prepare-data`` runs (no PyTorch needed)."""

from battery_pinn import config
from battery_pinn.cli import main
from conftest import write_fake_mat


def _files(root):
    """Every file under ``root`` as {relative path: bytes}, so two output folders compare exactly."""
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_config_reproduces_convert_mat(tmp_path, capsys):
    mat_dir = tmp_path / "mat"
    write_fake_mat(mat_dir / "B0005.mat", "B0005")
    by_flags, by_config = tmp_path / "flags", tmp_path / "config"
    main(["convert-mat", "--mat-dir", str(mat_dir), "--out", str(by_flags), "--batteries", "B0005"])
    capsys.readouterr()
    cfg = tmp_path / "convert.toml"
    # TOML literal strings ('...') keep Windows backslashes as they are.
    cfg.write_text(f"[convert-mat]\nmat-dir = '{mat_dir}'\nout = '{by_config}'\nbatteries = ['B0005']\n")
    main(["convert-mat", "--config", str(cfg)])
    capsys.readouterr()
    written = _files(by_flags)
    assert "metadata.csv" in written
    assert _files(by_config) == written


def test_config_reproduces_prepare_data(raw_dataset, tmp_path, capsys):
    by_flags, by_config = tmp_path / "flags", tmp_path / "config"
    main(["prepare-data", "--raw", raw_dataset, "--out", str(by_flags), "--min-capacity-fraction", "0.5"])
    from_flags = capsys.readouterr().out
    cfg = tmp_path / "prepare.toml"
    cfg.write_text(f"[prepare-data]\nraw = '{raw_dataset}'\nout = '{by_config}'\nmin-capacity-fraction = 0.5\n")
    main(["prepare-data", "--config", str(cfg)])
    from_config = capsys.readouterr().out
    written = _files(by_flags)
    assert config.TRAIN_FILE in written and config.HELD_OUT_FILE in written
    assert _files(by_config) == written
    # The progress report is the same apart from the output folder it names.
    assert from_config.replace(str(by_config), str(by_flags)) == from_flags
