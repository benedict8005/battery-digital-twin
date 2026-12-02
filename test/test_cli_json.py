"""``--json`` prints one machine-readable object for ``simulate`` (no PyTorch needed)."""

import json
import os

import pytest

from battery_pinn.cli import main

BASE = ["simulate", "--current", "3", "--ambient", "30", "--duration", "120", "--n-x", "5", "--n-t", "20"]


def run(capsys, argv):
    main(argv)
    return capsys.readouterr().out


def text_rows(out):
    return [[float(v) for v in line.split()] for line in out.splitlines() if not line.startswith("#")]


def test_simulate_json_is_one_object_matching_the_text_output(capsys):
    rows = text_rows(run(capsys, BASE))
    out = run(capsys, [*BASE, "--json"])
    assert out.count("\n") == 1
    data = json.loads(out)
    assert data["command"] == "simulate"
    assert data["ambient_c"] == 30.0 and data["duration_s"] == 120.0
    assert len(data["x"]) == len(data["temperature_c"]) == 5
    assert "sei_stability" not in data
    for (x, temp), jx, jt in zip(rows, data["x"], data["temperature_c"]):
        assert x == pytest.approx(jx, abs=5e-5)
        assert temp == pytest.approx(jt, abs=5e-5)


def test_simulate_json_with_sei_adds_the_stability_profile(capsys):
    data = json.loads(run(capsys, [*BASE, "--log-a-sei", "1", "--json"]))
    assert data["log_a_sei"] == 1.0
    assert len(data["sei_stability"]) == 5
    assert all(0.0 <= c <= 1.0 for c in data["sei_stability"])


def test_json_flag_can_come_from_a_config_file(tmp_path, capsys):
    cfg = tmp_path / "run.toml"
    cfg.write_text("[simulate]\ncurrent = 3\nambient = 30\nduration = 120\nn-x = 5\nn-t = 20\njson = true\n")
    assert json.loads(run(capsys, ["simulate", "--config", str(cfg)])) == json.loads(run(capsys, [*BASE, "--json"]))


def test_inspect_data_json_matches_the_report_of_each_file(tmp_path, capsys):
    from battery_pinn import config, report
    from test_report import make_table

    make_table().to_csv(tmp_path / config.TRAIN_FILE, index=False)
    make_table().to_csv(tmp_path / config.HELD_OUT_FILE, index=False)
    data = json.loads(run(capsys, ["inspect-data", "--data", str(tmp_path), "--json"]))
    assert data["command"] == "inspect-data"
    assert len(data["reports"]) == 2
    one = data["reports"][str(tmp_path / config.TRAIN_FILE)]
    assert one["rows"] == 11
    assert one["columns"]["SoH"]["missing"] == 1
    assert one["dropped"] == json.loads(json.dumps(report.inspect_file(tmp_path / config.TRAIN_FILE)["dropped"]))
    assert one["dropped"]["B2"]["SoH"] == [1]


def test_inspect_data_raw_json_carries_the_skip_counts(raw_dataset, capsys):
    from battery_pinn import report

    data = json.loads(run(capsys, ["inspect-data", "--raw", raw_dataset, "--json"]))
    expected = report.inspect_raw(raw_dataset)
    assert data["summary"]["skip_counts"] == expected["skip_counts"]
    assert data["summary"]["total_kept"] == expected["total_kept"] == 13
    assert data["summary"]["skip_counts"] == {"file_not_found": 1, "too_short": 2, "low_capacity": 3}


def test_generate_data_json_reports_the_rows_written(tmp_path, capsys):
    import pandas as pd

    out = tmp_path / "syn"
    argv = ["generate-data", "--out", str(out), "--batteries", "3", "--held-out", "1", "--cycles", "4", "--seed", "5"]
    text = run(capsys, argv)
    assert "{" not in text  # text mode prints nothing on stdout
    data = json.loads(run(capsys, [*argv, "--json"]))
    assert data["command"] == "generate-data" and data["seed"] == 5
    assert data["out"] == str(out)
    assert data["train_rows"] == len(pd.read_csv(out / "train.csv"))
    assert data["held_out_rows"] == len(pd.read_csv(out / "held_out.csv"))


def test_convert_mat_json(tmp_path, capsys):
    from conftest import write_fake_mat

    mat_dir, out = tmp_path / "mat", tmp_path / "raw"
    write_fake_mat(mat_dir / "B0005.mat", "B0005")
    main(["convert-mat", "--mat-dir", str(mat_dir), "--out", str(out), "--json"])
    captured = capsys.readouterr()
    result = json.loads(captured.out)  # stdout is exactly one JSON object
    assert result["command"] == "convert-mat"
    assert result["out"] == str(out)
    assert result["cycles"] == sum(result["batteries"].values()) > 0
    assert list(result["batteries"]) == ["B0005"]
    assert "B0005:" in captured.err  # the progress lines moved to stderr


def test_prepare_data_json(raw_dataset, tmp_path, capsys):
    out = tmp_path / "processed"
    main(["prepare-data", "--raw", raw_dataset, "--out", str(out), "--min-capacity-fraction", "0.5", "--json"])
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert result["command"] == "prepare-data"
    assert result["total_kept"] <= result["total_candidates"]
    assert set(result["skip_counts"]) == {"file_not_found", "too_short", "low_capacity"}
    assert all(os.path.exists(p) for p in result["outputs"].values())
    assert "Cycle processing summary" in captured.err
