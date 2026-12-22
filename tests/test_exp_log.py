import csv
import json

from src.exp_log import FIELDNAMES, init_exp_log, log_exp


def test_init_creates_header(tmp_path):
    csv_path = tmp_path / "exps.csv"
    init_exp_log(csv_path, overwrite=True)
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == FIELDNAMES


def test_log_exp_app_row_wo_test_leakage(tmp_path):
    csv_path = tmp_path / "exps.csv"
    init_exp_log(csv_path, overwrite=True)
    log_exp(
        part="part1",
        exp="exp1",
        model="model1",
        hyperparams={"lr": 1e-2, "epochs": 10},
        val_acc=0.12,
        time_s=123,
        path=csv_path,
    )
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["exp"] == "exp1"
    assert rows[0]["val_acc"] == "0.1200"
    assert rows[0]["test_acc"] == ""
    assert json.loads(rows[0]["hyperparams"]) == {"lr": 1e-2, "epochs": 10}
