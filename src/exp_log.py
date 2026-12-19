import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import EXP_LOG_PATH

FIELDNAMES = [
    'date',
    'part',
    'exp',
    'model',
    'hyperparams',
    'val_acc',
    'test_acc',
    'time_s',
    'notes'
]

def init_exp_log(
        path: Path = EXP_LOG_PATH,
        overwrite: bool = False
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite or not path.exists():
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
    return path

def log_exp(
        part: str,
        exp: str,
        model: str,
        hyperparams: dict[str, Any],
        val_acc: float | None,
        time_s: float,
        test_acc: float | None = None,
        notes: str = "",
        path: Path = EXP_LOG_PATH
) -> dict[str, Any]:
    init_exp_log(path)
    row = {
        'date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'part': part,
        'exp': exp,
        'model': model,
        'hyperparams': json.dumps(hyperparams, sort_keys=True),
        'val_acc': f"{val_acc:.4f}" if val_acc is not None else "",
        'test_acc': f"{test_acc:.4f}" if test_acc is not None else "",
        'time_s': f"{time_s:.2f}",
        'notes': notes
    }
    with path.open('a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writerow(row)
    return row