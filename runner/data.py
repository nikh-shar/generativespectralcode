# Read and write CSV reports, NumPy arrays and PyTorch checkpoints.

import csv
from pathlib import Path
import numpy as np
import torch


def save_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def save_pt(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(value, path)


def load_pt(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def save_settings(path, settings):
    rows = []
    for group, values in settings.items():
        for name, value in values.items():
            if isinstance(value, list):
                value = ",".join(str(item) for item in value)
            rows.append(dict(group=group, setting=name, value=value))
    save_csv(path, rows)
