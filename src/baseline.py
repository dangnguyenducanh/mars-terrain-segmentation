"""Baseline: predict "soil" for every pixel. Shows why pixel accuracy alone misleads."""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data import load_split, prepare
from metrics import confusion, scores

RUNS = Path(__file__).resolve().parent.parent / "runs"

if __name__ == "__main__":
    rows = []
    for split in ("test_min3", "test_min1"):
        cm = np.zeros((4, 4), dtype=np.int64)
        for row in load_split(split):
            _, label = prepare(row)
            cm += confusion(np.zeros_like(label), label)
        rows.append(dict(model="all_soil", split=split, **scores(cm), run=time.strftime("%Y%m%d-%H%M%S")))
        print(split, "label pixels per class:", cm.sum(1).tolist())
    res = pd.DataFrame(rows)
    RUNS.mkdir(exist_ok=True)
    out = RUNS / "results.csv"
    (pd.concat([pd.read_csv(out), res]) if out.exists() else res).to_csv(out, index=False)  # columns may differ per model
    print(res.round(4).to_string(index=False))
