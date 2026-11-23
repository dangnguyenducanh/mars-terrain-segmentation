"""Score a trained model on the expert test sets at full 1024x1024 resolution.

Writes per-class IoU / mIoU / pixel accuracy to runs/results.csv, the confusion matrix, and a list of the
test images where sand is missed most (step 8: what do the sand misses have in common?).

python src/evaluate.py runs/<run>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from data import load_split, prepare, to_tensor
from metrics import CLASSES, confusion, scores

RUNS = Path(__file__).resolve().parent.parent / "runs"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def predict(model, image, size=512):
    """Grayscale HxW uint8 -> class map HxW at the image's own resolution."""
    logits = model(to_tensor(image, size)[None].to(DEV))
    return F.interpolate(logits, size=image.shape, mode="bilinear").argmax(1)[0].cpu().numpy()


def main(run_dir, size=512):
    run_dir = Path(run_dir)
    model = torch.load(run_dir / "model.pt", weights_only=False).to(DEV).eval()
    rows = []
    for split in ("test_min3", "test_min1"):
        cm, sand = np.zeros((4, 4), dtype=np.int64), []
        for i, row in enumerate(load_split(split)):
            image, label = prepare(row)
            c = confusion(predict(model, image, size), label)
            cm += c
            if c[2].sum():  # image has labeled sand
                sand.append(dict(index=i, sand_px=int(c[2].sum()), sand_recall=c[2, 2] / c[2].sum(),
                                 sand_as=CLASSES[int(np.argmax(np.r_[c[2, :2], 0, c[2, 3:]]))]))
        rows.append(dict(model=run_dir.name, split=split, **scores(cm)))
        pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(run_dir / f"confusion_{split}.csv")
        pd.DataFrame(sand).sort_values("sand_recall").to_csv(run_dir / f"sand_misses_{split}.csv", index=False)
    res = pd.DataFrame(rows)
    out = RUNS / "results.csv"
    (pd.concat([pd.read_csv(out), res]) if out.exists() else res).to_csv(out, index=False)  # columns may differ per model
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
