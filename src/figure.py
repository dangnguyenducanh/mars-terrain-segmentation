"""README figure: navcam image | expert label | model prediction, for a few test_min3 images.

python src/figure.py runs/full
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import load_split, prepare
from evaluate import DEV, predict
from metrics import IGNORE

COLORS = np.array([[150, 110, 60], [90, 90, 160], [255, 220, 0], [220, 40, 40]]) / 255  # soil, bedrock, sand, big rock


def paint(gray, cls, alpha=0.45):
    rgb = np.repeat(gray[..., None] / 255, 3, -1)
    ok = cls != IGNORE
    rgb[ok] = rgb[ok] * (1 - alpha) + COLORS[cls[ok]] * alpha
    return rgb


run = Path(sys.argv[1])
model = torch.load(run / "model.pt", weights_only=False).to(DEV).eval()
ds = load_split("test_min3")
rows = [prepare(ds[i]) for i in range(len(ds))]
# the images with the most labeled sand and the most labeled big rock
sand = sorted(range(len(rows)), key=lambda i: -(rows[i][1] == 2).sum())[:2]
rock = max((i for i in range(len(rows)) if i not in sand), key=lambda i: (rows[i][1] == 3).sum())
fig, axes = plt.subplots(3, 3, figsize=(12, 12))
for r, i in enumerate(sand + [rock]):
    gray, label = rows[i]
    for ax, (img, title) in zip(axes[r], [(np.repeat(gray[..., None], 3, -1), "navcam"),
                                          (paint(gray, label), "expert label (unlabeled = no color)"),
                                          (paint(gray, predict(model, gray)), "model prediction")]):
        ax.imshow(img); ax.set_title(title, fontsize=10); ax.axis("off")
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS]
fig.legend(handles, ["soil", "bedrock", "sand", "big rock"], loc="lower center", ncol=4)
fig.tight_layout(rect=(0, 0.03, 1, 1))
out = Path(__file__).resolve().parent.parent / "docs" / "img" / "terrain.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=80)
print(out)
