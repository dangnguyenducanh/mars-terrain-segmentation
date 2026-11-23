"""DeepLabV3+ (ResNet-50, ImageNet) on AI4MARS train, 10% held out for validation, weighted CE ignoring 255.

python src/train.py --epochs 20 --bs 8 --size 512
python src/train.py --epochs 1 --limit 200      # smoke test
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch

from data import Terrain, class_weights, load_split
from evaluate import main as evaluate
from metrics import IGNORE, confusion, scores

RUNS = Path(__file__).resolve().parent.parent / "runs"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def validate(model, loader):
    model.eval()
    cm = np.zeros((4, 4), dtype=np.int64)
    for x, y in loader:
        with torch.autocast(DEV, dtype=torch.bfloat16):
            pred = model(x.to(DEV)).argmax(1).cpu().numpy()
        cm += confusion(pred, y.numpy())
    return scores(cm)


def main(epochs, bs, size, lr, limit, seed=0):
    torch.manual_seed(seed)
    run_dir = RUNS / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    ds = load_split("train")
    idx = np.random.default_rng(seed).permutation(len(ds))[:limit]
    n_val = max(1, len(idx) // 10)
    val_idx, train_idx = idx[:n_val], idx[n_val:]  # expert test sets stay untouched until evaluate()
    weights = class_weights(ds, n=min(2000, len(train_idx)))
    print("class weights:", weights.round(3), flush=True)
    mk = lambda ix, aug, sh: torch.utils.data.DataLoader(Terrain(ds, ix, size, aug), bs, shuffle=sh,
                                                        num_workers=6, pin_memory=True, drop_last=sh)
    train_dl, val_dl = mk(train_idx, True, True), mk(val_idx, False, False)

    model = smp.DeepLabV3Plus("resnet50", encoder_weights="imagenet", classes=4).to(DEV)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=DEV),
                                        ignore_index=IGNORE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * len(train_dl))
    best, log = -1, []
    for ep in range(epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y in train_dl:
            with torch.autocast(DEV, dtype=torch.bfloat16):
                loss = loss_fn(model(x.to(DEV)), y.to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        v = validate(model, val_dl)
        log.append(dict(epoch=ep, loss=tot / len(train_dl), **v, sec=time.time() - t0))
        print(json.dumps({k: round(val, 4) for k, val in log[-1].items()}), flush=True)
        if v["miou"] > best:
            best = v["miou"]
            torch.save(model, run_dir / "model.pt")
    json.dump(dict(args=dict(epochs=epochs, bs=bs, size=size, lr=lr, limit=limit), log=log),
              open(run_dir / "train_log.json", "w"), indent=1)
    evaluate(run_dir, size)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--limit", type=int, help="use only N training images (smoke test)")
    a = ap.parse_args()
    main(a.epochs, a.bs, a.size, a.lr, a.limit)
