"""DeepLabV3+ (ResNet-50, ImageNet) on AI4MARS train, 10% held out for validation, weighted CE ignoring 255.

python src/train.py --epochs 20 --bs 8 --size 512
python src/train.py --epochs 1 --limit 200      # smoke test
python src/train.py --run-dir runs/full         # fixed dir: resumes from runs/full/last.pt if present (docker restarts)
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
        with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
            pred = model(x.to(DEV)).argmax(1).cpu().numpy()
        cm += confusion(pred, y.numpy())
    return scores(cm)


def main(epochs, bs, size, lr, limit, seed=0, run_dir=None):
    torch.manual_seed(seed)
    run_dir = Path(run_dir) if run_dir else RUNS / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    resume = (run_dir / "last.pt").exists()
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
    best, log, start = -1, [], 0
    if resume:  # same split/weights (seeded), restore model, optimizer, schedule and history
        ck = torch.load(run_dir / "last.pt", map_location=DEV, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        best, log, start = ck["best"], ck["log"], ck["epoch"] + 1
        print(f"resumed at epoch {start}, best val mIoU {best:.4f}", flush=True)
    for ep in range(start, epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y in train_dl:
            # fail loudly on bad targets instead of an opaque CUDA device-side assert
            assert ((y >= 0) & (y <= 3) | (y == IGNORE)).all(), f"bad label values {y.unique().tolist()}"
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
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
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        epoch=ep, best=best, log=log), run_dir / "last.pt")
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
    ap.add_argument("--run-dir", help="fixed output dir; resumes from its last.pt (same --epochs/--bs/--lr)")
    a = ap.parse_args()
    main(a.epochs, a.bs, a.size, a.lr, a.limit, run_dir=a.run_dir)
