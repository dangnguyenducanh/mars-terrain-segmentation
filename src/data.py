"""AI4MARS loading: rover/range masks -> unlabeled, class weights, torch Dataset with paired augmentation."""
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from PIL import Image

from metrics import IGNORE

DATA = Path(__file__).resolve().parent.parent / "data"
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])  # ImageNet encoder


def load_split(name):
    """name: train | test_min1 | test_min2 | test_min3. Memory-mapped, only rows that have labels."""
    files = sorted(str(p) for p in (DATA / "ai4mars").glob(f"{name}-*.parquet"))
    ds = load_dataset("parquet", data_files=files, split="train", cache_dir=str(DATA / "hf_cache"))
    return ds.filter(lambda h: h, input_columns="has_labels")


def prepare(row):
    """-> (grayscale image HxW uint8, label HxW int64 with rover body and >30 m set to IGNORE)."""
    image = np.array(row["image"].convert("L"))
    label = np.array(row["label_mask"])
    label = (label[..., 0] if label.ndim == 3 else label).astype(np.int64)
    for key in ("rover_mask", "range_mask"):
        if row[key] is not None:
            m = np.array(row[key])
            label[(m[..., 0] if m.ndim == 3 else m) > 0] = IGNORE
    return image, label


def class_weights(ds, n=2000, seed=0):
    """1 - class share over labeled pixels (as in the AI4Mars paper), estimated on n training rows."""
    counts = np.zeros(4)
    for i in np.random.default_rng(seed).permutation(len(ds))[:n]:
        _, label = prepare(ds[int(i)])
        counts += np.bincount(label[label != IGNORE].ravel(), minlength=4)[:4]
    return 1 - counts / counts.sum()


def to_tensor(image, size):
    """Grayscale uint8 -> normalized 3xSxS float tensor (bilinear resize for images only)."""
    x = np.asarray(Image.fromarray(image).resize((size, size), Image.BILINEAR), dtype=np.float32) / 255
    x = (np.repeat(x[..., None], 3, -1) - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).astype(np.float32))


class Terrain(torch.utils.data.Dataset):
    def __init__(self, ds, indices, size=512, augment=False):
        self.ds, self.indices, self.size, self.augment = ds, list(indices), size, augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        image, label = prepare(self.ds[int(self.indices[i])])
        label = np.array(Image.fromarray(label.astype(np.uint8)).resize((self.size,) * 2, Image.NEAREST))  # never bilinear
        if self.augment:
            rng = np.random.default_rng()
            if rng.random() < 0.5:  # same flip on image and mask
                image, label = image[:, ::-1], label[:, ::-1]
            image = np.clip(image * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
        return to_tensor(np.ascontiguousarray(image), self.size), torch.from_numpy(label.astype(np.int64).copy())
