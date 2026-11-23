"""Confusion matrix, per-class IoU, mean IoU and pixel accuracy. Unlabeled pixels (255) never count."""
import numpy as np

CLASSES = ["soil", "bedrock", "sand", "big rock"]  # pixel values 0..3
IGNORE = 255


def confusion(pred, label, n=4):
    ok = label != IGNORE
    return np.bincount(n * label[ok].astype(np.int64) + pred[ok], minlength=n * n).reshape(n, n)  # rows = truth


def scores(cm):
    inter = np.diag(cm)
    iou = inter / (cm.sum(0) + cm.sum(1) - inter + 1e-9)
    present = cm.sum(1) > 0  # a class absent from the test labels is left out of the mean
    return dict(**{f"iou_{c.replace(' ', '_')}": float(v) for c, v in zip(CLASSES, iou)},
                miou=float(iou[present].mean()), pixel_acc=float(inter.sum() / max(cm.sum(), 1)))


if __name__ == "__main__":
    label = np.array([[0, 0, 2, 255], [1, 3, 2, 255]])
    pred = np.array([[0, 0, 0, 3], [1, 3, 2, 0]])
    cm = confusion(pred, label)
    assert cm.sum() == 6 and cm[2, 0] == 1 and cm[2, 2] == 1
    s = scores(cm)
    assert abs(s["iou_soil"] - 2 / 3) < 1e-6 and s["iou_bedrock"] > 0.99 and abs(s["iou_sand"] - 0.5) < 1e-6
    assert abs(s["pixel_acc"] - 5 / 6) < 1e-6
    print("metrics self-check ok", s)
