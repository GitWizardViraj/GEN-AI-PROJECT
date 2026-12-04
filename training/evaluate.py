"""
evaluate.py
-----------
Loads a trained checkpoint and reports classification accuracy, per-class
precision/recall, bbox IoU-style localization error, and severity MAE on
the validation split.

Usage:
    python training/evaluate.py --checkpoint checkpoints/defectnet.npz
"""
import argparse
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import DefectImageDataset, train_val_split
from models.backbone import DefectNet, DEFECT_CLASSES


def bbox_iou(pred, target):
    """pred/target: (N,4) as (cx,cy,w,h) normalized. Returns IoU per row."""
    def to_xyxy(b):
        cx, cy, w, h = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2

    px1, py1, px2, py2 = to_xyxy(pred)
    tx1, ty1, tx2, ty2 = to_xyxy(target)

    ix1, iy1 = np.maximum(px1, tx1), np.maximum(py1, ty1)
    ix2, iy2 = np.minimum(px2, tx2), np.minimum(py2, ty2)
    iw, ih = np.clip(ix2 - ix1, 0, None), np.clip(iy2 - iy1, 0, None)
    inter = iw * ih

    area_p = np.clip(px2 - px1, 0, None) * np.clip(py2 - py1, 0, None)
    area_t = np.clip(tx2 - tx1, 0, None) * np.clip(ty2 - ty1, 0, None)
    union = area_p + area_t - inter
    return np.where(union > 1e-9, inter / union, 0.0)


def main(config_path, checkpoint):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    root = os.path.dirname(os.path.dirname(os.path.abspath(config_path)))
    samples_dir = os.path.join(root, cfg["data"]["samples_dir"])

    ds = DefectImageDataset(samples_dir, img_size=cfg["data"]["img_size"])
    X, y_cls, y_bbox, y_sev = ds.get_array()
    _, (Xval, yval_c, yval_b, yval_s) = train_val_split(
        X, y_cls, y_bbox, y_sev, val_frac=cfg["data"]["val_frac"], seed=cfg["data"]["seed"]
    )

    net = DefectNet(img_size=cfg["data"]["img_size"], num_classes=cfg["model"]["num_classes"])
    net.load(checkpoint if os.path.isabs(checkpoint) else os.path.join(root, checkpoint))

    probs, bbox_pred, sev_pred = net.predict(Xval)
    preds = probs.argmax(axis=1)

    acc = (preds == yval_c).mean()
    print(f"Overall accuracy: {acc*100:.2f}%\n")

    print(f"{'Class':<10}{'Precision':<12}{'Recall':<10}{'Support':<8}")
    n_classes = len(DEFECT_CLASSES)
    for c in range(n_classes):
        tp = ((preds == c) & (yval_c == c)).sum()
        fp = ((preds == c) & (yval_c != c)).sum()
        fn = ((preds != c) & (yval_c == c)).sum()
        support = (yval_c == c).sum()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        print(f"{DEFECT_CLASSES[c]:<10}{precision:<12.2f}{recall:<10.2f}{support:<8}")

    defect_mask = yval_c != 0
    if defect_mask.sum() > 0:
        ious = bbox_iou(bbox_pred[defect_mask], yval_b[defect_mask])
        print(f"\nMean bbox IoU (defective samples only): {ious.mean():.3f}")

    sev_mae = np.abs(sev_pred.reshape(-1) - yval_s).mean()
    print(f"Severity MAE: {sev_mae:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="training/config.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/defectnet.npz")
    args = parser.parse_args()
    main(args.config, args.checkpoint)
