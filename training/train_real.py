"""
train_real.py
--------------
Trains DefectNet on the REAL Kaggle casting-defect dataset (binary:
ok vs defective) instead of the synthetic generator. Produces a separate
checkpoint (checkpoints/defectnet_real.npz) so your original synthetic
5-class demo checkpoint is untouched — you can show both in your demo.

Usage:
    python training/train_real.py --config training/config_real.yaml
"""
import argparse
import os
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.real_dataset_loader import RealCastingDataset, REAL_CLASSES
from data.dataset import train_val_split, iterate_minibatches
from models.backbone import DefectNet


def evaluate(net, X, y_cls, y_bbox, y_sev, batch_size=32):
    n = X.shape[0]
    correct = 0
    for xb, ycb, ybb, ysb in iterate_minibatches(X, y_cls, y_bbox, y_sev, batch_size, shuffle=False):
        probs, _, _ = net.predict(xb)
        preds = probs.argmax(axis=1)
        correct += (preds == ycb).sum()
    return correct / n


def main(config_path):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    root = os.path.dirname(os.path.dirname(os.path.abspath(config_path)))
    data_root = os.path.join(root, cfg["data"]["root_dir"])

    print(f"Loading real casting dataset from: {data_root}")
    ds = RealCastingDataset(data_root, img_size=cfg["data"]["img_size"],
                             max_samples=cfg["data"].get("max_samples"),
                             seed=cfg["data"]["seed"])
    print(f"Found {len(ds)} images. Class distribution: {ds.class_counts()}")

    X, y_cls, y_bbox, y_sev = ds.get_array()
    (Xtr, ytr_c, ytr_b, ytr_s), (Xval, yval_c, yval_b, yval_s) = train_val_split(
        X, y_cls, y_bbox, y_sev, val_frac=cfg["data"]["val_frac"], seed=cfg["data"]["seed"]
    )
    print(f"Train: {Xtr.shape[0]} | Val: {Xval.shape[0]} | classes: {REAL_CLASSES}")

    net = DefectNet(img_size=cfg["data"]["img_size"], num_classes=cfg["model"]["num_classes"],
                     seed=cfg["train"]["seed"])
    net.optimizer.lr = cfg["train"]["learning_rate"]

    ckpt_path = os.path.join(root, cfg["model"]["checkpoint_path"])
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    best_acc = 0.0

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        t0 = time.time()
        losses = []
        for xb, ycb, ybb, ysb in iterate_minibatches(Xtr, ytr_c, ytr_b, ytr_s,
                                                       batch_size=cfg["train"]["batch_size"],
                                                       shuffle=True, seed=epoch):
            d = net.compute_loss_and_backward(
                xb, ycb, ybb, ysb,
                bbox_loss_weight=cfg["train"]["bbox_loss_weight"],
                sev_loss_weight=cfg["train"]["severity_loss_weight"],
            )
            net.step()
            losses.append(d["total_loss"])

        val_acc = evaluate(net, Xval, yval_c, yval_b, yval_s)
        dt = time.time() - t0
        print(f"Epoch {epoch:02d}/{cfg['train']['epochs']} | train_loss={np.mean(losses):.4f} "
              f"| val_acc={val_acc*100:.1f}% | {dt:.1f}s")

        if val_acc > best_acc:
            best_acc = val_acc
            net.save(ckpt_path)
            print(f"  -> new best model saved to {ckpt_path}")

    print(f"\nTraining complete. Best val accuracy: {best_acc*100:.2f}%")
    print(f"Checkpoint saved at: {ckpt_path}")
    print("\nNext step: launch the dashboard and switch 'Detection Mode' to "
          "'Real Casting Dataset (binary)' in the sidebar to use this model.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="training/config_real.yaml")
    args = parser.parse_args()
    main(args.config)
