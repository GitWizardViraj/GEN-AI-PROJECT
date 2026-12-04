"""
train.py
--------
Trains DefectNet on the synthetic (or later, real) labelled part-image
dataset with mini-batch Adam, and checkpoints the best-val-loss model.

Usage:
    python training/train.py --config training/config.yaml
"""
import argparse
import os
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import DefectImageDataset, train_val_split, iterate_minibatches
from models.backbone import DefectNet, DEFECT_CLASSES


def evaluate(net, X, y_cls, y_bbox, y_sev, batch_size=32):
    n = X.shape[0]
    correct, total, loss_sum = 0, 0, 0.0
    for xb, ycb, ybb, ysb in iterate_minibatches(X, y_cls, y_bbox, y_sev, batch_size, shuffle=False):
        probs, bbox, sev = net.predict(xb)
        preds = probs.argmax(axis=1)
        correct += (preds == ycb).sum()
        total += len(ycb)
        d = net.compute_loss_and_backward(xb, ycb, ybb, ysb)  # also gives loss (backward is harmless/unused here)
        loss_sum += d["total_loss"] * len(ycb)
    return {"accuracy": correct / total, "avg_loss": loss_sum / total}


def main(config_path):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    root = os.path.dirname(os.path.dirname(os.path.abspath(config_path)))
    samples_dir = os.path.join(root, cfg["data"]["samples_dir"])
    if not os.path.exists(os.path.join(samples_dir, "labels.json")):
        print(f"No dataset found at {samples_dir}. Generating a default synthetic dataset...")
        from data.dataset_generator import generate_dataset
        generate_dataset(samples_dir, num_samples=600, size=cfg["data"]["img_size"],
                          seed=cfg["data"]["seed"])

    ds = DefectImageDataset(samples_dir, img_size=cfg["data"]["img_size"])
    X, y_cls, y_bbox, y_sev = ds.get_array()
    (Xtr, ytr_c, ytr_b, ytr_s), (Xval, yval_c, yval_b, yval_s) = train_val_split(
        X, y_cls, y_bbox, y_sev, val_frac=cfg["data"]["val_frac"], seed=cfg["data"]["seed"]
    )
    print(f"Train: {Xtr.shape[0]} samples | Val: {Xval.shape[0]} samples | classes: {DEFECT_CLASSES}")

    net = DefectNet(img_size=cfg["data"]["img_size"], num_classes=cfg["model"]["num_classes"],
                     seed=cfg["train"]["seed"])
    net.optimizer.lr = cfg["train"]["learning_rate"]

    best_val_loss = float("inf")
    ckpt_path = os.path.join(root, cfg["model"]["checkpoint_path"])
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        t0 = time.time()
        epoch_losses = []
        for xb, ycb, ybb, ysb in iterate_minibatches(Xtr, ytr_c, ytr_b, ytr_s,
                                                       batch_size=cfg["train"]["batch_size"],
                                                       shuffle=True, seed=epoch):
            d = net.compute_loss_and_backward(
                xb, ycb, ybb, ysb,
                bbox_loss_weight=cfg["train"]["bbox_loss_weight"],
                sev_loss_weight=cfg["train"]["severity_loss_weight"],
            )
            net.step()
            epoch_losses.append(d["total_loss"])

        val_metrics = evaluate(net, Xval, yval_c, yval_b, yval_s)
        train_loss = float(np.mean(epoch_losses))
        dt = time.time() - t0
        print(f"Epoch {epoch:02d}/{cfg['train']['epochs']} | train_loss={train_loss:.4f} "
              f"| val_loss={val_metrics['avg_loss']:.4f} | val_acc={val_metrics['accuracy']*100:.1f}% "
              f"| {dt:.1f}s")

        if val_metrics["avg_loss"] < best_val_loss:
            best_val_loss = val_metrics["avg_loss"]
            net.save(ckpt_path)
            print(f"  -> new best model saved to {ckpt_path}")

    print("Training complete.")
    print(f"Best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="training/config.yaml")
    args = parser.parse_args()
    main(args.config)
