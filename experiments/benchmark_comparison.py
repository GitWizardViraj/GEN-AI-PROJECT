"""
benchmark_comparison.py
------------------------
Compares three baselines on the validation split, mirroring the reference
project's benchmark script:

    1. Random guess classifier
    2. Handcrafted-feature MLP (mean RGB + simple edge-density feature -> sklearn MLP)
    3. DefectNet (our trained CNN)

Usage:
    python experiments/benchmark_comparison.py
"""
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import DefectImageDataset, train_val_split
from models.backbone import DefectNet, DEFECT_CLASSES


def handcrafted_features(X):
    """X: (N,3,H,W) in [0,1]. Returns simple engineered features per image:
    per-channel mean/std + a crude Sobel-based edge-density proxy."""
    n = X.shape[0]
    feats = []
    for i in range(n):
        img = X[i]  # (3,H,W)
        mean_rgb = img.mean(axis=(1, 2))
        std_rgb = img.std(axis=(1, 2))
        gray = img.mean(axis=0)
        gx = np.abs(np.diff(gray, axis=1)).mean()
        gy = np.abs(np.diff(gray, axis=0)).mean()
        feats.append(np.concatenate([mean_rgb, std_rgb, [gx, gy]]))
    return np.array(feats)


def run_random_baseline(y_val, n_classes):
    rng = np.random.RandomState(0)
    preds = rng.randint(0, n_classes, size=len(y_val))
    return (preds == y_val).mean()


def run_handcrafted_mlp(Xtr, ytr, Xval, yval):
    from sklearn.neural_network import MLPClassifier
    ftr, fval = handcrafted_features(Xtr), handcrafted_features(Xval)
    clf = MLPClassifier(hidden_layer_sizes=(32,), max_iter=500, random_state=0)
    clf.fit(ftr, ytr)
    preds = clf.predict(fval)
    return (preds == yval).mean()


def run_defectnet(Xtr, ytr_c, ytr_b, ytr_s, Xval, yval_c, cfg, root):
    ckpt = os.path.join(root, cfg["model"]["checkpoint_path"])
    net = DefectNet(img_size=cfg["data"]["img_size"], num_classes=cfg["model"]["num_classes"])
    if os.path.exists(ckpt):
        net.load(ckpt)
    else:
        print("  (no checkpoint found, training a quick model for this benchmark...)")
        from data.dataset import iterate_minibatches
        for epoch in range(8):
            for xb, ycb, ybb, ysb in iterate_minibatches(Xtr, ytr_c, ytr_b, ytr_s, 16, True, epoch):
                net.compute_loss_and_backward(xb, ycb, ybb, ysb)
                net.step()
    probs, _, _ = net.predict(Xval)
    preds = probs.argmax(axis=1)
    return (preds == yval_c).mean()


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg_path = os.path.join(root, "training", "config.yaml")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    samples_dir = os.path.join(root, cfg["data"]["samples_dir"])
    ds = DefectImageDataset(samples_dir, img_size=cfg["data"]["img_size"])
    X, y_cls, y_bbox, y_sev = ds.get_array()
    (Xtr, ytr_c, ytr_b, ytr_s), (Xval, yval_c, yval_b, yval_s) = train_val_split(
        X, y_cls, y_bbox, y_sev, val_frac=cfg["data"]["val_frac"], seed=cfg["data"]["seed"]
    )

    print("Running benchmark comparison on the validation split "
          f"({Xval.shape[0]} samples, {len(DEFECT_CLASSES)} classes)...\n")

    acc_random = run_random_baseline(yval_c, len(DEFECT_CLASSES))
    print(f"1. Random guess classifier........ accuracy = {acc_random*100:5.1f}%")

    acc_mlp = run_handcrafted_mlp(Xtr, ytr_c, Xval, yval_c)
    print(f"2. Handcrafted-feature MLP......... accuracy = {acc_mlp*100:5.1f}%")

    acc_cnn = run_defectnet(Xtr, ytr_c, ytr_b, ytr_s, Xval, yval_c, cfg, root)
    print(f"3. DefectNet (ours, trained CNN)... accuracy = {acc_cnn*100:5.1f}%")

    print("\nDefectNet improves over handcrafted features by "
          f"{(acc_cnn - acc_mlp) * 100:+.1f} points and over random guessing by "
          f"{(acc_cnn - acc_random) * 100:+.1f} points.")


if __name__ == "__main__":
    main()
