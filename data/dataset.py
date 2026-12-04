"""
dataset.py
----------
Loads the synthetic image samples + labels.json produced by
dataset_generator.py, and exposes a minimal NumPy-batch iterator
(no torch dependency, mirrors what a torch DataLoader would give you).
"""
import json
import os

import numpy as np
from PIL import Image

from models.backbone import DEFECT_CLASSES

CLASS_TO_IDX = {c: i for i, c in enumerate(DEFECT_CLASSES)}


class DefectImageDataset:
    def __init__(self, root_dir, img_size=64):
        self.root_dir = root_dir
        self.img_size = img_size
        label_path = os.path.join(root_dir, "labels.json")
        if not os.path.exists(label_path):
            raise FileNotFoundError(
                f"No labels.json found in {root_dir}. Run data/dataset_generator.py first."
            )
        with open(label_path) as f:
            self.records = json.load(f)

    def __len__(self):
        return len(self.records)

    def _load_image(self, fname):
        img = Image.open(os.path.join(self.root_dir, fname)).convert("RGB")
        if img.size != (self.img_size, self.img_size):
            img = img.resize((self.img_size, self.img_size))
        arr = np.asarray(img, dtype=np.float64) / 255.0
        return arr.transpose(2, 0, 1)  # C,H,W

    def get_array(self):
        """Load the whole (small) synthetic dataset into memory as arrays."""
        n = len(self.records)
        X = np.zeros((n, 3, self.img_size, self.img_size), dtype=np.float64)
        y_cls = np.zeros(n, dtype=np.int64)
        y_bbox = np.zeros((n, 4), dtype=np.float64)
        y_sev = np.zeros(n, dtype=np.float64)
        for i, rec in enumerate(self.records):
            X[i] = self._load_image(rec["file"])
            y_cls[i] = CLASS_TO_IDX[rec["defect_type"]]
            y_bbox[i] = rec["bbox"]
            y_sev[i] = rec["severity"]
        return X, y_cls, y_bbox, y_sev


def train_val_split(X, y_cls, y_bbox, y_sev, val_frac=0.2, seed=0):
    n = X.shape[0]
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    n_val = int(n * val_frac)
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    return (
        (X[train_idx], y_cls[train_idx], y_bbox[train_idx], y_sev[train_idx]),
        (X[val_idx], y_cls[val_idx], y_bbox[val_idx], y_sev[val_idx]),
    )


def iterate_minibatches(X, y_cls, y_bbox, y_sev, batch_size=16, shuffle=True, seed=None):
    n = X.shape[0]
    idx = np.arange(n)
    if shuffle:
        rng = np.random.RandomState(seed)
        rng.shuffle(idx)
    for start in range(0, n, batch_size):
        b = idx[start:start + batch_size]
        yield X[b], y_cls[b], y_bbox[b], y_sev[b]
