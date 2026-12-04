"""
real_dataset_loader.py
------------------------
Loader for the REAL Kaggle dataset: "Real-life Industrial Dataset of
Casting Product" (submersible pump impeller castings, binary labels).

Kaggle page:
    https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product

After downloading + unzipping, you'll typically get a folder structure like:

    casting_data/
        train/
            def_front/   <- defective images
            ok_front/    <- good images
        test/
            def_front/
            ok_front/

(there may also be a `casting_512x512/` variant with the same layout).

This loader does NOT assume an exact folder name — it walks the given
root directory recursively and treats any subfolder whose name contains
"def" as the DEFECTIVE class (label 1) and any subfolder whose name
contains "ok" as the GOOD class (label 0). This makes it robust to
whichever exact zip layout Kaggle gives you.

Unlike the synthetic generator, this real dataset has:
    - NO defect-type sub-labels (crack/dent/rust/scratch) — just binary
    - NO bounding box annotations
    - NO severity score

So downstream we train DefectNet in a 2-class mode (ok / defective) with
the bbox loss disabled, and treat "confidence" as the main output. The
Generative AI layer still works — see the new "defective" entry added to
genai/knowledge_base.py with casting-specific root causes.
"""
import os

import numpy as np
from PIL import Image

REAL_CLASSES = ["ok", "defective"]
IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def _find_image_files(root_dir):
    """Returns list of (filepath, label) by walking root_dir and classifying
    by folder name containing 'def' (defective=1) or 'ok' (ok=0)."""
    samples = []
    for dirpath, _, filenames in os.walk(root_dir):
        folder_name = os.path.basename(dirpath).lower()
        if "def" in folder_name:
            label = 1
        elif "ok" in folder_name:
            label = 0
        else:
            continue
        for fname in filenames:
            if fname.lower().endswith(IMG_EXTENSIONS):
                samples.append((os.path.join(dirpath, fname), label))
    return samples


class RealCastingDataset:
    def __init__(self, root_dir, img_size=64, max_samples=None, seed=0):
        self.root_dir = root_dir
        self.img_size = img_size
        self.samples = _find_image_files(root_dir)
        if not self.samples:
            raise FileNotFoundError(
                f"No images found under {root_dir}. Expected subfolders with 'def' "
                f"(defective) or 'ok' (good) in their name, e.g. def_front/, ok_front/. "
                f"Download from: https://www.kaggle.com/datasets/"
                f"ravirajsinh45/real-life-industrial-dataset-of-casting-product"
            )
        if max_samples and len(self.samples) > max_samples:
            rng = np.random.RandomState(seed)
            idx = rng.choice(len(self.samples), max_samples, replace=False)
            self.samples = [self.samples[i] for i in idx]

    def __len__(self):
        return len(self.samples)

    def _load_image(self, path):
        img = Image.open(path).convert("RGB")
        if img.size != (self.img_size, self.img_size):
            img = img.resize((self.img_size, self.img_size))
        arr = np.asarray(img, dtype=np.float64) / 255.0
        return arr.transpose(2, 0, 1)  # C,H,W

    def get_array(self):
        n = len(self.samples)
        X = np.zeros((n, 3, self.img_size, self.img_size), dtype=np.float64)
        y_cls = np.zeros(n, dtype=np.int64)
        # No real bbox/severity labels available -> zeros / class-proxy severity
        y_bbox = np.zeros((n, 4), dtype=np.float64)
        y_sev = np.zeros(n, dtype=np.float64)
        for i, (path, label) in enumerate(self.samples):
            X[i] = self._load_image(path)
            y_cls[i] = label
            y_sev[i] = float(label)  # crude proxy: defective=1.0, ok=0.0
        return X, y_cls, y_bbox, y_sev

    def class_counts(self):
        counts = {"ok": 0, "defective": 0}
        for _, label in self.samples:
            counts[REAL_CLASSES[label]] += 1
        return counts
