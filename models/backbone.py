"""
backbone.py
-----------
DefectNet: the "Core AI Defect Detection Pipeline (Discriminative AI)" block
from the system block diagram.

Architecture (multi-task CNN, all layers hand-rolled in NumPy, see layers.py):

    Input RGB 64x64x3
        -> Conv(3->8, 5x5, pad2) -> ReLU -> MaxPool2        (32x32x8)
        -> Conv(8->16, 3x3, pad1) -> ReLU -> MaxPool2        (16x16x16)
        -> Flatten -> Dense(4096 -> 128) -> ReLU
        -> [Classification head: Dense(128 -> num_classes)]   softmax / CE
        -> [BBox head:           Dense(128 -> 4)]             sigmoid / MSE
        -> [Severity head:       Dense(128 -> 1)]              sigmoid / MSE

This mirrors the synopsis's "Defective Part Localization & Classification
(Defect Type, Location, Severity)" block: one shared trunk, three heads.
"""
import numpy as np
from models.layers import Conv2D, ReLU, MaxPool2D, Flatten, Dense, Adam, sigmoid, softmax

DEFECT_CLASSES = ["normal", "crack", "dent", "rust", "scratch"]
NUM_CLASSES = len(DEFECT_CLASSES)


class DefectNet:
    def __init__(self, img_size=64, num_classes=NUM_CLASSES, seed=42):
        np.random.seed(seed)
        self.img_size = img_size

        self.conv1 = Conv2D(3, 8, k=5, stride=1, pad=2, name="conv1")
        self.relu1 = ReLU()
        self.pool1 = MaxPool2D(2, 2)

        self.conv2 = Conv2D(8, 16, k=3, stride=1, pad=1, name="conv2")
        self.relu2 = ReLU()
        self.pool2 = MaxPool2D(2, 2)

        self.flatten = Flatten()
        flat_dim = 16 * (img_size // 4) * (img_size // 4)
        self.fc1 = Dense(flat_dim, 128, name="fc1")
        self.relu3 = ReLU()

        self.cls_head = Dense(128, num_classes, name="cls_head")
        self.bbox_head = Dense(128, 4, name="bbox_head")
        self.sev_head = Dense(128, 1, name="sev_head")

        self.optimizer = Adam(lr=1e-3)

    # ---------------------------------------------------------------- #
    def forward(self, x):
        """x: (N, 3, H, W) float array in [0, 1]. Returns raw head logits."""
        h = self.pool1.forward(self.relu1.forward(self.conv1.forward(x)))
        h = self.pool2.forward(self.relu2.forward(self.conv2.forward(h)))
        h = self.flatten.forward(h)
        h = self.relu3.forward(self.fc1.forward(h))
        self._trunk_out = h
        cls_logits = self.cls_head.forward(h)
        bbox_logits = self.bbox_head.forward(h)
        sev_logits = self.sev_head.forward(h)
        return cls_logits, bbox_logits, sev_logits

    def predict(self, x):
        """Inference: returns class probs, bbox in [0,1] (cx,cy,w,h), severity in [0,1]."""
        cls_logits, bbox_logits, sev_logits = self.forward(x)
        probs = softmax(cls_logits)
        bbox = sigmoid(bbox_logits)
        sev = sigmoid(sev_logits)
        return probs, bbox, sev

    # ---------------------------------------------------------------- #
    def compute_loss_and_backward(self, x, y_cls, y_bbox, y_sev, bbox_loss_weight=2.0, sev_loss_weight=1.0):
        """
        y_cls:  (N,) int class ids
        y_bbox: (N,4) normalized cx,cy,w,h  (ignored for 'normal' class rows)
        y_sev:  (N,) float in [0,1]
        """
        n = x.shape[0]
        cls_logits, bbox_logits, sev_logits = self.forward(x)

        # --- classification: softmax cross-entropy ---
        probs = softmax(cls_logits)
        cls_loss = -np.log(np.clip(probs[np.arange(n), y_cls], 1e-9, 1.0)).mean()
        dcls = probs.copy()
        dcls[np.arange(n), y_cls] -= 1
        dcls /= n

        # --- bbox: sigmoid + MSE, only for defective rows (class != 0/normal) ---
        bbox_pred = sigmoid(bbox_logits)
        defect_mask = (y_cls != 0).astype(np.float64).reshape(-1, 1)
        bbox_err = (bbox_pred - y_bbox) * defect_mask
        bbox_loss = (bbox_err ** 2).sum() / max(defect_mask.sum(), 1)
        dbbox_pred = 2 * bbox_err / max(defect_mask.sum(), 1)
        dbbox_logits = dbbox_pred * bbox_pred * (1 - bbox_pred) * bbox_loss_weight

        # --- severity: sigmoid + MSE ---
        sev_pred = sigmoid(sev_logits).reshape(-1)
        sev_err = sev_pred - y_sev
        sev_loss = (sev_err ** 2).mean()
        dsev_pred = (2 * sev_err / n).reshape(-1, 1)
        dsev_logits = dsev_pred * (sev_pred.reshape(-1, 1)) * (1 - sev_pred.reshape(-1, 1)) * sev_loss_weight

        total_loss = cls_loss + bbox_loss_weight * bbox_loss + sev_loss_weight * sev_loss

        # --- backward pass through shared trunk ---
        d_trunk = (self.cls_head.backward(dcls)
                   + self.bbox_head.backward(dbbox_logits)
                   + self.sev_head.backward(dsev_logits))
        d_trunk = self.relu3.backward(d_trunk)
        d_trunk = self.fc1.backward(d_trunk)
        d_trunk = self.flatten.backward(d_trunk)
        d_trunk = self.pool2.backward(d_trunk)
        d_trunk = self.relu2.backward(d_trunk)
        d_trunk = self.conv2.backward(d_trunk)
        d_trunk = self.pool1.backward(d_trunk)
        d_trunk = self.relu1.backward(d_trunk)
        self.conv1.backward(d_trunk)

        return {
            "total_loss": float(total_loss),
            "cls_loss": float(cls_loss),
            "bbox_loss": float(bbox_loss),
            "sev_loss": float(sev_loss),
        }

    def step(self):
        pairs = []
        for layer in [self.conv1, self.conv2, self.fc1, self.cls_head, self.bbox_head, self.sev_head]:
            pairs.extend(layer.params_and_grads())
        self.optimizer.step(pairs)

    # ---------------------------------------------------------------- #
    def save(self, path):
        state = {}
        for name, layer in [("conv1", self.conv1), ("conv2", self.conv2), ("fc1", self.fc1),
                             ("cls_head", self.cls_head), ("bbox_head", self.bbox_head),
                             ("sev_head", self.sev_head)]:
            state[f"{name}.W"] = layer.W
            state[f"{name}.b"] = layer.b
        np.savez(path, **state)

    def load(self, path):
        data = np.load(path)
        for name, layer in [("conv1", self.conv1), ("conv2", self.conv2), ("fc1", self.fc1),
                             ("cls_head", self.cls_head), ("bbox_head", self.bbox_head),
                             ("sev_head", self.sev_head)]:
            layer.W = data[f"{name}.W"]
            layer.b = data[f"{name}.b"]
