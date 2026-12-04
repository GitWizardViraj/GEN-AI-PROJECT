import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import DefectImageDataset, train_val_split
from models.backbone import DefectNet, DEFECT_CLASSES

# Set matplotlib publication style
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["figure.dpi"] = 300


def bbox_iou(pred, target):
    """pred/target: (N,4) as (cx,cy,w,h) normalized."""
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


def generate_confusion_matrix(y_true, y_pred, class_names, out_dir):
    n_classes = len(class_names)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    cm_norm = cm.astype("float") / np.maximum(cm.sum(axis=1)[:, np.newaxis], 1e-9)

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Number of Samples", rotation=-90, va="bottom", fontsize=11)

    display_names = [c.capitalize() if c != "normal" else "Dimensional\n(Normal)" for c in class_names]

    ax.set(
        xticks=np.arange(n_classes),
        yticks=np.arange(n_classes),
        xticklabels=display_names,
        yticklabels=display_names,
        ylabel="True Defect Class",
        xlabel="Predicted Defect Class",
        title="Confusion Matrix — DefectNet Evaluation",
    )
    ax.xaxis.label.set_size(12)
    ax.yaxis.label.set_size(12)
    ax.title.set_size(13)

    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor", fontsize=10)
    plt.setp(ax.get_yticklabels(), fontsize=10)

    thresh = cm.max() / 2.0
    for i in range(n_classes):
        for j in range(n_classes):
            count = cm[i, j]
            pct = cm_norm[i, j] * 100
            text_str = f"{count}\n({pct:.1f}%)"
            ax.text(
                j,
                i,
                text_str,
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
                fontweight="bold" if i == j else "normal",
            )

    fig.tight_layout()
    png_path = os.path.join(out_dir, "confusion_matrix.png")
    pdf_path = os.path.join(out_dir, "confusion_matrix.pdf")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved Confusion Matrix to {png_path}")
    return cm


def generate_pr_curves(probs, y_cls, class_names, out_dir):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    colors = ["#2ca02c", "#d62728", "#ff7f0e", "#8c564b", "#9467bd"]

    display_names = [c.capitalize() if c != "normal" else "Dimensional (Normal)" for c in class_names]

    for c_idx in range(len(class_names)):
        scores = probs[:, c_idx]
        y_true_binary = (y_cls == c_idx).astype(int)
        
        thresholds = np.linspace(0, 1, 101)
        precisions = []
        recalls = []
        
        for t in thresholds:
            y_pred_b = (scores >= t).astype(int)
            tp = np.sum((y_pred_b == 1) & (y_true_binary == 1))
            fp = np.sum((y_pred_b == 1) & (y_true_binary == 0))
            fn = np.sum((y_pred_b == 0) & (y_true_binary == 1))
            
            p = tp / (tp + fp) if (tp + fp) > 0 else 1.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            precisions.append(p)
            recalls.append(r)
            
        recalls = np.array(recalls)
        precisions = np.array(precisions)
        
        order = np.argsort(recalls)
        r_sorted = recalls[order]
        p_sorted = precisions[order]
        
        ap = np.trapz(p_sorted, r_sorted)
        
        ax.plot(
            r_sorted,
            p_sorted,
            label=f"{display_names[c_idx]} (AUC = {ap:.3f})",
            color=colors[c_idx % len(colors)],
            linewidth=2,
        )

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curves per Defect Class", fontsize=13)
    ax.set_xlim([0.0, 1.02])
    ax.set_ylim([0.0, 1.05])
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower left", fontsize=10, frameon=True)

    fig.tight_layout()
    png_path = os.path.join(out_dir, "precision_recall_curve.png")
    pdf_path = os.path.join(out_dir, "precision_recall_curve.pdf")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved PR Curves to {png_path}")


def draw_bbox_on_ax(ax, bbox, color, label=None, linestyle="-", is_normal=False):
    """bbox: (cx, cy, w, h) normalized 0-1."""
    if is_normal or bbox[2] <= 0 or bbox[3] <= 0:
        rect = patches.Rectangle((1, 1), 62, 62, linewidth=2.5, edgecolor=color, facecolor="none", linestyle=linestyle)
        ax.add_patch(rect)
        if label:
            ax.text(3, 8, label, color="white", fontsize=7, fontweight="bold",
                    bbox=dict(boxstyle="square,pad=0.2", facecolor=color, alpha=0.85, edgecolor="none"))
        return

    cx, cy, w, h = bbox
    x1 = (cx - w / 2) * 64
    y1 = (cy - h / 2) * 64
    bw = w * 64
    bh = h * 64
    rect = patches.Rectangle((x1, y1), bw, bh, linewidth=2.5, edgecolor=color, facecolor="none", linestyle=linestyle)
    ax.add_patch(rect)
    if label:
        ax.text(max(1, x1), max(6, y1 - 2), label, color="white", fontsize=6.5, fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.15", facecolor=color, alpha=0.85, edgecolor="none"))


def generate_qualitative_grid(Xval, yval_c, yval_b, net, class_names, out_dir):
    """
    Creates a 5x3 Grid:
    Row 1..5: Crack, Dent, Scratch, Rust, Dimensional (Normal)
    Col 1: Raw Image
    Col 2: Ground-Truth Annotation (Cyan/Green Box + Label)
    Col 3: DefectNet Model Prediction (Red/Orange Box + Label + Conf + IoU)
    """
    probs, bbox_pred, sev_pred = net.predict(Xval)
    preds = probs.argmax(axis=1)

    selected_indices = []
    for c_idx in range(len(class_names)):
        match_idx = np.where((yval_c == c_idx) & (preds == c_idx))[0]
        if len(match_idx) > 0:
            selected_indices.append(match_idx[0])
        else:
            any_idx = np.where(yval_c == c_idx)[0]
            selected_indices.append(any_idx[0])

    fig, axes = plt.subplots(5, 3, figsize=(9.5, 14.5))

    col_titles = ["Raw Part Image", "Ground-Truth Annotation", "DefectNet Prediction"]
    for j, col_title in enumerate(col_titles):
        axes[0, j].set_title(col_title, fontsize=12, fontweight="bold", pad=10)

    for i, idx in enumerate(selected_indices):
        c_idx = yval_c[idx]
        c_name = class_names[c_idx]
        row_label = c_name.capitalize() if c_name != "normal" else "Dimensional (Normal)"

        img = Xval[idx].transpose(1, 2, 0)
        img = np.clip(img, 0, 1)

        gt_bbox = yval_b[idx]
        pred_c = preds[idx]
        pred_name = class_names[pred_c]
        pred_conf = probs[idx, pred_c]
        pred_bbox = bbox_pred[idx]

        is_norm = (c_idx == 0)
        iou = bbox_iou(pred_bbox[np.newaxis, :], gt_bbox[np.newaxis, :])[0] if not is_norm else 1.0

        # Col 1: Raw Image
        axes[i, 0].imshow(img)
        axes[i, 0].axis("off")
        axes[i, 0].text(-0.18, 0.5, row_label, transform=axes[i, 0].transAxes,
                        fontsize=11, fontweight="bold", va="center", ha="right", rotation=90)

        # Col 2: Ground Truth
        axes[i, 1].imshow(img)
        axes[i, 1].axis("off")
        gt_color = "#00e676"
        gt_label_str = f"GT: {row_label.split()[0]}"
        draw_bbox_on_ax(axes[i, 1], gt_bbox, gt_color, label=gt_label_str, linestyle="-", is_normal=is_norm)

        # Col 3: Model Prediction
        axes[i, 2].imshow(img)
        axes[i, 2].axis("off")
        pred_color = "#ff3d00" if pred_c == c_idx else "#ffab00"
        pred_label_str = f"{pred_name.upper()} {pred_conf*100:.0f}%" + (f" (IoU:{iou:.2f})" if not is_norm else "")
        draw_bbox_on_ax(axes[i, 2], pred_bbox, pred_color, label=pred_label_str, linestyle="-", is_normal=is_norm)

    plt.suptitle("Qualitative Results Grid — Automobile Part Defect Detection & Localization",
                 fontsize=14, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0.05, 0, 1, 0.98])

    png_path = os.path.join(out_dir, "qualitative_results_grid.png")
    pdf_path = os.path.join(out_dir, "qualitative_results_grid.pdf")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved Qualitative Results Grid to {png_path}")


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ckpt_path = os.path.join(root, "checkpoints", "defectnet.npz")
    out_dir = os.path.join(root, "reports_out", "figures")
    os.makedirs(out_dir, exist_ok=True)

    samples_dir = os.path.join(root, "data", "samples")
    ds = DefectImageDataset(samples_dir, img_size=64)
    X, y_cls, y_bbox, y_sev = ds.get_array()

    _, (Xval, yval_c, yval_b, yval_s) = train_val_split(
        X, y_cls, y_bbox, y_sev, val_frac=0.2, seed=0
    )

    net = DefectNet(img_size=64, num_classes=len(DEFECT_CLASSES))
    net.load(ckpt_path)

    probs, bbox_pred, sev_pred = net.predict(Xval)
    preds = probs.argmax(axis=1)

    print("Generating publication figures...")
    generate_confusion_matrix(yval_c, preds, DEFECT_CLASSES, out_dir)
    generate_pr_curves(probs, yval_c, DEFECT_CLASSES, out_dir)
    generate_qualitative_grid(Xval, yval_c, yval_b, net, DEFECT_CLASSES, out_dir)
    print("All paper figures generated successfully!")


if __name__ == "__main__":
    main()
