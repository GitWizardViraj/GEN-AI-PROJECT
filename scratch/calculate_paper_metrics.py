import os
import sys
import time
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


def compute_ap(probs, preds, bbox_pred, y_cls, y_bbox, class_idx, iou_threshold=0.50):
    """
    Computes Average Precision (AP) for a given class at a specified IoU threshold.
    For defect classes (class_idx > 0):
      A prediction for sample i is TP if pred_class == class_idx AND gt_class == class_idx AND IoU >= iou_threshold.
    For normal class (class_idx == 0):
      A prediction for sample i is TP if pred_class == 0 AND gt_class == 0.
    """
    n_gt = (y_cls == class_idx).sum()
    if n_gt == 0:
        return 0.0

    # Get confidence scores for this class
    scores = probs[:, class_idx]
    # Sort samples by confidence score descending
    order = np.argsort(-scores)
    
    tp = np.zeros(len(order))
    fp = np.zeros(len(order))
    
    for rank, i in enumerate(order):
        pred_c = preds[i]
        gt_c = y_cls[i]
        
        if class_idx == 0:  # Normal class
            if pred_c == 0 and gt_c == 0:
                tp[rank] = 1.0
            elif pred_c == 0 and gt_c != 0:
                fp[rank] = 1.0
        else:  # Defect classes
            if gt_c == class_idx:
                # Calculate IoU with target bbox
                iou = bbox_iou(bbox_pred[i:i+1], y_bbox[i:i+1])[0]
                if pred_c == class_idx and iou >= iou_threshold:
                    tp[rank] = 1.0
                else:
                    fp[rank] = 1.0
            else:
                if pred_c == class_idx:
                    fp[rank] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    
    recalls = tp_cum / n_gt
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)

    # 11-point interpolated AP or COCO continuous AUC
    # 11-point interpolation:
    ap = 0.0
    for t in np.arange(0.0, 1.1, 0.1):
        mask = recalls >= t
        if np.any(mask):
            p = np.max(precisions[mask])
        else:
            p = 0.0
        ap += p / 11.0
        
    return ap


def evaluate_dataset(X, y_cls, y_bbox, y_sev, net, dataset_name="Validation"):
    probs, bbox_pred, sev_pred = net.predict(X)
    preds = probs.argmax(axis=1)

    n_classes = len(DEFECT_CLASSES)
    
    # 1. Classification Metrics
    tp_all = 0
    fp_all = 0
    fn_all = 0
    
    class_metrics = {}
    
    for c in range(n_classes):
        c_name = DEFECT_CLASSES[c]
        tp = ((preds == c) & (y_cls == c)).sum()
        fp = ((preds == c) & (y_cls != c)).sum()
        fn = ((preds != c) & (y_cls == c)).sum()
        support = (y_cls == c).sum()
        
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        
        ap50 = compute_ap(probs, preds, bbox_pred, y_cls, y_bbox, c, iou_threshold=0.50)
        
        class_metrics[c_name] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "ap50": ap50,
            "support": support,
            "tp": tp, "fp": fp, "fn": fn
        }
        
        tp_all += tp
        fp_all += fp
        fn_all += fn

    # Overall Metrics across defect classes (or all classes)
    # Macro averages (averaging across classes)
    macro_prec = np.mean([class_metrics[DEFECT_CLASSES[c]]["precision"] for c in range(n_classes)])
    macro_rec = np.mean([class_metrics[DEFECT_CLASSES[c]]["recall"] for c in range(n_classes)])
    macro_f1 = 2 * macro_prec * macro_rec / (macro_prec + macro_rec) if (macro_prec + macro_rec) > 0 else 0.0
    
    # Weighted / Overall total Precision, Recall, F1
    overall_acc = (preds == y_cls).mean()
    overall_prec = tp_all / (tp_all + fp_all) if (tp_all + fp_all) > 0 else 0.0
    overall_rec = tp_all / (tp_all + fn_all) if (tp_all + fn_all) > 0 else 0.0
    overall_f1 = 2 * overall_prec * overall_rec / (overall_prec + overall_rec) if (overall_prec + overall_rec) > 0 else 0.0

    # mAP@50 (mean over all 5 classes)
    mAP50 = np.mean([class_metrics[DEFECT_CLASSES[c]]["ap50"] for c in range(n_classes)])
    # mAP@50 for defect classes only (crack, dent, rust, scratch)
    mAP50_defects = np.mean([class_metrics[c]["ap50"] for c in DEFECT_CLASSES if c != "normal"])

    # mAP@50:95
    iou_thresholds = np.arange(0.50, 1.00, 0.05)
    maps_at_thresholds = []
    for t in iou_thresholds:
        aps = [compute_ap(probs, preds, bbox_pred, y_cls, y_bbox, c, iou_threshold=t) for c in range(n_classes)]
        maps_at_thresholds.append(np.mean(aps))
    mAP50_95 = np.mean(maps_at_thresholds)
    
    # mAP@50:95 for defects only
    maps_at_thresholds_defects = []
    for t in iou_thresholds:
        aps = [compute_ap(probs, preds, bbox_pred, y_cls, y_bbox, c, iou_threshold=t) for c in range(n_classes) if DEFECT_CLASSES[c] != "normal"]
        maps_at_thresholds_defects.append(np.mean(aps))
    mAP50_95_defects = np.mean(maps_at_thresholds_defects)

    return {
        "class_metrics": class_metrics,
        "macro_prec": macro_prec,
        "macro_rec": macro_rec,
        "macro_f1": macro_f1,
        "overall_acc": overall_acc,
        "overall_prec": overall_prec,
        "overall_rec": overall_rec,
        "overall_f1": overall_f1,
        "mAP50": mAP50,
        "mAP50_defects": mAP50_defects,
        "mAP50_95": mAP50_95,
        "mAP50_95_defects": mAP50_95_defects
    }


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg_path = os.path.join(root, "training", "config.yaml")
    ckpt_path = os.path.join(root, "checkpoints", "defectnet.npz")
    
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    samples_dir = os.path.join(root, cfg["data"]["samples_dir"])
    ds = DefectImageDataset(samples_dir, img_size=cfg["data"]["img_size"])
    X, y_cls, y_bbox, y_sev = ds.get_array()
    
    (Xtr, ytr_c, ytr_b, ytr_s), (Xval, yval_c, yval_b, yval_s) = train_val_split(
        X, y_cls, y_bbox, y_sev, val_frac=cfg["data"]["val_frac"], seed=cfg["data"]["seed"]
    )
    
    net = DefectNet(img_size=cfg["data"]["img_size"], num_classes=cfg["model"]["num_classes"])
    net.load(ckpt_path)

    # 1. Evaluate on Validation Set (120 samples)
    res_val = evaluate_dataset(Xval, yval_c, yval_b, yval_s, net, "Validation")
    
    # 2. Evaluate on Full Set (600 samples)
    res_full = evaluate_dataset(X, y_cls, y_bbox, y_sev, net, "Full")

    # 3. Measure Inference Speed (FPS)
    dummy_input = Xval[:1]
    # Warmup
    for _ in range(50):
        net.predict(dummy_input)
        
    n_runs = 500
    t0 = time.time()
    for _ in range(n_runs):
        net.predict(dummy_input)
    t1 = time.time()
    avg_latency_ms = ((t1 - t0) / n_runs) * 1000.0
    fps = 1000.0 / avg_latency_ms

    # Batch size 16 inference speed
    dummy_batch = Xval[:16] if len(Xval) >= 16 else Xval
    t0 = time.time()
    for _ in range(n_runs):
        net.predict(dummy_batch)
    t1 = time.time()
    batch_fps = (len(dummy_batch) * n_runs) / (t1 - t0)

    # 4. Checkpoint File Size & Model Parameter Size
    file_size_bytes = os.path.getsize(ckpt_path)
    file_size_mb = file_size_bytes / (1024 * 1024)
    
    total_params = 0
    for name, layer in [("conv1", net.conv1), ("conv2", net.conv2), ("fc1", net.fc1),
                         ("cls_head", net.cls_head), ("bbox_head", net.bbox_head),
                         ("sev_head", net.sev_head)]:
        total_params += layer.W.size + layer.b.size
    param_size_mb = (total_params * 4) / (1024 * 1024)  # 4 bytes per float32

    print("=" * 70)
    print("RESULTS FOR VALIDATION SPLIT (120 samples)")
    print("=" * 70)
    print(f"{'Class':<15}{'Precision':<12}{'Recall':<12}{'F1-Score':<12}{'AP@50':<12}")
    print("-" * 63)
    for c in DEFECT_CLASSES:
        m = res_val["class_metrics"][c]
        print(f"{c.capitalize():<15}{m['precision']:<12.4f}{m['recall']:<12.4f}{m['f1']:<12.4f}{m['ap50']:<12.4f}")
    print("-" * 63)
    print(f"{'Macro Average':<15}{res_val['macro_prec']:<12.4f}{res_val['macro_rec']:<12.4f}{res_val['macro_f1']:<12.4f}{res_val['mAP50']:<12.4f}")
    print(f"{'Overall (Total)':<15}{res_val['overall_prec']:<12.4f}{res_val['overall_rec']:<12.4f}{res_val['overall_f1']:<12.4f}{res_val['mAP50']:<12.4f}")

    print("\nOVERALL DETECTION & SPEED MEASURES (Validation Set):")
    print(f"Precision (all classes): {res_val['overall_prec']:.4f} (Macro: {res_val['macro_prec']:.4f})")
    print(f"Recall (all classes):    {res_val['overall_rec']:.4f} (Macro: {res_val['macro_rec']:.4f})")
    print(f"F1 score:                {res_val['overall_f1']:.4f} (Macro: {res_val['macro_f1']:.4f})")
    print(f"mAP@50:                  {res_val['mAP50']:.4f} (Defects only: {res_val['mAP50_defects']:.4f})")
    print(f"mAP@50:95:               {res_val['mAP50_95']:.4f} (Defects only: {res_val['mAP50_95_defects']:.4f})")
    print(f"Inference speed (FPS):   {fps:.2f} (Single image), {batch_fps:.2f} (Batch 16)")
    print(f"Model size (MB):         {file_size_mb:.2f} MB (File), {param_size_mb:.2f} MB (Parameters)")

    print("\n" + "=" * 70)
    print("RESULTS FOR FULL DATASET (600 samples)")
    print("=" * 70)
    print(f"{'Class':<15}{'Precision':<12}{'Recall':<12}{'F1-Score':<12}{'AP@50':<12}")
    print("-" * 63)
    for c in DEFECT_CLASSES:
        m = res_full["class_metrics"][c]
        print(f"{c.capitalize():<15}{m['precision']:<12.4f}{m['recall']:<12.4f}{m['f1']:<12.4f}{m['ap50']:<12.4f}")
    print("-" * 63)
    print(f"{'Macro Average':<15}{res_full['macro_prec']:<12.4f}{res_full['macro_rec']:<12.4f}{res_full['macro_f1']:<12.4f}{res_full['mAP50']:<12.4f}")
    print(f"{'Overall (Total)':<15}{res_full['overall_prec']:<12.4f}{res_full['overall_rec']:<12.4f}{res_full['overall_f1']:<12.4f}{res_full['mAP50']:<12.4f}")

    print("\nOVERALL DETECTION & SPEED MEASURES (Full Set):")
    print(f"Precision (all classes): {res_full['overall_prec']:.4f} (Macro: {res_full['macro_prec']:.4f})")
    print(f"Recall (all classes):    {res_full['overall_rec']:.4f} (Macro: {res_full['macro_rec']:.4f})")
    print(f"F1 score:                {res_full['overall_f1']:.4f} (Macro: {res_full['macro_f1']:.4f})")
    print(f"mAP@50:                  {res_full['mAP50']:.4f} (Defects only: {res_full['mAP50_defects']:.4f})")
    print(f"mAP@50:95:               {res_full['mAP50_95']:.4f} (Defects only: {res_full['mAP50_95_defects']:.4f})")

if __name__ == "__main__":
    main()
