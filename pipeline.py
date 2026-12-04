"""
pipeline.py
-----------
Wires together every block in the block diagram into one callable
end-to-end pipeline:

    Image Capture -> Preprocessing -> Core AI Defect Detection Pipeline
        -> Defective Part Localization & Classification
        -> Generative AI Integration Layer (root cause, corrective action, synopsis)
        -> Centralized Database (log)
        -> Automated Report Generation (PDF)

Used by both `test_pipeline.py` (smoke test) and `visualizer/app.py`
(Streamlit operator dashboard), so behaviour is identical in both.
"""
import os
from datetime import datetime, timezone

import numpy as np
from PIL import Image

from models.backbone import DefectNet, DEFECT_CLASSES
from data.real_dataset_loader import REAL_CLASSES
from genai.diagnostics import DiagnosticsEngine
from genai.report_generator import build_pdf_report
from database.db import get_connection, log_inspection, fetch_recent

ROOT = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_PATH = os.path.join(ROOT, "checkpoints", "defectnet.npz")
REAL_CHECKPOINT_PATH = os.path.join(ROOT, "checkpoints", "defectnet_real.npz")
REPORTS_DIR = os.path.join(ROOT, "reports_out")

# "synthetic": 5-class (normal/crack/dent/rust/scratch), has bbox+severity
# "real_casting": 2-class (ok/defective) trained on the real Kaggle dataset, no bbox
DATASET_MODES = {
    "synthetic": {"classes": DEFECT_CLASSES, "checkpoint": CHECKPOINT_PATH, "has_bbox": True},
    "real_casting": {"classes": REAL_CLASSES, "checkpoint": REAL_CHECKPOINT_PATH, "has_bbox": False},
}


def preprocess_image(pil_img: Image.Image, img_size: int = 64) -> np.ndarray:
    """Image Data Preprocessing block: resize, normalize to [0,1], CHW."""
    img = pil_img.convert("RGB")
    if img.size != (img_size, img_size):
        img = img.resize((img_size, img_size))
    arr = np.asarray(img, dtype=np.float64) / 255.0
    return arr.transpose(2, 0, 1)[None, ...]  # (1,3,H,W)


class DefectDetectionPipeline:
    def __init__(self, mode: str = "synthetic", checkpoint_path: str = None, img_size: int = 64,
                 use_llm: bool = True):
        if mode not in DATASET_MODES:
            raise ValueError(f"mode must be one of {list(DATASET_MODES)}, got {mode!r}")
        self.mode = mode
        self.classes = DATASET_MODES[mode]["classes"]
        self.has_bbox = DATASET_MODES[mode]["has_bbox"]
        checkpoint_path = checkpoint_path or DATASET_MODES[mode]["checkpoint"]

        self.img_size = img_size
        self.net = DefectNet(img_size=img_size, num_classes=len(self.classes))
        if os.path.exists(checkpoint_path):
            self.net.load(checkpoint_path)
            self.model_loaded = True
        else:
            self.model_loaded = False  # untrained weights; predict() will still run

        from genai.llm_client import LLMClient
        llm = LLMClient() if use_llm else LLMClient(api_key="")
        self.diagnostics = DiagnosticsEngine(llm_client=llm)
        self.db_conn = get_connection()

    # ------------------------------------------------------------------ #
    def inspect(self, pil_img: Image.Image, part_type_hint: str = None,
                generate_report: bool = True, save_image: bool = True) -> dict:
        """Runs the full pipeline on a single PIL image and returns the inspection record."""
        x = preprocess_image(pil_img, self.img_size)
        probs, bbox, sev = self.net.predict(x)

        cls_id = int(probs.argmax(axis=1)[0])
        defect_type = self.classes[cls_id]
        is_defect_free = defect_type in ("normal", "ok")
        confidence = float(probs[0, cls_id])
        if self.has_bbox:
            bbox_out = bbox[0].tolist() if not is_defect_free else [0.0, 0.0, 0.0, 0.0]
        else:
            bbox_out = [0.0, 0.0, 0.0, 0.0]  # real_casting mode has no localization labels
        severity = float(sev[0, 0]) if not is_defect_free else 0.0

        part_type = part_type_hint or ("impeller" if self.mode == "real_casting" else "automobile_part")

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "part_type": part_type,
            "defect_type": defect_type,
            "confidence": confidence,
            "severity": severity,
            "bbox": bbox_out,
        }

        # Generative AI Integration Layer
        record["root_cause"] = self.diagnostics.root_cause_analysis(part_type, defect_type, severity)
        record["corrective_action"] = self.diagnostics.corrective_action(part_type, defect_type, severity)
        record["synopsis"] = self.diagnostics.generate_synopsis(record)

        image_path = ""
        if save_image:
            os.makedirs(os.path.join(REPORTS_DIR, "images"), exist_ok=True)
            image_path = os.path.join(REPORTS_DIR, "images",
                                       f"inspection_{int(datetime.now().timestamp()*1000)}.png")
            pil_img.convert("RGB").resize((256, 256)).save(image_path)
        record["image_path"] = image_path

        # Centralized Database System
        record_id = log_inspection(self.db_conn, record)
        record["id"] = record_id

        # Automated Report Generation
        if generate_report:
            pdf_path = os.path.join(REPORTS_DIR, f"report_{record_id}.pdf")
            build_pdf_report(record, pdf_path, image_path=image_path or None)
            record["report_path"] = pdf_path

        return record

    def chat(self, question: str, record: dict) -> str:
        history = fetch_recent(self.db_conn, limit=15)
        return self.diagnostics.chatbot_answer(question, record, history=history)

    def history(self, limit: int = 20):
        return fetch_recent(self.db_conn, limit=limit)
