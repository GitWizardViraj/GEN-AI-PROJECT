"""
test_pipeline.py
-----------------
Verification / smoke test for the whole system: generates a couple of
synthetic sample images on the fly, runs them through the full pipeline
(CV detection -> GenAI diagnostics -> DB logging -> PDF report), and
asserts every stage produced sane output. Mirrors the reference PointNet
project's `test_pipeline.py`.

Usage:
    python test_pipeline.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.dataset_generator import generate_sample
from pipeline import DefectDetectionPipeline


def main():
    print("=" * 70)
    print("AI-Based Automobile Part Defect Detection System — Pipeline Test")
    print("=" * 70)

    pipe = DefectDetectionPipeline()
    print(f"[1/4] Model checkpoint loaded: {pipe.model_loaded}")
    if not pipe.model_loaded:
        print("      (no checkpoint found — run `python training/train.py` first "
              "for meaningful predictions; pipeline will still execute end-to-end "
              "with randomly-initialized weights.)")

    print(f"[2/4] Generative AI layer LLM connected: {pipe.diagnostics.llm.is_available}")
    if not pipe.diagnostics.llm.is_available:
        print("      (no ANTHROPIC_API_KEY set — using offline rule-based fallback templates.)")

    n_ok = 0
    for i, defect_type in enumerate(["normal", "crack", "dent", "rust", "scratch"]):
        img, gt = None, None
        # force-generate one sample per defect type for a representative smoke test
        while True:
            img, gt = generate_sample(size=64)
            if gt["defect_type"] == defect_type:
                break

        record = pipe.inspect(img, part_type_hint=gt["part_type"], generate_report=True)

        assert record["defect_type"] in ["normal", "crack", "dent", "rust", "scratch"]
        assert 0.0 <= record["confidence"] <= 1.0
        assert 0.0 <= record["severity"] <= 1.0
        assert len(record["root_cause"]) > 0
        assert len(record["corrective_action"]) > 0
        assert len(record["synopsis"]) > 0
        assert os.path.exists(record["report_path"])

        match = "OK " if record["defect_type"] == gt["defect_type"] else "DIFF"
        print(f"   [{match}] ground_truth={gt['defect_type']:<9} predicted={record['defect_type']:<9} "
              f"confidence={record['confidence']:.2f} severity={record['severity']:.2f} "
              f"report={os.path.basename(record['report_path'])}")
        n_ok += 1

    print(f"[3/4] Ran {n_ok}/5 representative inspections through the full pipeline successfully.")

    chat_answer = pipe.chat("What corrective action do you recommend?", record)
    assert len(chat_answer) > 0
    print(f"[4/4] Chatbot responded ({len(chat_answer)} chars): {chat_answer[:120]}...")

    history = pipe.history(limit=5)
    assert len(history) > 0
    print(f"\nCentralized database now holds {len(history)}+ logged inspection(s).")

    print("\nAll pipeline stages executed successfully.")


if __name__ == "__main__":
    main()
