# AI-Based Automobile Part Defect Detection System

> **Gen AI Capstone Prototype** (Grp_Cap_66)
> Computer-Vision Defect Detection + Generative AI Diagnostic Layer, built the same way as the
> team's PointNet assembly-fit-risk project — synthetic data generator, hand-rolled trainable
> model, training/eval scripts, Streamlit dashboard, benchmark experiment, smoke test.

This implements the exact block diagram from Section 5.1 of the synopsis:

```
Image Capture → Preprocessing → Core AI Defect Detection Pipeline (Discriminative AI)
                                        │
                     ┌──────────────────┴──────────────────┐
                     ▼                                      ▼
           Normal Part Identification         Defective Part Localization &
                                                Classification (type/location/severity)
                                                      │
                                        Generative AI Integration Layer
                                        (Root Cause → Corrective Action → Synopsis)
                                                      │
                        ┌─────────────────────────────┼─────────────────────────────┐
                        ▼                              ▼                              ▼
              Centralized Database          Automated Report Generation     Operator Dashboard
              (historical data)             (PDF / quality logs)            (+ Interactive Chatbot)
```

No real labelled factory-defect dataset ships with the repo (none was provided), so — exactly
like the reference project's synthetic CAD-assembly generator — `data/dataset_generator.py`
procedurally renders part images (gear / brake disc / piston / engine block) and injects
labelled crack / dent / rust / scratch defects. Swap it for a real camera/dataset loader later;
every downstream module only depends on the (image, label) contract, not on how the image was
produced.

The CV model ("DefectNet") is a **from-scratch NumPy CNN** (`models/layers.py` implements
Conv2D/ReLU/MaxPool/Dense with real forward+backward passes, trained with Adam) — no torch/GPU
required, so it runs on any laptop. The Generative AI layer calls the Anthropic API if
`ANTHROPIC_API_KEY` is set, and otherwise falls back to a deterministic, domain-grounded
template engine (`genai/knowledge_base.py`) so the whole pipeline always produces sensible
output, live demo or offline viva.

---

## 📁 Project Structure

```
AutoDefectAI/
├── data/
│   ├── dataset_generator.py   # Synthetic part+defect image generator (gear, brake disc, piston, engine block)
│   ├── dataset.py             # Loader + train/val split + minibatch iterator (NumPy, no torch)
│   └── samples/                # Pre-generated 600-image dataset + labels.json
├── models/
│   ├── layers.py               # Conv2D / ReLU / MaxPool2D / Dense / Adam (pure NumPy, real backprop)
│   └── backbone.py             # DefectNet: multi-task CNN (class + bbox + severity heads)
├── genai/
│   ├── knowledge_base.py       # Domain knowledge: root causes / corrective actions per defect type
│   ├── llm_client.py           # Anthropic API wrapper (falls back to offline template if no API key)
│   ├── diagnostics.py          # Root cause analysis, corrective action, synopsis, chatbot
│   └── report_generator.py     # PDF inspection report + CSV quality log export (reportlab)
├── database/
│   └── db.py                   # SQLite centralized database (historical inspection log)
├── training/
│   ├── train.py                 # Trains DefectNet with mini-batch Adam
│   ├── evaluate.py              # Accuracy / precision / recall / bbox IoU / severity MAE
│   └── config.yaml              # Hyperparameters
├── visualizer/
│   ├── app.py                   # Streamlit Operator Dashboard + Interactive Chatbot
│   └── plot_utils.py            # Bounding-box overlay drawing
├── experiments/
│   └── benchmark_comparison.py  # Random vs handcrafted-features vs DefectNet
├── pipeline.py                  # Wires every block together end-to-end (used by app + test)
├── test_pipeline.py             # Full pipeline smoke test (run this first!)
├── requirements.txt
└── README.md
```

---

## 🔧 Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt --break-system-packages   # (drop the flag on Windows/most setups)

# 2. (Dataset already included in data/samples/, but to regenerate/resize it:)
python data/dataset_generator.py --num_samples 600 --size 64

# 3. Train DefectNet (checkpoint already included in checkpoints/defectnet.npz, but to retrain:)
python training/train.py --config training/config.yaml

# 4. Evaluate
python training/evaluate.py --config training/config.yaml --checkpoint checkpoints/defectnet.npz

# 5. Run the full pipeline smoke test (CV + GenAI + DB + PDF report, all 5 defect classes)
python test_pipeline.py

# 6. Run benchmark comparison (random vs handcrafted vs DefectNet)
python experiments/benchmark_comparison.py

# 7. (Optional) enable live LLM-generated root-cause/report/chat text
export ANTHROPIC_API_KEY=sk-ant-...        # Windows: set ANTHROPIC_API_KEY=sk-ant-...

# 8. Launch the operator dashboard
streamlit run visualizer/app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`). Use **Live Inspection** to
upload an image or pick a sample, run detection, read the GenAI root-cause/corrective-action
output, download the PDF report, and chat with the operator assistant. **Inspection History**
and **Analytics** read from the SQLite database (`database/inspections.db`).

---

## 📊 What each synopsis section maps to

| Synopsis section | Code |
|---|---|
| 5.1 Block diagram | `pipeline.py` (wires every block together) |
| Core AI Defect Detection Pipeline (Discriminative AI) | `models/backbone.py` — `DefectNet` |
| Defective Part Localization & Classification | `DefectNet`'s bbox + classification + severity heads |
| Generative AI Integration Layer → Root Cause Analysis | `genai/diagnostics.py` → `root_cause_analysis()` |
| → Corrective Action Recommendation | `genai/diagnostics.py` → `corrective_action()` |
| → Synopsis Generation | `genai/diagnostics.py` → `generate_synopsis()` |
| Centralized Database System | `database/db.py` (SQLite) |
| Automated Report Generation (PDF) | `genai/report_generator.py` |
| Operator Interface & Dashboard (+ Interactive Chatbot) | `visualizer/app.py` |

---

## 🏭 Using the REAL Kaggle Casting Dataset (optional, for better accuracy)

By default the project trains on the synthetic generator above. To additionally train on a
**real, publicly available industrial dataset**, use the second model included:

**Dataset:** [Real-life Industrial Dataset of Casting Product](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product)
(7,348 real photos of submersible pump impeller castings, labelled `ok` / `defective`.)

```bash
# 1. Download + unzip the Kaggle dataset into data/real_casting/
#    (needs a free Kaggle account — click "Download" on the dataset page)
#    End result should look like:
#      data/real_casting/casting_data/train/def_front/*.jpeg
#      data/real_casting/casting_data/train/ok_front/*.jpeg
#      data/real_casting/casting_data/test/def_front/*.jpeg
#      data/real_casting/casting_data/test/ok_front/*.jpeg

# 2. Train the second model (separate checkpoint, doesn't touch your synthetic one)
python training/train_real.py --config training/config_real.yaml

# 3. Launch the dashboard and switch "Detection Model" in the sidebar to
#    "Real Casting Dataset (binary: ok/defective)"
streamlit run visualizer/app.py
```

**What's different in this mode:**
- Only 2 classes (`ok` / `defective`) — the Kaggle dataset doesn't label the specific
  defect sub-type (crack/dent/rust/etc.), only whether the casting is defective.
- No bounding box — the dashboard shows a full-frame border instead, since this dataset
  has no localization annotations.
- The GenAI root-cause layer uses a new **casting-specific knowledge base** entry
  (`genai/knowledge_base.py` → `"defective"`) covering standard casting-defect causes:
  blow holes, shrinkage cavity, sand inclusion, mould shift, cold shut.
- `data/real_dataset_loader.py` is written to auto-detect the folder layout (any subfolder
  with "def" or "ok" in its name), so it's robust even if your unzip produces a slightly
  different structure than described above.

Your synthetic 5-class model and this real binary model are **completely independent**
checkpoints (`checkpoints/defectnet.npz` vs `checkpoints/defectnet_real.npz`) — you can
demo both to your teacher by switching the sidebar dropdown.

---

## ⚠️ Notes for the viva / report

- The CNN is intentionally implemented in raw NumPy (not PyTorch/YOLO) so the whole project
  installs and runs in seconds on any machine with no GPU — good for a live demo, but say so
  explicitly in your report/PPT: "for the prototype we implemented a lightweight custom CNN;
  production deployment would use a YOLO/Transformer-based detector per the literature survey
  (papers [2],[6]-[15])."
- The dataset is **synthetic** (procedurally generated), clearly state this as a limitation and
  the next step (collect/annotate a real automobile-part defect image dataset).
- The GenAI layer works fully offline (template fallback) so your demo won't break if there's no
  internet/API key in the exam hall — but for a stronger demo, set `ANTHROPIC_API_KEY`
  beforehand so root-cause/report/chatbot text is genuinely LLM-generated.
