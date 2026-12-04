"""
app.py
------
Streamlit "Operator Interface & Dashboard (with Interactive Chatbot)" —
the final block in the system block diagram. Ties together every other
module: upload/select an image -> run the full pipeline -> show CV
detection + GenAI diagnostics -> log to DB -> download PDF report ->
chat with the GenAI layer about the result or inspection history.

Run with:
    streamlit run visualizer/app.py
"""
import os
import sys
import random

import streamlit as st
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline import DefectDetectionPipeline, REPORTS_DIR
from visualizer.plot_utils import draw_bbox_overlay, severity_color
from database.db import fetch_stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYNTHETIC_SAMPLES_DIR = os.path.join(PROJECT_ROOT, "data", "samples")
REAL_SAMPLES_ROOT = os.path.join(PROJECT_ROOT, "data", "real_casting")

st.set_page_config(page_title="AI-Based Automobile Part Defect Detection System",
                    page_icon="🔧", layout="wide")


@st.cache_resource
def load_pipeline(mode: str):
    return DefectDetectionPipeline(mode=mode)


def get_sample_files(mode: str):
    """Returns list of (display_label, full_path) for the sample browser, mode-aware."""
    if mode == "synthetic":
        if not os.path.exists(SYNTHETIC_SAMPLES_DIR):
            return []
        return [(f, os.path.join(SYNTHETIC_SAMPLES_DIR, f))
                for f in sorted(os.listdir(SYNTHETIC_SAMPLES_DIR)) if f.endswith(".png")]

    # real_casting mode: walk data/real_casting/ for any def*/ok* subfolder images
    found = []
    if os.path.exists(REAL_SAMPLES_ROOT):
        for dirpath, _, filenames in os.walk(REAL_SAMPLES_ROOT):
            folder = os.path.basename(dirpath).lower()
            if "def" in folder or "ok" in folder:
                for fn in sorted(filenames)[:25]:  # cap per folder so the dropdown stays usable
                    if fn.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                        rel_label = f"{os.path.basename(os.path.dirname(dirpath))}/{folder}/{fn}"
                        found.append((rel_label, os.path.join(dirpath, fn)))
    return found


# --------------------------------------------------------------------------- #
def render_sidebar():
    st.sidebar.title("🔧 AutoDefect AI")
    st.sidebar.caption("AI-Based Automobile Part Defect Detection System")

    mode_label = st.sidebar.selectbox(
        "Detection Model",
        ["Synthetic (5-class: crack/dent/rust/scratch)", "Real Casting Dataset (binary: ok/defective)"],
    )
    mode = "synthetic" if mode_label.startswith("Synthetic") else "real_casting"
    if "current_mode" not in st.session_state or st.session_state.current_mode != mode:
        st.session_state.current_mode = mode
        st.session_state.pop("last_record", None)  # clear stale result from the other model

    page = st.sidebar.radio("Navigate", ["Live Inspection", "Inspection History", "Analytics"])
    st.sidebar.divider()
    pipe = load_pipeline(mode)
    st.sidebar.markdown("**System status**")
    st.sidebar.write(f"CV model checkpoint: {'✅ loaded' if pipe.model_loaded else '⚠️ untrained'}")
    if not pipe.model_loaded and mode == "real_casting":
        st.sidebar.caption("Run `python training/train_real.py` after downloading the Kaggle "
                            "casting dataset into `data/real_casting/`.")
    st.sidebar.write(f"GenAI LLM connected: {'✅ live' if pipe.diagnostics.llm.is_available else '🔌 offline fallback'}")
    if not pipe.diagnostics.llm.is_available:
        st.sidebar.caption("Set ANTHROPIC_API_KEY to enable live LLM root-cause/report/chat generation.")
    return page, pipe


# --------------------------------------------------------------------------- #
def page_live_inspection(pipe):
    st.title("Live Part Inspection")
    st.caption("Automobile Part Image Capture → Preprocessing → Core AI Defect Detection "
               "→ Generative AI Diagnostics → Report")

    col_input, col_result = st.columns([1, 1.4])

    with col_input:
        st.subheader("1. Image Capture")
        source = st.radio("Image source", ["Upload image", "Use a sample part image"], horizontal=True)

        pil_img = None
        part_hint = None
        if source == "Upload image":
            uploaded = st.file_uploader("Upload an automobile part image", type=["png", "jpg", "jpeg"])
            if uploaded:
                pil_img = Image.open(uploaded)
            if pipe.mode == "synthetic":
                part_hint = st.selectbox("Part type", ["gear", "brake_disc", "piston", "engine_block", "unknown"])
            else:
                part_hint = "impeller"
                st.caption("Real casting dataset mode is fixed to submersible pump impellers.")
        else:
            samples = get_sample_files(pipe.mode)  # list of (label, full_path)
            state_key = f"sample_choice_{pipe.mode}"
            if samples:
                labels = [s[0] for s in samples]
                paths_by_label = dict(samples)
                if state_key not in st.session_state:
                    st.session_state[state_key] = random.choice(labels)
                choice = st.selectbox("Sample image", labels,
                                       index=labels.index(st.session_state[state_key]))
                st.session_state[state_key] = choice
                pil_img = Image.open(paths_by_label[choice])
                if pipe.mode == "synthetic":
                    part_hint = None  # inferred later via selectbox default if user uploads; samples have no hint needed
                else:
                    part_hint = "impeller"
                if st.button("🎲 Random sample"):
                    st.session_state[state_key] = random.choice(labels)
                    st.rerun()
            elif pipe.mode == "synthetic":
                st.warning("No sample images found. Run `python data/dataset_generator.py` first.")
            else:
                st.warning(
                    "No real casting images found under `data/real_casting/`. Download the dataset "
                    "from https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product "
                    "and unzip it into `data/real_casting/`."
                )

        if pil_img is not None:
            st.image(pil_img, caption="Captured image", width=220)

        run = st.button("▶️ Run Inspection", type="primary", disabled=pil_img is None)

    with col_result:
        st.subheader("2–5. Detection, Diagnostics & Report")
        if run and pil_img is not None:
            with st.spinner("Running defect detection pipeline..."):
                record = pipe.inspect(pil_img, part_type_hint=part_hint or "automobile_part")
            st.session_state.last_record = record

        record = st.session_state.get("last_record")
        if record:
            overlay = draw_bbox_overlay(pil_img if pil_img else Image.open(record["image_path"]),
                                         record["defect_type"], record["bbox"], record["confidence"])
            c1, c2 = st.columns([1, 1.3])
            with c1:
                st.image(overlay, caption="Detection overlay")
            with c2:
                badge = "🟢 NORMAL" if record["defect_type"] == "normal" else f"🔴 {record['defect_type'].upper()}"
                st.metric("Result", badge)
                st.metric("Model confidence", f"{record['confidence']*100:.1f}%")
                st.markdown(
                    f"**Severity:** <span style='color:{severity_color(record['severity'])}'>"
                    f"{record['severity']:.2f} / 1.00</span>",
                    unsafe_allow_html=True,
                )

            st.markdown("#### 📝 Synopsis")
            st.info(record["synopsis"])

            with st.expander("🔍 Root Cause Analysis (Generative AI)", expanded=True):
                st.write(record["root_cause"])

            with st.expander("🛠️ Recommended Corrective Action", expanded=True):
                st.write(record["corrective_action"])

            if record.get("report_path") and os.path.exists(record["report_path"]):
                with open(record["report_path"], "rb") as f:
                    st.download_button("⬇️ Download PDF Inspection Report", f,
                                        file_name=os.path.basename(record["report_path"]),
                                        mime="application/pdf")

            st.markdown("#### 💬 Ask the Operator Chatbot")
            question = st.text_input("Ask about this inspection (e.g. 'why did this happen?', "
                                      "'what should I do?', 'how severe is this?')")
            if st.button("Ask") and question:
                with st.spinner("Thinking..."):
                    answer = pipe.chat(question, record)
                st.success(answer)
        else:
            st.write("Run an inspection to see results here.")


# --------------------------------------------------------------------------- #
def page_history(pipe):
    st.title("Inspection History")
    st.caption("Centralized Database System — historical inspection log")
    records = pipe.history(limit=100)
    if not records:
        st.info("No inspections logged yet. Run some from the Live Inspection page.")
        return

    import pandas as pd
    df = pd.DataFrame(records)[["id", "timestamp", "part_type", "defect_type",
                                 "confidence", "severity"]]
    st.dataframe(df, use_container_width=True, hide_index=True)

    sel_id = st.selectbox("Inspect / re-download a report by ID", df["id"].tolist())
    report_path = os.path.join(REPORTS_DIR, f"report_{sel_id}.pdf")
    if os.path.exists(report_path):
        with open(report_path, "rb") as f:
            st.download_button("⬇️ Download this PDF report", f,
                                file_name=os.path.basename(report_path), mime="application/pdf")
    else:
        st.caption("No PDF report was saved for this record.")


# --------------------------------------------------------------------------- #
def page_analytics(pipe):
    st.title("Quality Analytics")
    stats = fetch_stats(pipe.db_conn)

    c1, c2, c3 = st.columns(3)
    c1.metric("Total inspections", stats["total"])
    c2.metric("Defective parts", stats["defective"])
    c3.metric("Defect rate", f"{stats['defect_rate']*100:.1f}%")

    if stats["by_type"]:
        st.subheader("Defects by type")
        st.bar_chart(stats["by_type"])
    else:
        st.info("No data yet — run some inspections first.")


# --------------------------------------------------------------------------- #
def main():
    page, pipe = render_sidebar()
    if page == "Live Inspection":
        page_live_inspection(pipe)
    elif page == "Inspection History":
        page_history(pipe)
    else:
        page_analytics(pipe)


if __name__ == "__main__":
    main()
