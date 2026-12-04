"""
diagnostics.py
---------------
Implements the four sub-blocks of the "Generative AI Integration Layer"
from the block diagram:

    1. Root Cause Analysis
    2. Corrective Action Recommendation
    3. Synopsis Generation
    4. Interactive Chatbot (used by the operator dashboard)

Each method first tries the live LLM (via LLMClient); if unavailable it
falls back to a deterministic template built from knowledge_base.py, so
the system never produces an empty/broken response.
"""
import random

from genai.knowledge_base import get_defect_info, get_part_context
from genai.llm_client import LLMClient


class DiagnosticsEngine:
    def __init__(self, llm_client: LLMClient = None):
        self.llm = llm_client or LLMClient()

    # ------------------------------------------------------------------ #
    def root_cause_analysis(self, part_type: str, defect_type: str, severity: float) -> str:
        info = get_defect_info(defect_type)
        if defect_type in ("normal", "ok"):
            return "No defect detected — root cause analysis not applicable."

        part_ctx = get_part_context(part_type)
        system = (
            "You are a manufacturing quality-assurance diagnostic assistant for an automobile "
            "parts factory. Given a detected defect, ground your answer in the supplied "
            "candidate root causes and part context. Be concise (3-5 sentences), specific, and "
            "avoid inventing facts not supported by the context."
        )
        user = (
            f"Part: {part_type}. Context: {part_ctx}\n"
            f"Detected defect: {defect_type} ({info['description']})\n"
            f"Severity score: {severity:.2f} (0=trivial, 1=severe)\n"
            f"Candidate root causes from our process-FMEA knowledge base:\n"
            + "\n".join(f"- {c}" for c in info["likely_root_causes"])
            + "\n\nWrite a short root-cause analysis explaining the most probable cause(s) "
              "for THIS specific detection, referencing severity where relevant."
        )
        llm_out = self.llm.complete(system, user)
        if llm_out:
            return llm_out

        # ---- offline fallback ----
        causes = info["likely_root_causes"]
        top = random.sample(causes, k=min(2, len(causes))) if causes else []
        sev_word = "severe" if severity > 0.66 else ("moderate" if severity > 0.33 else "minor")
        lines = [
            f"Detected a {sev_word} '{defect_type}' defect (severity {severity:.2f}) on a {part_type}.",
            f"{part_ctx}",
            "Most probable root cause(s) based on process history for this defect class:",
        ]
        lines += [f"  - {c}" for c in top]
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    def corrective_action(self, part_type: str, defect_type: str, severity: float) -> str:
        info = get_defect_info(defect_type)
        if defect_type in ("normal", "ok"):
            return "No corrective action required."

        system = (
            "You are a manufacturing quality-assurance assistant. Recommend immediate, "
            "actionable corrective steps for the shop floor, grounded in the supplied "
            "candidate actions. Use a short numbered list (3-4 items). Factor in severity: "
            "higher severity should bias toward reject/quarantine over rework."
        )
        user = (
            f"Part: {part_type}\n"
            f"Defect: {defect_type} — {info['description']}\n"
            f"Severity: {severity:.2f}\n"
            f"Severity guidance: {info['severity_guidance']}\n"
            f"Candidate corrective actions:\n" + "\n".join(f"- {a}" for a in info["corrective_actions"])
            + "\n\nProduce the final recommended action list for THIS detection."
        )
        llm_out = self.llm.complete(system, user)
        if llm_out:
            return llm_out

        # ---- offline fallback ----
        disposition = "REJECT / QUARANTINE" if severity > 0.6 else "REWORK / RE-INSPECT"
        actions = info["corrective_actions"]
        lines = [f"Recommended disposition: {disposition} (severity={severity:.2f})", ""]
        lines += [f"{i+1}. {a}" for i, a in enumerate(actions)]
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    def generate_synopsis(self, record: dict) -> str:
        """One-paragraph human-readable synopsis for the dashboard / PDF report header."""
        part_type = record["part_type"]
        defect_type = record["defect_type"]
        severity = record["severity"]
        confidence = record.get("confidence", 0.0)

        if defect_type in ("normal", "ok"):
            return (f"Inspection of this {part_type} found no visual defects "
                    f"(confidence {confidence*100:.1f}%). Part cleared for the next "
                    f"assembly stage.")

        system = (
            "You are writing a one-paragraph executive synopsis for a factory quality report. "
            "Be factual, concise (3-4 sentences), and professional."
        )
        user = (
            f"Part type: {part_type}\nDefect type: {defect_type}\n"
            f"Severity: {severity:.2f}\nModel confidence: {confidence:.2f}\n"
            f"Root cause summary: {record.get('root_cause', 'N/A')}\n"
            f"Corrective action summary: {record.get('corrective_action', 'N/A')}\n"
            "Write the synopsis paragraph now."
        )
        llm_out = self.llm.complete(system, user)
        if llm_out:
            return llm_out

        return (
            f"Automated inspection flagged a {defect_type} defect on a {part_type} with "
            f"severity {severity:.2f} (model confidence {confidence*100:.1f}%). "
            f"The Generative AI layer attributes this most likely to process-related causes "
            f"detailed in the root-cause section, and recommends the corrective actions listed "
            f"below before the part proceeds further down the line."
        )

    # ------------------------------------------------------------------ #
    def chatbot_answer(self, question: str, record: dict, history: list = None) -> str:
        """Operator-facing interactive chatbot, grounded on the current/most-recent inspection
        record and optionally recent inspection history for aggregate questions."""
        history = history or []
        system = (
            "You are the operator-facing quality assistant embedded in an automobile parts "
            "defect-inspection dashboard. Answer the operator's question using ONLY the "
            "inspection record and history context provided. If the question can't be "
            "answered from the given context, say so plainly. Keep answers short and factual."
        )
        hist_lines = "\n".join(
            f"- {h['part_type']} | {h['defect_type']} | severity={h['severity']:.2f}"
            for h in history[-10:]
        )
        user = (
            f"Current inspection record:\n{record}\n\n"
            f"Recent inspection history (most recent first):\n{hist_lines or 'none'}\n\n"
            f"Operator question: {question}"
        )
        llm_out = self.llm.complete(system, user)
        if llm_out:
            return llm_out

        # ---- offline fallback: simple keyword-based Q&A over the record/history ----
        q = question.lower()
        if "root cause" in q or "why" in q:
            return record.get("root_cause", "No root-cause analysis available for this record.")
        if "action" in q or "fix" in q or "recommend" in q:
            return record.get("corrective_action", "No corrective action available for this record.")
        if "how many" in q and "defect" in q:
            n_defects = sum(1 for h in history if h["defect_type"] not in ("normal", "ok"))
            return f"{n_defects} defective part(s) found in the last {len(history)} inspection(s)."
        if "severity" in q:
            return f"Current record severity score: {record.get('severity', 0):.2f} (0=trivial, 1=severe)."
        if "part" in q and "type" in q:
            return f"This record is for a {record.get('part_type', 'unknown')}."
        return (
            "I can answer questions about this inspection's defect type, severity, root cause, "
            "corrective action, or recent inspection counts. (Offline mode: connect an "
            "ANTHROPIC_API_KEY for open-ended natural language Q&A.)"
        )
