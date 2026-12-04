"""
report_generator.py
--------------------
"Automated Report Generation (PDF/Detailed Quality Logs)" block.

Builds a per-inspection PDF report (and can also export a batch CSV quality
log) from a completed inspection record produced by the pipeline.
"""
import csv
import os
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, HRFlowable
)


def build_pdf_report(record: dict, out_path: str, image_path: str = None):
    """
    record keys expected: part_type, defect_type, confidence, severity, bbox,
                           root_cause, corrective_action, synopsis, timestamp
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleX", parent=styles["Title"], fontSize=18, spaceAfter=4)
    heading_style = ParagraphStyle("HeadingX", parent=styles["Heading2"], textColor=colors.HexColor("#1f3864"))
    body_style = styles["BodyText"]

    doc = SimpleDocTemplate(out_path, pagesize=A4,
                             topMargin=1.5 * cm, bottomMargin=1.5 * cm,
                             leftMargin=1.8 * cm, rightMargin=1.8 * cm)
    story = []

    story.append(Paragraph("AI-Based Automobile Part Defect Detection System", title_style))
    story.append(Paragraph("Automated Quality Inspection Report", styles["Heading3"]))
    story.append(HRFlowable(width="100%", color=colors.HexColor("#1f3864"), thickness=1))
    story.append(Spacer(1, 10))

    ts = record.get("timestamp", datetime.utcnow().isoformat())
    meta_table = Table([
        ["Report generated", ts],
        ["Part type", record.get("part_type", "-").replace("_", " ").title()],
        ["Detected defect", record.get("defect_type", "-").upper()],
        ["Model confidence", f"{record.get('confidence', 0)*100:.1f}%"],
        ["Severity score", f"{record.get('severity', 0):.2f} / 1.00"],
    ], colWidths=[5 * cm, 10 * cm])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef2f8")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bbbbbb")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 14))

    if image_path and os.path.exists(image_path):
        story.append(Paragraph("Captured / Analyzed Image", heading_style))
        story.append(RLImage(image_path, width=4 * cm, height=4 * cm))
        story.append(Spacer(1, 10))

    story.append(Paragraph("Synopsis", heading_style))
    story.append(Paragraph(record.get("synopsis", "N/A").replace("\n", "<br/>"), body_style))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Root Cause Analysis (Generative AI)", heading_style))
    story.append(Paragraph(record.get("root_cause", "N/A").replace("\n", "<br/>"), body_style))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Recommended Corrective Action", heading_style))
    story.append(Paragraph(record.get("corrective_action", "N/A").replace("\n", "<br/>"), body_style))
    story.append(Spacer(1, 16))

    story.append(HRFlowable(width="100%", color=colors.HexColor("#cccccc"), thickness=0.5))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "Generated automatically by the AI-Based Automobile Part Defect Detection System "
        "(Discriminative CV pipeline + Generative AI diagnostic layer).",
        ParagraphStyle("footer", parent=styles["Normal"], fontSize=8, textColor=colors.grey),
    ))

    doc.build(story)
    return out_path


def export_csv_log(records: list, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fieldnames = ["timestamp", "part_type", "defect_type", "confidence", "severity",
                  "root_cause", "corrective_action"]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            writer.writerow(r)
    return out_path
