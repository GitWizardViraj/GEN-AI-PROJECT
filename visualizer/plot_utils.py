"""
plot_utils.py
-------------
Visualization helpers for the Streamlit operator dashboard.
"""
from PIL import Image, ImageDraw, ImageFont


DEFECT_COLORS = {
    "normal": (46, 160, 67),
    "ok": (46, 160, 67),
    "crack": (211, 47, 47),
    "dent": (255, 143, 0),
    "rust": (141, 66, 0),
    "scratch": (123, 31, 162),
    "defective": (211, 47, 47),
}


def draw_bbox_overlay(pil_img: Image.Image, defect_type: str, bbox_norm, confidence: float,
                       out_size: int = 320) -> Image.Image:
    """bbox_norm: (cx, cy, w, h) normalized 0-1, or all-zero if unavailable (e.g. the
    real_casting binary model has no localization labels). Returns a resized RGB image
    with an overlaid bounding box + label ('normal'/'ok' and no-bbox cases get a
    full-frame border instead of a meaningless zero-size box)."""
    img = pil_img.convert("RGB").resize((out_size, out_size))
    color = DEFECT_COLORS["normal"] if defect_type in ("normal", "ok") else DEFECT_COLORS.get(defect_type, (211, 47, 47))

    cx, cy, w, h = bbox_norm
    no_bbox_available = (w <= 0 or h <= 0)

    draw = ImageDraw.Draw(img)
    label = f"{defect_type.upper()} {confidence*100:.0f}%"

    if defect_type in ("normal", "ok") or no_bbox_available:
        draw.rectangle([2, 2, out_size - 2, out_size - 2], outline=color, width=4)
        draw.rectangle([2, 2, 10 + 8 * len(label), 18], fill=color)
        draw.text((6, 2), label, fill=(255, 255, 255))
        return img

    x1 = (cx - w / 2) * out_size
    y1 = (cy - h / 2) * out_size
    x2 = (cx + w / 2) * out_size
    y2 = (cy + h / 2) * out_size
    draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
    draw.rectangle([x1, max(0, y1 - 14), x1 + 8 * len(label), y1], fill=color)
    draw.text((x1 + 2, max(0, y1 - 14)), label, fill=(255, 255, 255))
    return img


def severity_color(severity: float) -> str:
    if severity >= 0.66:
        return "#d32f2f"
    if severity >= 0.33:
        return "#f57c00"
    return "#2e7d32"
