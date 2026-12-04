"""
dataset_generator.py
---------------------
Synthetic automobile-part image generator.

No public labelled dataset of gears/brake-discs/pistons/engine-blocks with
crack/dent/rust/scratch annotations ships with this repo, so — exactly like
the reference project's `dataset_generator.py` which synthesizes shaft-hole /
flange / peg / dovetail point clouds — this script procedurally renders
part images with PIL and injects controllable, labelled defects.

Each sample = one PNG image + one JSON record:
    {
        "part_type":  "gear" | "brake_disc" | "piston" | "engine_block",
        "defect_type": "normal" | "crack" | "dent" | "rust" | "scratch",
        "bbox": [cx, cy, w, h]   # normalized 0-1, (0,0,0,0) if normal
        "severity": float 0-1   # 0 if normal
    }

Swap this module out for a real camera/dataset loader later; every other
module downstream only depends on the (image, label-json) contract, not on
how the image was produced.
"""
import argparse
import json
import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

PART_TYPES = ["gear", "brake_disc", "piston", "engine_block"]
DEFECT_TYPES = ["normal", "crack", "dent", "rust", "scratch"]

METAL_BASE = [(150, 152, 158), (120, 122, 128), (175, 176, 180)]


def _metal_background(size):
    """Rough brushed-metal looking background with noise + radial shading."""
    base = random.choice(METAL_BASE)
    arr = np.zeros((size, size, 3), dtype=np.float32)
    for c in range(3):
        arr[:, :, c] = base[c]
    noise = np.random.normal(0, 8, (size, size, 1))
    arr += noise
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = size / 2, size / 2
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (size / 1.4)
    shade = (1.0 - 0.25 * dist)[:, :, None]
    arr *= shade
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _draw_part_shape(draw, part_type, size):
    margin = size * 0.12
    color = (100, 102, 108)
    outline = (60, 61, 65)
    if part_type == "gear":
        cx, cy, r = size / 2, size / 2, size * 0.32
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color, outline=outline, width=2)
        n_teeth = 12
        for i in range(n_teeth):
            ang = 2 * np.pi * i / n_teeth
            x1, y1 = cx + r * np.cos(ang), cy + r * np.sin(ang)
            x2, y2 = cx + (r + size * 0.06) * np.cos(ang), cy + (r + size * 0.06) * np.sin(ang)
            draw.line([x1, y1, x2, y2], fill=outline, width=int(size * 0.05))
        draw.ellipse([cx - r * 0.25, cy - r * 0.25, cx + r * 0.25, cy + r * 0.25],
                     fill=(70, 71, 75), outline=outline)
    elif part_type == "brake_disc":
        cx, cy, r = size / 2, size / 2, size * 0.36
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color, outline=outline, width=2)
        draw.ellipse([cx - r * 0.3, cy - r * 0.3, cx + r * 0.3, cy + r * 0.3],
                     fill=(70, 71, 75), outline=outline)
        for i in range(6):
            ang = 2 * np.pi * i / 6
            bx, by = cx + r * 0.55 * np.cos(ang), cy + r * 0.55 * np.sin(ang)
            draw.ellipse([bx - 3, by - 3, bx + 3, by + 3], fill=(40, 40, 40))
    elif part_type == "piston":
        w, h = size * 0.5, size * 0.7
        x0, y0 = (size - w) / 2, (size - h) / 2
        draw.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=size * 0.08,
                                fill=color, outline=outline, width=2)
        for i in range(3):
            yy = y0 + h * 0.15 + i * h * 0.12
            draw.line([x0, yy, x0 + w, yy], fill=outline, width=2)
    else:  # engine_block
        w, h = size * 0.62, size * 0.62
        x0, y0 = (size - w) / 2, (size - h) / 2
        draw.rectangle([x0, y0, x0 + w, y0 + h], fill=color, outline=outline, width=2)
        for r_ in range(2):
            for c_ in range(2):
                bx = x0 + w * 0.25 + c_ * w * 0.5
                by = y0 + h * 0.25 + r_ * h * 0.5
                draw.ellipse([bx - 6, by - 6, bx + 6, by + 6], fill=(70, 71, 75), outline=outline)


def _random_bbox_region(size, min_frac=0.12, max_frac=0.30):
    margin = size * 0.18
    w = random.uniform(min_frac, max_frac) * size
    h = random.uniform(min_frac, max_frac) * size
    cx = random.uniform(margin + w / 2, size - margin - w / 2)
    cy = random.uniform(margin + h / 2, size - margin - h / 2)
    return cx, cy, w, h


def _draw_defect(draw, defect_type, size):
    cx, cy, w, h = _random_bbox_region(size)
    severity = random.uniform(0.25, 1.0)

    if defect_type == "crack":
        x, y = cx - w / 2, cy - h / 2
        points = [(x, y)]
        steps = 6
        for i in range(1, steps + 1):
            nx = x + (w * i / steps) + random.uniform(-w * 0.08, w * 0.08)
            ny = y + (h * i / steps) + random.uniform(-h * 0.15, h * 0.15)
            points.append((nx, ny))
        draw.line(points, fill=(15, 15, 15), width=max(1, int(1 + severity * 3)))

    elif defect_type == "dent":
        shade = int(90 - 45 * severity)
        draw.ellipse([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
                     fill=(shade, shade, shade))
        draw.ellipse([cx - w / 4, cy - h / 4, cx + w / 4, cy + h / 4],
                     fill=(max(shade - 20, 20),) * 3)

    elif defect_type == "rust":
        n_blotches = int(4 + severity * 8)
        for _ in range(n_blotches):
            bx = cx + random.uniform(-w / 2, w / 2)
            by = cy + random.uniform(-h / 2, h / 2)
            r = random.uniform(2, max(3, w * 0.12))
            rust_color = (
                int(120 + 60 * random.random()),
                int(50 + 30 * random.random()),
                int(20 + 15 * random.random()),
            )
            draw.ellipse([bx - r, by - r, bx + r, by + r], fill=rust_color)

    elif defect_type == "scratch":
        length = w
        angle = random.uniform(0, np.pi)
        x1 = cx - length / 2 * np.cos(angle)
        y1 = cy - length / 2 * np.sin(angle)
        x2 = cx + length / 2 * np.cos(angle)
        y2 = cy + length / 2 * np.sin(angle)
        draw.line([x1, y1, x2, y2], fill=(210, 210, 200), width=max(1, int(1 + severity * 2)))

    return (cx / size, cy / size, w / size, h / size), severity


def generate_sample(size=64):
    part_type = random.choice(PART_TYPES)
    defect_type = random.choices(
        DEFECT_TYPES, weights=[0.30, 0.175, 0.175, 0.175, 0.175], k=1
    )[0]

    img = _metal_background(size)
    draw = ImageDraw.Draw(img)
    _draw_part_shape(draw, part_type, size)

    if defect_type == "normal":
        bbox, severity = (0.0, 0.0, 0.0, 0.0), 0.0
    else:
        bbox, severity = _draw_defect(draw, defect_type, size)

    img = img.filter(ImageFilter.SMOOTH_MORE)
    img = img.filter(ImageFilter.GaussianBlur(radius=0.4))

    record = {
        "part_type": part_type,
        "defect_type": defect_type,
        "bbox": list(bbox),
        "severity": severity,
    }
    return img, record


def generate_dataset(out_dir, num_samples=600, size=64, seed=0):
    random.seed(seed)
    np.random.seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    index = []
    for i in range(num_samples):
        img, record = generate_sample(size=size)
        fname = f"sample_{i:05d}.png"
        img.save(os.path.join(out_dir, fname))
        record["file"] = fname
        index.append(record)

    with open(os.path.join(out_dir, "labels.json"), "w") as f:
        json.dump(index, f, indent=2)

    print(f"Generated {num_samples} synthetic part images -> {out_dir}")
    counts = {}
    for r in index:
        counts[r["defect_type"]] = counts.get(r["defect_type"], 0) + 1
    print("Class distribution:", counts)
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic automobile part defect dataset")
    parser.add_argument("--num_samples", type=int, default=600)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--out_dir", type=str, default=os.path.join(os.path.dirname(__file__), "samples"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    generate_dataset(args.out_dir, num_samples=args.num_samples, size=args.size, seed=args.seed)
