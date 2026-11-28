"""Slide ingestion, auto-cropping of presentation screenshots, and spatial zone detection."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image

from autoboard.schema import ZoneBox


def _load_rgb_image(image_path: str | Path) -> Image.Image:
    """Load any image format (PNG, JPG, WEBP, GIF, BMP, RGBA) onto a clean RGB canvas."""
    try:
        with Image.open(image_path) as im:
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[3])
                return bg
            return im.convert("RGB")
    except Exception as exc:
        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            raise FileNotFoundError(f"Could not read slide image: {image_path}") from exc
        return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


def load_and_prepare_slide(
    image_path: str | Path,
    target_width: int = 1280,
    target_height: int = 720,
    auto_crop: bool = True,
) -> Tuple[Image.Image, dict]:
    """Load a slide image, optionally auto-crop browser/app chrome, and fit to 16:9 canvas.

    Returns:
        (prepared_pil_image, metadata_dict)
    """
    pil_src = _load_rgb_image(image_path)
    img_bgr = cv2.cvtColor(np.array(pil_src), cv2.COLOR_RGB2BGR)

    orig_h, orig_w = img_bgr.shape[:2]
    cropped = False
    crop_box = (0, 0, orig_w, orig_h)

    if auto_crop:
        detected = _detect_slide_canvas(img_bgr)
        if detected is not None:
            x, y, w, h = detected
            # Only crop if it meaningfully trims UI chrome (area < 92% of original)
            if (w * h) < 0.92 * (orig_w * orig_h) and w > 300 and h > 200:
                img_bgr = img_bgr[y : y + h, x : x + w]
                cropped = True
                crop_box = (x, y, w, h)
                pil_src = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

    src_w, src_h = pil_src.size
    scale = min(target_width / src_w, target_height / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))

    resized = pil_src.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_width, target_height), (255, 255, 255))
    offset_x = (target_width - new_w) // 2
    offset_y = (target_height - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))

    meta = {
        "orig_size": (orig_w, orig_h),
        "cropped": cropped,
        "crop_box": crop_box,
        "target_size": (target_width, target_height),
    }
    return canvas, meta


def _detect_slide_canvas(img_bgr: np.ndarray) -> Tuple[int, int, int, int] | None:
    """Detect the inner white slide rectangle inside a Google Slides / PowerPoint screenshot."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Pure white slide interior (>= 252) without closing so 1px gray slide borders stay intact
    mask = (gray >= 252).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask)

    best_rect = None
    best_area = 0
    for i in range(1, num_labels):
        rx, ry, rw, rh, area = stats[i]
        bbox_area = int(rw) * int(rh)
        if bbox_area < 0.25 * (w * h) or bbox_area > 0.92 * (w * h):
            continue
        aspect = rw / max(1, rh)
        if 1.2 <= aspect <= 2.1 and bbox_area > best_area:
            best_area = bbox_area
            inset = 2
            best_rect = (
                min(w - 1, int(rx) + inset),
                min(h - 1, int(ry) + inset),
                max(10, int(rw) - 2 * inset),
                max(10, int(rh) - 2 * inset),
            )

    return best_rect


def detect_zones(slide_img: Image.Image) -> list[ZoneBox]:
    """Analyze the prepared slide to find text/option regions and safe open work_area."""
    rgb = np.array(slide_img)
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Support both light-background slides and dark-mode screenshots
    is_dark = float(np.median(gray)) < 128.0
    ink_mask = ((gray > 140) if is_dark else (gray < 175)).astype(np.uint8) * 255

    # Dilate horizontally & slightly vertically to merge words into lines
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (22, 8))
    blocks = cv2.dilate(ink_mask, kernel, iterations=1)
    contours, _ = cv2.findContours(blocks, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    raw_boxes: list[Tuple[int, int, int, int]] = []
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw * bh < 80:
            continue
        raw_boxes.append((bx, by, bw, bh))

    raw_boxes.sort(key=lambda b: (b[1], b[0]))

    zones: list[ZoneBox] = []
    # Identify question block (top-left/top-wide, y < 0.35, not top-right logo)
    question_bottom = 0.22
    options_right = 0.28
    option_labels = ["option_A", "option_B", "option_C", "option_D"]
    opt_idx = 0

    for bx, by, bw, bh in raw_boxes:
        nx, ny, nw, nh = bx / w, by / h, bw / w, bh / h
        # Skip top-right PW logo or thin top border artifacts
        if nx > 0.78 and ny < 0.32:
            zones.append(ZoneBox(name="logo", x=nx, y=ny, w=nw, h=nh))
            continue
        if ny < 0.04 and nh < 0.04:
            continue

        if 0.04 <= ny < 0.17 and nw > 0.25:
            zones.append(ZoneBox(name="question", x=nx, y=ny, w=nw, h=nh))
            question_bottom = max(question_bottom, ny + nh)
        elif nx < 0.38 and 0.17 <= ny <= 0.75 and opt_idx < len(option_labels):
            zones.append(ZoneBox(name=option_labels[opt_idx], x=nx, y=ny, w=nw, h=nh))
            options_right = max(options_right, nx + nw)
            opt_idx += 1

    # Compute safe work_area to the right of options and below the question
    work_x = min(0.45, max(0.30, options_right + 0.06))
    work_y = min(0.35, max(0.24, question_bottom + 0.05))
    zones.append(
        ZoneBox(
            name="work_area",
            x=round(work_x, 3),
            y=round(work_y, 3),
            w=round(0.95 - work_x, 3),
            h=round(0.92 - work_y, 3),
        )
    )
    return zones
