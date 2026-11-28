"""Fast on-device OCR using RapidOCR (ONNX Runtime) for any question slide."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

from PIL import Image

_OCR_ENGINE = None


@dataclass
class OCRLine:
    """Single recognized line of text with top-left normalized [0, 1] bounding box."""

    text: str
    x: float
    y: float
    w: float
    h: float


def _get_engine():
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def extract_slide_text(image_path: str | Path) -> List[OCRLine]:
    """Run OCR on an image and return lines sorted top-to-bottom with normalized boxes."""
    try:
        with Image.open(image_path) as im:
            w, h = im.size
        engine = _get_engine()
        result, _ = engine(str(image_path))
        if not result:
            return []

        lines: List[OCRLine] = []
        for item in result:
            box, text, _score = item
            clean = str(text).strip()
            if not clean:
                continue
            xs = [pt[0] for pt in box]
            ys = [pt[1] for pt in box]
            x0, x1 = min(xs) / max(1, w), max(xs) / max(1, w)
            y0, y1 = min(ys) / max(1, h), max(ys) / max(1, h)
            lines.append(
                OCRLine(
                    text=clean,
                    x=round(float(x0), 4),
                    y=round(float(y0), 4),
                    w=round(float(x1 - x0), 4),
                    h=round(float(y1 - y0), 4),
                )
            )
        lines.sort(key=lambda l: (round(l.y, 2), l.x))
        return lines
    except Exception:
        return []
