r"""Human-like vector stroke font, math layout engine (\sqrt, ^, _, \frac), and organic pen physics."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from autoboard.schema import AnnotationEvent, PenStyle

Point = Tuple[float, float]
Polyline = List[Point]


@dataclass
class StrokePath:
    """A single continuous pen stroke with style and cumulative arc-length."""

    points: Polyline
    color: str
    width_px: float
    alpha: float
    length: float


# Normalized glyph strokes in [0..1] x [0..1] (baseline at y=1.0, cap height y=0.0..1.0)
# Format: char -> (advance_width, list_of_polylines)
GLYPHS: dict[str, Tuple[float, List[Polyline]]] = {
    " ": (0.42, []),
    "0": (0.62, [[(0.35, 0.08), (0.14, 0.22), (0.10, 0.55), (0.18, 0.88), (0.38, 0.96), (0.54, 0.80), (0.56, 0.42), (0.48, 0.14), (0.35, 0.08)]]),
    "1": (0.46, [[(0.16, 0.24), (0.32, 0.08), (0.32, 0.96)], [(0.16, 0.96), (0.48, 0.96)]]),
    "2": (0.60, [[(0.12, 0.28), (0.22, 0.10), (0.42, 0.08), (0.54, 0.22), (0.50, 0.44), (0.12, 0.95), (0.56, 0.95)]]),
    "3": (0.58, [[(0.14, 0.18), (0.34, 0.08), (0.50, 0.20), (0.46, 0.42), (0.26, 0.49), (0.48, 0.56), (0.54, 0.78), (0.38, 0.96), (0.14, 0.88)]]),
    "4": (0.62, [[(0.46, 0.96), (0.46, 0.08), (0.10, 0.66), (0.58, 0.66)]]),
    "5": (0.60, [[(0.52, 0.10), (0.18, 0.10), (0.16, 0.46), (0.38, 0.42), (0.54, 0.56), (0.52, 0.82), (0.34, 0.96), (0.14, 0.88)]]),
    "6": (0.60, [[(0.48, 0.12), (0.28, 0.08), (0.14, 0.30), (0.12, 0.74), (0.26, 0.96), (0.48, 0.92), (0.54, 0.68), (0.40, 0.52), (0.16, 0.58)]]),
    "7": (0.58, [[(0.12, 0.12), (0.54, 0.10), (0.26, 0.96)]]),
    "8": (0.60, [[(0.32, 0.48), (0.16, 0.34), (0.18, 0.14), (0.34, 0.08), (0.50, 0.18), (0.48, 0.38), (0.32, 0.48), (0.14, 0.64), (0.16, 0.88), (0.34, 0.96), (0.52, 0.86), (0.50, 0.62), (0.32, 0.48)]]),
    "9": (0.60, [[(0.52, 0.38), (0.36, 0.52), (0.16, 0.46), (0.12, 0.24), (0.26, 0.08), (0.48, 0.14), (0.54, 0.42), (0.48, 0.82), (0.28, 0.96), (0.16, 0.90)]]),
    "+": (0.62, [[(0.32, 0.26), (0.32, 0.78)], [(0.08, 0.52), (0.56, 0.52)]]),
    "-": (0.54, [[(0.10, 0.52), (0.46, 0.52)]]),
    "=": (0.64, [[(0.10, 0.40), (0.54, 0.40)], [(0.10, 0.62), (0.54, 0.62)]]),
    "(": (0.36, [[(0.28, 0.04), (0.14, 0.30), (0.12, 0.58), (0.16, 0.86), (0.28, 1.06)]]),
    ")": (0.36, [[(0.10, 0.04), (0.24, 0.30), (0.26, 0.58), (0.22, 0.86), (0.10, 1.06)]]),
    ",": (0.28, [[(0.16, 0.88), (0.12, 1.08)]]),
    ".": (0.26, [[(0.13, 0.90), (0.15, 0.95)]]),
    ":": (0.28, [[(0.14, 0.38), (0.15, 0.42)], [(0.14, 0.88), (0.15, 0.92)]]),
    "/": (0.50, [[(0.42, 0.06), (0.10, 0.98)]]),
    # Lowercase letters
    "a": (0.56, [[(0.46, 0.46), (0.24, 0.42), (0.12, 0.62), (0.14, 0.88), (0.32, 0.96), (0.46, 0.78)], [(0.46, 0.44), (0.48, 0.96)]]),
    "b": (0.56, [[(0.14, 0.08), (0.14, 0.96)], [(0.14, 0.56), (0.34, 0.44), (0.50, 0.58), (0.48, 0.86), (0.30, 0.96), (0.14, 0.88)]]),
    "c": (0.50, [[(0.44, 0.50), (0.26, 0.42), (0.12, 0.58), (0.14, 0.86), (0.30, 0.96), (0.46, 0.88)]]),
    "d": (0.58, [[(0.46, 0.54), (0.28, 0.44), (0.12, 0.60), (0.14, 0.88), (0.30, 0.96), (0.46, 0.82)], [(0.48, 0.06), (0.46, 0.96)]]),
    "e": (0.52, [[(0.14, 0.68), (0.46, 0.64), (0.42, 0.46), (0.24, 0.42), (0.12, 0.60), (0.14, 0.88), (0.32, 0.96), (0.46, 0.88)]]),
    "f": (0.42, [[(0.38, 0.14), (0.26, 0.08), (0.20, 0.22), (0.20, 0.96)], [(0.08, 0.46), (0.36, 0.46)]]),
    "g": (0.56, [[(0.46, 0.52), (0.26, 0.44), (0.12, 0.60), (0.16, 0.88), (0.34, 0.92), (0.46, 0.76)], [(0.46, 0.46), (0.46, 1.10), (0.32, 1.24), (0.16, 1.18)]]),
    "h": (0.56, [[(0.14, 0.08), (0.14, 0.96)], [(0.14, 0.58), (0.30, 0.44), (0.46, 0.54), (0.48, 0.96)]]),
    "i": (0.28, [[(0.14, 0.46), (0.14, 0.96)], [(0.14, 0.22), (0.15, 0.26)]]),
    "j": (0.32, [[(0.20, 0.46), (0.20, 1.10), (0.10, 1.22)], [(0.20, 0.22), (0.21, 0.26)]]),
    "k": (0.52, [[(0.14, 0.08), (0.14, 0.96)], [(0.44, 0.44), (0.14, 0.72), (0.46, 0.96)]]),
    "l": (0.30, [[(0.16, 0.08), (0.16, 0.94), (0.26, 0.96)]]),
    "m": (0.76, [[(0.10, 0.46), (0.10, 0.96)], [(0.10, 0.56), (0.26, 0.44), (0.40, 0.56), (0.40, 0.96)], [(0.40, 0.56), (0.56, 0.44), (0.68, 0.56), (0.68, 0.96)]]),
    "n": (0.56, [[(0.14, 0.46), (0.14, 0.96)], [(0.14, 0.56), (0.30, 0.44), (0.46, 0.56), (0.46, 0.96)]]),
    "o": (0.54, [[(0.28, 0.44), (0.12, 0.58), (0.14, 0.86), (0.30, 0.96), (0.46, 0.84), (0.44, 0.54), (0.28, 0.44)]]),
    "p": (0.56, [[(0.14, 0.46), (0.14, 1.22)], [(0.14, 0.56), (0.32, 0.44), (0.48, 0.58), (0.44, 0.88), (0.26, 0.96), (0.14, 0.86)]]),
    "q": (0.56, [[(0.46, 0.52), (0.28, 0.44), (0.12, 0.60), (0.16, 0.88), (0.34, 0.94), (0.46, 0.78)], [(0.46, 0.46), (0.46, 1.22)]]),
    "r": (0.42, [[(0.14, 0.46), (0.14, 0.96)], [(0.14, 0.60), (0.26, 0.44), (0.38, 0.48)]]),
    "s": (0.48, [[(0.42, 0.48), (0.24, 0.42), (0.12, 0.54), (0.24, 0.68), (0.42, 0.78), (0.38, 0.94), (0.14, 0.92)]]),
    "t": (0.40, [[(0.22, 0.14), (0.22, 0.88), (0.34, 0.96)], [(0.08, 0.44), (0.36, 0.44)]]),
    "u": (0.56, [[(0.14, 0.46), (0.14, 0.84), (0.28, 0.96), (0.46, 0.82)], [(0.46, 0.46), (0.46, 0.96)]]),
    "v": (0.52, [[(0.10, 0.46), (0.26, 0.96), (0.44, 0.46)]]),
    "w": (0.72, [[(0.08, 0.46), (0.20, 0.96), (0.36, 0.58), (0.52, 0.96), (0.64, 0.46)]]),
    "x": (0.52, [[(0.10, 0.46), (0.44, 0.96)], [(0.44, 0.46), (0.10, 0.96)]]),
    "y": (0.54, [[(0.12, 0.46), (0.28, 0.92)], [(0.46, 0.46), (0.20, 1.22)]]),
    "z": (0.50, [[(0.10, 0.46), (0.44, 0.46), (0.10, 0.96), (0.44, 0.96)]]),
    # Uppercase letters
    "A": (0.66, [[(0.10, 0.96), (0.34, 0.08), (0.58, 0.96)], [(0.18, 0.64), (0.50, 0.64)]]),
    "B": (0.64, [[(0.14, 0.08), (0.14, 0.96)], [(0.14, 0.08), (0.44, 0.10), (0.52, 0.28), (0.42, 0.48), (0.14, 0.50), (0.46, 0.54), (0.56, 0.76), (0.42, 0.96), (0.14, 0.96)]]),
    "C": (0.60, [[(0.52, 0.20), (0.34, 0.08), (0.14, 0.26), (0.12, 0.72), (0.28, 0.96), (0.52, 0.88)]]),
    "D": (0.64, [[(0.14, 0.08), (0.14, 0.96)], [(0.14, 0.08), (0.42, 0.14), (0.56, 0.46), (0.46, 0.84), (0.14, 0.96)]]),
    "E": (0.58, [[(0.50, 0.08), (0.14, 0.08), (0.14, 0.96), (0.52, 0.96)], [(0.14, 0.50), (0.44, 0.50)]]),
    "F": (0.56, [[(0.50, 0.08), (0.14, 0.08), (0.14, 0.96)], [(0.14, 0.50), (0.44, 0.50)]]),
    "G": (0.64, [[(0.54, 0.20), (0.34, 0.08), (0.14, 0.26), (0.12, 0.74), (0.30, 0.96), (0.54, 0.86), (0.54, 0.56), (0.34, 0.56)]]),
    "H": (0.64, [[(0.14, 0.08), (0.14, 0.96)], [(0.52, 0.08), (0.52, 0.96)], [(0.14, 0.50), (0.52, 0.50)]]),
    "I": (0.38, [[(0.10, 0.08), (0.30, 0.08)], [(0.20, 0.08), (0.20, 0.96)], [(0.10, 0.96), (0.30, 0.96)]]),
    "J": (0.52, [[(0.42, 0.08), (0.42, 0.76), (0.28, 0.96), (0.12, 0.86)]]),
    "K": (0.62, [[(0.14, 0.08), (0.14, 0.96)], [(0.52, 0.08), (0.14, 0.54), (0.54, 0.96)]]),
    "L": (0.56, [[(0.14, 0.08), (0.14, 0.96), (0.50, 0.96)]]),
    "M": (0.78, [[(0.10, 0.96), (0.14, 0.08), (0.39, 0.62), (0.64, 0.08), (0.68, 0.96)]]),
    "N": (0.66, [[(0.14, 0.96), (0.14, 0.08), (0.52, 0.96), (0.52, 0.08)]]),
    "O": (0.64, [[(0.32, 0.08), (0.14, 0.24), (0.12, 0.74), (0.32, 0.96), (0.52, 0.78), (0.54, 0.28), (0.32, 0.08)]]),
    "P": (0.60, [[(0.14, 0.08), (0.14, 0.96)], [(0.14, 0.08), (0.44, 0.10), (0.52, 0.30), (0.42, 0.52), (0.14, 0.52)]]),
    "Q": (0.66, [[(0.32, 0.08), (0.14, 0.24), (0.12, 0.74), (0.32, 0.96), (0.52, 0.78), (0.54, 0.28), (0.32, 0.08)], [(0.38, 0.72), (0.58, 1.02)]]),
    "R": (0.62, [[(0.14, 0.08), (0.14, 0.96)], [(0.14, 0.08), (0.44, 0.10), (0.52, 0.28), (0.42, 0.50), (0.14, 0.50), (0.54, 0.96)]]),
    "S": (0.58, [[(0.48, 0.18), (0.30, 0.08), (0.14, 0.22), (0.22, 0.46), (0.46, 0.58), (0.48, 0.84), (0.28, 0.96), (0.12, 0.86)]]),
    "T": (0.60, [[(0.08, 0.08), (0.52, 0.08)], [(0.30, 0.08), (0.30, 0.96)]]),
    "U": (0.64, [[(0.14, 0.08), (0.14, 0.76), (0.32, 0.96), (0.50, 0.76), (0.50, 0.08)]]),
    "V": (0.62, [[(0.10, 0.08), (0.32, 0.96), (0.54, 0.08)]]),
    "W": (0.82, [[(0.08, 0.08), (0.24, 0.96), (0.40, 0.36), (0.56, 0.96), (0.72, 0.08)]]),
    "X": (0.62, [[(0.12, 0.08), (0.52, 0.96)], [(0.52, 0.08), (0.12, 0.96)]]),
    "Y": (0.60, [[(0.10, 0.08), (0.30, 0.54), (0.50, 0.08)], [(0.30, 0.54), (0.30, 0.96)]]),
    "Z": (0.60, [[(0.12, 0.08), (0.50, 0.08), (0.12, 0.96), (0.52, 0.96)]]),
    # Extra math & punctuation symbols
    "*": (0.48, [[(0.24, 0.30), (0.24, 0.66)], [(0.10, 0.39), (0.38, 0.57)], [(0.38, 0.39), (0.10, 0.57)]]),
    "%": (0.68, [[(0.54, 0.12), (0.14, 0.92)], [(0.18, 0.20), (0.12, 0.28), (0.20, 0.36), (0.26, 0.28), (0.18, 0.20)], [(0.50, 0.72), (0.44, 0.80), (0.52, 0.88), (0.58, 0.80), (0.50, 0.72)]]),
    "<": (0.56, [[(0.46, 0.24), (0.12, 0.52), (0.46, 0.80)]]),
    ">": (0.56, [[(0.12, 0.24), (0.46, 0.52), (0.12, 0.80)]]),
    "?": (0.52, [[(0.14, 0.24), (0.28, 0.08), (0.44, 0.18), (0.40, 0.40), (0.26, 0.56), (0.26, 0.72)], [(0.26, 0.88), (0.27, 0.94)]]),
    "!": (0.32, [[(0.16, 0.08), (0.16, 0.72)], [(0.16, 0.88), (0.17, 0.94)]]),
    "[": (0.36, [[(0.28, 0.06), (0.14, 0.06), (0.14, 1.02), (0.28, 1.02)]]),
    "]": (0.36, [[(0.10, 0.06), (0.24, 0.06), (0.24, 1.02), (0.10, 1.02)]]),
    "'": (0.24, [[(0.12, 0.10), (0.10, 0.28)]]),
}


def _polyline_length(pts: Polyline) -> float:
    if len(pts) < 2:
        return 0.0
    total = 0.0
    for i in range(1, len(pts)):
        dx = pts[i][0] - pts[i - 1][0]
        dy = pts[i][1] - pts[i - 1][1]
        total += math.hypot(dx, dy)
    return total


def _chaikin_smooth(pts: Polyline, iterations: int = 2) -> Polyline:
    """Round sharp polygon corners into fluid handwritten curves using Chaikin subdivision."""
    if len(pts) < 3:
        return pts
    cur = pts
    for _ in range(iterations):
        nxt: Polyline = [cur[0]]
        for i in range(len(cur) - 1):
            p0 = cur[i]
            p1 = cur[i + 1]
            nxt.append((0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]))
            nxt.append((0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]))
        nxt.append(cur[-1])
        cur = nxt
    return cur


def _humanize_polyline(
    pts: Polyline,
    jitter_px: float,
    slant: float,
    origin_y: float,
    seed: int,
) -> Polyline:
    """Smooth corners, apply subtle handwriting slant, and add deterministic micro-jitter."""
    if len(pts) < 2:
        return pts

    smooth = _chaikin_smooth(pts, iterations=2) if len(pts) >= 3 else pts
    rng = np.random.default_rng(seed)
    dense: Polyline = []
    for i in range(len(smooth) - 1):
        x0, y0 = smooth[i]
        x1, y1 = smooth[i + 1]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        steps = max(2, int(seg_len / 4.0))
        for s in range(steps):
            t = s / steps
            px = x0 + (x1 - x0) * t
            py = y0 + (y1 - y0) * t
            # Apply subtle italic slant around local line baseline
            px += (origin_y - py) * slant
            if 0 < s < steps:
                px += float(rng.normal(0.0, jitter_px))
                py += float(rng.normal(0.0, jitter_px))
            dense.append((px, py))

    lx, ly = smooth[-1]
    lx += (origin_y - ly) * slant
    dense.append((lx, ly))
    return dense


def _layout_tokens(
    expr: str,
    x: float,
    y: float,
    size_px: float,
    color: str,
    width_px: float,
    alpha: float,
    jitter_px: float,
    slant: float,
    seed_base: int,
) -> Tuple[List[StrokePath], float, float]:
    r"""Recursively lay out math/text string with \sqrt{}, _{}, ^{}, \frac{}{}."""
    strokes: List[StrokePath] = []
    cx = x
    max_right = x
    i = 0
    n = len(expr)

    while i < n:
        ch = expr[i]

        # Handle LaTeX commands
        if ch == "\\":
            if expr.startswith(r"\sqrt", i):
                i += 5
                inner, i = _extract_braced(expr, i)
                pad_left = size_px * 0.44
                pad_top = size_px * 0.28
                sub_strokes, sub_w, _ = _layout_tokens(
                    inner,
                    cx + pad_left,
                    y + pad_top * 0.35,
                    size_px * 0.90,
                    color,
                    width_px,
                    alpha,
                    jitter_px,
                    slant,
                    seed_base + i * 17,
                )
                # Radical symbol: small hook -> bottom dip -> diagonal up -> horizontal bar
                rad_pts: Polyline = [
                    (cx + size_px * 0.02, y + size_px * 0.60),
                    (cx + size_px * 0.12, y + size_px * 0.52),
                    (cx + size_px * 0.24, y + size_px * 1.04),
                    (cx + pad_left - size_px * 0.04, y - pad_top * 0.55),
                    (cx + pad_left + sub_w + size_px * 0.10, y - pad_top * 0.55),
                ]
                h_rad = _humanize_polyline(rad_pts, jitter_px * 0.6, slant * 0.3, y + size_px, seed_base + 999 + i)
                strokes.append(StrokePath(h_rad, color, width_px, alpha, _polyline_length(h_rad)))
                strokes.extend(sub_strokes)
                cx += pad_left + sub_w + size_px * 0.14
                max_right = max(max_right, cx)
                continue

            if expr.startswith(r"\frac", i):
                i += 5
                num, i = _extract_braced(expr, i)
                den, i = _extract_braced(expr, i)
                num_s, num_w, _ = _layout_tokens(num, cx, y - size_px * 0.45, size_px * 0.72, color, width_px * 0.9, alpha, jitter_px, slant, seed_base + 31 + i)
                den_s, den_w, _ = _layout_tokens(den, cx, y + size_px * 0.58, size_px * 0.72, color, width_px * 0.9, alpha, jitter_px, slant, seed_base + 73 + i)
                bar_w = max(num_w, den_w) + size_px * 0.15
                bar = _humanize_polyline([(cx, y + size_px * 0.42), (cx + bar_w, y + size_px * 0.42)], jitter_px * 0.4, 0.0, y, seed_base + 55 + i)
                strokes.extend(num_s)
                strokes.append(StrokePath(bar, color, width_px, alpha, _polyline_length(bar)))
                strokes.extend(den_s)
                cx += bar_w + size_px * 0.15
                max_right = max(max_right, cx)
                continue

        # Subscript or Superscript
        if ch in ("_", "^"):
            is_sup = ch == "^"
            i += 1
            if i < n and expr[i] == "{":
                sub_txt, i = _extract_braced(expr, i)
            elif i < n:
                sub_txt = expr[i]
                i += 1
            else:
                sub_txt = ""
            sub_y = y - size_px * 0.30 if is_sup else y + size_px * 0.38
            sub_s, sub_w, _ = _layout_tokens(
                sub_txt,
                cx - size_px * 0.04,
                sub_y,
                size_px * 0.58,
                color,
                width_px * 0.85,
                alpha,
                jitter_px * 0.7,
                slant,
                seed_base + i * 29,
            )
            strokes.extend(sub_s)
            cx += sub_w + size_px * 0.04
            max_right = max(max_right, cx)
            continue

        # Regular glyph
        glyph_key = ch if ch in GLYPHS else ch.lower()
        if glyph_key in GLYPHS:
            adv, polylines = GLYPHS[glyph_key]
            for p_idx, raw_poly in enumerate(polylines):
                scaled = [(cx + px * size_px, y + py * size_px) for px, py in raw_poly]
                h_poly = _humanize_polyline(scaled, jitter_px, slant, y + size_px, seed_base + i * 101 + p_idx)
                strokes.append(StrokePath(h_poly, color, width_px, alpha, _polyline_length(h_poly)))
            cx += adv * size_px * 1.02
            max_right = max(max_right, cx)
        else:
            cx += size_px * 0.40
            max_right = max(max_right, cx)
        i += 1

    return strokes, max_right - x, size_px


def _extract_braced(expr: str, idx: int) -> Tuple[str, int]:
    """Extract {...} content starting at idx (skipping leading whitespace)."""
    n = len(expr)
    while idx < n and expr[idx] == " ":
        idx += 1
    if idx >= n or expr[idx] != "{":
        return "", idx
    depth = 0
    start = idx + 1
    for j in range(idx, n):
        if expr[j] == "{":
            depth += 1
        elif expr[j] == "}":
            depth -= 1
            if depth == 0:
                return expr[start:j], j + 1
    return expr[start:], n


def build_event_strokes(event: AnnotationEvent, width: int, height: int) -> List[StrokePath]:
    """Convert an AnnotationEvent into pixel-space StrokePath objects."""
    st: PenStyle = event.style
    color = st.color
    width_px = max(1.5, st.width * height)
    jitter_px = st.jitter * height
    size_px = event.scale * height
    x0 = event.x * width
    y0 = event.y * height
    seed = abs(hash(event.id)) % 100000

    if event.kind in ("write_math", "write_text"):
        strokes, _, _ = _layout_tokens(
            event.content,
            x0,
            y0,
            size_px,
            color,
            width_px,
            st.alpha,
            jitter_px,
            st.slant,
            seed,
        )
        return strokes

    if event.kind == "underline":
        x1 = (event.x2 if event.x2 is not None else event.x + 0.15) * width
        y1 = (event.y2 if event.y2 is not None else event.y) * height
        pts = _humanize_polyline([(x0, y0), ((x0 + x1) * 0.5, (y0 + y1) * 0.5 + 1.5), (x1, y1)], jitter_px * 0.5, 0.0, y0, seed)
        return [StrokePath(pts, color, width_px, st.alpha, _polyline_length(pts))]

    if event.kind == "arrow":
        x1 = (event.x2 if event.x2 is not None else event.x + 0.07) * width
        y1 = (event.y2 if event.y2 is not None else event.y) * height
        angle = math.atan2(y1 - y0, x1 - x0)
        head_len = max(10.0, height * 0.018)
        shaft = _humanize_polyline([(x0, y0), (x1, y1)], jitter_px * 0.5, 0.0, y0, seed)
        h1 = (x1 - head_len * math.cos(angle - 0.52), y1 - head_len * math.sin(angle - 0.52))
        h2 = (x1 - head_len * math.cos(angle + 0.52), y1 - head_len * math.sin(angle + 0.52))
        head = _humanize_polyline([h1, (x1, y1), h2], jitter_px * 0.4, 0.0, y1, seed + 7)
        return [
            StrokePath(shaft, color, width_px, st.alpha, _polyline_length(shaft)),
            StrokePath(head, color, width_px, st.alpha, _polyline_length(head)),
        ]

    if event.kind in ("box_answer", "highlight_box"):
        x1 = (event.x2 if event.x2 is not None else event.x + 0.2) * width
        y1 = (event.y2 if event.y2 is not None else event.y + 0.08) * height
        # Draw 4 individual hand-drawn sides so corners stay crisp like 1.mov (not rounded into an oval)
        sides = [
            [(x0 - 2.0, y0), (x1 + 2.0, y0 + 1.0)],
            [(x1, y0 - 1.0), (x1 - 1.0, y1 + 1.5)],
            [(x1 + 1.5, y1), (x0 - 1.5, y1 - 1.0)],
            [(x0, y1 + 1.5), (x0 - 1.0, y0 - 2.0)],
        ]
        return [
            StrokePath(
                p := _humanize_polyline(side, jitter_px * 0.55, 0.0, y1, seed + i * 13),
                color,
                width_px,
                st.alpha,
                _polyline_length(p),
            )
            for i, side in enumerate(sides)
        ]

    if event.kind == "tick_option":
        s = size_px
        pts = [(x0, y0 + s * 0.05), (x0 + s * 0.35, y0 + s * 0.42), (x0 + s * 0.95, y0 - s * 0.38)]
        poly = _humanize_polyline(pts, jitter_px * 0.5, 0.0, y0, seed)
        return [StrokePath(poly, color, width_px * 1.15, st.alpha, _polyline_length(poly))]

    if event.kind == "coord_diagram":
        return _build_coord_diagram_strokes(event, width, height, jitter_px, seed)

    return []


def _build_coord_diagram_strokes(
    event: AnnotationEvent,
    width: int,
    height: int,
    jitter_px: float,
    seed: int,
) -> List[StrokePath]:
    """Draw a clean mini coordinate-plane right-triangle diagram in the given bounding box."""
    x0 = event.x * width
    y0 = event.y * height
    x1 = (event.x2 if event.x2 is not None else event.x + 0.22) * width
    y1 = (event.y2 if event.y2 is not None else event.y + 0.30) * height

    try:
        data = json.loads(event.content) if event.content else {}
    except Exception:
        data = {}

    p1 = data.get("p1", [1, 2])
    p2 = data.get("p2", [4, 6])

    pad = 16.0
    ox = x0 + pad + 10.0
    oy = y1 - pad - 10.0
    usable_w = max(40.0, (x1 - x0) - 2 * pad - 14.0)
    usable_h = max(40.0, (y1 - y0) - 2 * pad - 14.0)

    max_x = max(5, p2[0] + 1)
    max_y = max(7, p2[1] + 1)

    def to_px(gx: float, gy: float) -> Point:
        return (ox + (gx / max_x) * usable_w, oy - (gy / max_y) * usable_h)

    strokes: List[StrokePath] = []
    axis_color = "#64748b"
    w_axis = max(1.5, height * 0.0024)

    # Axes
    x_axis = _humanize_polyline([(ox - 8, oy), (ox + usable_w + 8, oy)], jitter_px * 0.3, 0.0, oy, seed + 1)
    y_axis = _humanize_polyline([(ox, oy + 8), (ox, oy - usable_h - 8)], jitter_px * 0.3, 0.0, oy, seed + 2)
    strokes.append(StrokePath(x_axis, axis_color, w_axis, 0.85, _polyline_length(x_axis)))
    strokes.append(StrokePath(y_axis, axis_color, w_axis, 0.85, _polyline_length(y_axis)))

    pt_a = to_px(p1[0], p1[1])
    pt_b = to_px(p2[0], p2[1])
    pt_c = to_px(p2[0], p1[1])  # right-angle corner

    # Triangle legs (subtle slate) + hypotenuse (blue accent)
    leg1 = _humanize_polyline([pt_a, pt_c], jitter_px * 0.4, 0.0, oy, seed + 3)
    leg2 = _humanize_polyline([pt_c, pt_b], jitter_px * 0.4, 0.0, oy, seed + 4)
    hyp = _humanize_polyline([pt_a, pt_b], jitter_px * 0.4, 0.0, oy, seed + 5)

    w_tri = max(2.0, height * 0.0030)
    strokes.append(StrokePath(leg1, "#475569", w_tri, 0.85, _polyline_length(leg1)))
    strokes.append(StrokePath(leg2, "#475569", w_tri, 0.85, _polyline_length(leg2)))
    strokes.append(StrokePath(hyp, event.style.color, w_tri * 1.2, 0.95, _polyline_length(hyp)))

    # Dynamic point labels A(x1,y1) and B(x2,y2) and legs dx, dy
    dx_val = data.get("dx", abs(p2[0] - p1[0]))
    dy_val = data.get("dy", abs(p2[1] - p1[1]))
    lbl_sz = max(12.0, height * 0.021)
    lbl_a, _, _ = _layout_tokens(f"A({p1[0]},{p1[1]})", pt_a[0] + 6, pt_a[1] - 24, lbl_sz, "#1f242c", w_axis, 0.9, jitter_px * 0.4, 0.05, seed + 10)
    lbl_b, _, _ = _layout_tokens(f"({p2[0]},{p2[1]})", pt_b[0] - 24, pt_b[1] - 24, lbl_sz, "#1f242c", w_axis, 0.9, jitter_px * 0.4, 0.05, seed + 20)
    lbl_dx, _, _ = _layout_tokens(str(dx_val), (pt_a[0] + pt_c[0]) / 2 - 4, pt_c[1] + 4, lbl_sz, "#475569", w_axis, 0.9, jitter_px * 0.4, 0.05, seed + 30)
    lbl_dy, _, _ = _layout_tokens(str(dy_val), pt_c[0] + 6, (pt_c[1] + pt_b[1]) / 2 - 6, lbl_sz, "#475569", w_axis, 0.9, jitter_px * 0.4, 0.05, seed + 40)
    strokes.extend(lbl_a + lbl_b + lbl_dx + lbl_dy)
    return strokes


def sample_strokes_at_progress(
    strokes: List[StrokePath],
    progress: float,
) -> Tuple[List[Tuple[Polyline, str, float, float]], Point | None]:
    """Return visible polylines and active pen cursor at progress in [0.0, 1.0]."""
    if not strokes or progress <= 0.0:
        return [], None

    total_len = sum(s.length for s in strokes)
    if total_len <= 0.0:
        return [], None

    target_len = min(1.0, max(0.0, progress)) * total_len
    acc = 0.0
    visible: List[Tuple[Polyline, str, float, float]] = []
    cursor: Point | None = None

    for s in strokes:
        if acc >= target_len:
            break
        remaining = target_len - acc
        if remaining >= s.length:
            visible.append((s.points, s.color, s.width_px, s.alpha))
            cursor = s.points[-1]
            acc += s.length
        else:
            # Partial stroke interpolation
            partial: Polyline = [s.points[0]]
            seg_acc = 0.0
            for i in range(1, len(s.points)):
                p0 = s.points[i - 1]
                p1 = s.points[i]
                seg_l = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                if seg_acc + seg_l <= remaining:
                    partial.append(p1)
                    seg_acc += seg_l
                else:
                    ratio = (remaining - seg_acc) / max(1e-6, seg_l)
                    px = p0[0] + (p1[0] - p0[0]) * ratio
                    py = p0[1] + (p1[1] - p0[1]) * ratio
                    partial.append((px, py))
                    cursor = (px, py)
                    break
            if len(partial) >= 2:
                visible.append((partial, s.color, s.width_px, s.alpha))
            break

    return visible, (cursor if progress < 1.0 else None)
