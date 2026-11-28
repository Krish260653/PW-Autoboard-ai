"""Pedagogical Scene Graph planner: maps slide zones + word timestamps to annotation events."""

from __future__ import annotations

import json
import math
import os
import re
import urllib.request
from pathlib import Path
from typing import Optional, Tuple

from autoboard.audio_align import find_phrase_window
from autoboard.schema import (
    AnnotationEvent,
    PenStyle,
    SceneTimeline,
    WordTimestamp,
    ZoneBox,
)

# PW Classic Pen palette (matching 1.mov: thin, natural stylus ink, no cursor dot)
INK_CHARCOAL = PenStyle(color="#22262c", width=0.0029, jitter=0.0007, slant=0.08, show_cursor=False)
INK_RED_HIGHLIGHT = PenStyle(color="#c93b2b", width=0.0025, jitter=0.0005, slant=0.0, show_cursor=False)
INK_BLUE_ACCENT = PenStyle(color="#22262c", width=0.0029, jitter=0.0007, slant=0.07, show_cursor=False)
INK_GREEN_TICK = PenStyle(color="#22262c", width=0.0032, jitter=0.0005, slant=0.0, show_cursor=False)
INK_MUTED_NOTE = PenStyle(color="#4b5563", width=0.0024, jitter=0.0006, slant=0.07, show_cursor=False)


def plan_scene(
    zones: list[ZoneBox],
    duration: float,
    transcript: str,
    words: list[WordTimestamp],
    width: int = 1280,
    height: int = 720,
    enable_diagram: bool = False,
    slide_image_path: Optional[str | Path] = None,
) -> SceneTimeline:
    """Generate a Pedagogical SceneTimeline from slide zones and aligned transcript.

    Uses Gemini VLM if GEMINI_API_KEY is configured and slide_image_path is given,
    otherwise uses the deterministic local pedagogical planner.
    """
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if api_key and slide_image_path:
        try:
            return _plan_with_gemini(
                api_key=api_key,
                slide_image_path=slide_image_path,
                zones=zones,
                duration=duration,
                transcript=transcript,
                words=words,
                width=width,
                height=height,
            )
        except Exception:
            # Gracefully fall back to local planner if API call fails
            pass

    return _plan_locally(
        zones=zones,
        duration=duration,
        transcript=transcript,
        words=words,
        width=width,
        height=height,
        enable_diagram=enable_diagram,
    )


def _get_zone(zones: list[ZoneBox], name: str, default: ZoneBox) -> ZoneBox:
    for z in zones:
        if z.name == name:
            return z
    return default


def _plan_locally(
    zones: list[ZoneBox],
    duration: float,
    transcript: str,
    words: list[WordTimestamp],
    width: int,
    height: int,
    enable_diagram: bool,
) -> SceneTimeline:
    """Deterministic, zero-API-key pedagogical planner synced to word timestamps."""
    work = _get_zone(zones, "work_area", ZoneBox(name="work_area", x=0.33, y=0.25, w=0.62, h=0.68))
    q_zone = _get_zone(zones, "question", ZoneBox(name="question", x=0.05, y=0.09, w=0.72, h=0.10))

    events: list[AnnotationEvent] = []
    lower_t = transcript.lower()

    # 1. Reading phase: underline the question text while teacher reads
    if words:
        first_few = " ".join(w.word.lower() for w in words[:8])
        # Find keywords in the first few spoken words to underline
        q_keywords = []
        for kw in ["find", "what", "distance", "calculate", "evaluate", "solve", "determine"]:
            if kw in first_few:
                q_keywords.append(kw)
                break
        if q_keywords:
            t_read_s, t_read_e = find_phrase_window(words, q_keywords, min_t=0.0, fallback_start=1.0, fallback_end=3.0)
            if t_read_e > t_read_s + 0.3:
                events.append(
                    AnnotationEvent(
                        id="read_question",
                        t_start=t_read_s,
                        t_end=min(duration - 0.5, t_read_e + 0.5),
                        kind="underline",
                        x=q_zone.x + 0.02,
                        y=q_zone.y + q_zone.h + 0.008,
                        x2=q_zone.x + min(0.65, q_zone.w * 0.85),
                        y2=q_zone.y + q_zone.h + 0.008,
                        style=INK_RED_HIGHLIGHT,
                        spoken_cue="reading the question",
                    )
                )

    # Check if this is a distance-formula problem
    if "distance" in lower_t and ("root" in lower_t or "sqrt" in lower_t or "x2" in lower_t or "between" in lower_t):
        events.extend(
            _build_distance_formula_events(
                zones=zones,
                work=work,
                duration=duration,
                transcript=transcript,
                words=words,
                enable_diagram=enable_diagram,
            )
        )
    else:
        # General purpose: works for any question type
        events.extend(_build_generic_step_events(zones=zones, work=work, duration=duration, transcript=transcript, words=words))

    # Ensure strictly valid timestamps and sorted order
    safe_dur = max(1.0, duration)
    cleaned: list[AnnotationEvent] = []
    for ev in sorted(events, key=lambda e: e.t_start):
        ts = max(0.0, min(ev.t_start, safe_dur - 0.4))
        te = max(ts + 0.35, min(ev.t_end, safe_dur - 0.05))
        ev.t_start = round(ts, 3)
        ev.t_end = round(te, 3)
        cleaned.append(ev)

    return SceneTimeline(
        width=width,
        height=height,
        duration=round(safe_dur, 3),
        transcript=transcript,
        words=words,
        zones=zones,
        events=cleaned,
    )


def plan_from_solved_question(
    solved: "SolvedQuestion",
    seg_windows: dict[str, Tuple[float, float]],
    zones: list[ZoneBox],
    duration: float,
    transcript: str,
    words: list[WordTimestamp],
    width: int = 1280,
    height: int = 720,
    enable_diagram: bool = False,
) -> SceneTimeline:
    """Build a tightly synced SceneTimeline from an OCR-solved question and TTS windows."""
    work = _get_zone(zones, "work_area", ZoneBox(name="work_area", x=0.33, y=0.25, w=0.62, h=0.68))
    q_zone = _get_zone(zones, "question", ZoneBox(name="question", x=0.05, y=0.09, w=0.72, h=0.10))
    safe_dur = max(1.0, duration)
    events: list[AnnotationEvent] = []

    # 1. Underline question during intro narration
    intro_s, intro_e = seg_windows.get("intro", (0.2, min(2.5, safe_dur * 0.25)))
    events.append(
        AnnotationEvent(
            id="read_question",
            t_start=intro_s,
            t_end=max(intro_s + 0.6, intro_e),
            kind="underline",
            x=q_zone.x + 0.02,
            y=q_zone.y + q_zone.h + 0.008,
            x2=q_zone.x + min(0.65, q_zone.w * 0.85),
            y2=q_zone.y + q_zone.h + 0.008,
            style=INK_RED_HIGHLIGHT,
            spoken_cue="reading the question",
        )
    )

    # 2. Write each solved step synced to its exact TTS window
    n_steps = max(1, len(solved.steps))
    y_step = min(0.11, max(0.075, work.h / (n_steps + 1.2)))
    wx = max(0.32, work.x)
    wy = max(0.24, work.y)
    final_ev: Optional[AnnotationEvent] = None

    for idx, st in enumerate(solved.steps):
        ts, te = seg_windows.get(st.step_id, (intro_e + idx * 1.5, intro_e + (idx + 1) * 1.5))
        ev = AnnotationEvent(
            id=st.step_id,
            t_start=ts,
            t_end=max(ts + 0.6, te),
            kind="write_math",
            x=wx,
            y=wy + 0.03 + idx * y_step,
            scale=0.036 if len(st.math_expr) <= 32 else 0.030,
            content=st.math_expr,
            style=INK_CHARCOAL,
            spoken_cue=st.spoken_text,
        )
        events.append(ev)
        if st.is_final:
            final_ev = ev

    # 3. Box the final answer
    if final_ev is not None:
        bs = min(safe_dur - 0.6, final_ev.t_end + 0.05)
        be = min(safe_dur - 0.1, bs + 0.55)
        est_w = min(work.w, max(0.18, len(final_ev.content) * 0.017))
        events.append(
            AnnotationEvent(
                id="final_answer_box",
                t_start=bs,
                t_end=be,
                kind="box_answer",
                x=max(0.02, final_ev.x - 0.015),
                y=max(0.02, final_ev.y - 0.015),
                x2=min(0.97, final_ev.x + est_w),
                y2=min(0.95, final_ev.y + 0.060),
                style=INK_BLUE_ACCENT,
                spoken_cue="final answer",
            )
        )

    # 4. Tick matched MCQ option if present
    if solved.matched_option:
        opt_zone = _get_zone(
            zones,
            f"option_{solved.matched_option}",
            ZoneBox(name=f"option_{solved.matched_option}", x=0.05, y=0.45, w=0.14, h=0.05),
        )
        t_tick_s = min(safe_dur - 0.5, (final_ev.t_end if final_ev else safe_dur - 1.2) + 0.15)
        events.append(
            AnnotationEvent(
                id=f"tick_{solved.matched_option.lower()}",
                t_start=t_tick_s,
                t_end=min(safe_dur - 0.08, t_tick_s + 0.45),
                kind="tick_option",
                x=opt_zone.x + opt_zone.w + 0.015,
                y=opt_zone.y + opt_zone.h * 0.5,
                scale=0.045,
                style=INK_GREEN_TICK,
                spoken_cue=f"option {solved.matched_option} is correct",
            )
        )

    cleaned: list[AnnotationEvent] = []
    for ev in sorted(events, key=lambda e: e.t_start):
        ts = max(0.0, min(ev.t_start, safe_dur - 0.4))
        te = max(ts + 0.35, min(ev.t_end, safe_dur - 0.05))
        ev.t_start = round(ts, 3)
        ev.t_end = round(te, 3)
        cleaned.append(ev)

    return SceneTimeline(
        width=width,
        height=height,
        duration=round(safe_dur, 3),
        transcript=transcript,
        words=words,
        zones=zones,
        events=cleaned,
    )


def _extract_two_points(transcript: str) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Extract two 2D coordinate points from transcript, defaulting to (1, 2) and (4, 6)."""
    # Match patterns like "1, 2 and 4, 6" or "(1, 2) and (4, 6)"
    m = re.search(
        r"(-?\d+)\s*,\s*(-?\d+)\s*(?:\)?\s*and\s*\(?|\s+to\s+)\s*(-?\d+)\s*,\s*(-?\d+)",
        transcript,
        re.IGNORECASE,
    )
    if m:
        return (int(m.group(1)), int(m.group(2))), (int(m.group(3)), int(m.group(4)))
    return (1, 2), (4, 6)


def _detect_spoken_option(transcript: str) -> Optional[str]:
    """Detect which MCQ option (A, B, C, or D) the teacher states as the final answer."""
    matches = re.findall(r"(?:option|answer(?:\s+is)?)\s+(?:number\s+)?([a-d])\b", transcript, re.IGNORECASE)
    if matches:
        return matches[-1].upper()
    return None


def _fmt_num(val: int) -> str:
    return f"({val})" if val < 0 else str(val)


def _build_distance_formula_events(
    zones: list[ZoneBox],
    work: ZoneBox,
    duration: float,
    transcript: str,
    words: list[WordTimestamp],
    enable_diagram: bool,
) -> list[AnnotationEvent]:
    """Build tightly synced, mathematically verified events for any 2D distance problem."""
    wx = max(0.32, work.x)
    wy = max(0.25, work.y)
    events: list[AnnotationEvent] = []

    (x1, y1), (x2, y2) = _extract_two_points(transcript)
    dx = x2 - x1
    dy = y2 - y1
    dx2 = dx * dx
    dy2 = dy * dy
    sq_sum = dx2 + dy2
    root_int = math.isqrt(sq_sum)
    ans_str = str(root_int) if root_int * root_int == sq_sum else f"\\sqrt{{{sq_sum}}}"
    chosen_opt = _detect_spoken_option(transcript) or "C"

    # Step 1: Formula: d = \sqrt{(x_2 - x_1)^2 + (y_2 - y_1)^2}
    f_s, _ = find_phrase_window(words, ["distance", "between", "two", "points"], min_t=6.0, fallback_start=11.0, fallback_end=15.0)
    f_root_s, f_root_e = find_phrase_window(words, ["under", "root"], min_t=f_s, fallback_start=13.5, fallback_end=18.5)
    formula_start = min(f_s, f_root_s)
    formula_end = max(formula_start + 3.8, f_root_e + 0.6)

    events.append(
        AnnotationEvent(
            id="step_1_formula",
            t_start=formula_start,
            t_end=formula_end,
            kind="write_math",
            x=wx,
            y=wy + 0.03,
            scale=0.040,
            content=r"d = \sqrt{(x_2 - x_1)^2 + (y_2 - y_1)^2}",
            style=INK_CHARCOAL,
            spoken_cue="distance between two points is given as under root of (x2 - x1)^2 + (y2 - y1)^2",
        )
    )

    # Optional z-coordinate side note if mentioned
    if "z" in transcript.lower() or "zed" in transcript.lower():
        z_s, z_e = find_phrase_window(words, ["coordinate"], min_t=formula_end - 1.0, fallback_start=formula_end + 0.3, fallback_end=formula_end + 3.2)
        events.append(
            AnnotationEvent(
                id="step_1b_z_note",
                t_start=max(formula_end + 0.15, z_s),
                t_end=max(formula_end + 1.8, z_e + 0.8),
                kind="write_math",
                x=wx + 0.04,
                y=wy + 0.115,
                scale=0.027,
                content=r"(+ (z_2 - z_1)^2  for 3D)",
                style=INK_MUTED_NOTE,
                spoken_cue="if there is z coordinate we will also write + (z2 - z1)^2",
            )
        )
        y_cursor = wy + 0.19
    else:
        y_cursor = wy + 0.14

    # Step 2: Dynamic Substitution
    sub_s, _ = find_phrase_window(words, ["calculation"], min_t=formula_end, fallback_start=22.0, fallback_end=26.0)
    sub_end_s, sub_end_e = find_phrase_window(words, [str(y2), str(y1)], min_t=sub_s, fallback_start=26.5, fallback_end=30.0)
    sub_start = max(events[-1].t_end + 0.2, sub_s)
    sub_end = max(sub_start + 3.8, sub_end_e + 0.4)

    events.append(
        AnnotationEvent(
            id="step_2_substitute",
            t_start=sub_start,
            t_end=sub_end,
            kind="write_math",
            x=wx,
            y=y_cursor,
            scale=0.040,
            content=f"d = \\sqrt{{({x2} - {_fmt_num(x1)})^2 + ({y2} - {_fmt_num(y1)})^2}}",
            style=INK_CHARCOAL,
            spoken_cue=f"({x2} - {x1})^2 + ({y2} - {y1})^2",
        )
    )

    # Step 3: Simplification 1: = \sqrt{dx^2 + dy^2}
    s3_s, s3_e = find_phrase_window(words, [str(abs(dx)), str(abs(dy))], min_t=sub_end - 0.5, fallback_start=sub_end + 0.3, fallback_end=sub_end + 2.8)
    s3_start = max(sub_end + 0.2, s3_s)
    s3_end = max(s3_start + 2.2, s3_e + 0.3)
    events.append(
        AnnotationEvent(
            id="step_3_squares",
            t_start=s3_start,
            t_end=s3_end,
            kind="write_math",
            x=wx + 0.035,
            y=y_cursor + 0.11,
            scale=0.040,
            content=f"= \\sqrt{{{_fmt_num(dx)}^2 + {_fmt_num(dy)}^2}}",
            style=INK_CHARCOAL,
            spoken_cue=f"under root of {dx}^2 + {dy}^2",
        )
    )

    # Step 4: Simplification 2: = \sqrt{dx2 + dy2}
    s4_s, s4_e = find_phrase_window(words, [str(dx2), str(dy2)], min_t=s3_end - 0.3, fallback_start=s3_end + 0.2, fallback_end=s3_end + 2.3)
    s4_start = max(s3_end + 0.15, s4_s)
    s4_end = max(s4_start + 1.9, s4_e + 0.3)
    events.append(
        AnnotationEvent(
            id="step_4_sum",
            t_start=s4_start,
            t_end=s4_end,
            kind="write_math",
            x=wx + 0.035,
            y=y_cursor + 0.21,
            scale=0.040,
            content=f"= \\sqrt{{{dx2} + {dy2}}}",
            style=INK_CHARCOAL,
            spoken_cue=f"equal to under root of {dx2} + {dy2}",
        )
    )

    # Step 5: = \sqrt{sq_sum}
    s5_s, s5_e = find_phrase_window(words, [str(sq_sum)], min_t=s4_end - 0.3, fallback_start=s4_end + 0.2, fallback_end=s4_end + 1.8)
    s5_start = max(s4_end + 0.15, s5_s)
    s5_end = max(s5_start + 1.5, s5_e + 0.3)
    events.append(
        AnnotationEvent(
            id="step_5_root_sum",
            t_start=s5_start,
            t_end=s5_end,
            kind="write_math",
            x=wx + 0.27,
            y=y_cursor + 0.21,
            scale=0.040,
            content=f"= \\sqrt{{{sq_sum}}}",
            style=INK_CHARCOAL,
            spoken_cue=f"comes out to be under root {sq_sum}",
        )
    )

    # Step 6: Arrow + Final Answer + Box
    ans_s, ans_e = find_phrase_window(words, [ans_str, "units"], min_t=s5_end - 0.3, fallback_start=s5_end + 0.2, fallback_end=duration - 3.5)
    ans_start = max(s5_end + 0.15, ans_s)
    ans_end = max(ans_start + 1.8, ans_e)

    events.append(
        AnnotationEvent(
            id="step_6_arrow",
            t_start=ans_start,
            t_end=ans_start + 0.55,
            kind="arrow",
            x=wx + 0.08,
            y=y_cursor + 0.31,
            x2=wx + 0.15,
            y2=y_cursor + 0.31,
            style=INK_BLUE_ACCENT,
            spoken_cue="so the answer will be",
        )
    )
    events.append(
        AnnotationEvent(
            id="step_6_answer",
            t_start=ans_start + 0.45,
            t_end=ans_end,
            kind="write_math",
            x=wx + 0.17,
            y=y_cursor + 0.30,
            scale=0.042,
            content=f"d = {ans_str} units",
            style=INK_CHARCOAL,
            spoken_cue=f"d = {ans_str} units",
        )
    )
    ts_box = min(duration - 0.8, ans_end + 0.05)
    te_box = min(duration - 0.25, max(ts_box + 0.45, ans_end + 0.75))
    events.append(
        AnnotationEvent(
            id="step_6_box",
            t_start=ts_box,
            t_end=te_box,
            kind="box_answer",
            x=wx + 0.155,
            y=y_cursor + 0.28,
            x2=wx + 0.375,
            y2=y_cursor + 0.365,
            style=INK_BLUE_ACCENT,
            spoken_cue="final answer boxed",
        )
    )

    # Optional mini coordinate diagram in bottom-right corner
    if enable_diagram:
        diag_s = max(sub_start + 0.5, s3_start)
        diag_e = min(ans_start, diag_s + 4.5)
        if diag_e > diag_s + 1.0:
            events.append(
                AnnotationEvent(
                    id="coord_visual",
                    t_start=diag_s,
                    t_end=diag_e,
                    kind="coord_diagram",
                    x=0.73,
                    y=0.56,
                    x2=0.95,
                    y2=0.89,
                    content=json.dumps({"p1": [x1, y1], "p2": [x2, y2], "dx": abs(dx), "dy": abs(dy), "d": ans_str}),
                    style=INK_BLUE_ACCENT,
                    spoken_cue=f"visualizing points ({x1},{y1}) and ({x2},{y2})",
                )
            )

    # Step 7: Tick the dynamically detected option (A/B/C/D)
    opt_zone = _get_zone(zones, f"option_{chosen_opt}", ZoneBox(name=f"option_{chosen_opt}", x=0.05, y=0.45, w=0.14, h=0.05))
    tick_s, tick_e = find_phrase_window(words, ["option", chosen_opt.lower()], min_t=ans_end - 0.5, fallback_start=duration - 2.6, fallback_end=duration - 1.2)
    tick_start = min(duration - 0.6, max(te_box + 0.1, tick_s))
    tick_end = min(duration - 0.1, max(tick_start + 0.45, tick_e))
    events.append(
        AnnotationEvent(
            id=f"step_7_tick_{chosen_opt.lower()}",
            t_start=tick_start,
            t_end=tick_end,
            kind="tick_option",
            x=opt_zone.x + opt_zone.w + 0.015,
            y=opt_zone.y + opt_zone.h * 0.5,
            scale=0.045,
            style=INK_GREEN_TICK,
            spoken_cue=f"option {chosen_opt} is the answer",
        )
    )

    return events


def _speech_to_math(sentence: str) -> str:
    """Convert spoken math/STEM phrases into clean symbolic whiteboard notation."""
    s = sentence.strip()
    # Strip conversational lead-ins
    s = re.sub(
        r"^(?:so\s+|now\s+|here\s+|therefore\s+|hence\s+|thus\s+|then\s+|and\s+|that\s+|it\s+|let\s+us\s+|we\s+know\s+that\s+|we\s+get\s+|which\s+gives\s+|that\s+means\s+|it\s+comes\s+out\s+to\s+be\s+)+",
        "",
        s,
        flags=re.IGNORECASE,
    ).strip()

    replacements = [
        (r"\bis equal to\b|\bequal to\b|\bequals\b", "="),
        (r"\bgreater than or equal to\b", ">="),
        (r"\bless than or equal to\b", "<="),
        (r"\bgreater than\b", ">"),
        (r"\bless than\b", "<"),
        (r"\bplus\b", "+"),
        (r"\bminus\b", "-"),
        (r"\bmultiplied by\b|\binto\b|\btimes\b", "*"),
        (r"\bpercent(?:age)?\b", "%"),
        (r"\bsquared\b|\bsquare\b", "^2"),
        (r"\bcubed\b|\bcube\b", "^3"),
        (r"\b([a-zA-Z])\s*(1|2|3)\b", r"\1_\2"),
    ]
    for pat, rep in replacements:
        s = re.sub(pat, rep, s, flags=re.IGNORECASE)

    # Convert "square root of X" / "under root (of) X" -> \sqrt{X}
    s = re.sub(
        r"(?:square\s+root\s+of|under\s+root\s+of|under\s+root)\s+([a-zA-Z0-9_+\-*/()^.]+)",
        r"\\sqrt{\1}",
        s,
        flags=re.IGNORECASE,
    )
    # Convert "A divided by B" / "A upon B" / "A over B" -> \frac{A}{B}
    s = re.sub(
        r"([a-zA-Z0-9_().^]+)\s+(?:divided\s+by|upon|over)\s+([a-zA-Z0-9_().^]+)",
        r"\\frac{\1}{\2}",
        s,
        flags=re.IGNORECASE,
    )
    # Collapse excess whitespace around operators
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _align_sentence_window(
    sentence: str,
    words: list[WordTimestamp],
    min_t: float,
    fallback_start: float,
    fallback_end: float,
) -> Tuple[float, float]:
    """Find the [start, end] time window in ASR words matching a spoken sentence."""
    tokens = [t for t in re.findall(r"[a-zA-Z0-9]+", sentence.lower()) if len(t) > 1]
    if not words or not tokens:
        return fallback_start, fallback_end

    # Use first 2-3 content tokens and last 1-2 content tokens to bracket the sentence
    start_keys = tokens[:2]
    end_keys = tokens[-2:] if len(tokens) >= 3 else tokens[-1:]
    ts, te_start = find_phrase_window(words, start_keys, min_t=min_t, fallback_start=fallback_start, fallback_end=fallback_end)
    _, te = find_phrase_window(words, end_keys, min_t=ts, fallback_start=ts + 1.2, fallback_end=max(te_start, fallback_end))
    return ts, max(ts + 1.0, te)


def _build_generic_step_events(
    zones: list[ZoneBox],
    work: ZoneBox,
    duration: float,
    transcript: str,
    words: list[WordTimestamp],
) -> list[AnnotationEvent]:
    """Extract mathematical steps, answer box, and option tick for any general STEM narration."""
    safe_dur = max(1.0, duration)
    raw_sentences = [s.strip() for s in re.split(r"[.?!]+", transcript) if s.strip()]
    # Filter out greetings, sign-offs, and pure option-selection sentences (handled by tick_option)
    sentences = [
        s for s in raw_sentences
        if not re.match(r"^(hello|hi|welcome|thank you|thanks|i hope|subscribe|like)\b", s, re.IGNORECASE)
        and not re.match(r"^(?:therefore\s+|so\s+|hence\s+)?(?:option\s+[a-d]\b.*\b(?:correct|right|answer)|(?:correct\s+)?answer\s+is\s+option\s+[a-d]\b)", s, re.IGNORECASE)
    ] or raw_sentences

    events: list[AnnotationEvent] = []
    if not sentences:
        # Silent or non-speech audio fallback: underline question cleanly
        q_zone = _get_zone(zones, "question", ZoneBox(name="question", x=0.05, y=0.09, w=0.72, h=0.10))
        events.append(
            AnnotationEvent(
                id="highlight_question",
                t_start=0.2,
                t_end=min(safe_dur - 0.1, 2.0),
                kind="underline",
                x=q_zone.x + 0.02,
                y=q_zone.y + q_zone.h + 0.008,
                x2=q_zone.x + min(0.65, q_zone.w * 0.85),
                y2=q_zone.y + q_zone.h + 0.008,
                style=INK_RED_HIGHLIGHT,
                spoken_cue="question focus",
            )
        )
        return events

    max_lines = min(6, len(sentences))
    selected = sentences[:max_lines]
    step_dur = max(0.8, (safe_dur - 1.5) / max(1, len(selected)))
    y_step = min(0.105, max(0.07, work.h / (len(selected) + 1.2)))
    cursor_t = 0.4
    last_step_event: Optional[AnnotationEvent] = None

    for idx, sent in enumerate(selected):
        fb_s = min(safe_dur - 0.8, max(cursor_t, 0.5 + idx * step_dur))
        fb_e = min(safe_dur - 0.3, fb_s + step_dur * 0.85)
        ts, te = _align_sentence_window(sent, words, min_t=cursor_t, fallback_start=fb_s, fallback_end=fb_e)
        ts = max(cursor_t, min(ts, safe_dur - 0.6))
        te = max(ts + 0.5, min(te, safe_dur - 0.25))
        cursor_t = te + 0.1

        math_expr = _speech_to_math(sent)
        short = math_expr if len(math_expr) <= 44 else math_expr[:41] + "..."
        ev = AnnotationEvent(
            id=f"step_{idx+1}",
            t_start=ts,
            t_end=te,
            kind="write_math",
            x=work.x,
            y=work.y + 0.04 + idx * y_step,
            scale=0.032,
            content=short,
            style=INK_CHARCOAL,
            spoken_cue=sent,
        )
        events.append(ev)
        last_step_event = ev

    # Box the final step if it looks like a final answer/result
    if last_step_event is not None and re.search(
        r"(=|answer|therefore|hence|thus|final|units|percent|%)",
        last_step_event.spoken_cue + " " + last_step_event.content,
        re.IGNORECASE,
    ):
        box_s = min(safe_dur - 0.6, last_step_event.t_end + 0.05)
        box_e = min(safe_dur - 0.15, box_s + 0.55)
        est_w = min(work.w, max(0.18, len(last_step_event.content) * 0.015))
        events.append(
            AnnotationEvent(
                id="final_answer_box",
                t_start=box_s,
                t_end=box_e,
                kind="box_answer",
                x=max(0.02, last_step_event.x - 0.015),
                y=max(0.02, last_step_event.y - 0.015),
                x2=min(0.97, last_step_event.x + est_w),
                y2=min(0.95, last_step_event.y + 0.055),
                style=INK_BLUE_ACCENT,
                spoken_cue="final answer",
            )
        )

    # Tick MCQ option only if an option was spoken AND option zones exist on the slide
    chosen_opt = _detect_spoken_option(transcript)
    if chosen_opt is not None:
        opt_zone = next((z for z in zones if z.name == f"option_{chosen_opt}"), None)
        if opt_zone is not None:
            tick_s, tick_e = find_phrase_window(
                words,
                ["option", chosen_opt.lower()],
                min_t=max(0.0, cursor_t - 2.0),
                fallback_start=max(0.5, safe_dur - 1.8),
                fallback_end=safe_dur - 0.2,
            )
            events.append(
                AnnotationEvent(
                    id=f"tick_{chosen_opt.lower()}",
                    t_start=min(safe_dur - 0.5, tick_s),
                    t_end=min(safe_dur - 0.1, max(tick_s + 0.45, tick_e)),
                    kind="tick_option",
                    x=opt_zone.x + opt_zone.w + 0.015,
                    y=opt_zone.y + opt_zone.h * 0.5,
                    scale=0.045,
                    style=INK_GREEN_TICK,
                    spoken_cue=f"option {chosen_opt} is the answer",
                )
            )

    return events


def _plan_with_gemini(
    api_key: str,
    slide_image_path: str | Path,
    zones: list[ZoneBox],
    duration: float,
    transcript: str,
    words: list[WordTimestamp],
    width: int,
    height: int,
) -> SceneTimeline:
    """Optional Gemini VLM planner via REST API when GEMINI_API_KEY is available."""
    import base64

    img_bytes = Path(slide_image_path).read_bytes()
    b64_img = base64.b64encode(img_bytes).decode("utf-8")

    prompt = (
        "You are an educational video annotation planner. Given this question slide, "
        f"detected zones={json.dumps([z.model_dump() for z in zones])}, audio duration={duration}s, "
        f"and word timestamps={json.dumps([w.model_dump() for w in words[:120]])}, "
        "return ONLY valid JSON matching SceneTimeline.events (list of AnnotationEvent objects) "
        "with normalized coordinates [0, 1] placed inside work_area without overlapping question/options."
    )

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                ]
            }
        ],
        "generationConfig": {"response_mime_type": "application/json"},
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
    parsed = json.loads(raw_text)
    ev_list = parsed if isinstance(parsed, list) else parsed.get("events", [])
    events = [AnnotationEvent.model_validate(e) for e in ev_list]
    return SceneTimeline(
        width=width,
        height=height,
        duration=duration,
        transcript=transcript,
        words=words,
        zones=zones,
        events=events,
    )
