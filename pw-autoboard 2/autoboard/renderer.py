"""Fast, anti-aliased video compositor that syncs stroke animations with teacher audio."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable, Optional

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image

from autoboard.schema import SceneTimeline
from autoboard.strokes import StrokePath, build_event_strokes, sample_strokes_at_progress


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (30, 36, 43)
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def _draw_polylines_aa(
    canvas_bgr: np.ndarray,
    polylines: list[tuple[list[tuple[float, float]], str, float, float]],
) -> None:
    """Draw anti-aliased polylines onto BGR canvas in-place."""
    for pts, color_hex, width_px, alpha in polylines:
        if len(pts) < 2:
            continue
        bgr = _hex_to_bgr(color_hex)
        arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        thickness = max(1, int(round(width_px)))
        if alpha >= 0.94:
            cv2.polylines(canvas_bgr, [arr], isClosed=False, color=bgr, thickness=thickness, lineType=cv2.LINE_AA)
        else:
            overlay = canvas_bgr.copy()
            cv2.polylines(overlay, [arr], isClosed=False, color=bgr, thickness=thickness, lineType=cv2.LINE_AA)
            cv2.addWeighted(overlay, alpha, canvas_bgr, 1.0 - alpha, 0.0, dst=canvas_bgr)


def _draw_pen_cursor(canvas_bgr: np.ndarray, cursor: tuple[float, float], color_hex: str, height: int) -> None:
    """Draw a subtle, natural stylus/laser nib at the active drawing point."""
    cx, cy = int(round(cursor[0])), int(round(cursor[1]))
    r_outer = max(5, int(round(height * 0.008)))
    r_inner = max(2, int(round(height * 0.004)))
    bgr = _hex_to_bgr(color_hex)
    overlay = canvas_bgr.copy()
    cv2.circle(overlay, (cx, cy), r_outer, bgr, thickness=-1, lineType=cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.25, canvas_bgr, 0.75, 0.0, dst=canvas_bgr)
    cv2.circle(canvas_bgr, (cx, cy), r_inner, bgr, thickness=-1, lineType=cv2.LINE_AA)


def render_video(
    slide_img: Image.Image,
    timeline: SceneTimeline,
    audio_path: str | Path,
    output_path: str | Path,
    fps: int = 30,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> Path:
    """Render the full audio-synced MP4 video from a prepared slide and SceneTimeline."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    width, height = timeline.width, timeline.height
    base_rgb = np.array(slide_img.convert("RGB"))
    base_bgr = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR)

    # Pre-build all event strokes once
    event_strokes: list[tuple[int, list[StrokePath]]] = []
    for idx, ev in enumerate(timeline.events):
        event_strokes.append((idx, build_event_strokes(ev, width, height)))

    baked_bgr = base_bgr.copy()
    baked_flags = [False] * len(timeline.events)

    total_frames = max(1, int(round(timeline.duration * fps)))
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{width}x{height}",
        "-pix_fmt",
        "bgr24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-i",
        str(audio_path),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        str(out_path),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        for frame_idx in range(total_frames):
            t = frame_idx / fps

            # Bake any newly completed events onto baked_bgr
            for idx, ev in enumerate(timeline.events):
                if not baked_flags[idx] and t >= ev.t_end:
                    strokes = event_strokes[idx][1]
                    visible, _ = sample_strokes_at_progress(strokes, 1.0)
                    _draw_polylines_aa(baked_bgr, visible)
                    baked_flags[idx] = True

            frame = baked_bgr.copy()
            active_cursor: tuple[float, float, str] | None = None

            # Draw active events
            for idx, ev in enumerate(timeline.events):
                if baked_flags[idx] or t < ev.t_start:
                    continue
                prog = (t - ev.t_start) / max(1e-4, ev.t_end - ev.t_start)
                # Subtle ease-in-out for natural pen acceleration
                eased = 0.5 - 0.5 * np.cos(np.pi * min(1.0, max(0.0, prog)))
                strokes = event_strokes[idx][1]
                visible, cursor = sample_strokes_at_progress(strokes, float(eased))
                _draw_polylines_aa(frame, visible)
                if cursor is not None and ev.style.show_cursor:
                    active_cursor = (cursor[0], cursor[1], ev.style.color)

            if active_cursor is not None:
                _draw_pen_cursor(frame, (active_cursor[0], active_cursor[1]), active_cursor[2], height)

            proc.stdin.write(frame.tobytes())

            if progress_cb and frame_idx % 30 == 0:
                progress_cb(frame_idx / total_frames)

        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg failed (code {ret}): {stderr[-600:]}")
    finally:
        if proc.poll() is None:
            proc.kill()

    if progress_cb:
        progress_cb(1.0)

    return out_path
