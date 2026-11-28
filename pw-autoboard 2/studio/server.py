"""FastAPI server for the PW AutoBoard Interactive Web Studio."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from autoboard.audio_align import transcribe_with_word_timestamps
from autoboard.ingest import detect_zones, load_and_prepare_slide
from autoboard.ocr import extract_slide_text
from autoboard.planner import plan_from_solved_question, plan_scene
from autoboard.renderer import render_video
from autoboard.schema import SceneTimeline
from autoboard.solver import parse_question_and_options, solve_question_text
from autoboard.strokes import build_event_strokes
from autoboard.tts import synthesize_teacher_audio

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
SESSIONS_DIR = BASE_DIR.parent / ".studio_sessions"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_IMAGE_PATH = Path(
    "/Users/krishkumarsingh/.gemini/antigravity/brain/2869acb1-f8d8-4216-888e-811fcc3cbf07/.user_uploaded/media_1795787708070_49c233b1.jpg"
)
SAMPLE_AUDIO_PATH = Path(
    "/Users/krishkumarsingh/.gemini/antigravity/brain/2869acb1-f8d8-4216-888e-811fcc3cbf07/.user_uploaded/media_1795787707957_e034d121.mpeg"
)

app = FastAPI(title="PW AutoBoard Studio", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/sessions", StaticFiles(directory=str(SESSIONS_DIR)), name="sessions")


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.post("/api/analyze")
async def analyze(
    image: UploadFile = File(...),
    audio: Optional[UploadFile] = File(None),
    auto_crop: bool = Form(True),
    enable_diagram: bool = Form(False),
) -> dict:
    session_id = uuid.uuid4().hex[:10]
    sdir = SESSIONS_DIR / session_id
    sdir.mkdir(parents=True, exist_ok=True)

    img_name = Path(image.filename or "slide.png").name
    raw_img_path = sdir / f"raw_{img_name}"
    with raw_img_path.open("wb") as f:
        shutil.copyfileobj(image.file, f)

    try:
        slide_img, meta = load_and_prepare_slide(raw_img_path, target_width=1280, target_height=720, auto_crop=auto_crop)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read uploaded image '{img_name}': {exc}") from exc

    prepared_path = sdir / "slide_prepared.png"
    slide_img.save(prepared_path)
    zones = detect_zones(slide_img)

    has_audio = audio is not None and bool(audio.filename)
    if has_audio:
        aud_name = Path(audio.filename or "audio.mpeg").name
        audio_path = sdir / f"audio_{aud_name}"
        with audio_path.open("wb") as f:
            shutil.copyfileobj(audio.file, f)
        try:
            duration, transcript, words = transcribe_with_word_timestamps(audio_path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not process uploaded audio '{aud_name}': {exc}") from exc
        if duration <= 0.1:
            raise HTTPException(status_code=400, detail=f"Uploaded audio '{aud_name}' has no playable audio frames.")
        timeline = plan_scene(
            zones=zones,
            duration=duration,
            transcript=transcript,
            words=words,
            width=1280,
            height=720,
            enable_diagram=enable_diagram,
            slide_image_path=prepared_path,
        )
    else:
        # Image-only mode: OCR -> Solve -> Auto-TTS -> Synced SceneTimeline
        ocr_lines = extract_slide_text(prepared_path)
        q_text, options = parse_question_and_options([l.text for l in ocr_lines])
        if not q_text:
            q_text = "Uploaded question slide"
        solved = solve_question_text(q_text, options)
        segments = [("intro", f"Let us solve this question: {q_text}.")]
        segments.extend((st.step_id, st.spoken_text) for st in solved.steps)

        audio_path = sdir / "audio_generated.wav"
        duration, transcript, words, seg_windows = synthesize_teacher_audio(segments, audio_path)
        timeline = plan_from_solved_question(
            solved=solved,
            seg_windows=seg_windows,
            zones=zones,
            duration=duration,
            transcript=transcript,
            words=words,
            width=1280,
            height=720,
            enable_diagram=enable_diagram,
        )
        meta["ocr_question"] = q_text
        meta["solved_topic"] = solved.topic

    return _build_session_payload(session_id, timeline, audio_path.name, meta)


@app.post("/api/load-sample")
async def load_sample(
    auto_crop: bool = Form(True),
    enable_diagram: bool = Form(True),
) -> dict:
    """One-click demo loader using the Physics Wallah assignment sample inputs."""
    if not SAMPLE_IMAGE_PATH.exists() or not SAMPLE_AUDIO_PATH.exists():
        raise HTTPException(status_code=404, detail="Sample assignment files not found on disk")

    session_id = "sample_" + uuid.uuid4().hex[:6]
    sdir = SESSIONS_DIR / session_id
    sdir.mkdir(parents=True, exist_ok=True)

    raw_img_path = sdir / "raw_sample.jpg"
    audio_path = sdir / "audio_sample.mpeg"
    shutil.copy2(SAMPLE_IMAGE_PATH, raw_img_path)
    shutil.copy2(SAMPLE_AUDIO_PATH, audio_path)

    slide_img, meta = load_and_prepare_slide(raw_img_path, target_width=1280, target_height=720, auto_crop=auto_crop)
    prepared_path = sdir / "slide_prepared.png"
    slide_img.save(prepared_path)

    zones = detect_zones(slide_img)
    duration, transcript, words = transcribe_with_word_timestamps(audio_path)
    timeline = plan_scene(
        zones=zones,
        duration=duration,
        transcript=transcript,
        words=words,
        width=1280,
        height=720,
        enable_diagram=enable_diagram,
        slide_image_path=prepared_path,
    )

    return _build_session_payload(session_id, timeline, audio_path.name, meta)


@app.post("/api/preview-strokes")
async def preview_strokes(timeline: SceneTimeline) -> dict:
    """Recompute vector strokes after user edits timeline events in the Studio."""
    return {"event_strokes": _serialize_strokes(timeline)}


@app.post("/api/render/{session_id}")
async def render_session(session_id: str, timeline: SceneTimeline) -> dict:
    sdir = SESSIONS_DIR / session_id
    prepared_path = sdir / "slide_prepared.png"
    if not prepared_path.exists():
        raise HTTPException(status_code=404, detail="Session not found")

    audio_files = list(sdir.glob("audio_*"))
    if not audio_files:
        raise HTTPException(status_code=404, detail="Audio file missing in session")

    slide_img = Image.open(prepared_path).convert("RGB")
    out_mp4 = sdir / "output_annotated.mp4"
    render_video(slide_img, timeline, audio_files[0], out_mp4, fps=30)
    return {"video_url": f"/sessions/{session_id}/output_annotated.mp4"}


@app.get("/api/download/{session_id}")
async def download_video(session_id: str) -> FileResponse:
    out_mp4 = SESSIONS_DIR / session_id / "output_annotated.mp4"
    if not out_mp4.exists():
        raise HTTPException(status_code=404, detail="Rendered video not found")
    return FileResponse(path=str(out_mp4), filename="pw_autoboard_solution.mp4", media_type="video/mp4")


def _serialize_strokes(timeline: SceneTimeline) -> list[dict]:
    out = []
    for ev in timeline.events:
        strokes = build_event_strokes(ev, timeline.width, timeline.height)
        out.append(
            {
                "id": ev.id,
                "t_start": ev.t_start,
                "t_end": ev.t_end,
                "show_cursor": ev.style.show_cursor,
                "color": ev.style.color,
                "strokes": [
                    {
                        "points": s.points,
                        "color": s.color,
                        "width_px": s.width_px,
                        "alpha": s.alpha,
                        "length": s.length,
                    }
                    for s in strokes
                ],
            }
        )
    return out


def _build_session_payload(session_id: str, timeline: SceneTimeline, audio_name: str, meta: dict) -> dict:
    return {
        "session_id": session_id,
        "slide_url": f"/sessions/{session_id}/slide_prepared.png",
        "audio_url": f"/sessions/{session_id}/{audio_name}",
        "meta": meta,
        "timeline": timeline.model_dump(),
        "event_strokes": _serialize_strokes(timeline),
    }


def run_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_studio()
