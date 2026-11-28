"""Unit tests for PW AutoBoard pipeline."""

from pathlib import Path

from autoboard.ingest import detect_zones, load_and_prepare_slide
from autoboard.planner import plan_scene
from autoboard.schema import WordTimestamp
from autoboard.strokes import build_event_strokes, sample_strokes_at_progress

SAMPLE_IMG = Path(
    "/Users/krishkumarsingh/.gemini/antigravity/brain/2869acb1-f8d8-4216-888e-811fcc3cbf07/.user_uploaded/media_1795787708070_49c233b1.jpg"
)


def test_slide_auto_crop_and_zones() -> None:
    if not SAMPLE_IMG.exists():
        return
    slide, meta = load_and_prepare_slide(SAMPLE_IMG, target_width=1280, target_height=720, auto_crop=True)
    assert slide.size == (1280, 720)
    assert meta["cropped"] is True
    zones = detect_zones(slide)
    names = {z.name for z in zones}
    assert "work_area" in names
    work = next(z for z in zones if z.name == "work_area")
    assert 0.25 <= work.x <= 0.45
    assert work.w >= 0.45


def test_planner_and_stroke_synthesis() -> None:
    slide, _ = load_and_prepare_slide(SAMPLE_IMG, target_width=1280, target_height=720, auto_crop=True)
    zones = detect_zones(slide)
    words = [
        WordTimestamp(word="distance", start=1.5, end=2.0),
        WordTimestamp(word="between", start=2.1, end=2.6),
        WordTimestamp(word="under", start=14.0, end=14.3),
        WordTimestamp(word="root", start=14.4, end=14.8),
        WordTimestamp(word="25", start=38.0, end=38.7),
        WordTimestamp(word="5", start=40.5, end=40.9),
        WordTimestamp(word="units", start=41.0, end=41.5),
        WordTimestamp(word="option", start=42.2, end=42.7),
        WordTimestamp(word="c", start=42.9, end=43.2),
    ]
    timeline = plan_scene(
        zones=zones,
        duration=45.0,
        transcript="Find the distance between points. Under root of x2 - x1 squared. Answer 5 units. Option C.",
        words=words,
        enable_diagram=True,
    )
    assert len(timeline.events) >= 7
    for ev in timeline.events:
        assert 0.0 <= ev.t_start < ev.t_end <= 45.0
        strokes = build_event_strokes(ev, 1280, 720)
        assert len(strokes) > 0
        vis_half, cursor = sample_strokes_at_progress(strokes, 0.5)
        assert len(vis_half) > 0
        assert cursor is not None
        vis_full, cursor_end = sample_strokes_at_progress(strokes, 1.0)
        assert len(vis_full) == len(strokes)
        assert cursor_end is None


def test_generic_stem_question_and_rgba_webp_ingest(tmp_path: Path) -> None:
    from PIL import Image, ImageDraw

    # Create a dark-mode RGBA PNG and a WEBP image with a non-distance physics question
    img = Image.new("RGBA", (900, 500), (18, 22, 32, 255))
    draw = ImageDraw.Draw(img)
    draw.text((40, 40), "Find Force if m = 5 kg and a = 4 m/s^2", fill=(245, 245, 245, 255))
    png_path = tmp_path / "physics_dark.png"
    webp_path = tmp_path / "physics_dark.webp"
    img.save(png_path)
    img.convert("RGB").save(webp_path, format="WEBP")

    for p in (png_path, webp_path):
        slide, _ = load_and_prepare_slide(p, target_width=1280, target_height=720, auto_crop=True)
        assert slide.size == (1280, 720)
        zones = detect_zones(slide)
        assert any(z.name == "work_area" for z in zones)

    words = [
        WordTimestamp(word="Find", start=0.5, end=0.9),
        WordTimestamp(word="force", start=1.0, end=1.4),
        WordTimestamp(word="F", start=2.0, end=2.3),
        WordTimestamp(word="equals", start=2.4, end=2.8),
        WordTimestamp(word="m", start=2.9, end=3.2),
        WordTimestamp(word="times", start=3.3, end=3.6),
        WordTimestamp(word="a", start=3.7, end=4.0),
        WordTimestamp(word="Answer", start=6.0, end=6.4),
        WordTimestamp(word="is", start=6.5, end=6.7),
        WordTimestamp(word="20", start=6.8, end=7.2),
        WordTimestamp(word="N", start=7.3, end=7.6),
    ]
    timeline = plan_scene(
        zones=zones,
        duration=10.0,
        transcript="Find force. F equals m times a. So F equals 5 multiplied by 4. Answer is 20 N.",
        words=words,
    )
    assert len(timeline.events) >= 3
    assert any(ev.kind == "box_answer" for ev in timeline.events)
    assert not any(ev.kind == "tick_option" for ev in timeline.events)
    for ev in timeline.events:
        assert 0.0 <= ev.t_start < ev.t_end <= 10.0
        strokes = build_event_strokes(ev, 1280, 720)
        assert len(strokes) > 0


def test_studio_upload_analyze_arbitrary_image(tmp_path: Path) -> None:
    import wave
    import numpy as np
    from fastapi.testclient import TestClient
    from PIL import Image, ImageDraw
    from studio.server import app

    # Arbitrary synthetic question slide PNG
    img = Image.new("RGBA", (800, 450), (255, 255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((40, 40), "Solve: 2x + 5 = 15", fill=(20, 20, 20, 255))
    img_path = tmp_path / "online_question.png"
    img.save(img_path)

    # 2-second silent WAV audio
    wav_path = tmp_path / "test_audio.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(32000, dtype=np.int16).tobytes())

    client = TestClient(app)
    with img_path.open("rb") as f_img, wav_path.open("rb") as f_aud:
        resp = client.post(
            "/api/analyze",
            files={"image": ("online_question.png", f_img, "image/png"), "audio": ("test_audio.wav", f_aud, "audio/wav")},
            data={"auto_crop": "true", "enable_diagram": "false"},
        )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["timeline"]["events"]
    assert payload["event_strokes"]


def test_image_only_upload_ocr_solve_and_auto_tts(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from PIL import Image, ImageDraw, ImageFont
    from studio.server import app

    # Create a clean question slide image with large legible text (no audio uploaded!)
    img = Image.new("RGB", (1000, 560), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=28)
    draw.text((50, 45), "Solve: 3x + 7 = 22", fill=(20, 20, 20), font=font)
    draw.text((50, 140), "(A) 3", fill=(30, 30, 30), font=font)
    draw.text((50, 190), "(B) 5", fill=(30, 30, 30), font=font)
    draw.text((50, 240), "(C) 7", fill=(30, 30, 30), font=font)
    draw.text((50, 290), "(D) 9", fill=(30, 30, 30), font=font)

    img_path = tmp_path / "linear_eq_online.png"
    img.save(img_path)

    client = TestClient(app)
    with img_path.open("rb") as f_img:
        resp = client.post(
            "/api/analyze",
            files={"image": ("linear_eq_online.png", f_img, "image/png")},
            data={"auto_crop": "true", "enable_diagram": "false"},
        )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["meta"]["solved_topic"] == "Linear Equation"
    assert payload["audio_url"].endswith("audio_generated.wav")
    events = payload["timeline"]["events"]
    assert any("5" in ev["content"] for ev in events if ev["kind"] == "write_math")
    assert any(ev["kind"] == "box_answer" for ev in events)
    assert any(ev["id"] == "tick_b" for ev in events)
