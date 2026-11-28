# PW AutoBoard — Automated Educational Annotation System

An AI-driven, resolution-independent **Automated Educational Annotation Engine** that converts a static question slide image and a teacher's audio narration into a naturally handwritten, audio-synced instructional video.

## Architecture

1. **Slide Ingest & Zone Detector (`autoboard/ingest.py`)**: Auto-crops browser/presentation chrome (e.g. Google Slides screenshots) to a clean 16:9 canvas and detects question, option, and safe whitespace `work_area` zones.
2. **Word-Level Audio Aligner (`autoboard/audio_align.py`)**: Uses `faster-whisper` to extract exact word-level timestamps from the teacher's narration.
3. **Pedagogical Scene Graph Planner (`autoboard/planner.py`)**: Maps spoken cues and spatial zones into a declarative JSON timeline (`SceneTimeline`), with optional Gemini VLM support (`GEMINI_API_KEY`) and a zero-API-key offline fallback.
4. **Vector Math & Pen-Stroke Engine (`autoboard/strokes.py`)**: Renders handwritten characters, `\sqrt{...}`, `\frac{}{}`, superscripts/subscripts, arrows, boxes, checkmarks, and mini coordinate diagrams with organic micro-jitter and stylus cursor tracking.
5. **Video Compositor (`autoboard/renderer.py`) & Interactive Web Studio (`studio/server.py`)**: Exports crisp 30fps `H.264` + `AAC` MP4s via FFmpeg and provides a 60fps HTML5 Canvas Studio for live scrubbing, timeline editing, and 1-click MP4 export.

## Quick Start

### Run Unit Tests
```bash
.venv/bin/pytest tests/
```

### Generate Annotated Video via CLI
```bash
.venv/bin/python -m autoboard.cli \
  --image /path/to/slide.jpg \
  --audio /path/to/Audio.mpeg \
  --out output_solution.mp4 \
  --timeline-out timeline.json
```

### Launch Interactive Web Studio
```bash
.venv/bin/python -m studio.server
# Open http://127.0.0.1:8765
```
