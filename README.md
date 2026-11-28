# PW AutoBoard — Automated Pedagogical Annotation System

PW AutoBoard is an automated educational video annotation engine and interactive web studio. Given a static question slide image and a teacher's audio narration, it generates an audio-synchronized annotation layer—handwritten equations, underlines, arrows, boxed final answers, and option checkmarks—rendered progressively the way an instructor writes by hand.

---

## Core Architecture

Rather than burning fixed text overlays or generating raw video frames with an end-to-end pixel model, PW AutoBoard decouples **Pedagogical Planning** from **Deterministic Stroke Rendering** via a resolution-independent **Pedagogical Scene Graph** (`SceneTimeline` JSON).

```
Input 1: Slide Image  --->  Ingest & Zone Detection   --+
                                                        +--> Pedagogical Scene Graph (JSON)
Input 2: Audio Track  --->  Word-Level ASR Alignment  --+           |
                                                                    v
                        60fps Interactive Canvas  <---  Vector Stroke & Physics Engine  --->  FFmpeg MP4 Export
```

### Why This Architecture
- **Resolution Independence**: All coordinates, stroke widths, and font scales in the Scene Graph are stored in normalized `[0, 1]` space relative to canvas dimensions, allowing identical layouts at 720p, 1080p, or 4K.
- **Mathematical Correctness**: Numerical substitutions and solutions are computed and verified deterministically before strokes are synthesized.
- **Human-Editable Timeline**: Instructors and editors can inspect, adjust timestamps, or edit LaTeX expressions inside the Web Studio and preview changes at 60fps before rendering the final MP4.
- **Pluggable Planning Backend**: Runs completely offline with zero external API keys by default, while supporting Vision-LLM planning when `GEMINI_API_KEY` is configured.

---

## System Components

### 1. Slide Ingestion & Spatial Zone Detection (`autoboard/ingest.py`)
- **Multi-Format Image Loading**: Loads PNG (including RGBA with alpha compositing onto white), JPEG, WEBP, GIF, and BMP images cleanly via Pillow and OpenCV.
- **Chrome Auto-Cropping**: Uses connected-component analysis on near-pure-white pixels (`gray >= 252`) to isolate the inner 16:9 slide rectangle from browser or presentation UI chrome without merging thin 1px slide borders.
- **Collision-Free Zone Detection**: Identifies dark-ink text blocks (supporting both light-mode and dark-mode slides) while intentionally ignoring faint background watermarks, classifying `question`, `option_A` through `option_D`, `logo`, and computing a safe open `work_area` so annotations never overlap slide text.

### 2. Audio Decoding & Word-Level Alignment (`autoboard/audio_align.py`)
- **Format-Agnostic Decoding**: Pre-decodes `.mpeg`, `.mp3`, `.wav`, `.m4a`, `.aiff`, and `.ogg` audio into 16kHz mono float32 PCM via PyAV (`av`).
- **Word-Level Timestamps**: Uses `faster-whisper` (`base.en`, `int8`, VAD filtering enabled) to extract exact `[start, end]` timestamps for every spoken word.
- **Phrase Window Lookup**: Matches spoken mathematical cues forward in time (`min_t` constrained) so repeated terms earlier in the explanation do not cause premature triggers.

### 3. Pedagogical Scene Graph Planner (`autoboard/planner.py`, `autoboard/schema.py`)
- **Validated Schema**: Pydantic models (`SceneTimeline`, `AnnotationEvent`, `ZoneBox`, `WordTimestamp`, `PenStyle`) enforce strict timestamp ordering (`t_end > t_start`) and normalized coordinate bounds.
- **Distance Formula & Coordinate Geometry**: Dynamically extracts coordinate points from narration, verifies `dx`, `dy`, squares, sums, and integer/surd roots, detects the spoken MCQ option, and schedules formula, substitution, simplification, answer boxing, and option ticking in sync with the audio.
- **General STEM Fallback**: Translates spoken math phrases (`equal to`, `square root of`, `divided by / upon`, `squared`, `cubed`) into symbolic notation, aligns sentences to ASR word windows, boxes the final numerical result, and ticks the corresponding MCQ option when options are present on the slide.
- **Optional Gemini VLM Mode**: Automatically delegates planning to `gemini-2.5-flash` when `GEMINI_API_KEY` or `GOOGLE_API_KEY` is set in the environment.

### 4. Vector Math Layout & Handwriting Physics (`autoboard/strokes.py`)
- **Custom Vector Stroke Font**: Multi-stroke vector glyphs for digits `0-9`, uppercase `A-Z`, lowercase `a-z`, and mathematical operators/punctuation.
- **Recursive Math Layout**: Parses and lays out `\sqrt{...}` (radical hook and dynamically sized overbar), `\frac{num}{den}`, superscripts (`^{}`), and subscripts (`_{}`).
- **Organic Pen Physics**:
  - **Chaikin Curve Subdivision**: Smooths sharp glyph vertices into fluid handwritten curves (while keeping `box_answer` corners crisp by stroking four individual hand-drawn edges).
  - **Italic Slant & Deterministic Micro-Jitter**: Applies natural writing slant and seeded Gaussian tremor so strokes look natural without frame-to-frame flicker.
  - **Arc-Length Progressive Sampling**: Interpolates strokes incrementally by cumulative Euclidean arc length.

### 5. Video Compositor (`autoboard/renderer.py`)
- **Cosine Ease-In-Out Velocity**: Animates stroke progress via `0.5 - 0.5 * cos(pi * progress)` for natural pen acceleration and deceleration.
- **Incremental Frame Baking**: Completed annotation events are rasterized once onto a cached background buffer so per-frame rendering only interpolates currently active strokes.
- **FFmpeg Export**: Anti-aliased BGR frames (`cv2.LINE_AA`) are piped directly to FFmpeg (`imageio-ffmpeg`) to produce `1280x720`, 30fps `H.264` (`yuv420p`, CRF 19) + `AAC` (`192k`) MP4 output.

### 6. Interactive Web Studio (`studio/server.py`, `studio/static/index.html`)
- **FastAPI Backend**: Exposes `/api/analyze`, `/api/load-sample`, `/api/preview-strokes`, `/api/render/{session_id}`, and `/api/download/{session_id}`.
- **60fps HTML5 Canvas Player**: Mirrors the exact Python easing and arc-length sampling in JavaScript for real-time scrubbing, word-click seeking in the transcript strip, spatial zone overlay inspection, live Scene Graph editing (`Start (s)`, `End (s)`, LaTeX preview and editor), and one-click MP4 export.
- **Optional Image-Only Mode**: When audio is omitted during upload, `autoboard/ocr.py` (`RapidOCR`), `autoboard/solver.py`, and `autoboard/tts.py` extract the question, compute step-by-step solutions, and synthesize teacher narration automatically.

---

## Project Structure

```
pw-autoboard/
├── autoboard/
│   ├── __init__.py
│   ├── audio_align.py      # PyAV decoding + faster-whisper word alignment
│   ├── cli.py              # Command-line interface
│   ├── ingest.py           # Slide auto-crop & spatial zone detection
│   ├── ocr.py              # Optional RapidOCR text extraction
│   ├── planner.py          # Pedagogical Scene Graph planner (local + Gemini VLM)
│   ├── renderer.py         # Incremental compositor + FFmpeg MP4 writer
│   ├── schema.py           # Pydantic SceneTimeline & AnnotationEvent models
│   ├── solver.py           # Optional deterministic STEM solver
│   ├── strokes.py          # Vector glyph font, math layout, Chaikin smoothing
│   └── tts.py              # Optional macOS say + PyAV speech synthesizer
├── studio/
│   ├── server.py           # FastAPI application and session endpoints
│   └── static/
│       └── index.html      # Interactive PW-themed 60fps Canvas Studio UI
├── tests/
│   └── test_pipeline.py    # Automated unit and API integration tests
├── APPROACH_NOTES.md       # Technical design notes and trade-offs
├── requirements.txt        # Python dependencies
└── README.md
```

---

## Installation & Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Note**: On first run, `faster-whisper` downloads the `base.en` model weights from Hugging Face and caches them locally. FFmpeg is bundled automatically via `imageio-ffmpeg`.

---

## Usage

### 1. Interactive Web Studio
```bash
python -m studio.server
```
Open `http://127.0.0.1:8765` in your browser. Upload a **Slide Image** and **Teacher Audio** (or click **Load PW Sample**), inspect or edit the **Pedagogical Scene Graph**, and click **Render MP4**.

### 2. Command-Line Interface (CLI)
```bash
python -m autoboard.cli \
  --image path/to/slide.jpg \
  --audio path/to/narration.mpeg \
  --out output_solution.mp4 \
  --timeline-out timeline.json
```

#### CLI Options
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--image` | Required | Path to question slide image |
| `--audio` | Required | Path to teacher audio narration |
| `--out` | Required | Output MP4 file path |
| `--timeline-out` | `None` | Optional path to save generated `SceneTimeline` JSON |
| `--width` | `1280` | Output video width in pixels |
| `--height` | `720` | Output video height in pixels |
| `--fps` | `30` | Output video frame rate |
| `--whisper-model` | `base.en` | `faster-whisper` model size |
| `--no-crop` | `False` | Disable auto-cropping of browser/UI chrome |
| `--diagram` | `False` | Enable optional mini coordinate triangle diagram |

### 3. Running Tests
```bash
python -m pytest -v tests/
```

---

## API Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Serves the interactive Web Studio UI |
| `/api/analyze` | `POST` | Accepts `image` (and optional `audio`), returns `session_id`, `timeline`, and synthesized `event_strokes` |
| `/api/load-sample` | `POST` | Loads the built-in sample question and audio session |
| `/api/preview-strokes` | `POST` | Recomputes vector strokes after editing `SceneTimeline` events |
| `/api/render/{session_id}` | `POST` | Renders the `1280x720` MP4 for the given session |
| `/api/download/{session_id}` | `GET` | Downloads the rendered `pw_autoboard_solution.mp4` |
