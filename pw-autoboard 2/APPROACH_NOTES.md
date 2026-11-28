# Engineering & Approach Notes (Interview Prep)

## 1. Core Design Philosophy
Rather than baking video frames directly in an end-to-end generative model or hardcoding slide pixel offsets, **PW AutoBoard** separates **Pedagogical Planning** from **Deterministic Stroke Rendering** via a declarative **Pedagogical Scene Graph (`SceneTimeline` JSON)**:

```
Slide Image (Input 1) ──► Auto-Crop & Zone Detection ──┐
                                                       ├──► Pedagogical Scene Graph (JSON) ──► Vector Stroke Engine ──► FFmpeg MP4 / 60fps Canvas
Audio (Input 2)       ──► faster-whisper Word Timing ──┘
```

### Why this architecture?
- **Deterministic & Editable**: Teachers or automated checks can inspect/edit timestamps and formulas in the Scene Graph before exporting the final MP4.
- **Mathematically Verified**: Symbolic/numeric calculations (`dx`, `dy`, squares, sums, roots, linear/quadratic equations, physics formulas) are verified in Python before stroking, guaranteeing 100% accuracy.
- **Natural Handwriting Physics**: Instead of rigid computer fonts or choppy line segments, every character and symbol uses custom multi-stroke vector glyphs smoothed with **Chaikin curve subdivision**, subtle italic slant, deterministic Perlin-like micro-jitter, and **cosine ease-in-out** draw velocity.

## 2. Key Technical Challenges & Solutions
1. **Messy Real-World Slide Screenshots (`autoboard/ingest.py`)**:
   - *Challenge*: Input 1 is a browser screenshot of Google Slides (`1024x665`), not a raw exported slide image. Morphological closing merged the 1px slide border with browser chrome.
   - *Solution*: Connected-component analysis on near-pure-white pixels (`gray >= 252`) extracts the inner 16:9 slide cleanly, then dark-ink contour merging locates the `question`, `option_A..D`, `logo`, and safe open `work_area`.
2. **Word-Level Audio Synchronization (`autoboard/audio_align.py`)**:
   - *Challenge*: Standard sentence-level timestamps lag behind fast mathematical substitutions, and `av 19.0.2` broke `faster-whisper`'s internal `av.open(..., metadata_errors=...)` call.
   - *Solution*: Pre-decode any audio format (`.mpeg`, `.mp3`, `.wav`, `.m4a`) via PyAV to 16kHz mono PCM before running `faster-whisper` (`word_timestamps=True`, `vad_filter=True`), then align each step via `find_phrase_window()`.
3. **Math Layout Engine (`autoboard/strokes.py`)**:
   - *Challenge*: STEM explanations require nested `\sqrt{...}`, `\frac{num}{den}`, superscripts (`^2`), and subscripts (`_1, _2`) drawn stroke-by-stroke like a real stylus.
   - *Solution*: Recursive token layout engine computes bounding boxes, draws the radical/fraction bars and nested glyphs in natural left-to-right writing order, and samples cumulative arc-length progressively per frame.
4. **Generalization Beyond the Sample (`autoboard/ocr.py`, `autoboard/solver.py`, `autoboard/tts.py`)**:
   - Added on-device `RapidOCR` + STEM solver + optional macOS `say` auto-voice fallback so the Studio works both for the two-input assignment workflow and image-only questions.

## 3. Known Trade-offs & Future Extensions
- **Local vs Cloud VLM**: Uses deterministic local planning with zero API dependencies by default, while supporting `GEMINI_API_KEY` (`_plan_with_gemini`) as a drop-in VLM planner for complex multi-step diagrams.
- **Font Variety**: Custom vector glyphs give full pen-order control; extending to Bezier handwriting datasets (e.g. IAM On-Line Handwriting) would add multiple teacher handwriting styles.
