"""Command-line interface for PW AutoBoard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoboard.audio_align import transcribe_with_word_timestamps
from autoboard.ingest import detect_zones, load_and_prepare_slide
from autoboard.planner import plan_scene
from autoboard.renderer import render_video


def main() -> None:
    parser = argparse.ArgumentParser(description="PW AutoBoard — Automated Educational Annotation System")
    parser.add_argument("--image", required=True, help="Path to Input 1 (question slide image)")
    parser.add_argument("--audio", required=True, help="Path to Input 2 (teacher audio narration)")
    parser.add_argument("--out", required=True, help="Output MP4 video path")
    parser.add_argument("--timeline-out", default=None, help="Optional path to save SceneTimeline JSON")
    parser.add_argument("--width", type=int, default=1280, help="Output video width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Output video height (default: 720)")
    parser.add_argument("--fps", type=int, default=30, help="Output FPS (default: 30)")
    parser.add_argument("--whisper-model", default="base.en", help="Whisper model size (default: base.en)")
    parser.add_argument("--no-crop", action="store_true", help="Disable auto-crop of browser/presentation chrome")
    parser.add_argument("--diagram", action="store_true", help="Include optional mini coordinate diagram")
    args = parser.parse_args()

    print(f"[1/4] Preparing slide image: {args.image}")
    slide_img, meta = load_and_prepare_slide(
        args.image,
        target_width=args.width,
        target_height=args.height,
        auto_crop=not args.no_crop,
    )
    print(f"      Slide prepared (cropped={meta['cropped']}, size={meta['target_size']})")

    zones = detect_zones(slide_img)
    print(f"      Detected {len(zones)} spatial zones")

    print(f"[2/4] Transcribing & aligning audio: {args.audio}")
    duration, transcript, words = transcribe_with_word_timestamps(args.audio, model_size=args.whisper_model)
    print(f"      Duration: {duration:.2f}s | Words: {len(words)}")
    print(f"      Transcript: {transcript[:120]}...")

    print("[3/4] Planning Pedagogical Scene Graph...")
    timeline = plan_scene(
        zones=zones,
        duration=duration,
        transcript=transcript,
        words=words,
        width=args.width,
        height=args.height,
        enable_diagram=args.diagram,
        slide_image_path=args.image,
    )
    print(f"      Planned {len(timeline.events)} annotation events")

    if args.timeline_out:
        Path(args.timeline_out).write_text(json.dumps(timeline.model_dump(), indent=2))
        print(f"      Saved timeline JSON to {args.timeline_out}")

    print(f"[4/4] Rendering synced MP4 video: {args.out}")
    out_file = render_video(slide_img, timeline, args.audio, args.out, fps=args.fps)
    print(f"Done! Output video saved to: {out_file}")


if __name__ == "__main__":
    main()
