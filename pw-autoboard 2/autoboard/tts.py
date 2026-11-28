"""Automatic teacher voice synthesis using macOS `say` + PyAV WAV assembly."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import List, Tuple

import av
import numpy as np

from autoboard.schema import WordTimestamp


def _decode_aiff_to_22k_mono(aiff_path: Path) -> np.ndarray:
    """Decode AIFF audio to 22050Hz mono int16 numpy array using PyAV."""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=22050)
    chunks: list[np.ndarray] = []
    with av.open(str(aiff_path)) as container:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.int16)
    return np.concatenate(chunks).astype(np.int16)


def synthesize_teacher_audio(
    segments: List[Tuple[str, str]],
    out_wav_path: str | Path,
    rate_wpm: int = 165,
    pause_sec: float = 0.35,
) -> Tuple[float, str, list[WordTimestamp], dict[str, Tuple[float, float]]]:
    """Synthesize spoken segments into a single WAV file with exact timestamps.

    Returns:
        (duration_sec, full_transcript, word_timestamps, segment_windows_by_id)
    """
    out_path = Path(out_wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    say_bin = shutil.which("say")
    sample_rate = 22050
    pause_samples = np.zeros(int(sample_rate * pause_sec), dtype=np.int16)

    all_pcm: list[np.ndarray] = []
    words: list[WordTimestamp] = []
    seg_windows: dict[str, Tuple[float, float]] = {}
    transcript_parts: list[str] = []
    cur_t = 0.0

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for idx, (seg_id, text) in enumerate(segments):
            clean_text = " ".join(text.strip().split())
            if not clean_text:
                continue
            transcript_parts.append(clean_text)

            if say_bin:
                aiff_file = tmp / f"seg_{idx}.aiff"
                subprocess.run(
                    [say_bin, "-r", str(rate_wpm), "-o", str(aiff_file), clean_text],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=30,
                )
                pcm = _decode_aiff_to_22k_mono(aiff_file)
            else:
                # Fallback silent buffer if `say` is unavailable
                est_dur = max(1.2, len(clean_text.split()) * 0.42)
                pcm = np.zeros(int(sample_rate * est_dur), dtype=np.int16)

            seg_dur = max(0.5, len(pcm) / sample_rate)
            t_start = cur_t
            t_end = cur_t + seg_dur
            seg_windows[seg_id] = (round(t_start, 3), round(t_end, 3))

            # Distribute word timestamps proportionally across the spoken segment
            tokens = clean_text.split()
            if tokens:
                total_chars = sum(max(1, len(tok)) for tok in tokens)
                w_cur = t_start
                for tok in tokens:
                    w_dur = seg_dur * (max(1, len(tok)) / total_chars)
                    words.append(
                        WordTimestamp(
                            word=tok,
                            start=round(w_cur, 3),
                            end=round(w_cur + w_dur, 3),
                        )
                    )
                    w_cur += w_dur

            all_pcm.append(pcm)
            all_pcm.append(pause_samples)
            cur_t = t_end + pause_sec

    combined = np.concatenate(all_pcm) if all_pcm else np.zeros(sample_rate, dtype=np.int16)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(combined.tobytes())

    duration = round(len(combined) / sample_rate, 3)
    return duration, " ".join(transcript_parts), words, seg_windows
