"""Audio duration inspection and word-level ASR alignment using faster-whisper."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import av
import numpy as np

from autoboard.schema import WordTimestamp


def get_audio_duration(audio_path: str | Path) -> float:
    """Return exact audio duration in seconds using PyAV."""
    with av.open(str(audio_path)) as container:
        if container.duration is not None:
            return float(container.duration) / 1_000_000.0
        for stream in container.streams.audio:
            if stream.duration is not None and stream.time_base is not None:
                return float(stream.duration * stream.time_base)
    return 0.0


def _load_audio_16k_mono(audio_path: str | Path) -> Tuple[np.ndarray, float]:
    """Decode any audio file into a 16kHz mono float32 numpy array using PyAV."""
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
    chunks: list[np.ndarray] = []

    with av.open(str(audio_path)) as container:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                chunks.append(arr.reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))

    if not chunks:
        return np.zeros(0, dtype=np.float32), 0.0

    audio = np.concatenate(chunks).astype(np.float32)
    duration = float(len(audio)) / 16000.0
    return audio, duration


def transcribe_with_word_timestamps(
    audio_path: str | Path,
    model_size: str = "base.en",
) -> Tuple[float, str, list[WordTimestamp]]:
    """Transcribe audio and return (duration_sec, full_text, word_timestamps)."""
    from faster_whisper import WhisperModel

    audio_np, decoded_dur = _load_audio_16k_mono(audio_path)
    duration = get_audio_duration(audio_path) or decoded_dur

    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, info = model.transcribe(
        audio_np,
        word_timestamps=True,
        vad_filter=True,
    )

    if duration <= 0.0 and getattr(info, "duration", None):
        duration = float(info.duration)

    words: list[WordTimestamp] = []
    text_parts: list[str] = []

    for seg in segments:
        text_parts.append(seg.text.strip())
        if seg.words:
            for w in seg.words:
                token = w.word.strip()
                if token:
                    words.append(
                        WordTimestamp(
                            word=token,
                            start=round(float(w.start), 3),
                            end=round(float(w.end), 3),
                        )
                    )

    full_text = " ".join(p for p in text_parts if p)
    return round(duration, 3), full_text, words


def find_phrase_window(
    words: list[WordTimestamp],
    keywords: list[str],
    min_t: float = 0.0,
    fallback_start: float = 0.0,
    fallback_end: float = 2.0,
) -> Tuple[float, float]:
    """Find the [start, end] time window where a sequence/set of keywords is spoken."""
    if not words:
        return fallback_start, fallback_end

    norm_words = [(w.word.lower().strip(".,?!:;()"), w.start, w.end) for w in words if w.start >= min_t]
    if not norm_words:
        return fallback_start, fallback_end

    kw_lower = [k.lower() for k in keywords]
    for i in range(len(norm_words)):
        window_text = " ".join(tok for tok, _, _ in norm_words[i : i + len(kw_lower) + 3])
        if all(k in window_text for k in kw_lower):
            start_t = norm_words[i][1]
            end_idx = min(len(norm_words) - 1, i + len(kw_lower))
            end_t = max(start_t + 0.6, norm_words[end_idx][2])
            return round(start_t, 3), round(end_t, 3)

    # Single-keyword fallback
    for k in kw_lower:
        for tok, s, e in norm_words:
            if k in tok:
                return round(s, 3), round(max(s + 1.0, e + 0.5), 3)

    return fallback_start, fallback_end
