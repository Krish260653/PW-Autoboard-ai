"""Resolution-independent Pedagogical Scene Graph schema."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator


EventKind = Literal[
    "underline",
    "highlight_box",
    "write_math",
    "write_text",
    "arrow",
    "box_answer",
    "tick_option",
    "coord_diagram",
]


class PenStyle(BaseModel):
    """Visual styling for a pen or highlighter stroke."""

    color: str = Field(default="#1e242b", description="Hex color of the stroke")
    width: float = Field(default=0.0040, gt=0, description="Stroke width relative to canvas height")
    jitter: float = Field(default=0.0010, ge=0, description="Natural hand micro-jitter amplitude")
    slant: float = Field(default=0.07, description="Handwriting slant factor")
    alpha: float = Field(default=0.95, ge=0.0, le=1.0)
    show_cursor: bool = Field(default=True, description="Show subtle pen tip indicator while drawing")


class ZoneBox(BaseModel):
    """Normalized [0, 1] bounding box for slide regions."""

    name: str
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    w: float = Field(gt=0.0, le=1.0)
    h: float = Field(gt=0.0, le=1.0)


class WordTimestamp(BaseModel):
    """Single word with ASR start/end timestamps in seconds."""

    word: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)


class AnnotationEvent(BaseModel):
    """A single timed annotation primitive on the board."""

    id: str
    t_start: float = Field(ge=0.0)
    t_end: float = Field(gt=0.0)
    kind: EventKind
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    x2: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    y2: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    scale: float = Field(default=0.036, gt=0.0, le=0.25)
    content: str = Field(default="")
    style: PenStyle = Field(default_factory=PenStyle)
    spoken_cue: str = Field(default="")

    @model_validator(mode="after")
    def validate_times(self) -> "AnnotationEvent":
        if self.t_end <= self.t_start:
            raise ValueError(f"Event {self.id}: t_end ({self.t_end}) must be > t_start ({self.t_start})")
        return self


class SceneTimeline(BaseModel):
    """Complete resolution-independent annotation timeline."""

    version: str = "1.0"
    width: int = 1280
    height: int = 720
    duration: float = Field(gt=0.0)
    transcript: str = ""
    words: list[WordTimestamp] = Field(default_factory=list)
    zones: list[ZoneBox] = Field(default_factory=list)
    events: list[AnnotationEvent] = Field(default_factory=list)
