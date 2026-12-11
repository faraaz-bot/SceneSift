"""Validated settings for the single, fixed-weight classical CV method."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field, fields
import math
from pathlib import Path

CLASSICAL_FEATURES = ("residual", "moving", "camera", "edges", "colour")

@dataclass
class Config:
    motion_fps: float = 4.0
    visual_fps: float = 1.0
    analysis_width: int = 160
    window_seconds: list[float] = field(default_factory=lambda: [4.0, 8.0])
    window_overlap: float = 0.5
    min_segment_seconds: float = 2.0
    max_segment_seconds: float = 12.0
    snap_seconds: float = 0.75
    blank_frame_std: float = 6.0
    max_blank_fraction: float = 0.5
    context_window_seconds: float = 60.0
    max_overlap: float = 0.25
    context_before: float = 1.0
    context_after: float = 1.0
    crf: int = 20
    preset: str = "veryfast"
    cache_dir: str = "~/.cache/scenesift"
    use_cache: bool = True

    def __post_init__(self):
        positive = ("motion_fps", "visual_fps", "analysis_width", "min_segment_seconds",
                    "max_segment_seconds", "context_window_seconds")
        nonnegative = ("snap_seconds", "blank_frame_std", "context_before", "context_after")
        for name in positive + nonnegative:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number.")
            if value < 0 or (name in positive and value == 0):
                raise ValueError(f"{name} must be {'positive' if name in positive else 'nonnegative'}.")
        if not isinstance(self.analysis_width, int) or self.analysis_width < 8:
            raise ValueError("analysis_width must be an integer of at least 8 pixels.")
        if self.visual_fps > self.motion_fps:
            raise ValueError("visual_fps cannot exceed motion_fps in the shared decoding pass.")
        if self.min_segment_seconds > self.max_segment_seconds:
            raise ValueError("min_segment_seconds cannot exceed max_segment_seconds.")
        if not isinstance(self.window_seconds, list) or not self.window_seconds:
            raise ValueError("window_seconds must be a nonempty list.")
        for window in self.window_seconds:
            if isinstance(window, bool) or not isinstance(window, (int, float)) or not math.isfinite(window) or window <= 0:
                raise ValueError("Every candidate window must have a finite positive duration.")
            if not self.min_segment_seconds <= window <= self.max_segment_seconds:
                raise ValueError("Candidate windows must lie between the segment length limits.")
        for name in ("window_overlap", "max_overlap", "max_blank_fraction"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a numeric fraction.")
            upper_ok = value < 1 if name == "window_overlap" else value <= 1
            if not math.isfinite(value) or value < 0 or not upper_ok:
                raise ValueError(f"Invalid {name} fraction.")
        if isinstance(self.crf, bool) or not isinstance(self.crf, int) or not 0 <= self.crf <= 51:
            raise ValueError("crf must be an integer in [0, 51].")
        if self.preset not in {"ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"}:
            raise ValueError("Unsupported FFmpeg encoding preset.")
        if not isinstance(self.use_cache, bool) or not isinstance(self.cache_dir, str) or not self.cache_dir.strip():
            raise ValueError("use_cache must be boolean and cache_dir must be a nonempty path.")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("Configuration must be a mapping.")
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        return cls(**data)

    @classmethod
    def from_file(cls, path: str | Path):
        import yaml
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(yaml.safe_load(handle) or {})
