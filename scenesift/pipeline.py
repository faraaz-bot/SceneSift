"""One classical-CV pipeline: measure pixels, rank candidates, select and render clips."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import zipfile
from dataclasses import dataclass, field

import numpy as np

from .config import CLASSICAL_FEATURES, Config
from .datatypes import Clip, Segment
from .features.classical import (FrameAligner, HistogramEncoder, edge_density, histogram_difference,
                                 mask_cuts, to_analysis_gray)
from .frames import iter_frames
from .media import decoded_video_duration, format_duration, inspect_video
from .scoring import combine, fuse, robust_unit
from .segmentation import build_candidates, cuts_from_differences, drop_blank
from .selection import select
from .export import render as render_video

CACHE_VERSION = 7
EVIDENCE_LABELS = {"residual": "scene motion", "moving": "moving area", "camera": "camera motion",
                   "edges": "edge detail", "colour": "colour distinctiveness"}

@dataclass
class Analysis:
    path: str
    info: dict
    cuts: list[float]
    motion_times: np.ndarray
    detail: np.ndarray
    cues: dict[str, np.ndarray]
    visual_times: np.ndarray
    colour_embeddings: np.ndarray
    timings: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def duration(self):
        return float(self.info["duration_seconds"])

@dataclass
class Scored:
    segments: list[Segment]
    features: dict[str, np.ndarray | None]
    score: np.ndarray
    contributions: dict[str, np.ndarray]
    weights: dict[str, float]

@dataclass
class Summary:
    video: str
    target_seconds: float
    clips: list[dict]
    total_seconds: float
    source_seconds: float
    weights: dict[str, float]
    evidence_missing: list[str]
    timings: dict[str, float]
    notes: list[str]
    method: str = "classical"
    output_path: str | None = None
    json_path: str | None = None

    def to_dict(self):
        return dict(self.__dict__)

    def intervals(self):
        return [(c["start"], c["end"]) for c in self.clips]

    def describe(self):
        if self.target_seconds >= self.source_seconds:
            return f"Returned the full video ({format_duration(self.source_seconds)}). The requested duration covers the source."
        return (f"Selected {len(self.clips)} clip(s), {format_duration(self.total_seconds)} "
                f"from {format_duration(self.source_seconds)}, using classical CV cues.")


def _cache_file(path, cfg):
    stat = Path(path).stat()
    identity = [str(Path(path).resolve()), stat.st_size, stat.st_mtime_ns, CACHE_VERSION,
                cfg.motion_fps, cfg.visual_fps, cfg.analysis_width]
    return Path(cfg.cache_dir).expanduser() / (hashlib.sha256(json.dumps(identity).encode()).hexdigest() + ".npz")


def _save(analysis, file):
    file.parent.mkdir(parents=True, exist_ok=True)
    meta = {"info": analysis.info, "cuts": analysis.cuts, "warnings": analysis.warnings}
    # Atomic replacement prevents concurrent readers seeing a half-written cache.
    with tempfile.NamedTemporaryFile(dir=file.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary, meta=json.dumps(meta), motion_times=analysis.motion_times,
                            detail=analysis.detail, visual_times=analysis.visual_times,
                            colour_embeddings=analysis.colour_embeddings,
                            **{f"cue_{k}": v for k, v in analysis.cues.items()})
        os.replace(temporary, file)
    finally:
        temporary.unlink(missing_ok=True)


def _load(path, file):
    with np.load(file, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        return Analysis(path, meta["info"], meta["cuts"], data["motion_times"], data["detail"],
                        {k[4:]: data[k] for k in data.files if k.startswith("cue_")},
                        data["visual_times"], data["colour_embeddings"], warnings=meta["warnings"])


def analyze(video_path, cfg=None, progress=None):
    cfg = cfg or Config()
    cfg.__post_init__()
    started = time.perf_counter()
    video_path = str(video_path)
    cache = _cache_file(video_path, cfg)
    if cfg.use_cache and cache.is_file():
        try:
            result = _load(video_path, cache)
            result.timings = {"analysis": time.perf_counter()-started, "cache_hit": True}
            return result
        except (ValueError, KeyError, OSError, EOFError, zipfile.BadZipFile):
            pass  # Recompute a corrupt or obsolete cache rather than failing the request.
    info = inspect_video(video_path)
    info["duration_seconds"] = decoded_video_duration(video_path)
    times, differences, detail, colour_times, colours = [], [], [], [], []
    cues = {k: [] for k in ("residual", "moving", "camera", "edges")}
    aligner, descriptor = FrameAligner(), HistogramEncoder()
    previous, next_colour = None, 0.0
    for moment, frame in iter_frames(video_path, cfg.motion_fps):
        gray = to_analysis_gray(frame, cfg.analysis_width)
        times.append(moment)
        detail.append(float(gray.std()))
        differences.append(np.nan if previous is None else histogram_difference(previous, gray))
        movement = aligner.measure(gray)
        for name in ("residual", "moving", "camera"):
            cues[name].append(getattr(movement, name))
        cues["edges"].append(edge_density(gray))
        previous = gray
        if moment + 1e-9 >= next_colour:
            colour_times.append(moment)
            # The histogram descriptor accepts RGB, while OpenCV decodes BGR.
            colours.append(descriptor.encode_images([frame[:, :, ::-1].copy()])[0])
            next_colour = (np.floor((moment + 1e-9)*cfg.visual_fps)+1)/cfg.visual_fps
        if progress:
            progress(min(0.9, 0.9*moment/info["duration_seconds"]), "Measuring classical CV cues")
    if not times:
        raise ValueError("No video frames could be decoded.")
    times = np.asarray(times)
    cuts = cuts_from_differences(times, np.asarray(differences))
    measured = {name: np.asarray(values, dtype=float) if name == "edges"
                else mask_cuts(times, np.asarray(values, dtype=float), cuts)
                for name, values in cues.items()}
    result = Analysis(video_path, info, cuts, times, np.asarray(detail), measured,
                      np.asarray(colour_times), np.vstack(colours), warnings=[])
    if cfg.use_cache:
        _save(result, cache)
    result.timings = {"analysis": time.perf_counter()-started, "cache_hit": False}
    return result


def _unit(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def _within(times, start, end):
    return np.flatnonzero((times >= start) & (times < end))


def score(analysis, cfg=None):
    cfg = cfg or Config()
    segments = drop_blank(build_candidates(analysis.duration, analysis.cuts, cfg),
                          analysis.motion_times, analysis.detail, cfg.blank_frame_std, cfg.max_blank_fraction)
    count = len(segments)
    raw = {name: np.full(count, np.nan) for name in analysis.cues}
    distinct, novelty = np.full(count, np.nan), np.full(count, np.nan)
    colours, times = analysis.colour_embeddings, analysis.visual_times
    video_mean = _unit(colours.mean(axis=0))
    for index, segment in enumerate(segments):
        inside = _within(times, segment.start, segment.end)
        if not inside.size:
            inside = np.array([int(np.argmin(abs(times-(segment.start+segment.end)/2)))])
        vector = _unit(colours[inside].mean(axis=0))
        distinct[index] = 1-float(vector @ video_mean)
        before = _within(times, segment.start-cfg.context_window_seconds, segment.start)
        if before.size:
            novelty[index] = 1-float(vector @ _unit(colours[before].mean(axis=0)))
        dense = _within(analysis.motion_times, segment.start, segment.end)
        for name, values in analysis.cues.items():
            if np.isfinite(values[dense]).any():
                raw[name][index] = float(np.nanmean(values[dense]))
    features = {name: robust_unit(values) if np.isfinite(values).any() else None
                for name, values in raw.items()}
    features["colour"] = combine([robust_unit(distinct), robust_unit(novelty)])
    fused, contributions, weights = fuse(features)
    return Scored(segments, features, fused, contributions, weights)


def importance_curve(scored, duration, step, count=None):
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Importance step must be positive and finite.")
    count = int(np.ceil(duration/step-1e-9)) if count is None else count
    starts = np.arange(count)*step
    ends = np.minimum(starts+step, duration)
    centres = (starts+ends)/2
    total, hits = np.zeros(count), np.zeros(count)
    for segment, value in zip(scored.segments, scored.score):
        inside = (starts < ends) & (centres >= segment.start) & (centres < segment.end)
        total[inside] += value
        hits[inside] += 1
    floor = float(np.min(scored.score))
    return np.where(hits > 0, total/np.maximum(hits, 1), floor)


def summarize(video_path, *, target_seconds=60.0, cfg=None, out_dir=None, render=True,
              analysis=None, scored=None, progress=None):
    cfg = cfg or Config()
    if not np.isfinite(target_seconds) or target_seconds <= 0:
        raise ValueError("Summary duration must be positive and finite.")
    analysis = analysis if analysis is not None else analyze(video_path, cfg, progress)
    started = time.perf_counter()
    scored = scored if scored is not None else score(analysis, cfg)
    clips = select(scored.segments, scored.score, float(target_seconds), analysis.duration,
                   max_overlap=cfg.max_overlap, context_before=cfg.context_before,
                   context_after=cfg.context_after, min_clip_seconds=cfg.min_segment_seconds)
    records = []
    for clip in clips:
        lead = max(clip.members, key=lambda i: scored.score[i])
        evidence = {k: round(float(v[lead]), 4) for k,v in scored.contributions.items()}
        strong = [EVIDENCE_LABELS[k] for k in evidence if np.nan_to_num(scored.features[k][lead], nan=.5) >= .6]
        if target_seconds >= analysis.duration:
            evidence, strong = {}, []
        records.append({"start": clip.start, "end": clip.end, "score": round(clip.score,4),
                        "evidence": evidence,
                        "rationale": ("Full source video; requested duration covers the source" if target_seconds >= analysis.duration else
                                      "Above this video's norm for "+", ".join(strong) if strong else "Highest combined classical score available")})
    summary = Summary(str(video_path), float(target_seconds), records,
                      sum(c.length for c in clips), analysis.duration,
                      {k: round(v,4) for k,v in scored.weights.items()},
                      [k for k in CLASSICAL_FEATURES if k not in scored.weights],
                      {**analysis.timings, "score_select": time.perf_counter()-started}, list(analysis.warnings))
    if out_dir is not None:
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        if render:
            started = time.perf_counter()
            summary.output_path = str(render_video(str(video_path), clips, out_dir/"highlights.mp4",
                                      has_audio=analysis.info["has_audio"],
                                      video_start_seconds=analysis.info.get("video_start_seconds",0.0),
                                      crf=cfg.crf, preset=cfg.preset))
            summary.timings["render"] = time.perf_counter()-started
        summary.json_path = str(out_dir/"highlights.json")
        Path(summary.json_path).write_text(json.dumps({**summary.to_dict(), "config": cfg.to_dict()},indent=2), encoding="utf-8")
    return summary
