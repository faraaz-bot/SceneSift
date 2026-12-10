"""Evaluation of the classical CV method against independent human references."""
from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

from .config import Config
from .pipeline import analyze, importance_curve, score, summarize

Interval = tuple[float, float]


def merge(intervals: list[Interval]) -> list[Interval]:
    merged: list[list[float]] = []
    for start, end in sorted((float(s), float(e)) for s, e in intervals if e > s):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def total_length(intervals: list[Interval]) -> float:
    return sum(end - start for start, end in merge(intervals))


def overlap_length(a: list[Interval], b: list[Interval]) -> float:
    a, b = merge(a), merge(b)
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        total += max(0.0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def temporal_prf(predicted: list[Interval], reference: list[Interval]) -> tuple[float, float, float]:
    """Precision, recall, and F1 measured in seconds of overlap."""
    overlap = overlap_length(predicted, reference)
    predicted_length, reference_length = total_length(predicted), total_length(reference)
    precision = overlap / predicted_length if predicted_length > 0 else 0.0
    recall = overlap / reference_length if reference_length > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return precision, recall, f1


def event_coverage(predicted: list[Interval], events: list[Interval], min_fraction: float = 0.5) -> float:
    """Fraction of reference events with at least `min_fraction` of their duration in the summary."""
    events = [(s, e) for s, e in events if e > s]
    if not events:
        return 0.0
    covered = sum(1 for event in events
                  if overlap_length(predicted, [event]) >= min_fraction * (event[1] - event[0]) - 1e-9)
    return covered / len(events)


@dataclass
class Annotation:
    video_id: str
    category: str
    annotators: dict[str, list[Interval]]
    prompt: str | None = None
    # Optional per-annotator importance scores on a regular grid (TVSum: one score per 2-second shot).
    importance: dict[str, list[float]] | None = None
    importance_step: float = 1.0


def load_annotation(path: str | Path) -> Annotation:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    annotators = {name: [(float(s), float(e)) for s, e in intervals]
                  for name, intervals in data["annotators"].items()}
    if not annotators:
        raise ValueError(f"{path}: no annotators.")
    for intervals in annotators.values():
        if any(not np.isfinite([s,e]).all() or s < 0 or e <= s for s,e in intervals):
            raise ValueError("Reference intervals must be finite nonnegative [start, end) spans.")
    importance = data.get("importance") or None
    if importance:
        if not np.isfinite(importance["step_seconds"]) or importance["step_seconds"] <= 0:
            raise ValueError("Importance grid spacing must be positive and finite.")
        if set(importance["annotators"]) != set(annotators):
            raise ValueError("Importance curves must match the interval annotators.")
        if any(not np.isfinite(values).all() for values in importance["annotators"].values()):
            raise ValueError("Importance scores must be finite.")
    return Annotation(str(data["video_id"]), str(data.get("category", "unknown")), annotators,
                      data.get("prompt") or None,
                      {name: [float(v) for v in values] for name, values in importance["annotators"].items()}
                      if importance else None,
                      float(importance["step_seconds"]) if importance else 1.0)


def annotator_agreement(annotation: Annotation) -> float | None:
    """Mean pairwise temporal F1 between annotators; None with a single annotator."""
    pairs = list(combinations(annotation.annotators.values(), 2))
    if not pairs:
        return None
    return statistics.fmean(temporal_prf(a, b)[2] for a, b in pairs)


def evaluate_intervals(predicted: list[Interval], annotation: Annotation) -> dict[str, float]:
    """Score one summary against every annotator independently, then average."""
    rows = [(*temporal_prf(predicted, reference), event_coverage(predicted, reference))
            for reference in annotation.annotators.values()]
    precision, recall, f1, coverage = (statistics.fmean(column) for column in zip(*rows))
    return {"precision": precision, "recall": recall, "f1": f1, "f1_best_annotator": max(r[2] for r in rows),
            "event_coverage": coverage}


def reference_scores(annotation: Annotation, duration: float) -> tuple[float, dict[str, np.ndarray]]:
    """Each annotator's importance on a regular grid: (bin length in seconds, scores per annotator).

    Uses the annotation's importance scores when it has them. Otherwise each annotator's intervals
    become the share of every one-second bin that they selected.
    """
    if annotation.importance:
        return annotation.importance_step, {name: np.asarray(values, dtype=float)
                                            for name, values in annotation.importance.items()}
    count = max(1, int(np.ceil(duration)))
    bins = [(float(k), min(float(k + 1), duration)) for k in range(count)]
    scores = {name: np.array([overlap_length(intervals, [(start, end)]) / (end - start)
                              for start, end in bins])
              for name, intervals in annotation.annotators.items()}
    return 1.0, scores


def _correlations(a: np.ndarray, b: np.ndarray) -> tuple[float, float] | None:
    if len(a) != len(b):
        raise ValueError("Predicted and reference curves must use the same time grid.")
    size = len(a)
    if size < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None  # undefined when either side is constant
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Importance scores must be finite.")
    return float(stats.kendalltau(a, b).statistic), float(stats.spearmanr(a, b).statistic)


def rank_correlation(curve: np.ndarray, references: dict[str, np.ndarray]) -> dict[str, float | None]:
    """Kendall's tau and Spearman's rho against each annotator's scores, averaged over annotators."""
    pairs = [c for c in (_correlations(curve, reference) for reference in references.values()) if c]
    if not pairs:
        return {"kendall_tau": None, "spearman_rho": None}
    return {"kendall_tau": statistics.fmean(p[0] for p in pairs),
            "spearman_rho": statistics.fmean(p[1] for p in pairs)}


def annotator_rank_agreement(references: dict[str, np.ndarray]) -> float | None:
    """Mean pairwise Kendall's tau between annotators, as a descriptive reference, not a performance bound."""
    pairs = [c for c in (_correlations(a, b) for a, b in combinations(references.values(), 2)) if c]
    return statistics.fmean(p[0] for p in pairs) if pairs else None


def read_manifest(path: str | Path) -> list[dict]:
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"source_id", "category", "path", "annotation", "split"}
    if rows and not required <= set(rows[0]):
        raise ValueError(f"{path}: manifest needs columns {sorted(required)}.")
    for row in rows:
        for key in ("path", "annotation"):
            if row[key] and not Path(row[key]).is_absolute():
                row[key] = str((path.parent / row[key]).resolve())
    return rows


def parse_budget(value: float | str, duration: float) -> tuple[str, float]:
    """A budget is seconds (`30`) or a share of the source length (`"15%"`). Returns (label, seconds)."""
    if isinstance(value, str) and value.strip().endswith("%"):
        percent = float(value.strip()[:-1])
        if not 0 < percent < 100:
            raise ValueError(f"Budget percentage must be between 0 and 100: {value!r}")
        return f"{percent:g}%", duration * percent / 100.0
    seconds = float(value)
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"Budget must be positive: {value!r}")
    return f"{seconds:g}s", seconds


def run_evaluation(manifest, out_dir, *, cfg=None, budgets=("15%",), split="test", log=print):
    """Evaluate only classical CV, with measured timings and complete run provenance."""
    import hashlib
    import importlib.metadata
    import platform
    import subprocess
    import time
    from dataclasses import replace
    from datetime import datetime, timezone

    cfg = cfg or Config()
    # Measure actual fresh analysis rather than attributing selected stages of a shared model pass.
    cfg = replace(cfg, use_cache=False)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    videos = [r for r in read_manifest(manifest) if r["split"] == split]
    if not videos:
        raise ValueError(f"No videos with split={split!r}.")
    ids = [r["source_id"] for r in videos]
    if len(set(ids)) != len(ids):
        raise ValueError("Manifest source IDs must be unique within the evaluated split.")
    results, sources = [], []
    def digest(path):
        h = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1024*1024), b""):
                h.update(block)
        return h.hexdigest()
    for row in videos:
        annotation = load_annotation(row["annotation"])
        if annotation.video_id != row["source_id"]:
            raise ValueError("Annotation video_id must match the manifest source_id.")
        if annotation.prompt or row.get("prompt", "").strip():
            raise ValueError("The classical method does not support request-conditioned evaluation.")
        log(f"[{row['source_id']}] measuring classical cues")
        analysis = analyze(row["path"], cfg)
        sources.append({"source_id": row["source_id"], "video_sha256": digest(row["path"]),
                        "annotation_sha256": digest(row["annotation"]), "info": analysis.info})
        step, references = reference_scores(annotation, analysis.duration)
        sizes = {len(v) for v in references.values()}
        if len(sizes) != 1:
            raise ValueError("All annotation curves must have the same number of bins.")
        bins = sizes.pop()
        for requested in budgets:
            label, seconds = parse_budget(requested, analysis.duration)
            if seconds >= analysis.duration:
                continue
            started = time.perf_counter()
            scored = score(analysis, cfg)
            summary = summarize(row["path"], target_seconds=seconds, cfg=cfg, analysis=analysis, scored=scored)
            scoring_seconds = time.perf_counter()-started
            results.append({"source_id": row["source_id"], "category": row["category"],
                            "method": "classical", "budget": label, "budget_seconds": seconds,
                            "summary_seconds": summary.total_seconds,
                            **evaluate_intervals(summary.intervals(), annotation),
                            **rank_correlation(importance_curve(scored, analysis.duration, step, bins), references),
                            "annotator_agreement_f1": annotator_agreement(annotation),
                            "annotator_agreement_tau": annotator_rank_agreement(references),
                            "analysis_seconds": analysis.timings["analysis"],
                            "score_select_seconds": scoring_seconds,
                            "seconds_per_source_minute": (analysis.timings["analysis"]+scoring_seconds)/(analysis.duration/60),
                            "evidence_used": "+".join(summary.weights)})
    if not results:
        raise ValueError("No usable budgets: every requested summary covered the entire source.")
    with open(out_dir/"results.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    dependencies = {}
    for package in ("numpy", "scipy", "opencv-python", "pyyaml", "imageio-ffmpeg"):
        try: dependencies[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: dependencies[package] = "unavailable"
    def git(*args):
        root = Path(__file__).resolve().parent.parent
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=root, capture_output=True, text=True, check=False)
        if top.returncode or Path(top.stdout.strip()).resolve() != root:
            return None
        result = subprocess.run(["git", *args], cwd=root,
                                capture_output=True, text=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else None
    metadata = {"created_utc": datetime.now(timezone.utc).isoformat(), "config": cfg.to_dict(),
                "python": platform.python_version(), "platform": platform.platform(),
                "dependencies": dependencies, "revision": git("rev-parse", "HEAD"),
                "working_tree_dirty": bool(git("status", "--porcelain")), "sources": sources,
                "manifest_sha256": digest(manifest), "budgets": list(budgets), "split": split,
                "timing_scope": "Fresh metadata inspection, decoding, classical measurements, scoring and selection; excludes rendering, metrics and input hashing."}
    (out_dir/"run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (out_dir/"summary.md").write_text(summarize_results(results), encoding="utf-8")
    return results


def summarize_results(results):
    """Keep each duration budget separate; do not silently overwrite multi-budget results."""
    metrics = ("f1", "kendall_tau", "spearman_rho", "seconds_per_source_minute")
    lines = ["# Classical CV evaluation", "", "Inter-annotator agreement is a reference, not a ceiling.", "",
             "| Category | Budget | n | "+" | ".join(metrics)+" |",
             "| --- | --- | --- | "+" | ".join("---" for _ in metrics)+" |"]
    groups = defaultdict(list)
    for row in results:
        groups[(row["category"], row["budget"])].append(row)
        groups[("all", row["budget"])].append(row)
    for (category, budget), rows in sorted(groups.items()):
        values = []
        for metric in metrics:
            valid = [row[metric] for row in rows if row[metric] is not None]
            values.append(f"{statistics.fmean(valid):.3f}" if valid else "undefined")
        lines.append(f"| {category} | {budget} | {len(rows)} | "+" | ".join(values)+" |")
    return "\n".join(lines)+"\n"
