"""Decode frames at their presentation timestamps, including variable-frame-rate video."""
from __future__ import annotations
import math
import cv2
import numpy as np


def iter_frames(path: str, fps: float):
    """Yield source-relative (seconds, BGR frame); never derive time from average FPS."""
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Sampling FPS must be finite and positive.")
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        capture.release()
        raise ValueError("OpenCV could not open the video.")
    first = previous = None
    next_time = 0.0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            timestamp = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
            if not math.isfinite(timestamp) or (previous is not None and timestamp <= previous):
                raise ValueError("The decoder did not expose increasing presentation timestamps. Convert the video to H.264 before analysis.")
            if first is None:
                first = timestamp
            previous = timestamp
            moment = timestamp - first
            if moment + 1e-9 >= next_time:
                yield moment, frame
                next_time = (math.floor((moment + 1e-9) * fps) + 1) / fps
    finally:
        capture.release()


def can_decode(path: str) -> bool:
    capture = cv2.VideoCapture(path)
    try:
        return bool(capture.isOpened() and capture.read()[0])
    finally:
        capture.release()
