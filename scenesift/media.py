"""Validated video metadata with a bundled-FFmpeg fallback when ffprobe is absent."""
from __future__ import annotations
import json
import math
import os
import re
import subprocess
from fractions import Fraction


def format_duration(seconds: float | int) -> str:
    if not math.isfinite(float(seconds)):
        raise ValueError("Duration must be finite.")
    total = max(0, int(round(float(seconds))))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:d}:{secs:02d}"


def _number(*values, positive=False):
    for value in values:
        try:
            number = float(Fraction(str(value)))
        except (ValueError, TypeError, ZeroDivisionError, OverflowError):
            continue
        if math.isfinite(number) and (not positive or number > 0):
            return number
    return None


def inspect_video(path: str) -> dict:
    if not path or not os.path.isfile(path):
        raise FileNotFoundError("The uploaded file is no longer available.")
    try:
        completed = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                                   capture_output=True, text=True, timeout=30, check=False)
    except FileNotFoundError:
        return _inspect_without_ffprobe(path)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Video metadata inspection timed out.") from exc
    if completed.returncode:
        raise ValueError("FFmpeg could not read the video.")
    try:
        payload = json.loads(completed.stdout)
        streams = payload.get("streams", [])
        if not isinstance(streams, list) or not all(isinstance(s, dict) for s in streams):
            raise ValueError("Malformed video metadata.")
        videos = [s for s in streams if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic", 0)]
        if not videos:
            raise ValueError("No video stream was found.")
        visual = max(videos, key=lambda s: s.get("disposition", {}).get("default", 0))
        fmt = payload.get("format") or {}
        # Prefer the actual video stream; container duration can include a longer audio tail.
        seconds = _number(visual.get("duration"), fmt.get("duration"), positive=True)
        width, height = int(visual.get("width") or 0), int(visual.get("height") or 0)
        if seconds is None or width <= 0 or height <= 0:
            raise ValueError("The video has no readable duration or dimensions.")
        fps = _number(visual.get("avg_frame_rate"), visual.get("r_frame_rate"), positive=True) or 0.0
        return {"duration_seconds": seconds, "width": width, "height": height, "fps": fps,
                "has_audio": any(s.get("codec_type") == "audio" for s in streams),
                "video_start_seconds": _number(visual.get("start_time"), fmt.get("start_time")) or 0.0}
    except (AttributeError, TypeError, KeyError, ZeroDivisionError, OverflowError, json.JSONDecodeError) as exc:
        raise ValueError("Malformed video metadata.") from exc


def _inspect_without_ffprobe(path: str) -> dict:
    import cv2
    from .ffmpeg import ffmpeg_exe
    capture = cv2.VideoCapture(path)
    try:
        if not capture.isOpened():
            raise ValueError("The video could not be opened.")
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = _number(capture.get(cv2.CAP_PROP_FPS), positive=True) or 0.0
    finally:
        capture.release()
    # Read stream metadata from FFmpeg's input banner; do not estimate VFR duration as count/FPS.
    try:
        banner = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)],
                                capture_output=True, text=True, timeout=30, check=False).stderr
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Video metadata inspection timed out.") from exc
    duration = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", banner)
    timing = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-copyts", "-i", str(path), "-map", "0:V:0",
         "-an", "-vf", "showinfo", "-frames:v", "1", "-f", "null", "-"],
        capture_output=True, text=True, timeout=30, check=False)
    start = re.search(r"pts_time:([-\d.]+)", timing.stderr)
    if not duration or width <= 0 or height <= 0:
        raise ValueError("The source video has no readable duration or dimensions.")
    h,m,s = map(float, duration.groups())
    seconds = decoded_video_duration(path)
    if seconds <= 0:
        raise ValueError("The source video has no readable duration.")
    return {"duration_seconds": seconds, "width": width, "height": height, "fps": fps,
            "has_audio": any("Stream #" in line and "Audio:" in line for line in banner.splitlines()),
            "video_start_seconds": float(start.group(1)) if start else 0.0}


def decoded_video_duration(path: str) -> float:
    """Validate the complete video stream and measure its source-relative decoded duration."""
    from .ffmpeg import ffmpeg_exe
    try:
        result = subprocess.run(
            [ffmpeg_exe(), '-v', 'error', '-xerror', '-i', str(path), '-map', '0:V:0',
             '-an', '-vf', 'setpts=PTS-STARTPTS', '-progress', 'pipe:1', '-f', 'null', '-'],
            capture_output=True, text=True, timeout=600, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError('Video validation timed out.') from exc
    values = re.findall(r'^out_time_us=(\d+)$', result.stdout, re.MULTILINE)
    if result.returncode or not values or int(values[-1]) <= 0:
        raise ValueError('The video is incomplete or cannot be decoded. Provide an intact source file.')
    return int(values[-1]) / 1_000_000


def preferred_audio_stream(path: str) -> int:
    """Choose the default audio stream, falling back to the first audio stream."""
    from .ffmpeg import ffmpeg_exe
    result = subprocess.run([ffmpeg_exe(), '-hide_banner', '-i', str(path)],
                            capture_output=True, text=True, timeout=30, check=False)
    streams = [(int(match.group(1)), '(default)' in line)
               for line in result.stderr.splitlines()
               if (match := re.search(r'Stream #0:(\d+).*Audio:', line))]
    if not streams:
        raise ValueError('No readable audio stream was found.')
    return next((index for index, default in streams if default), streams[0][0])
