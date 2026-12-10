"""Render selected clips into one MP4 with FFmpeg, re-encoding for frame-accurate cuts."""
from __future__ import annotations

import subprocess
from pathlib import Path

from .ffmpeg import ffmpeg_exe
from .datatypes import Clip


def render(video_path: str, clips: list[Clip], out_path: str | Path, *, has_audio: bool,
           crf: int = 20, preset: str = "veryfast", video_start_seconds: float = 0.0) -> Path:
    if not clips:
        raise ValueError("No clips to render.")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    chains, inputs = [], []
    for index, clip in enumerate(clips):
        chains.append(f"[0:V:0]setpts=PTS-STARTPTS,trim=start={clip.start:.3f}:end={clip.end:.3f},setpts=PTS-STARTPTS[v{index}]")
        inputs.append(f"[v{index}]")
        if has_audio:
            chains.append(f"[0:a]asetpts=PTS-{video_start_seconds}/TB,aresample=async=1:first_pts=0,apad,atrim=start={clip.start:.3f}:end={clip.end:.3f},asetpts=PTS-STARTPTS[a{index}]")
            inputs.append(f"[a{index}]")
    outputs = "[vcat][a]" if has_audio else "[vcat]"
    chains.append(f"{''.join(inputs)}concat=n={len(clips)}:v=1:a={1 if has_audio else 0}{outputs}")
    chains.append("[vcat]scale=trunc(iw/2)*2:trunc(ih/2)*2[v]")  # yuv420p needs even dimensions

    command = [ffmpeg_exe(), "-y", "-v", "error", "-copyts", "-i", video_path, "-filter_complex", ";".join(chains),
               "-map", "[v]"]
    if has_audio:
        command += ["-map", "[a]", "-c:a", "aac"]
    command += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(out_path)]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, check=False, timeout=600)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Rendering timed out after 10 minutes.") from exc
    if completed.returncode != 0:
        raise RuntimeError(f"FFmpeg failed to render the highlight reel: {completed.stderr.strip()[-600:]}")
    return out_path
