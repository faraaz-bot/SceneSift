"""Regression cases for misleading durations, corrupt inputs and session output cleanup."""
import subprocess
import tempfile
import unittest
from pathlib import Path

from scenesift.config import Config
from scenesift.ffmpeg import ffmpeg_exe
from scenesift.media import decoded_video_duration
from scenesift.pipeline import summarize


class ExportStressTests(unittest.TestCase):
    def test_audio_tail_does_not_extend_video_and_whole_source_is_explicit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video = root / 'tail.mp4'
            subprocess.run([ffmpeg_exe(), '-y', '-v', 'error', '-f', 'lavfi', '-i',
                            'testsrc2=s=160x120:r=12:d=2', '-f', 'lavfi', '-i',
                            'sine=frequency=400:duration=8', '-c:v', 'libx264', '-c:a', 'aac',
                            str(video)], check=True)
            result = summarize(video, target_seconds=6, cfg=Config(use_cache=False), out_dir=root/'out')
            self.assertAlmostEqual(result.source_seconds, 2, delta=.04)
            self.assertAlmostEqual(decoded_video_duration(result.output_path), 2, delta=.04)
            self.assertIn('full video', result.describe())
            self.assertEqual(result.clips[0]['evidence'], {})

    def test_truncated_input_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            video = Path(temporary)/'truncated.mp4'
            subprocess.run([ffmpeg_exe(), '-y', '-v', 'error', '-f', 'lavfi', '-i',
                            'testsrc2=s=160x120:r=12:d=6', '-c:v', 'libx264',
                            '-movflags', '+faststart', str(video)], check=True)
            data = video.read_bytes()
            video.write_bytes(data[:int(len(data)*.6)])
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                summarize(video, target_seconds=3, cfg=Config(use_cache=False))

    def test_low_fps_export_respects_duration(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video = root/'slow.mp4'
            subprocess.run([ffmpeg_exe(), '-y', '-v', 'error', '-f', 'lavfi', '-i',
                            'testsrc2=s=160x120:r=2:d=8', '-c:v', 'libx264', str(video)], check=True)
            result = summarize(video, target_seconds=3.2, cfg=Config(use_cache=False), out_dir=root/'out')
            self.assertAlmostEqual(decoded_video_duration(result.output_path), 3.2, delta=.04)

    def test_numeric_fraction_strings_raise_value_error(self):
        with self.assertRaises(ValueError):
            Config(window_overlap='0.5')
