"""Unit tests for the UI's independent video-inspection helper."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from scenesift.media import format_duration, inspect_video

class MediaTests(unittest.TestCase):
    def test_duration(self):
        self.assertEqual(format_duration(60), "1:00")
        self.assertEqual(format_duration(3661), "1:01:01")

    def test_missing_video(self):
        with self.assertRaises(FileNotFoundError):
            inspect_video("/unlikely/to/exist.mp4")

    def test_inspect_video_metadata(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "test.mp4"
            path.write_bytes(b"placeholder")
            payload = {"format":{"duration":"610.5"},"streams":[
                {"codec_type":"video","width":1920,"height":1080,"avg_frame_rate":"30000/1001"},
                {"codec_type":"audio"}]}
            mocked = SimpleNamespace(returncode=0, stdout=json.dumps(payload))
            with patch("scenesift.media.subprocess.run", return_value=mocked) as run:
                found = inspect_video(str(path))
            self.assertAlmostEqual(found["duration_seconds"], 610.5)
            self.assertTrue(found["has_audio"])
            self.assertAlmostEqual(found["fps"], 29.97, places=2)
            self.assertEqual(run.call_args.kwargs["timeout"], 30)

    def test_falls_back_when_ffprobe_is_not_installed(self):
        from synthetic import make_video
        with tempfile.TemporaryDirectory() as root:
            video = make_video(Path(root))
            real_run = __import__("subprocess").run

            def no_ffprobe(command, *args, **kwargs):
                if command[0] == "ffprobe":
                    raise FileNotFoundError("ffprobe")
                return real_run(command, *args, **kwargs)

            with patch("scenesift.media.subprocess.run", side_effect=no_ffprobe):
                found = inspect_video(str(video))
            self.assertAlmostEqual(found["duration_seconds"], 24.0, delta=0.2)
            self.assertEqual((found["width"], found["height"]), (160, 120))
            self.assertTrue(found["has_audio"])

class MetadataRegressionTests(unittest.TestCase):
    def test_truthy_invalid_fields_fall_back_and_cover_art_is_ignored(self):
        payload={"format":{"duration":"N/A"},"streams":[
            {"codec_type":"video","width":600,"height":600,"disposition":{"attached_pic":1}},
            {"codec_type":"video","width":640,"height":480,"duration":"60",
             "avg_frame_rate":"0/0","r_frame_rate":"30/1"}]}
        with tempfile.NamedTemporaryFile() as f:
            with patch("scenesift.media.subprocess.run",return_value=SimpleNamespace(returncode=0,stdout=json.dumps(payload))):
                info=inspect_video(f.name)
        self.assertEqual(info["fps"],30)
        self.assertEqual(info["duration_seconds"],60)
        self.assertEqual(info["width"],640)

    def test_malformed_shapes_and_zero_dimensions_are_user_errors(self):
        values=[None,[],{"streams":[None]},
                {"format":{"duration":"1"},"streams":[{"codec_type":"video","width":0,"height":0}]}]
        with tempfile.NamedTemporaryFile() as f:
            for value in values:
                with self.subTest(value=value),patch("scenesift.media.subprocess.run",return_value=SimpleNamespace(returncode=0,stdout=json.dumps(value))):
                    with self.assertRaises(ValueError):inspect_video(f.name)

if __name__ == "__main__":
    unittest.main()
