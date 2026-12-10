import unittest
from dataclasses import fields
from pathlib import Path
import yaml
from scenesift.config import Config

class ConfigTests(unittest.TestCase):
    def test_default_file_matches_every_setting(self):
        path=Path(__file__).resolve().parent.parent/"configs/default.yaml"
        self.assertEqual(Config.from_file(path), Config())
        self.assertEqual(set(yaml.safe_load(path.read_text())), {f.name for f in fields(Config)})

    def test_rejects_values_that_would_hang_or_break_processing(self):
        for values in ({"window_seconds":[0]}, {"window_seconds":[-1]}, {"window_seconds":[]},
                       {"motion_fps":-1}, {"motion_fps":float("nan")}, {"visual_fps":0},
                       {"visual_fps":5}, {"analysis_width":0}, {"analysis_width":16.5},
                       {"context_before":-1}, {"window_overlap":1}, {"max_overlap":float("nan")},
                       {"crf":52}, {"preset":"invalid"}, {"min_segment_seconds":20}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                Config(**values)

    def test_removed_model_and_fitting_config_is_rejected(self):
        for data in ({"visual_backend":"clip"}, {"method_weights":{}}, {"weights":{}}, {"unknown":1}):
            with self.assertRaises(ValueError): Config.from_dict(data)
