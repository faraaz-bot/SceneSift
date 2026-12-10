"""Real decoding/export and regressions for the audit's timing and media failures."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from scenesift.config import Config, CLASSICAL_FEATURES
from scenesift.datatypes import Clip, Segment
from scenesift.evaluation import Annotation, reference_scores, run_evaluation, temporal_prf, parse_budget, rank_correlation
from scenesift.export import render
from scenesift.ffmpeg import ffmpeg_exe
from scenesift.frames import iter_frames
from scenesift.media import inspect_video
from scenesift.pipeline import Scored, analyze, importance_curve, summarize, _cache_file
from synthetic import make_video, EVENTS

class AnnotationTimeGridTests(unittest.TestCase):
    def test_short_final_bin_samples_the_available_video(self):
        scored = Scored([Segment(0, 2, "shot"), Segment(2, 2.5, "shot")], {},
                        np.array([0.2, 0.9]), {}, {})
        np.testing.assert_allclose(importance_curve(scored, 2.5, 2, count=3), [0.2, 0.9, 0.2])

    def test_summe_final_bin_measures_fraction_of_available_video(self):
        annotation = Annotation("video", "summe", {"rater": [(2, 2.25)]})
        step, scores = reference_scores(annotation, 2.5)
        self.assertEqual(step, 1)
        np.testing.assert_allclose(scores["rater"], [0, 0, 0.5])

class ClassicalPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(); cls.root=Path(cls.temp.name)
        cls.video=str(make_video(cls.root))
        cls.cfg=Config(cache_dir=str(cls.root/"cache"))
        cls.analysis=analyze(cls.video, cls.cfg)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_classical_selection_uses_only_classical_evidence(self):
        summary=summarize(self.video, target_seconds=9, cfg=self.cfg, analysis=self.analysis)
        self.assertLessEqual(summary.total_seconds,9)
        self.assertGreater(temporal_prf(summary.intervals(),EVENTS)[2],.6)
        self.assertEqual(set(summary.weights),set(CLASSICAL_FEATURES)-{"camera"})
        self.assertEqual(summary.evidence_missing,["camera"])
        self.assertNotIn("torch",sys.modules)
        self.assertNotIn("open_clip",sys.modules)
        self.assertNotIn("faster_whisper",sys.modules)

    def test_render_and_metadata(self):
        summary=summarize(self.video,target_seconds=8,cfg=self.cfg,analysis=self.analysis,out_dir=self.root/"out")
        info=inspect_video(summary.output_path)
        self.assertAlmostEqual(info["duration_seconds"],summary.total_seconds,delta=.3)
        self.assertTrue(info["has_audio"])
        self.assertEqual(json.loads(Path(summary.json_path).read_text())["clips"],summary.clips)

    def test_cache_and_corruption_recovery(self):
        cached=analyze(self.video,self.cfg)
        self.assertTrue(cached.timings["cache_hit"])
        np.testing.assert_allclose(cached.cues["edges"],self.analysis.cues["edges"])
        _cache_file(self.video,self.cfg).write_bytes(b"broken")
        recovered=analyze(self.video,self.cfg)
        self.assertFalse(recovered.timings["cache_hit"])
        np.testing.assert_allclose(recovered.colour_embeddings,self.analysis.colour_embeddings)

    def test_evaluator_keeps_budgets_and_writes_provenance(self):
        annotation=self.root/"ann.json"
        annotation.write_text(json.dumps({"video_id":"synthetic","category":"test","annotators":{"a":EVENTS}}))
        manifest=self.root/"manifest.csv"
        with manifest.open("w",newline="") as f:
            writer=csv.writer(f);writer.writerow(["source_id","category","path","annotation","split"])
            writer.writerow(["synthetic","test",self.video,str(annotation),"test"])
        output=self.root/"evaluation"
        results=run_evaluation(manifest,output,cfg=self.cfg,budgets=(6,8,"25%"),log=lambda _:None)
        self.assertEqual({r["budget"] for r in results},{"6s","8s","25%"})
        self.assertTrue(all(r["method"]=="classical" for r in results))
        metadata=json.loads((output/"run.json").read_text())
        self.assertFalse(metadata["config"]["use_cache"])
        self.assertEqual(len(metadata["sources"][0]["video_sha256"]),64)
        self.assertIn("opencv-python",metadata["dependencies"])
        report=(output/"summary.md").read_text()
        self.assertIn("| all | 6s |",report);self.assertIn("| all | 8s |",report)

    def test_nonfinite_budget_and_mismatched_curves_are_rejected(self):
        for value in (float("nan"),float("inf"),0,-1):
            with self.assertRaises(ValueError):parse_budget(value,20)
            with self.assertRaises(ValueError):summarize(self.video,target_seconds=value)
        with self.assertRaises(ValueError):rank_correlation(np.arange(4),{"a":np.arange(5)})

class TimestampTests(unittest.TestCase):
    def test_variable_frame_rate_uses_decoded_timestamps(self):
        with tempfile.TemporaryDirectory() as td:
            video=Path(td)/"vfr.mp4"
            subprocess.run([ffmpeg_exe(),"-y","-v","error","-f","lavfi","-i",
                "testsrc2=size=160x120:rate=10:duration=3","-f","lavfi","-i",
                "testsrc2=size=160x120:rate=30:duration=1","-filter_complex",
                "[0:v][1:v]concat=n=2:v=1:a=0[v]","-map","[v]","-fps_mode","vfr",
                "-c:v","libx264",str(video)],check=True,capture_output=True)
            actual=list(iter_frames(str(video),30))
            self.assertAlmostEqual(actual[30][0],3.0,delta=.02)
            cap=cv2.VideoCapture(str(video));average=cap.get(cv2.CAP_PROP_FPS);cap.release()
            self.assertGreater(abs(30/average-actual[30][0]),.5)

    def test_delayed_audio_keeps_its_offset_in_export(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);video=root/"delayed.mp4";out=root/"reel.mp4"
            subprocess.run([ffmpeg_exe(),"-y","-v","error","-f","lavfi","-i",
                "testsrc2=size=160x120:rate=12:duration=6","-itsoffset","2","-f","lavfi","-i",
                "sine=frequency=880:sample_rate=16000:duration=4","-map","0:v","-map","1:a",
                "-c:v","libx264","-c:a","aac",str(video)],check=True,capture_output=True)
            render(str(video),[Clip(0,5,1)],out,has_audio=True)
            decoded=subprocess.run([ffmpeg_exe(),"-v","error","-i",str(out),"-vn","-ac","1","-ar","16000",
                "-f","f32le","-"],check=True,capture_output=True)
            samples=np.frombuffer(decoded.stdout,dtype=np.float32)
            self.assertLess(float(np.sqrt((samples[:16000]**2).mean())),.001)
            self.assertGreater(float(np.sqrt((samples[3*16000:4*16000]**2).mean())),.02)
