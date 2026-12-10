import unittest
import cv2
import numpy as np
from scenesift.features.classical import FrameAligner, edge_density, frame_change

class AlignmentTests(unittest.TestCase):
    @staticmethod
    def scene(shift=0, blob=False):
        rng=np.random.default_rng(1)
        canvas=cv2.GaussianBlur((rng.random((200,320))*255).astype(np.uint8),(0,0),2)
        canvas=cv2.normalize(canvas,None,0,255,cv2.NORM_MINMAX)
        frame=canvas[20:140,40+shift:200+shift].copy()
        if blob:cv2.circle(frame,(80,60),14,255,-1)
        return frame

    def pair(self, frame):
        aligner=FrameAligner();aligner.measure(self.scene())
        return aligner.measure(frame)

    def test_camera_pan_is_measured_and_removed(self):
        pan=self.pair(self.scene(6))
        self.assertAlmostEqual(pan.camera,6,delta=1)
        self.assertLess(pan.residual,.25*frame_change(self.scene(),self.scene(6)))
        self.assertLess(pan.moving,.02)

    def test_independent_object_survives_alignment(self):
        pan=self.pair(self.scene(6));obj=self.pair(self.scene(6,True))
        self.assertGreater(obj.residual,2*pan.residual)
        self.assertGreater(obj.moving,pan.moving+.01)

    def test_featureless_frames_fall_back_with_unknown_camera(self):
        aligner=FrameAligner();aligner.measure(np.zeros((60,80),np.uint8))
        moved=aligner.measure(np.full((60,80),40,np.uint8))
        self.assertAlmostEqual(moved.residual,40)
        self.assertEqual(moved.moving,1)
        self.assertTrue(np.isnan(moved.camera))

    def test_canny_marks_structure_not_flat_regions(self):
        flat=np.full((60,80),90,np.uint8)
        stripes=np.tile(np.array([0,255],np.uint8).repeat(4),(60,10))
        self.assertEqual(edge_density(flat),0)
        self.assertGreater(edge_density(stripes),.15)
