import unittest
import json
import numpy as np
from vision.mock import MockVision
from agent.tools import VisionTools

class TestContract(unittest.TestCase):
    def setUp(self):
        self.v=MockVision(); self.im=np.zeros((80,100,3),np.uint8)
    def test_segment(self):
        r=self.v.segment(self.im,[10,20,40,50]); self.assertTrue(r.success)
        self.assertEqual(r.mask.shape,(80,100)); self.assertEqual(r.mask.dtype,np.uint8)
        self.assertEqual(r.area_pixels,900); self.assertAlmostEqual(r.area_ratio,900/8000)
    def test_invalid(self):
        for box in ([0,0,101,80],[0,0,0,5],[1.2,0,2,3]):
            self.assertEqual(self.v.segment(self.im,box).error_code,'INVALID_BBOX')
        self.assertEqual(self.v.segment(self.im,None).error_code,'MISSING_BBOX')
        self.assertEqual(self.v.segment(self.im[:,:,0],[0,0,1,1]).error_code,'INVALID_IMAGE')
    def test_full_image(self):
        self.assertEqual(self.v.segment(self.im,[0,0,100,80]).area_pixels,8000)
    def test_empty(self):
        self.assertFalse(self.v.inspect(self.im,np.zeros((80,100),np.uint8))['valid'])
    def test_adapter(self):
        t=VisionTools(self.v); t.images['i']=self.im
        r=t.segment('i',[0,0,5,5]); json.dumps(r)
        self.assertTrue(t.inspect(r['mask_id'])['valid'])
        self.assertFalse(t.segment('absent',[])['success'])
    def test_metrics(self):
        a=np.array([[1,0],[1,0]],np.uint8); b=np.array([[1,1],[0,0]],np.uint8)
        self.assertEqual(self.v.evaluate(a,b)['dice'],.5)
        self.assertAlmostEqual(self.v.evaluate(a,b)['iou'],1/3)

if __name__=='__main__': unittest.main()
