"""Development double only; never use for model performance claims."""
import numpy as np
from interfaces import SegmentationResult

class MockVision:
    def initialize(self, checkpoint='', device='cpu'):
        return True

    def segment(self, image, bbox):
        def fail(code):
            return SegmentationResult(False, None, [], 0, 0., 0., code, 'MOCK: '+code)
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            return fail('INVALID_IMAGE')
        h,w = image.shape[:2]
        if bbox is None or (isinstance(bbox, list) and not bbox):
            return fail('MISSING_BBOX')
        if not isinstance(bbox, list) or len(bbox)!=4 or any(type(v) is not int for v in bbox):
            return fail('INVALID_BBOX')
        x1,y1,x2,y2 = bbox
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            return fail('INVALID_BBOX')
        mask = np.zeros((h,w), dtype=np.uint8)
        mask[y1:y2,x1:x2] = 1
        area = int(mask.sum())
        return SegmentationResult(True, mask, bbox.copy(), area, area/(h*w), 0., message='MOCK ONLY')

    def refine(self, mask, method='remove_small_regions'):
        if method not in ('none','remove_small_regions'):
            raise ValueError('UNSUPPORTED_METHOD')
        # Deliberate no-op: actual connected-component processing belongs to A.
        return mask.copy()

    def inspect(self, image, mask):
        if not isinstance(mask,np.ndarray) or mask.shape != image.shape[:2] or mask.dtype != np.uint8 or not np.isin(mask,[0,1]).all():
            return {'valid':False,'issues':['INVALID_MASK'],'area_pixels':0,'area_ratio':0.}
        area=int(mask.sum())
        return {'valid':bool(area),'issues':[] if area else ['EMPTY_MASK'],'area_pixels':area,'area_ratio':area/mask.size}

    def visualize(self, image, mask):
        out=image.copy(); selected=mask==1
        out[selected]=(0.5*out[selected]+0.5*np.array([0,255,0])).astype(np.uint8)
        return out

    def evaluate(self, mask, gt_mask):
        if mask.shape != gt_mask.shape or not np.isin(mask,[0,1]).all() or not np.isin(gt_mask,[0,1]).all():
            raise ValueError('INVALID_MASK')
        a,b=mask.astype(bool),gt_mask.astype(bool)
        inter=int((a&b).sum()); union=int((a|b).sum()); denom=int(a.sum()+b.sum())
        return {'dice':2*inter/denom if denom else 1.,'iou':inter/union if union else 1.}
