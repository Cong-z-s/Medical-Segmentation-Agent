"""Adapter: ndarray remains in local state; LLM sees JSON-compatible metadata."""
from interfaces import VisionInterface

class VisionTools:
    def __init__(self, vision: VisionInterface):
        self.vision=vision
        self.images={}
        self.masks={}
        self._counter=0

    def segment(self, image_id, bbox):
        if image_id not in self.images:
            return {'success':False,'error_code':'IMAGE_NOT_FOUND'}
        result=self.vision.segment(self.images[image_id],bbox)
        meta={'success':result.success,'error_code':result.error_code,'message':result.message,'area_pixels':result.area_pixels,'area_ratio':result.area_ratio,'inference_time_ms':result.inference_time_ms}
        if result.success and result.mask is not None:
            self._counter+=1
            key=f'mask_{self._counter:04d}'
            self.masks[key]=(image_id,result.mask)
            meta['mask_id']=key
        return meta

    def inspect(self, mask_id):
        if mask_id not in self.masks:
            return {'valid':False,'issues':['MASK_NOT_FOUND']}
        image_id,mask=self.masks[mask_id]
        return self.vision.inspect(self.images[image_id],mask)
