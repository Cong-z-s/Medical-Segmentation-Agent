import json
import numpy as np
from vision.mock import MockVision
from agent.tools import VisionTools

if __name__=='__main__':
    tools=VisionTools(MockVision())
    tools.images['image_001']=np.zeros((512,512,3),dtype=np.uint8)
    result=tools.segment('image_001',[100,100,200,200])
    print(json.dumps(result,indent=2))
    print(tools.inspect(result['mask_id']))
