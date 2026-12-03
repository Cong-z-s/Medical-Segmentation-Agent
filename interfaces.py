from dataclasses import dataclass
from typing import Protocol, Optional
import numpy as np

@dataclass
class SegmentationResult:
    success: bool
    mask: Optional[np.ndarray]
    bbox: list[int]
    area_pixels: int
    area_ratio: float
    inference_time_ms: float
    error_code: str = ''
    message: str = ''

class VisionInterface(Protocol):
    def initialize(self, checkpoint: str, device: str = 'cuda') -> bool: ...
    def segment(self, image: np.ndarray, bbox: list[int]) -> SegmentationResult: ...
    def refine(self, mask: np.ndarray, method: str = 'remove_small_regions') -> np.ndarray: ...
    def inspect(self, image: np.ndarray, mask: np.ndarray) -> dict: ...
    def visualize(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray: ...
    def evaluate(self, mask: np.ndarray, gt_mask: np.ndarray) -> dict: ...
