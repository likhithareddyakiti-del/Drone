"""CrowdWatch: simulated drone + YOLO person detection + crowd-density heatmaps."""
from .config import Config
from .pipeline import CrowdPipeline, FrameResult

__all__ = ["Config", "CrowdPipeline", "FrameResult"]
__version__ = "1.0.0"
