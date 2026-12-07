from dataclasses import dataclass
from typing import Optional


@dataclass
class Config:
    # ---- detector (YOLO) ----
    model: str = "yolov8n.pt"      # yolov8n/s/m.pt, or a custom/VisDrone-trained .pt
    imgsz: int = 960
    conf: float = 0.25
    iou: float = 0.5
    tile: int = 0                  # tile size in px for tiled inference (0 = off)
    tile_overlap: float = 0.2
    device: Optional[str] = None   # "cpu", "cuda:0", "mps" or None (auto)
    skip: int = 2                  # run YOLO every N frames (speed)

    # ---- drone simulation ----
    pan: bool = False              # virtual camera flies over a larger scene
    zoom: float = 0.6              # camera window as fraction of the scene (pan mode)
    path: str = "patrol"           # "patrol" or "waypoints"
    waypoints: Optional[list] = None
    speed: float = 0.04            # normalized path units per second (waypoints mode)
    scene_width_m: float = 200.0
    view_width_m: float = 80.0     # assumed real-world width seen by camera (people / m2)

    # ---- density / heatmap ----
    sigma: float = 8.0
    scale: int = 4
    smoothing: float = 0.4
    alpha: float = 0.65
    grid_cols: int = 8
    grid_rows: int = 6
    hot_threshold: int = 6         # people per grid cell => "high concentration"

    # ---- I/O ----
    resize_width: Optional[int] = 1280
    max_frames: Optional[int] = None
    show_boxes: bool = True
