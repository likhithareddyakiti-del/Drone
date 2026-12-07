"""YOLO person detector with optional tiled inference (better for tiny aerial people)."""
from typing import List, Optional, Tuple

import cv2
import numpy as np


class PersonDetector:
    """`detect(frame)` -> (N, 5) array of [x1, y1, x2, y2, conf]."""

    PERSON_CLASS = 0  # COCO

    def __init__(self, model: str = "yolov8n.pt", imgsz: int = 960, conf: float = 0.25,
                 iou: float = 0.5, tile: int = 0, overlap: float = 0.2, device: Optional[str] = None):
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover
            raise ImportError("ultralytics is required: pip install ultralytics") from e
        self.model = YOLO(model)
        self.imgsz, self.conf, self.iou = imgsz, conf, iou
        self.tile, self.overlap, self.device = tile, overlap, device

    def _windows(self, W: int, H: int) -> List[Tuple[int, int, int, int]]:
        if self.tile <= 0 or (W <= self.tile and H <= self.tile):
            return [(0, 0, W, H)]
        step = max(int(self.tile * (1 - self.overlap)), 1)
        xs = list(range(0, max(W - self.tile, 0) + 1, step))
        ys = list(range(0, max(H - self.tile, 0) + 1, step))
        if xs[-1] + self.tile < W:
            xs.append(W - self.tile)
        if ys[-1] + self.tile < H:
            ys.append(H - self.tile)
        return [(x, y, min(self.tile, W), min(self.tile, H)) for y in ys for x in xs]

    def detect(self, frame: np.ndarray) -> np.ndarray:
        H, W = frame.shape[:2]
        wins = self._windows(W, H)
        boxes, scores = [], []
        for x0, y0, w, h in wins:
            res = self.model.predict(
                frame[y0:y0 + h, x0:x0 + w], imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                classes=[self.PERSON_CLASS], device=self.device, verbose=False)[0]
            for b in res.boxes:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                boxes.append([x1 + x0, y1 + y0, x2 - x1, y2 - y1])
                scores.append(float(b.conf[0]))
        if not boxes:
            return np.zeros((0, 5), dtype=np.float32)
        if len(wins) > 1:
            keep = np.array(cv2.dnn.NMSBoxes(boxes, scores, self.conf, self.iou)).flatten()
        else:
            keep = np.arange(len(boxes))
        out = np.array([[boxes[i][0], boxes[i][1], boxes[i][0] + boxes[i][2],
                         boxes[i][1] + boxes[i][3], scores[i]] for i in keep], dtype=np.float32)
        return out.reshape(-1, 5)
