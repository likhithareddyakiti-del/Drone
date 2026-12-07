"""Crowd density maths: density maps, grid counts, hotspots, accumulation."""
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

Centers = Sequence[Tuple[float, float]]


def box_centers(boxes: np.ndarray) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    return np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], axis=1)


def _points_to_small(centers: Centers, shape, scale: int) -> np.ndarray:
    H, W = shape[:2]
    small = np.zeros((H // scale + 1, W // scale + 1), np.float32)
    for cx, cy in centers:
        r = int(np.clip(cy // scale, 0, small.shape[0] - 1))
        c = int(np.clip(cx // scale, 0, small.shape[1] - 1))
        small[r, c] += 1.0
    return small


def density_map(centers: Centers, shape, sigma: float = 8.0, scale: int = 4) -> np.ndarray:
    H, W = shape[:2]
    small = cv2.GaussianBlur(_points_to_small(centers, shape, scale), (0, 0), sigma)
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)


def grid_counts(centers: Centers, shape, cols: int, rows: int) -> np.ndarray:
    H, W = shape[:2]
    counts = np.zeros((rows, cols), dtype=int)
    for cx, cy in centers:
        if 0 <= cx < W and 0 <= cy < H:
            counts[min(int(cy / H * rows), rows - 1), min(int(cx / W * cols), cols - 1)] += 1
    return counts


def find_hotspots(counts: np.ndarray, threshold: int) -> List[Tuple[int, int, int]]:
    rows, cols = np.nonzero(counts >= threshold)
    hot = [(int(r), int(c), int(counts[r, c])) for r, c in zip(rows, cols)]
    return sorted(hot, key=lambda h: -h[2])


def classify_level(max_cell: int, threshold: int) -> str:
    if max_cell >= threshold:
        return "HIGH"
    if max_cell >= max(threshold // 2, 1):
        return "MEDIUM"
    return "LOW"


def people_per_m2(count: int, shape, view_width_m: float) -> float:
    H, W = shape[:2]
    area = view_width_m * (view_width_m * H / W)
    return count / area if area > 0 else 0.0


class DensityTracker:
    """Temporal smoothing + running peak so the heatmap colour scale stays stable."""

    def __init__(self, smoothing: float = 0.4):
        self.smoothing = smoothing
        self.dens: Optional[np.ndarray] = None
        self.peak = 1e-3

    def update(self, dens: np.ndarray) -> np.ndarray:
        if self.dens is None or self.dens.shape != dens.shape:
            self.dens = dens
        else:
            self.dens = (1 - self.smoothing) * self.dens + self.smoothing * dens
        self.peak = max(0.98 * self.peak, float(self.dens.max()), 1e-3)
        return self.dens


class SceneAccumulator:
    """Accumulates detections in *scene* coordinates over the whole flight."""

    def __init__(self, scene_shape, sigma: float = 8.0, scale: int = 4):
        self.shape, self.sigma, self.scale = scene_shape, sigma, scale
        H, W = scene_shape[:2]
        self.small = np.zeros((H // scale + 1, W // scale + 1), np.float32)
        self.n_updates = 0

    def add(self, centers_view: Centers, offset=(0, 0)):
        ox, oy = offset
        self.small += _points_to_small([(cx + ox, cy + oy) for cx, cy in centers_view], self.shape, self.scale)
        self.n_updates += 1

    def render(self) -> np.ndarray:
        H, W = self.shape[:2]
        blurred = cv2.GaussianBlur(self.small, (0, 0), self.sigma)
        return cv2.resize(blurred, (W, H), interpolation=cv2.INTER_LINEAR)
