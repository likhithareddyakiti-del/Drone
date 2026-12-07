"""Drawing helpers: heatmap overlay, boxes, hotspots, HUD and minimap."""
from typing import List, Sequence, Tuple

import cv2
import numpy as np

LEVEL_COLORS = {"LOW": (80, 220, 80), "MEDIUM": (0, 200, 255), "HIGH": (0, 0, 255)}


def overlay_heatmap(frame: np.ndarray, dens: np.ndarray, peak: float, alpha: float = 0.65) -> np.ndarray:
    norm = np.clip(dens / max(peak, 1e-6), 0, 1)
    color = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    a = (alpha * np.clip(norm * 2.0, 0, 1))[..., None]  # transparent where nobody is
    return (frame * (1 - a) + color * a).astype(np.uint8)


def draw_boxes(img: np.ndarray, boxes: np.ndarray) -> None:
    for x1, y1, x2, y2 in boxes[:, :4]:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 255), 1)


def draw_hotspots(img: np.ndarray, hot: Sequence[Tuple[int, int, int]], cols: int, rows: int) -> None:
    H, W = img.shape[:2]
    for r, c, n in hot:
        p1 = (int(c * W / cols), int(r * H / rows))
        p2 = (int((c + 1) * W / cols), int((r + 1) * H / rows))
        cv2.rectangle(img, p1, p2, (0, 0, 255), 2)
        cv2.putText(img, str(n), (p1[0] + 5, p1[1] + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)


def draw_hud(img: np.ndarray, lines: List[str], level: str) -> None:
    w = max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] for s in lines) + 16
    cv2.rectangle(img, (0, 0), (w, 12 + 22 * len(lines)), (0, 0, 0), -1)
    for i, s in enumerate(lines):
        color = LEVEL_COLORS[level] if s.startswith("Density") else (255, 255, 255)
        cv2.putText(img, s, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


def draw_minimap(img: np.ndarray, trail: List[Tuple[float, float]], tel, pan: bool, size: int = 140) -> None:
    h, w = img.shape[:2]
    x0, y0 = w - size - 10, 10
    cv2.rectangle(img, (x0, y0), (x0 + size, y0 + size), (30, 30, 30), -1)
    cv2.rectangle(img, (x0, y0), (x0 + size, y0 + size), (200, 200, 200), 1)
    pts = [(x0 + int(a * size), y0 + int(b * size)) for a, b in trail[-400:]]
    for p, q in zip(pts[:-1], pts[1:]):
        cv2.line(img, p, q, (0, 200, 255), 1)
    if pan:
        fx, fy = int(tel.fov_w * size), int(tel.fov_h * size)
        cx, cy = x0 + int(tel.cx * size), y0 + int(tel.cy * size)
        cv2.rectangle(img, (cx - fx // 2, cy - fy // 2), (cx + fx // 2, cy + fy // 2), (255, 255, 0), 1)
    cv2.circle(img, (x0 + int(tel.cx * size), y0 + int(tel.cy * size)), 4, (0, 0, 255), -1)
    cv2.putText(img, "SIM DRONE PATH", (x0 + 4, y0 + size - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (255, 255, 255), 1, cv2.LINE_AA)
