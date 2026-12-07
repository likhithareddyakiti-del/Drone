"""Drone simulation: flight path, telemetry, and the virtual camera view."""
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

BASE_LAT, BASE_LON = 13.0827, 80.2707  # arbitrary simulated home point


@dataclass
class Telemetry:
    u: float
    v: float
    cx: float
    cy: float
    fov_w: float
    fov_h: float
    altitude_m: float
    speed_mps: float
    heading_deg: float
    battery_pct: float
    lat: float
    lon: float


class DroneSimulator:
    """In `pan` mode the camera is a window moving across the larger video frame."""

    def __init__(self, fps: float, pan: bool = False, zoom: float = 0.6, path: str = "patrol",
                 waypoints: Optional[List[Tuple[float, float]]] = None, speed: float = 0.04,
                 scene_width_m: float = 200.0, battery_minutes: float = 25.0):
        self.fps = fps or 25.0
        self.pan = pan
        self.zoom = float(np.clip(zoom, 0.2, 1.0)) if pan else 1.0
        self.path = path
        self.speed = speed
        self.scene_width_m = scene_width_m
        self.battery_seconds = battery_minutes * 60.0
        self.waypoints = None
        if path == "waypoints":
            wps = list(waypoints or [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)])
            wps.append(wps[0])
            self.waypoints = np.array(wps, dtype=float)
            seg = np.linalg.norm(np.diff(self.waypoints, axis=0), axis=1)
            self._cum = np.concatenate([[0.0], np.cumsum(seg)])
            self._total = float(self._cum[-1]) or 1e-9

    def position(self, t: float) -> Tuple[float, float]:
        if self.path == "waypoints":
            d = (self.speed * t) % self._total
            i = int(np.searchsorted(self._cum, d, side="right") - 1)
            i = min(max(i, 0), len(self.waypoints) - 2)
            seg_len = self._cum[i + 1] - self._cum[i] or 1e-9
            a = (d - self._cum[i]) / seg_len
            p = self.waypoints[i] * (1 - a) + self.waypoints[i + 1] * a
            return float(p[0]), float(p[1])
        u = 0.5 + 0.5 * math.sin(2 * math.pi * t / 24.0)
        v = 0.5 + 0.5 * math.sin(2 * math.pi * t / 37.0 + 1.0)
        return u, v

    def step(self, frame_idx: int) -> Telemetry:
        t = frame_idx / self.fps
        u, v = self.position(t)
        u2, v2 = self.position(t + 0.2)
        du, dv = (u2 - u) * self.scene_width_m, (v2 - v) * self.scene_width_m
        speed = math.hypot(du, dv) / 0.2
        heading = (math.degrees(math.atan2(du, -dv)) + 360) % 360
        if self.pan:
            cx, cy = u * (1 - self.zoom) + self.zoom / 2, v * (1 - self.zoom) + self.zoom / 2
        else:
            cx, cy = u, v
        return Telemetry(
            u=u, v=v, cx=cx, cy=cy, fov_w=self.zoom, fov_h=self.zoom,
            altitude_m=40.0 + 5.0 * math.sin(t / 3.0), speed_mps=speed, heading_deg=heading,
            battery_pct=max(100.0 - 100.0 * t / self.battery_seconds, 0.0),
            lat=BASE_LAT + (0.5 - v) * 0.0009, lon=BASE_LON + (u - 0.5) * 0.0009)

    def crop(self, frame: np.ndarray, tel: Telemetry):
        """Return (camera_view, (x0, y0)); offset = view's position in the scene."""
        if not self.pan:
            return frame, (0, 0)
        H, W = frame.shape[:2]
        cw, ch = int(W * self.zoom), int(H * self.zoom)
        x0, y0 = int(tel.u * (W - cw)), int(tel.v * (H - ch))
        return np.ascontiguousarray(frame[y0:y0 + ch, x0:x0 + cw]), (x0, y0)
