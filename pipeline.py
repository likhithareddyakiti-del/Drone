"""End-to-end pipeline: video -> simulated drone view -> YOLO -> density heatmap -> outputs."""
import csv
import json
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from .config import Config
from .density import (DensityTracker, SceneAccumulator, box_centers, classify_level, density_map,
                      find_hotspots, grid_counts, people_per_m2)
from .drone_sim import DroneSimulator, Telemetry
from .report import plot_timeline, summarize
from .visualize import draw_boxes, draw_hotspots, draw_hud, draw_minimap, overlay_heatmap


@dataclass
class FrameResult:
    index: int
    time_s: float
    frame: np.ndarray            # annotated BGR frame
    boxes: np.ndarray            # (N, 5) boxes in view coordinates
    people: int
    max_cell: int
    hotspots: list = field(default_factory=list)
    level: str = "LOW"
    density_pm2: float = 0.0
    telemetry: Optional[Telemetry] = None


class CrowdPipeline:
    def __init__(self, cfg: Optional[Config] = None, detector=None):
        """`detector` is any object with `.detect(frame) -> (N,5) array`; defaults to YOLO."""
        self.cfg = cfg or Config()
        self._detector = detector

    @property
    def detector(self):
        if self._detector is None:
            from .detector import PersonDetector
            c = self.cfg
            self._detector = PersonDetector(c.model, c.imgsz, c.conf, c.iou, c.tile, c.tile_overlap, c.device)
        return self._detector

    def _prep(self, frame: np.ndarray) -> np.ndarray:
        w = self.cfg.resize_width
        if w and frame.shape[1] > w:
            frame = cv2.resize(frame, (w, int(frame.shape[0] * w / frame.shape[1])), interpolation=cv2.INTER_AREA)
        return frame

    @staticmethod
    def _open_writer(path: str, fps: float, size) -> cv2.VideoWriter:
        for codec in ("mp4v",):  # avc1 plays in browsers; mp4v is the safe fallback
            wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), fps, size)
            if wr.isOpened():
                return wr
        raise RuntimeError("Could not open a video writer for " + path)

    def run(self, video_path: str, out_dir: str = "outputs",
            on_frame: Optional[Callable[[FrameResult, int, int], None]] = None,
            write_video: bool = True) -> Dict:
        c = self.cfg
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        os.makedirs(out_dir, exist_ok=True)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        if c.max_frames:
            total = min(total, c.max_frames) if total else c.max_frames

        sim = DroneSimulator(fps, c.pan, c.zoom, c.path, c.waypoints, c.speed, c.scene_width_m)
        tracker = DensityTracker(c.smoothing)
        acc: Optional[SceneAccumulator] = None
        writer = None
        trail: List = []
        rows: List[Dict] = []
        scene_boxes = np.zeros((0, 5), dtype=np.float32)
        scene = None
        t_prev, proc_fps = time.time(), 0.0
        i = 0

        while True:
            ok, raw = cap.read()
            if not ok or (c.max_frames and i >= c.max_frames):
                break
            scene = self._prep(raw)
            if acc is None:
                acc = SceneAccumulator(scene.shape, c.sigma, c.scale)

            tel = sim.step(i)
            trail.append((tel.cx, tel.cy))
            view, (ox, oy) = sim.crop(scene, tel)
            vh, vw = view.shape[:2]

            # detection every `skip` frames; boxes stored in scene coordinates
            if i % max(c.skip, 1) == 0:
                det = np.asarray(self.detector.detect(view), dtype=np.float32).reshape(-1, 5)
                scene_boxes = det + np.array([ox, oy, ox, oy, 0], dtype=np.float32)
                acc.add(box_centers(det), (ox, oy))

            # re-project boxes into the current camera window
            vb = scene_boxes - np.array([ox, oy, ox, oy, 0], dtype=np.float32)
            if len(vb):
                ctr = box_centers(vb)
                inside = (ctr[:, 0] >= 0) & (ctr[:, 0] < vw) & (ctr[:, 1] >= 0) & (ctr[:, 1] < vh)
                vb = vb[inside]
                vb[:, [0, 2]] = np.clip(vb[:, [0, 2]], 0, vw - 1)
                vb[:, [1, 3]] = np.clip(vb[:, [1, 3]], 0, vh - 1)
            centers = box_centers(vb)

            dens = tracker.update(density_map(centers, view.shape, c.sigma, c.scale))
            counts = grid_counts(centers, view.shape, c.grid_cols, c.grid_rows)
            hot = find_hotspots(counts, c.hot_threshold)
            max_cell = int(counts.max())
            level = classify_level(max_cell, c.hot_threshold)
            dpm2 = people_per_m2(len(vb), view.shape, c.view_width_m)

            out = overlay_heatmap(view, dens, tracker.peak, c.alpha)
            if c.show_boxes and len(vb):
                draw_boxes(out, vb)
            draw_hotspots(out, hot, c.grid_cols, c.grid_rows)
            now = time.time()
            inst = 1 / max(now - t_prev, 1e-6)
            proc_fps = 0.9 * proc_fps + 0.1 * inst if proc_fps else inst
            t_prev = now
            draw_hud(out, [
                f"People in view: {len(vb)}",
                f"Density: {level}  ({dpm2:.3f} p/m2, max cell {max_cell})",
                f"Alt {tel.altitude_m:.0f} m | {tel.speed_mps:.1f} m/s | hdg {tel.heading_deg:.0f} deg",
                f"Batt {tel.battery_pct:.0f}% | GPS {tel.lat:.5f}, {tel.lon:.5f} (sim)",
                f"Proc {proc_fps:.1f} FPS | t = {i / fps:.1f}s",
            ], level)
            draw_minimap(out, trail, tel, c.pan)

            if write_video and writer is None:
                writer = self._open_writer(os.path.join(out_dir, "crowd_output.mp4"), fps, (vw, vh))
            if writer is not None:
                writer.write(out)

            rows.append({
                "frame": i, "time_s": round(i / fps, 3), "people": len(vb), "max_cell": max_cell,
                "hotspots": len(hot), "level": level, "density_pm2": round(dpm2, 4),
                "drone_u": round(tel.u, 4), "drone_v": round(tel.v, 4),
                "altitude_m": round(tel.altitude_m, 1), "battery_pct": round(tel.battery_pct, 1),
                "lat": round(tel.lat, 6), "lon": round(tel.lon, 6),
            })
            if on_frame:
                on_frame(FrameResult(i, i / fps, out, vb, len(vb), max_cell, hot, level, dpm2, tel), i, total)
            i += 1

        cap.release()
        if writer is not None:
            writer.release()
        return self._finalize(rows, acc, scene, fps, out_dir, write_video)

    def _finalize(self, rows, acc, scene, fps, out_dir, wrote_video) -> Dict:
        c = self.cfg
        summary = summarize(rows, fps, c.hot_threshold)
        if rows:
            with open(os.path.join(out_dir, "crowd_log.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            plot_timeline(rows, os.path.join(out_dir, "count_timeline.png"), c.hot_threshold)

        if acc is not None and acc.n_updates and scene is not None:
            dens = acc.render()
            img = overlay_heatmap(scene, dens, float(dens.max()), c.alpha)
            grid = cv2.resize(dens, (c.grid_cols, c.grid_rows), interpolation=cv2.INTER_AREA)
            order = np.dstack(np.unravel_index(np.argsort(-grid.ravel()), grid.shape))[0][:3]
            H, W = scene.shape[:2]
            tops = []
            for rank, (r, col) in enumerate(order, 1):
                if grid[r, col] <= 0:
                    continue
                p1 = (int(col * W / c.grid_cols), int(r * H / c.grid_rows))
                p2 = (int((col + 1) * W / c.grid_cols), int((r + 1) * H / c.grid_rows))
                cv2.rectangle(img, p1, p2, (255, 255, 255), 2)
                cv2.putText(img, f"#{rank}", (p1[0] + 6, p1[1] + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (255, 255, 255), 2)
                tops.append({"rank": rank, "row": int(r), "col": int(col)})
            cv2.imwrite(os.path.join(out_dir, "cumulative_heatmap.png"), img)
            summary["top_hotspot_cells"] = tops

        summary["outputs"] = {
            "video": "crowd_output.mp4" if wrote_video and rows else None,
            "log": "crowd_log.csv", "cumulative_heatmap": "cumulative_heatmap.png",
            "timeline": "count_timeline.png", "summary": "summary.json",
        }
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        return summary
