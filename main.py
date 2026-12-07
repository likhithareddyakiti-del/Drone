"""Command-line entry point.

Examples:
  python main.py --video samples/crowd.mp4 --show
  python main.py --video samples/crowd.mp4 --pan --tile 640 --model yolov8s.pt
  python main.py --video samples/crowd.mp4 --pan --path waypoints --max-frames 300
"""
import argparse
import json

import cv2

from crowdwatch import Config, CrowdPipeline


def parse_args():
    ap = argparse.ArgumentParser(description="Drone crowd-density monitor (simulated drone + YOLO)")
    ap.add_argument("--video", required=True, help="sample aerial video")
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--show", action="store_true", help="live preview window (press q to quit)")
    ap.add_argument("--no-video", action="store_true", help="skip writing the annotated video")
    g = ap.add_argument_group("detector")
    g.add_argument("--model", default="yolov8n.pt")
    g.add_argument("--imgsz", type=int, default=960)
    g.add_argument("--conf", type=float, default=0.25)
    g.add_argument("--tile", type=int, default=0, help="tile size for tiled inference (e.g. 640); 0 = off")
    g.add_argument("--device", default=None, help="cpu | cuda:0 | mps")
    g.add_argument("--skip", type=int, default=2, help="run YOLO every N frames")
    g = ap.add_argument_group("drone simulation")
    g.add_argument("--pan", action="store_true", help="virtual camera flies over the scene")
    g.add_argument("--zoom", type=float, default=0.6, help="camera window fraction in --pan mode")
    g.add_argument("--path", choices=["patrol", "waypoints"], default="patrol")
    g.add_argument("--view-width-m", type=float, default=80.0, help="real-world width seen by the camera")
    g = ap.add_argument_group("density")
    g.add_argument("--sigma", type=float, default=8.0)
    g.add_argument("--grid", type=int, nargs=2, default=[8, 6], metavar=("COLS", "ROWS"))
    g.add_argument("--hot", type=int, default=6, help="people per grid cell = high concentration")
    g.add_argument("--width", type=int, default=1280, help="resize frames to this width (0 = keep)")
    g.add_argument("--max-frames", type=int, default=None)
    return ap.parse_args()


def main():
    a = parse_args()
    cfg = Config(model=a.model, imgsz=a.imgsz, conf=a.conf, tile=a.tile, device=a.device, skip=a.skip,
                 pan=a.pan, zoom=a.zoom, path=a.path, view_width_m=a.view_width_m, sigma=a.sigma,
                 grid_cols=a.grid[0], grid_rows=a.grid[1], hot_threshold=a.hot,
                 resize_width=a.width or None, max_frames=a.max_frames)

    def on_frame(res, i, total):
        if i % 25 == 0:
            print(f"frame {i}/{total or '?'}  people={res.people}  level={res.level}")
        if a.show:
            cv2.imshow("Drone crowd monitor", res.frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                raise KeyboardInterrupt

    try:
        summary = CrowdPipeline(cfg).run(a.video, a.out_dir, on_frame, write_video=not a.no_video)
    except KeyboardInterrupt:
        print("Stopped by user.")
        return
    finally:
        cv2.destroyAllWindows()
    print(json.dumps(summary, indent=2))
    print(f"\nResults saved in: {a.out_dir}/")


if __name__ == "__main__":
    main()
