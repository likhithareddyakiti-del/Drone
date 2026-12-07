# Drone Crowd Monitor

Simulated drone flight over aerial footage + YOLO person detection + crowd-density heatmap.

## Tools you need
| Tool | Purpose |
|---|---|
| Python 3.9+ | runs everything |
| VS Code (or PyCharm) | editor |
| Ultralytics YOLOv8 | person detection (pretrained, auto-downloads) |
| OpenCV | video reading/writing, heatmap drawing |
| NumPy, Matplotlib | density maths, charts |
| Streamlit | optional browser demo UI |

## Setup
```
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

## Get a sample video
Download a free aerial crowd clip (Pexels / Pixabay: "drone crowd", "stadium aerial",
"railway station top view") or use the VisDrone / Stanford Drone datasets. Then:
```
python scripts/prepare_video.py downloaded.mp4 samples/crowd.mp4 --duration 30
```

## Run
```
python main.py --video samples/crowd.mp4 --show                                  # fixed camera
python main.py --video samples/crowd.mp4 --pan --tile 640 --model yolov8s.pt     # drone flies over scene
streamlit run app.py                                                             # browser demo
```
Outputs go to `outputs/`: `crowd_output.mp4`, `crowd_log.csv`, `cumulative_heatmap.png`,
`count_timeline.png`, `summary.json`.

## How it works
```
video -> DroneSimulator (path, telemetry, camera window) -> PersonDetector (YOLO, optional tiling)
      -> density map (gaussian) + grid counts -> hotspots (red cells) + HIGH/MEDIUM/LOW level
      -> annotated video + cumulative scene heatmap + CSV/JSON report
```

## Project layout
```
main.py            CLI                      app.py           Streamlit UI
crowdwatch/        config, drone_sim, detector, density, visualize, report, pipeline
scripts/           prepare_video.py, download_model.py
tests/             test_core.py (mock detector, no YOLO needed)
```

## Tuning tips
- Tiny people missed? use `--tile 640`, a bigger model (`yolov8s/m.pt`) or a VisDrone-trained model.
- Too slow on CPU? raise `--skip 3`, lower `--imgsz 640`, or use `--max-frames 300`.
- Adjust `--hot` (people per grid cell) to your footage. `--view-width-m` sets the p/m2 estimate.

## Test
`python tests/test_core.py` (or `pytest`)

## Limits
Generic COCO YOLO is weak on very small, top-down people. People/m2 is an approximation from an assumed view width.

## Webots version (3D simulation instead of a video file)
1. Install Webots (cyberbotics.com) and `pip install -r requirements.txt` in the Python that Webots uses
   (Webots > Preferences > Python command -> point it to your `.venv` python).
2. Generate a crowd world matching your Webots release:
   `python webots/make_world.py --people 80 --clusters 3 --version R2023b`
3. In Webots: File > Open World > `webots/worlds/crowd_arena.wbt`, then press Run.
4. The `crowd_drone` supervisor controller flies a patrol path at 35 m with a downward camera, runs YOLO,
   shows the live heatmap window and writes to `outputs/webots/`:
   `webots_crowd.mp4`, `webots_log.csv` (with world x,y of the busiest area) and `world_crowd_heatmap.png`.
Tune altitude / patrol area / model at the top of `webots/controllers/crowd_drone/crowd_drone.py`.
