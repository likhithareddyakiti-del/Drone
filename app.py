"""Streamlit demo UI.   Run:  streamlit run app.py"""
import json
import os
import tempfile

import streamlit as st

from crowdwatch import Config, CrowdPipeline

st.set_page_config(page_title="Drone Crowd Monitor", layout="wide")
st.title("Drone Crowd Monitor")
st.caption("Simulated drone flight over aerial footage · YOLO people detection · crowd-density heatmap")

with st.sidebar:
    st.header("Input")
    up = st.file_uploader("Aerial / crowd video", type=["mp4", "avi", "mov", "mkv"])
    path_in = st.text_input("...or path to a video file", "samples/crowd.mp4")
    st.header("Detector")
    model = st.selectbox("YOLO model", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"])
    conf = st.slider("Confidence", 0.05, 0.9, 0.25, 0.05)
    tile = st.selectbox("Tiled inference (tiny people)", [0, 416, 640, 800], index=0)
    skip = st.slider("Run YOLO every N frames", 1, 10, 2)
    st.header("Drone simulation")
    pan = st.checkbox("Pan across scene (virtual flight)", value=True)
    zoom = st.slider("Camera window (pan mode)", 0.3, 1.0, 0.6, 0.05)
    path = st.selectbox("Flight path", ["patrol", "waypoints"])
    st.header("Density")
    hot = st.slider("High-density threshold (people / cell)", 2, 30, 6)
    sigma = st.slider("Heatmap blur", 2, 20, 8)
    max_frames = st.number_input("Max frames (0 = all)", 0, 100000, 300)
    go = st.button("Run simulation", type="primary", use_container_width=True)

if go:
    if up is not None:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(up.name)[1])
        tmp.write(up.read())
        tmp.close()
        video = tmp.name
    else:
        video = path_in
    if not os.path.exists(video):
        st.error(f"Video not found: {video}")
        st.stop()

    cfg = Config(model=model, conf=conf, tile=tile, skip=skip, pan=pan, zoom=zoom, path=path,
                 hot_threshold=hot, sigma=sigma, max_frames=int(max_frames) or None)
    out_dir = tempfile.mkdtemp(prefix="crowd_")
    col_vid, col_stats = st.columns([3, 1])
    frame_box = col_vid.empty()
    stat_box = col_stats.empty()
    bar = st.progress(0.0)

    def on_frame(res, i, total):
        if i % 3 == 0:
            frame_box.image(res.frame[:, :, ::-1], channels="RGB", use_container_width=True)
            stat_box.metric("People in view", res.people)
        if total:
            bar.progress(min((i + 1) / total, 1.0))

    with st.spinner("Loading YOLO and processing..."):
        summary = CrowdPipeline(cfg).run(video, out_dir, on_frame)
    bar.progress(1.0)
    st.success("Done")

    st.subheader("Summary")
    m = st.columns(4)
    m[0].metric("Peak people", summary.get("max_people", 0))
    m[1].metric("Average people", summary.get("avg_people", 0))
    m[2].metric("High-density time", f"{summary.get('high_density_frames_pct', 0)}%")
    m[3].metric("Busiest cell", summary.get("max_cell_count", 0))

    a, b = st.columns(2)
    hm = os.path.join(out_dir, "cumulative_heatmap.png")
    tl = os.path.join(out_dir, "count_timeline.png")
    if os.path.exists(hm):
        a.image(hm, caption="Cumulative crowd heatmap (whole flight)")
    if os.path.exists(tl):
        b.image(tl, caption="People count & peak cell density over time")

    vid = os.path.join(out_dir, "crowd_output.mp4")
    if os.path.exists(vid):
        st.video(vid)
        with open(vid, "rb") as f:
            st.download_button("Download annotated video", f.read(), "crowd_output.mp4", "video/mp4")
    with open(os.path.join(out_dir, "crowd_log.csv"), "rb") as f:
        st.download_button("Download CSV log", f.read(), "crowd_log.csv", "text/csv")
    with st.expander("Raw summary.json"):
        st.code(json.dumps(summary, indent=2), language="json")
else:
    st.info("Choose a video in the sidebar and click **Run simulation**.")
