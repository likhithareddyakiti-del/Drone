"""Post-run reporting: summary statistics and a count-over-time plot."""
from typing import Dict, List


def summarize(rows: List[Dict], fps: float, hot_threshold: int) -> Dict:
    if not rows:
        return {"frames": 0}
    people = [r["people"] for r in rows]
    peak_row = max(rows, key=lambda r: r["people"])
    hot_frames = sum(1 for r in rows if r["max_cell"] >= hot_threshold)
    return {
        "frames": len(rows),
        "duration_s": round(len(rows) / fps, 2),
        "avg_people": round(sum(people) / len(people), 2),
        "max_people": int(peak_row["people"]),
        "peak_time_s": peak_row["time_s"],
        "max_cell_count": int(max(r["max_cell"] for r in rows)),
        "high_density_frames_pct": round(100.0 * hot_frames / len(rows), 1),
        "avg_density_people_per_m2": round(sum(r["density_pm2"] for r in rows) / len(rows), 4),
    }


def plot_timeline(rows: List[Dict], path: str, hot_threshold: int) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        return False
    if not rows:
        return False
    t = [r["time_s"] for r in rows]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    a1.plot(t, [r["people"] for r in rows], color="tab:blue")
    a1.set_ylabel("People in view")
    a1.grid(alpha=0.3)
    a2.plot(t, [r["max_cell"] for r in rows], color="tab:red")
    a2.axhline(hot_threshold, ls="--", color="gray", label=f"high-density threshold ({hot_threshold})")
    a2.set_ylabel("Max people / grid cell")
    a2.set_xlabel("Time (s)")
    a2.legend(loc="upper right")
    a2.grid(alpha=0.3)
    fig.suptitle("Crowd timeline")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True
