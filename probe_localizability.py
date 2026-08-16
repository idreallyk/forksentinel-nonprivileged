"""Measure how sharply the scan-vs-map score peaks at the true pose.

Alignment at ground truth only proves the geometry is right.  What decides
whether a scan matcher can localise is the shape of the score surface around
the truth: a sharp peak means a displaced hypothesis is clearly worse and can
be corrected, a flat one means the warehouse looks the same from everywhere
along that axis and the estimate will drift no matter how good the estimator.

Reports the score at the true pose and at deliberate offsets in x, y and yaw,
averaged over samples spread along the trajectory.

    python probe_localizability.py runs/lidar_ok1
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
parser.add_argument("episode", type=Path)
parser.add_argument("--map", type=Path, default=HERE / "lidar_occupancy.npz")
parser.add_argument("--samples", type=int, default=40)
parser.add_argument("--max-range", type=float, default=25.0)
args = parser.parse_args()

calibration = json.loads(
    (args.episode / "scan_map_alignment.json").read_text(encoding="utf-8"))
FORWARD = float(calibration["lidar_forward_m"])
LATERAL = float(calibration["lidar_lateral_m"])
YAW_OFFSET = math.radians(float(calibration["lidar_yaw_offset_deg"]))

grid = np.load(args.map, allow_pickle=True)
occupancy = np.asarray(grid["occupancy"]).astype(bool)
origin_x, origin_y = (float(v) for v in grid["origin"])
resolution = float(grid["resolution"])
rows, cols = occupancy.shape

scans = np.load(args.episode / "lidar_scans.npz", allow_pickle=True)
ranges = np.asarray(scans["ranges"], dtype=np.float32)
frame_index = np.asarray(scans["frame_index"], dtype=np.int64)
azimuth_lo, azimuth_hi = (float(v) for v in scans["azimuth_range_rad"])
azimuth = np.deg2rad(
    np.linspace(azimuth_lo, azimuth_hi, ranges.shape[1], endpoint=True))

poses = {}
for line in (args.episode / "frames.jsonl").read_text(
        encoding="utf-8").splitlines():
    if not line.strip():
        continue
    record = json.loads(line)
    x, y, yaw = record["base_xy_yaw"]
    poses[int(record["idx"])] = (float(x), float(y), float(yaw) + math.pi)

usable = [i for i, f in enumerate(frame_index) if int(f) in poses]
picks = usable[:: max(1, len(usable) // args.samples)][: args.samples]


def score_at(index: int, dx: float, dy: float, dyaw: float) -> float:
    distance = ranges[index]
    valid = (distance > 0.05) & (distance < args.max_range)
    if not valid.any():
        return float("nan")
    base_x, base_y, heading = poses[int(frame_index[index])]
    base_x, base_y, heading = base_x + dx, base_y + dy, heading + dyaw

    sensor_yaw = heading + YAW_OFFSET
    sensor_x = base_x + FORWARD * math.cos(heading) - LATERAL * math.sin(heading)
    sensor_y = base_y + FORWARD * math.sin(heading) + LATERAL * math.cos(heading)

    angle = azimuth[valid] + sensor_yaw
    end_x = sensor_x + distance[valid] * np.cos(angle)
    end_y = sensor_y + distance[valid] * np.sin(angle)

    ix = np.floor((end_x - origin_x) / resolution).astype(np.int32)
    iy = np.floor((end_y - origin_y) / resolution).astype(np.int32)
    inside = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows)
    if not inside.any():
        return float("nan")
    cy, cx = iy[inside], ix[inside]
    hit = occupancy[cy, cx].copy()
    for ddy, ddx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ny = np.clip(cy + ddy, 0, rows - 1)
        nx = np.clip(cx + ddx, 0, cols - 1)
        hit |= occupancy[ny, nx]
    return float(hit.mean())


def mean_score(dx: float, dy: float, dyaw: float) -> float:
    values = [score_at(i, dx, dy, dyaw) for i in picks]
    values = [v for v in values if not math.isnan(v)]
    return sum(values) / len(values) if values else float("nan")


truth = mean_score(0.0, 0.0, 0.0)
report = {
    "episode": str(args.episode),
    "samples": len(picks),
    "score_at_truth": round(truth, 4),
    "translation_m": {},
    "rotation_deg": {},
}
for offset in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0):
    report["translation_m"][f"x+{offset}"] = round(mean_score(offset, 0.0, 0.0), 4)
    report["translation_m"][f"y+{offset}"] = round(mean_score(0.0, offset, 0.0), 4)
for degrees in (1.0, 2.0, 5.0, 10.0, 30.0):
    report["rotation_deg"][f"yaw+{degrees}"] = round(
        mean_score(0.0, 0.0, math.radians(degrees)), 4)

print(json.dumps(report, indent=2, ensure_ascii=False))
(args.episode / "localizability.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
