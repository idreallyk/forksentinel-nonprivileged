"""Check that recorded scans land on the map when placed at the true pose.

This is the precondition for any localization work: if scan endpoints do not
fall on occupied cells of lidar_occupancy.npz when projected from the *known*
pose, no scan matcher can succeed, and the fault is in the geometry (mounting
offset, azimuth convention, map z-slice) rather than in the estimator.

The lidar's yaw convention on this asset is not documented, and the mounting
offset was derived from a single logged sample, so both are refined by a small
grid search that maximises the hit rate -- a calibration a real robot also has
to do once.

    python validate_scan_map_alignment.py runs/lidar_ok1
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
parser.add_argument("--samples", type=int, default=60)
parser.add_argument("--max-range", type=float, default=25.0)
args = parser.parse_args()

grid = np.load(args.map, allow_pickle=True)
occupancy = np.asarray(grid["occupancy"]).astype(bool)
origin_x, origin_y = (float(v) for v in grid["origin"])
resolution = float(grid["resolution"])
rows, cols = occupancy.shape

scans = np.load(args.episode / "lidar_scans.npz", allow_pickle=True)
ranges = np.asarray(scans["ranges"], dtype=np.float32)
frame_index = np.asarray(scans["frame_index"], dtype=np.int64)
azimuth_lo, azimuth_hi = (float(v) for v in scans["azimuth_range_rad"])
beams = ranges.shape[1]
# The field name says rad but the payload is degrees (-180 .. 179.887).
azimuth = np.deg2rad(np.linspace(azimuth_lo, azimuth_hi, beams, endpoint=True))

poses = {}
for line in (args.episode / "frames.jsonl").read_text(
        encoding="utf-8").splitlines():
    if not line.strip():
        continue
    record = json.loads(line)
    x, y, yaw = record["base_xy_yaw"]
    poses[int(record["idx"])] = (float(x), float(y), float(yaw) + math.pi)

usable = [i for i, f in enumerate(frame_index) if int(f) in poses]
if not usable:
    raise SystemExit("no recorded scan has a matching pose")
picks = usable[:: max(1, len(usable) // args.samples)][: args.samples]


def hit_rate(forward: float, lateral: float, yaw_offset: float) -> float:
    """Fraction of scan endpoints landing on an occupied cell."""
    hits = 0
    total = 0
    for index in picks:
        distance = ranges[index]
        valid = (distance > 0.05) & (distance < args.max_range)
        if not valid.any():
            continue
        base_x, base_y, heading = poses[int(frame_index[index])]
        sensor_yaw = heading + yaw_offset
        sensor_x = base_x + forward * math.cos(heading) - lateral * math.sin(heading)
        sensor_y = base_y + forward * math.sin(heading) + lateral * math.cos(heading)

        angle = azimuth[valid] + sensor_yaw
        end_x = sensor_x + distance[valid] * np.cos(angle)
        end_y = sensor_y + distance[valid] * np.sin(angle)

        ix = np.floor((end_x - origin_x) / resolution).astype(np.int32)
        iy = np.floor((end_y - origin_y) / resolution).astype(np.int32)
        inside = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows)
        if not inside.any():
            continue
        # Count a hit if the endpoint or any 4-neighbour cell is occupied, so a
        # half-cell discretisation error does not read as a miss.
        cy, cx = iy[inside], ix[inside]
        hit = occupancy[cy, cx].copy()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = np.clip(cy + dy, 0, rows - 1), np.clip(cx + dx, 0, cols - 1)
            hit |= occupancy[ny, nx]
        hits += int(hit.sum())
        total += int(hit.size)
    return hits / total if total else 0.0


baseline = hit_rate(-0.9297, 0.0, 0.0)
best = (baseline, -0.9297, 0.0, 0.0)
for yaw_offset in np.deg2rad(np.arange(-180.0, 180.0, 5.0)):
    score = hit_rate(-0.9297, 0.0, float(yaw_offset))
    if score > best[0]:
        best = (score, -0.9297, 0.0, float(yaw_offset))

_, forward, lateral, yaw_offset = best
for step in (2.0, 0.5):
    for candidate in np.deg2rad(
            np.arange(math.degrees(yaw_offset) - 3 * step,
                      math.degrees(yaw_offset) + 3 * step + 1e-9, step)):
        score = hit_rate(forward, lateral, float(candidate))
        if score > best[0]:
            best = (score, forward, lateral, float(candidate))
    _, forward, lateral, yaw_offset = best

for delta in (0.20, 0.05):
    for df in (-delta, 0.0, delta):
        for dl in (-delta, 0.0, delta):
            score = hit_rate(forward + df, lateral + dl, yaw_offset)
            if score > best[0]:
                best = (score, forward + df, lateral + dl, yaw_offset)
    _, forward, lateral, yaw_offset = best

report = {
    "episode": str(args.episode),
    "map": str(args.map),
    "scans_sampled": len(picks),
    "baseline_hit_rate": round(baseline, 4),
    "best_hit_rate": round(best[0], 4),
    "lidar_forward_m": round(forward, 4),
    "lidar_lateral_m": round(lateral, 4),
    "lidar_yaw_offset_deg": round(math.degrees(yaw_offset), 2),
}
print(json.dumps(report, indent=2, ensure_ascii=False))
(args.episode / "scan_map_alignment.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
