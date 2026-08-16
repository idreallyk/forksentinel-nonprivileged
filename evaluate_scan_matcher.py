"""Track pose by matching each scan to the map, without trusting the encoder.

AMCL on this vehicle tops out around 5 m of error no matter how the motion
noise is set, because its motion model assumes the odometry delta is locally
honest and this drive wheel slips.  slam_toolbox's front end does not make that
assumption: it matches the scan against the map and uses odometry only as a
starting guess.  This evaluates that directly.

Ground truth is used only to seed the first pose and to score; the tracker sees
scans and wheel odometry deltas.

    python evaluate_scan_matcher.py runs/lidar_ok1
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from amcl_localizer import Amcl, AmclParams, LikelihoodField, wrap

HERE = Path(__file__).resolve().parent
WHEEL_RADIUS = 0.13691
YAW_FROM_SWIVEL = 0.6587
DRIVE_SIGN = -1.0

parser = argparse.ArgumentParser()
parser.add_argument("episode", type=Path)
parser.add_argument("--map", type=Path, default=HERE / "lidar_occupancy.npz")
parser.add_argument("--stride", type=int, default=4,
                    help="match every Nth recorded scan")
args = parser.parse_args()

calibration = json.loads(
    (args.episode / "scan_map_alignment.json").read_text(encoding="utf-8"))
grid = np.load(args.map, allow_pickle=True)
scans = np.load(args.episode / "lidar_scans.npz", allow_pickle=True)
ranges = np.asarray(scans["ranges"], dtype=np.float32)
frame_index = np.asarray(scans["frame_index"], dtype=np.int64)
azimuth = np.deg2rad(np.linspace(
    float(scans["azimuth_range_rad"][0]), float(scans["azimuth_range_rad"][1]),
    ranges.shape[1], endpoint=True))

frames = {}
for line in (args.episode / "frames.jsonl").read_text(
        encoding="utf-8").splitlines():
    if line.strip():
        record = json.loads(line)
        frames[int(record["idx"])] = record

params = AmclParams(
    lidar_forward=float(calibration["lidar_forward_m"]),
    lidar_lateral=float(calibration["lidar_lateral_m"]),
    lidar_yaw_offset=math.radians(float(calibration["lidar_yaw_offset_deg"])),
)
tracker = Amcl(
    LikelihoodField(
        np.asarray(grid["occupancy"]).astype(bool),
        (float(grid["origin"][0]), float(grid["origin"][1])),
        float(grid["resolution"]), params.laser_likelihood_max_dist),
    params,
)

usable = [i for i, f in enumerate(frame_index) if int(f) in frames][:: args.stride]
first = frames[int(frame_index[usable[0]])]["base_xy_yaw"]
pose = (first[0], first[1], first[2] + math.pi)

errors = []
previous_odom = None
for i in usable:
    idx = int(frame_index[i])
    record = frames[idx]
    # Predict with the encoder, then let the scan correct it.
    speed = DRIVE_SIGN * WHEEL_RADIUS * float(record["joints"]["wheel_vel"])
    swivel = float(record["joints"]["swivel"])
    if previous_odom is not None:
        dt = float(record["sim_time"]) - previous_odom
        arc = speed * dt
        heading = wrap(pose[2] + YAW_FROM_SWIVEL * math.tan(swivel) * arc)
        pose = (pose[0] + arc * math.cos(heading),
                pose[1] + arc * math.sin(heading), heading)
    previous_odom = float(record["sim_time"])

    pose = tracker.refine(pose, ranges[i], azimuth)

    tx, ty, tyaw = record["base_xy_yaw"]
    theading = tyaw + math.pi
    dx, dy = pose[0] - tx, pose[1] - ty
    skill = (record.get("atomic_skill") or {}).get("active_skill_id")
    errors.append({
        "idx": idx,
        "skill": skill,
        # Carrying the pallet puts an object in the scan that the map does not
        # contain, so track it alongside the error to see if it explains the
        # outliers.
        "lift_height": round(float(record.get("lift_height", 0.0)), 3),
        "position": math.hypot(dx, dy),
        "along": dx * math.cos(theading) + dy * math.sin(theading),
        "across": -dx * math.sin(theading) + dy * math.cos(theading),
        "heading_deg": math.degrees(abs(wrap(pose[2] - theading))),
    })


def stats(key: str) -> dict:
    values = np.array([abs(e[key]) for e in errors])
    return {
        "mean": round(float(values.mean()), 4),
        "median": round(float(np.median(values)), 4),
        "p95": round(float(np.percentile(values, 95)), 4),
        "max": round(float(values.max()), 4),
    }


report = {
    "episode": str(args.episode),
    "matches": len(errors),
    "stride": args.stride,
    "position_m": stats("position"),
    "along_aisle_m": stats("along"),
    "across_aisle_m": stats("across"),
    "heading_deg": stats("heading_deg"),
    "final_position_m": round(errors[-1]["position"], 4),
}
by_skill: dict[str, list[float]] = {}
for entry in errors:
    by_skill.setdefault(entry["skill"] or "?", []).append(entry["position"])
report["by_skill_position_m"] = {
    name: {
        "n": len(values),
        "median": round(float(np.median(values)), 4),
        "max": round(float(np.max(values)), 4),
    }
    for name, values in sorted(by_skill.items())
}
worst = sorted(errors, key=lambda e: -e["position"])[:8]
report["worst_matches"] = [
    {k: (round(v, 4) if isinstance(v, float) else v) for k, v in entry.items()}
    for entry in worst
]

print(json.dumps(report, indent=2, ensure_ascii=False))
(args.episode / "scan_matcher_evaluation.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
