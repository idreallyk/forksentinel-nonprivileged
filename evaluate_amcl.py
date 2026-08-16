"""Score the AMCL localizer against a recorded trajectory's true poses.

Runs entirely offline on a recorded episode: wheel odometry drives the motion
model, the stored scans drive the measurement model, and the logged pose is
used only to seed the initial estimate and to score the result -- never inside
the filter.

Reports error split into along-aisle and across-aisle components, because the
warehouse is only weakly observable along the aisles (racks are long walls
parallel to y, and the bay pitch aliases), so a single RMS number would hide
which axis is actually failing.

    python evaluate_amcl.py runs/lidar_ok1
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from amcl_localizer import Amcl, AmclParams, LikelihoodField, wrap

HERE = Path(__file__).resolve().parent

# Calibrated in M1 against the measured swivel joint, not the controller's
# 0.549 which relates yaw to the *semantic* steering command.
WHEEL_RADIUS = 0.13691
YAW_FROM_SWIVEL = 0.6587
DRIVE_SIGN = -1.0

parser = argparse.ArgumentParser()
parser.add_argument("episode", type=Path)
parser.add_argument("--map", type=Path, default=HERE / "lidar_occupancy.npz")
parser.add_argument("--particles", type=int, default=2000)
# The odometry yaw on this vehicle is corrupted by drive-wheel slip (M1: the
# wheel turns while the base does not, worst case 0.169 m of phantom travel in
# one frame).  nav2_amcl's default alpha1/alpha2 of 0.2 does not spread the
# particle headings wide enough to bracket that, so the cloud follows odometry
# into the weeds even though the measurement model prefers the true heading by
# 5x.  Exposed so the noise can be matched to the platform, as Nav2 expects.
parser.add_argument("--alpha1", type=float, default=0.2)
parser.add_argument("--alpha2", type=float, default=0.2)
parser.add_argument("--alpha3", type=float, default=0.2)
parser.add_argument("--alpha4", type=float, default=0.2)
args = parser.parse_args()

calibration = json.loads(
    (args.episode / "scan_map_alignment.json").read_text(encoding="utf-8"))

grid = np.load(args.map, allow_pickle=True)
occupancy = np.asarray(grid["occupancy"]).astype(bool)
origin = (float(grid["origin"][0]), float(grid["origin"][1]))
resolution = float(grid["resolution"])

scans = np.load(args.episode / "lidar_scans.npz", allow_pickle=True)
ranges = np.asarray(scans["ranges"], dtype=np.float32)
frame_index = np.asarray(scans["frame_index"], dtype=np.int64)
azimuth_lo, azimuth_hi = (float(v) for v in scans["azimuth_range_rad"])
azimuth = np.deg2rad(
    np.linspace(azimuth_lo, azimuth_hi, ranges.shape[1], endpoint=True))

frames = {}
for line in (args.episode / "frames.jsonl").read_text(
        encoding="utf-8").splitlines():
    if not line.strip():
        continue
    record = json.loads(line)
    frames[int(record["idx"])] = record

# Dead reckoning from the wheel encoders, exactly what a real odom topic would
# carry.  It drifts badly on its own (M1: 7.7-13 m over 48 m) -- that is what
# the scan match is there to correct.
odom_pose = None
odometry: dict[int, tuple[float, float, float]] = {}
previous_time = None
for idx in sorted(frames):
    record = frames[idx]
    x, y, yaw = record["base_xy_yaw"]
    heading = yaw + math.pi
    if odom_pose is None:
        odom_pose = [float(x), float(y), heading]
        previous_time = float(record["sim_time"])
        odometry[idx] = tuple(odom_pose)
        continue
    dt = float(record["sim_time"]) - previous_time
    previous_time = float(record["sim_time"])
    speed = DRIVE_SIGN * WHEEL_RADIUS * float(record["joints"]["wheel_vel"])
    arc = speed * dt
    swivel = float(record["joints"]["swivel"])
    odom_pose[2] = wrap(odom_pose[2] + YAW_FROM_SWIVEL * math.tan(swivel) * arc)
    odom_pose[0] += arc * math.cos(odom_pose[2])
    odom_pose[1] += arc * math.sin(odom_pose[2])
    odometry[idx] = tuple(odom_pose)

params = AmclParams(
    max_particles=args.particles,
    alpha1=args.alpha1,
    alpha2=args.alpha2,
    alpha3=args.alpha3,
    alpha4=args.alpha4,
    lidar_forward=float(calibration["lidar_forward_m"]),
    lidar_lateral=float(calibration["lidar_lateral_m"]),
    lidar_yaw_offset=math.radians(float(calibration["lidar_yaw_offset_deg"])),
)
likelihood = LikelihoodField(
    occupancy, origin, resolution, params.laser_likelihood_max_dist)
amcl = Amcl(likelihood, params)

usable = [i for i, f in enumerate(frame_index) if int(f) in frames]
first = int(frame_index[usable[0]])
truth_first = frames[first]["base_xy_yaw"]
amcl.initialise((truth_first[0], truth_first[1], truth_first[2] + math.pi))

errors = []
for i in usable:
    idx = int(frame_index[i])
    estimate = amcl.update(odometry[idx], ranges[i], azimuth)
    tx, ty, tyaw = frames[idx]["base_xy_yaw"]
    theading = tyaw + math.pi
    dx, dy = estimate[0] - tx, estimate[1] - ty
    # Split into the vehicle's own axes: "along" is the direction it faces,
    # which in the aisles is the weakly observable one.
    along = dx * math.cos(theading) + dy * math.sin(theading)
    across = -dx * math.sin(theading) + dy * math.cos(theading)
    odom_dx = odometry[idx][0] - tx
    odom_dy = odometry[idx][1] - ty
    errors.append({
        "idx": idx,
        "position": math.hypot(dx, dy),
        "along": along,
        "across": across,
        "heading_deg": math.degrees(abs(wrap(estimate[2] - theading))),
        "odom_position": math.hypot(odom_dx, odom_dy),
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
    "updates": len(errors),
    "particles": args.particles,
    "amcl_position_m": stats("position"),
    "amcl_along_aisle_m": stats("along"),
    "amcl_across_aisle_m": stats("across"),
    "amcl_heading_deg": stats("heading_deg"),
    "odometry_only_position_m": stats("odom_position"),
    "final_amcl_position_m": round(errors[-1]["position"], 4),
    "final_odometry_position_m": round(errors[-1]["odom_position"], 4),
}
print(json.dumps(report, indent=2, ensure_ascii=False))
(args.episode / "amcl_evaluation.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
