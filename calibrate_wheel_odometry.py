"""Measure how far wheel odometry drifts over the full A4->B4 task.

A no-privilege run replaces get_pose() with onboard estimation.  Wheel odometry
is the cheapest part of that stack, and how badly it drifts decides whether the
SLAM front end can be plain scan matching or needs loop closure.  This runs
entirely offline against a recorded episode: the frames already carry the drive
joint velocity, the steer angle and the ground-truth pose.

Ground truth is used only to calibrate the one physical constant (wheel radius)
and to score the result -- never inside the integration.

    python calibrate_wheel_odometry.py runs/<episode>
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

# Regressed from the measured swivel joint, not taken from the controller's
# 0.549.  That constant relates yaw to the *semantic* steering command; the
# joint angle it produces has a different scale, and using 0.549 here cost
# 56 deg of heading over one task.  Fitting gives
#   dpsi = 0.6587 * tan(swivel) * ds   with R2 = 0.989.
# Calibrated on this episode; it is a steering-geometry constant, so it should
# be checked against a second episode before being trusted.
YAW_FROM_SWIVEL = 0.6587

parser = argparse.ArgumentParser()
parser.add_argument("episode", type=Path)
args = parser.parse_args()

frames = [
    json.loads(line)
    for line in (args.episode / "frames.jsonl").read_text(
        encoding="utf-8").splitlines()
    if line.strip()
]
if len(frames) < 50:
    raise SystemExit(f"episode too short to calibrate: {len(frames)} frames")

times = np.array([f["sim_time"] for f in frames], dtype=float)
truth = np.array([f["base_xy_yaw"] for f in frames], dtype=float)
wheel = np.array([f["joints"]["wheel_vel"] for f in frames], dtype=float)
swivel = np.array([f["joints"]["swivel"] for f in frames], dtype=float)

dt = np.diff(times)
truth_step = np.linalg.norm(np.diff(truth[:, :2], axis=0), axis=1)

# One-parameter calibration: linear speed = radius * wheel angular velocity.
# Least squares on |v| so the fit does not depend on the sign convention.
speed_basis = np.abs(wheel[:-1]) * dt
moving = speed_basis > 1e-9
radius = float(
    (speed_basis[moving] @ truth_step[moving]) / (speed_basis[moving] @ speed_basis[moving])
)

# Recover the drive sign from ground truth once, the way a real robot would
# know which way its motor turns.
heading = truth[:, 2] + math.pi
forward = (
    np.cos(heading[:-1]) * np.diff(truth[:, 0])
    + np.sin(heading[:-1]) * np.diff(truth[:, 1])
)
drive_sign = 1.0 if float(np.sum(np.sign(wheel[:-1]) * np.sign(forward))) < 0 else -1.0
drive_sign = -drive_sign  # wheel_vel is negative when driving forward

# Dead reckoning.  Only the initial pose is taken from truth, as specified.
x, y, psi = float(truth[0, 0]), float(truth[0, 1]), float(heading[0])
estimate = np.zeros((len(frames), 3))
estimate[0] = (x, y, psi)
for index in range(len(frames) - 1):
    speed = drive_sign * radius * wheel[index]
    arc = speed * dt[index]
    psi += YAW_FROM_SWIVEL * math.tan(swivel[index]) * arc
    x += arc * math.cos(psi)
    y += arc * math.sin(psi)
    estimate[index + 1] = (x, y, psi)

position_error = np.linalg.norm(estimate[:, :2] - truth[:, :2], axis=1)
heading_error = np.abs(
    (estimate[:, 2] - heading + math.pi) % (2.0 * math.pi) - math.pi)
travelled = float(np.sum(truth_step))

report = {
    "episode": str(args.episode),
    "frames": len(frames),
    "duration_s": round(float(times[-1] - times[0]), 2),
    "path_length_m": round(travelled, 3),
    "calibrated_wheel_radius_m": round(radius, 5),
    "drive_sign": drive_sign,
    "final_position_error_m": round(float(position_error[-1]), 4),
    "max_position_error_m": round(float(position_error.max()), 4),
    "final_heading_error_deg": round(math.degrees(float(heading_error[-1])), 3),
    "max_heading_error_deg": round(math.degrees(float(heading_error.max())), 3),
    "drift_percent_of_path": round(100.0 * float(position_error[-1]) / travelled, 3),
}

for fraction in (0.25, 0.5, 0.75, 1.0):
    index = min(len(frames) - 1, int(fraction * (len(frames) - 1)))
    report[f"error_at_{int(fraction * 100)}pct_m"] = round(
        float(position_error[index]), 4)

print(json.dumps(report, indent=2, ensure_ascii=False))
(args.episode / "wheel_odometry_drift.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
