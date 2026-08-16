"""Replay the head on a recorded dock and compare it with geometric truth.

The closed-loop run reported the head's own numbers, which cannot tell us
whether the head was wrong or the wiring was.  The episode recorded both the
ego depth frames and the true pose at each of them, so the two can be scored
against each other after the fact -- with truth computed the same way the
expert computes it, from the fork-tip centre rather than the base origin.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent

FORK_TIP = 2.146  # base origin to tine tip, along -X of the body frame


def tip_lateral(base_xy_yaw, line_y: float, direction: float) -> tuple[float, float]:
    """Fork-tip cross-track and heading error, the expert's controlled pose."""
    x, y, yaw = base_xy_yaw
    heading = yaw + math.pi
    tip_y = y + FORK_TIP * math.sin(heading)
    heading_error = math.atan2(math.sin(direction - heading),
                               math.cos(direction - heading))
    return tip_y - line_y, heading_error


def tip_longitudinal(base_xy_yaw, pallet_x: float) -> float:
    """Insertion-axis distance, the quantity the stop test is taken on.

    Pickup insertion axis is [-1, 0] in world terms, so e_long grows as the
    tines advance westward into the pallet.
    """
    x, _y, yaw = base_xy_yaw
    tip_x = x + FORK_TIP * math.cos(yaw + math.pi)
    return pallet_x - tip_x


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="runs/depthdock2")
    parser.add_argument("--skill", default="004:dock_linear")
    parser.add_argument("--line-y", type=float, default=15.628233253665396)
    parser.add_argument("--direction", type=float, default=math.pi)
    args = parser.parse_args()

    from depth_pose_head import DepthPoseHead
    head = DepthPoseHead(HERE / "pose_head_isaac.pt")

    run = (HERE / args.run).resolve()
    rows = []
    with open(run / "frames.jsonl", encoding="utf-8") as handle:
        for line in handle:
            frame = json.loads(line)
            skill = (frame.get("atomic_skill") or {}).get("active_skill_id")
            if skill == args.skill:
                rows.append(frame)
    if not rows:
        raise SystemExit(f"no frames tagged {args.skill} in {run}")

    records = []
    for frame in rows:
        path = run / "ego" / "depth" / f"{frame['idx']:06d}.png"
        if not path.is_file():
            continue
        depth = np.asarray(Image.open(path), dtype=np.float32) / 1000.0
        estimate = head.predict(depth)
        if estimate is None:
            continue
        truth_lat, truth_heading_error = tip_lateral(
            frame["base_xy_yaw"], args.line_y, args.direction)
        records.append({
            "idx": frame["idx"],
            "x": frame["base_xy_yaw"][0],
            "pred_e_lat_mm": estimate["e_lat_m"] * 1e3,
            "truth_tip_lat_mm": truth_lat * 1e3,
            "pred_e_yaw_deg": math.degrees(estimate["e_yaw_rad"]),
            # The policy form is steer = k*e_lat - k*e_yaw against the expert's
            # steer = k*tip_error + k*heading_error, so e_yaw is the negated
            # heading error.  Print it that way to compare like with like.
            "truth_e_yaw_deg": -math.degrees(truth_heading_error),
            "pred_e_long_m": estimate["e_long_m"],
        })

    lat_err = np.array([r["pred_e_lat_mm"] - r["truth_tip_lat_mm"] for r in records])
    yaw_err = np.array([r["pred_e_yaw_deg"] - r["truth_e_yaw_deg"] for r in records])
    pred_lat = np.array([r["pred_e_lat_mm"] for r in records])
    truth_lat = np.array([r["truth_tip_lat_mm"] for r in records])

    print(f"{'idx':>6} {'x':>8} {'pred_lat':>9} {'truth_lat':>10} "
          f"{'pred_yaw':>9} {'truth_yaw':>10} {'e_long':>8}")
    for r in records:
        print(f"{r['idx']:6d} {r['x']:8.3f} {r['pred_e_lat_mm']:9.2f} "
              f"{r['truth_tip_lat_mm']:10.2f} {r['pred_e_yaw_deg']:9.3f} "
              f"{r['truth_e_yaw_deg']:10.3f} {r['pred_e_long_m']:8.3f}")

    print(json.dumps({
        "frames": len(records),
        "e_lat_rmse_mm": round(float(np.sqrt((lat_err ** 2).mean())), 3),
        "e_lat_bias_mm": round(float(lat_err.mean()), 3),
        "e_yaw_rmse_deg": round(float(np.sqrt((yaw_err ** 2).mean())), 4),
        "e_yaw_bias_deg": round(float(yaw_err.mean()), 4),
        # A sign error shows up as a strong negative correlation and a slope
        # near -1; an accuracy problem shows up as a positive slope off 1.
        "lat_correlation": round(float(np.corrcoef(pred_lat, truth_lat)[0, 1]), 4),
        "lat_slope_pred_on_truth": round(float(
            np.polyfit(truth_lat, pred_lat, 1)[0]), 4),
    }, indent=2))


if __name__ == "__main__":
    main()
