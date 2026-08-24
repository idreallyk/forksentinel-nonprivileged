"""Measure coach-trajectory limits on the row-3 pickup set."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION\episodes_pickup_r3")


def wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def errors(frame: dict) -> tuple[float, float]:
    priv = frame["privileged_sim"]
    tip_y = float(priv["fork_tips"]["center_xy"][1])
    pallet_y = float(priv["pallet_pose"]["position"][1])
    yaw = float(priv["forklift_pose"][2])
    return (tip_y - pallet_y) * 1000.0, math.degrees(wrap(yaw))


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round((len(ordered) - 1) * q)))]


def main() -> None:
    planned_lat, planned_yaw = [], []
    by_diff = defaultdict(list)
    insert_lat, insert_yaw = [], []
    start_lat, start_yaw = [], []
    phases = defaultdict(int)
    episodes = 0
    for episode in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        meta_path = episode / "meta.json"
        frames_path = episode / "frames.jsonl"
        if not meta_path.is_file() or not frames_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("status") != "success":
            continue
        pert = meta.get("initial_perturbation") or {}
        lat = abs(float(pert.get("planned_lateral_offset_m") or 0.0)) * 1000.0
        yaw = abs(float(pert.get("planned_yaw_offset_deg") or 0.0))
        planned_lat.append(lat)
        planned_yaw.append(yaw)
        by_diff[pert.get("difficulty", "?")].append((lat, yaw))
        episodes += 1
        first_insert = True
        first_start = True
        with frames_path.open(encoding="utf-8") as stream:
            for line in stream:
                frame = json.loads(line)
                phase = frame.get("phase") or ""
                phases[phase] += 1
                e_lat, e_yaw = errors(frame)
                if first_start and phase.startswith("coarse"):
                    start_lat.append(abs(e_lat))
                    start_yaw.append(abs(e_yaw))
                    first_start = False
                if first_insert and phase == "insert_forks":
                    insert_lat.append(abs(e_lat))
                    insert_yaw.append(abs(e_yaw))
                    first_insert = False

    def report(name: str, values: list[float], unit: str) -> None:
        if not values:
            print(f"{name}: none")
            return
        print(f"{name}: n={len(values)}  min={min(values):.1f}  "
              f"p50={percentile(values, 0.5):.1f}  p95={percentile(values, 0.95):.1f}  "
              f"max={max(values):.1f} {unit}")

    print(f"successful episodes: {episodes}")
    print("\nplanned spawn (coach start)")
    report("  |lat|", planned_lat, "mm")
    report("  |yaw|", planned_yaw, "deg")
    for difficulty, rows in sorted(by_diff.items()):
        lats = [r[0] for r in rows]
        yaws = [r[1] for r in rows]
        print(f"  {difficulty:8} n={len(rows):3}  lat {min(lats):.1f}-{max(lats):.1f} mm  "
              f"yaw {min(yaws):.1f}-{max(yaws):.1f} deg")
    print("\nfirst coarse-align frame")
    report("  |lat|", start_lat, "mm")
    report("  |yaw|", start_yaw, "deg")
    print("\nfirst insert_forks frame (after align + lower)")
    report("  |lat|", insert_lat, "mm")
    report("  |yaw|", insert_yaw, "deg")
    print("\nphases:", dict(phases))


if __name__ == "__main__":
    main()
