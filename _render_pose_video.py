"""Top-down video from frames.jsonl when a run has no camera images."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

COLORS = {
    "nav_to_pose": (90, 200, 255),
    "set_fork_height": (170, 170, 170),
    "dock_linear": (120, 235, 130),
}


def main() -> None:
    run = Path(sys.argv[1]).resolve()
    frames = [json.loads(line) for line in
              (run / "frames.jsonl").read_text(encoding="utf-8").splitlines()
              if line.strip()]
    xy = np.array([frame["base_xy_yaw"][:2] for frame in frames], np.float32)
    cargo = np.array(frames[0]["cargo_xyz"][:2], np.float32)
    pad = 2.5
    min_x, min_y = xy.min(0) - pad
    max_x, max_y = xy.max(0) + pad
    min_x = min(min_x, cargo[0] - 1)
    max_x = max(max_x, cargo[0] + 1)
    min_y = min(min_y, cargo[1] - 1)
    max_y = max(max_y, cargo[1] + 1)
    ppm = 40
    width = int((max_x - min_x) * ppm) + 1
    height = int((max_y - min_y) * ppm) + 1
    banner = 72
    out = run / "video_trajectory.mp4"
    writer = cv2.VideoWriter(
        str(out), cv2.VideoWriter_fourcc(*"mp4v"), 15, (width, height + banner))

    def to_px(point):
        return (int((point[0] - min_x) * ppm),
                int((max_y - point[1]) * ppm))

    trail = []
    stride = max(1, len(frames) // 900)
    for frame in frames[::stride]:
        canvas = np.full((height + banner, width, 3), 22, np.uint8)
        canvas[:height] = (18, 18, 18)
        cv2.circle(canvas, to_px(cargo), 7, (80, 80, 220), -1)
        skill = ((frame.get("atomic_skill") or {}).get("active_skill") or "-")
        skill_id = ((frame.get("atomic_skill") or {}).get("active_skill_id")
                    or "-")
        color = COLORS.get(skill, (180, 180, 180))
        x, y, yaw = frame["base_xy_yaw"]
        trail.append((to_px((x, y)), color))
        for first, second in zip(trail, trail[1:]):
            cv2.line(canvas, first[0], second[0], first[1], 2, cv2.LINE_AA)
        px, py = to_px((x, y))
        heading = yaw + math.pi
        tip = (int(px + 28 * math.cos(heading)),
               int(py - 28 * math.sin(heading)))
        cv2.arrowedLine(canvas, (px, py), tip, color, 2, cv2.LINE_AA,
                        tipLength=0.35)
        cv2.circle(canvas, (px, py), 4, color, -1)
        canvas[height:] = (28, 28, 28)
        cv2.putText(canvas, skill_id, (12, height + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2,
                    cv2.LINE_AA)
        detail = (f"t={frame['sim_time']:6.1f}s  pose=({x:+.2f},{y:+.2f})  "
                  f"hdg={math.degrees(heading):+.1f}  "
                  f"lift={frame['lift_height']:+.3f}")
        cv2.putText(canvas, detail, (12, height + 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1,
                    cv2.LINE_AA)
        writer.write(canvas)
    writer.release()
    print(out, out.stat().st_size)


if __name__ == "__main__":
    main()
