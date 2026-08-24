"""One-off diagnostic: where do rear-box occupancy flags fire inside dock segments?

Prints, for a few sample runs, the violating frame poses and the eastern-most
free base x along the dock line, to distinguish real rear contact from the
conservative cell-guard margin firing during legitimate retry backoffs.
"""

import io
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_dock_segments import REAR_BOX, OccupancyMap, wrap  # noqa: E402

occ = OccupancyMap("mesh_occupancy.npz")
for run in ["dt1_seed1072", "dt1_seed2371", "clamp_3941", "batch1_seed8104"]:
    path = os.path.join("runs", run, "frames.jsonl")
    if not os.path.exists(path):
        continue
    frames = []
    with io.open(path, encoding="utf-8") as f:
        for line in f:
            if "004:dock_linear" not in line:
                continue
            rec = json.loads(line)
            sk = (rec.get("atomic_skill") or {}).get("active_skill_id")
            if sk == "004:dock_linear":
                frames.append(rec)
    if not frames:
        continue
    bad = []
    xs = []
    for rec in frames:
        x, y, yaw = (float(v) for v in rec["base_xy_yaw"])
        h = wrap(yaw + math.pi)
        xs.append(x)
        if not occ.pose_is_free(x, y, h, **REAR_BOX):
            bad.append((rec["idx"], round(x, 3), round(y, 3), round(math.degrees(h), 1)))
    print(run, "| dock frames:", len(frames),
          "| base x range:", round(min(xs), 3), "..", round(max(xs), 3))
    print("   violations:", bad[:20])
    y0 = float(frames[0]["base_xy_yaw"][1])
    for xprobe in np.arange(-6.2, -5.2, 0.025):
        if not occ.pose_is_free(float(xprobe), y0, math.pi, **REAR_BOX):
            print(f"   probe along y={y0:.3f}: first blocked base x = {xprobe:.3f} "
                  f"(rear box reaches {xprobe + 0.9:.3f})")
            break
