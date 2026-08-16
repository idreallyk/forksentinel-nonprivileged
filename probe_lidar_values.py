"""Check whether the RTX lidar actually sees the warehouse, not just the truck.

The first probe only confirmed the annotators returned arrays of the right
shape; it never looked at the numbers.  A recorded run then produced 88.5%
no-return beams with every valid range pinned between 0.40 and 0.63 m and a
constant 367 beams per frame -- the signature of hitting the forklift's own
body and nothing else.  This reports the range distribution over several
rendered frames, with the vehicle parked at its spawn pose, so the failure can
be localised to warmup, ray range, or scene visibility.

    C:\\isaacsim\\python.bat probe_lidar_values.py
"""

from __future__ import annotations

import json
import os

COLLECTOR_DIR = r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION"
SCENE = os.path.join(COLLECTOR_DIR, "full_warehouse.usd")
LIDAR = "/World/forklift_b_ROS/body/sensors/front_2d_lidar/RPLidar_S2E"

from isaacsim import SimulationApp  # noqa: E402

sim = SimulationApp({"headless": True, "renderer": "RayTracedLighting"})

import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.api import SimulationContext  # noqa: E402

omni.usd.get_context().open_stage(SCENE)
context = SimulationContext(physics_dt=1.0 / 60.0, rendering_dt=1.0 / 60.0)
context.initialize_physics()

render_product = rep.create.render_product(LIDAR, resolution=(1, 1))
flat = rep.AnnotatorRegistry.get_annotator("IsaacComputeRTXLidarFlatScan")
buffer = rep.AnnotatorRegistry.get_annotator("IsaacCreateRTXLidarScanBuffer")
flat.attach([render_product])
buffer.attach([render_product])

context.play()

report: dict = {"lidar": LIDAR, "frames": []}
for index in range(40):
    context.step(render=True)
    if index % 8 != 7:
        continue

    entry: dict = {"step": index + 1}

    data = flat.get_data() or {}
    ranges = np.asarray(data.get("linearDepthData", ()), dtype=np.float32)
    if ranges.size:
        valid = ranges[ranges > 0.05]
        entry["flat"] = {
            "beams": int(ranges.size),
            "no_return_pct": round(100.0 * float((ranges == -1).mean()), 2),
            "valid_beams": int(valid.size),
            "valid_min_m": round(float(valid.min()), 3) if valid.size else None,
            "valid_max_m": round(float(valid.max()), 3) if valid.size else None,
            "beyond_1m": int((ranges > 1.0).sum()),
            "beyond_5m": int((ranges > 5.0).sum()),
        }

    points = np.asarray((buffer.get_data() or {}).get("data", ()), dtype=np.float32)
    if points.size:
        points = points.reshape(-1, 3)
        radius = np.linalg.norm(points[:, :2], axis=1)
        entry["buffer"] = {
            "points": int(points.shape[0]),
            "radius_min_m": round(float(radius.min()), 3),
            "radius_max_m": round(float(radius.max()), 3),
            "beyond_1m": int((radius > 1.0).sum()),
            "beyond_5m": int((radius > 5.0).sum()),
            "z_min_m": round(float(points[:, 2].min()), 3),
            "z_max_m": round(float(points[:, 2].max()), 3),
        }
    report["frames"].append(entry)

with open("lidar_values.json", "w", encoding="utf-8") as handle:
    json.dump(report, handle, indent=2, ensure_ascii=False)

sim.close()
