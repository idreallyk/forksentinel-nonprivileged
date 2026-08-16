"""Check that the forklift's own 2D lidar can be read in-process.

A no-privilege run needs onboard sensing instead of get_pose(), and the
RPLidar_S2E at z=1.502 is the one sensor that stays above the carried pallet.
The collector disables the ``ros_lidars`` OmniGraph so its publishers do not
fight script control, so the scan has to be pulled directly off a render
product annotator rather than over ROS.

This probe only establishes feasibility and the data shape: it steps physics a
few frames and reports what comes back.

    C:\\isaacsim\\python.bat probe_lidar_readout.py
"""

from __future__ import annotations

import json
import os

COLLECTOR_DIR = r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION"
SCENE = os.path.join(COLLECTOR_DIR, "full_warehouse.usd")
LIDAR = "/World/forklift_b_ROS/body/sensors/front_2d_lidar/RPLidar_S2E"

from isaacsim import SimulationApp  # noqa: E402

sim = SimulationApp({"headless": True})

import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.api import SimulationContext  # noqa: E402

report: dict = {"lidar_prim": LIDAR}

omni.usd.get_context().open_stage(SCENE)
stage = omni.usd.get_context().get_stage()
prim = stage.GetPrimAtPath(LIDAR)
report["prim_valid"] = bool(prim and prim.IsValid())
report["prim_type"] = str(prim.GetTypeName()) if prim else None

context = SimulationContext(physics_dt=1.0 / 60.0, rendering_dt=1.0 / 60.0)
context.initialize_physics()

# Names as registered by Isaac 5.1.  IsaacComputeRTXLidarFlatScan is the 2D
# LaserScan-shaped output a planar SLAM front end wants; the scan buffer is the
# full point cloud and is kept here only to confirm both paths work.
annotator_names = [
    "IsaacComputeRTXLidarFlatScan",
    "IsaacCreateRTXLidarScanBuffer",
]

try:
    render_product = rep.create.render_product(LIDAR, resolution=(1, 1))
    report["render_product"] = str(render_product)
except Exception as exc:  # noqa: BLE001
    report["render_product_error"] = repr(exc)
    render_product = None

report["annotators"] = {}
if render_product is not None:
    for name in annotator_names:
        try:
            annotator = rep.AnnotatorRegistry.get_annotator(name)
            annotator.attach([render_product])
        except Exception as exc:  # noqa: BLE001
            report["annotators"][name] = {"attach_error": repr(exc)}
            continue

        for _ in range(12):
            context.step(render=True)

        try:
            data = annotator.get_data()
        except Exception as exc:  # noqa: BLE001
            report["annotators"][name] = {"get_data_error": repr(exc)}
            continue

        summary: dict = {"keys": sorted(map(str, data.keys()))
                         if hasattr(data, "keys") else str(type(data))}
        for key in ("data", "pointCloudData", "distance", "azimuth"):
            value = data.get(key) if hasattr(data, "get") else None
            if value is None:
                continue
            summary[key] = {
                "shape": list(getattr(value, "shape", [])),
                "dtype": str(getattr(value, "dtype", "")),
            }
            try:
                summary[key]["finite_count"] = int((value == value).sum())
            except Exception:  # noqa: BLE001
                pass
        report["annotators"][name] = summary

with open("lidar_readout.json", "w", encoding="utf-8") as handle:
    json.dump(report, handle, indent=2, ensure_ascii=False)

sim.close()
