"""Inventory the forklift's own sensors, which the collector disables.

A non-privileged run cannot use get_pose(); it has to come from whatever the
vehicle actually carries.  The collector deactivates front/right/left_hawk and
ros_lidars to stop their OmniGraphs fighting script control, but the prims are
still in the asset.  This reports what they are and where they sit, so a
sensor-driven pipeline can be scoped against real hardware rather than guesses.

    C:\\isaacsim\\python.bat probe_onboard_sensors.py
"""

from __future__ import annotations

import json
import os

COLLECTOR_DIR = r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION"
SCENE = os.path.join(COLLECTOR_DIR, "full_warehouse.usd")
FORKLIFT = "/World/forklift_b_ROS"

from isaacsim import SimulationApp  # noqa: E402

sim = SimulationApp({"headless": True})

from pxr import Usd, UsdGeom  # noqa: E402
import omni.usd  # noqa: E402

omni.usd.get_context().open_stage(SCENE)
stage = omni.usd.get_context().get_stage()

cache = UsdGeom.XformCache()
root = stage.GetPrimAtPath(FORKLIFT)

report = {"forklift": FORKLIFT, "sensors": []}
for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
    type_name = str(prim.GetTypeName())
    name = prim.GetName().lower()
    looks_like_sensor = (
        type_name == "Camera"
        or "lidar" in name
        or "hawk" in name
        or "imu" in name
        or "camera" in name
    )
    if not looks_like_sensor:
        continue
    matrix = cache.GetLocalToWorldTransform(prim)
    translation = matrix.ExtractTranslation()
    entry = {
        "path": str(prim.GetPath()),
        "type": type_name,
        "active": bool(prim.IsActive()),
        "world_xyz": [round(float(v), 4) for v in translation],
    }
    if type_name == "Camera":
        camera = UsdGeom.Camera(prim)
        entry["focal_length"] = float(camera.GetFocalLengthAttr().Get() or 0.0)
        entry["horizontal_aperture"] = float(
            camera.GetHorizontalApertureAttr().Get() or 0.0)
        entry["vertical_aperture"] = float(
            camera.GetVerticalApertureAttr().Get() or 0.0)
    report["sensors"].append(entry)

report["sensors"].sort(key=lambda item: item["path"])
with open("onboard_sensors.json", "w", encoding="utf-8") as handle:
    json.dump(report, handle, indent=2, ensure_ascii=False)

sim.close()
