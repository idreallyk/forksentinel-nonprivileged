"""Report the forklift lift joint's authored travel limits.

The floor set-down fails because the mast bottoms out ~10 mm too high.  Before
choosing between "place on a rack beam" and "extend the joint", we need the
authored range: the beam option is only viable if the mast can reach ~1.16 m.

    C:\\isaacsim\\python.bat probe_lift_limits.py
"""

from __future__ import annotations

import os

COLLECTOR_DIR = r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION"
SCENE = os.path.join(COLLECTOR_DIR, "full_warehouse.usd")

from isaacsim import SimulationApp  # noqa: E402

sim = SimulationApp({"headless": True})

from pxr import Usd, UsdPhysics  # noqa: E402
import omni.usd  # noqa: E402

omni.usd.get_context().open_stage(SCENE)
stage = omni.usd.get_context().get_stage()

root = stage.GetPrimAtPath("/World/forklift_b_ROS")
report = {"forklift_prim_valid": bool(root and root.IsValid()), "joints": []}

for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
    if not prim.IsA(UsdPhysics.PrismaticJoint):
        continue
    joint = UsdPhysics.PrismaticJoint(prim)
    report["joints"].append({
        "path": str(prim.GetPath()),
        "axis": str(joint.GetAxisAttr().Get()),
        "lower": joint.GetLowerLimitAttr().Get(),
        "upper": joint.GetUpperLimitAttr().Get(),
    })

# stdout is swallowed under this launcher, so the report has to land on disk.
import json  # noqa: E402

with open("lift_limits.json", "w", encoding="utf-8") as handle:
    json.dump(report, handle, indent=2)

sim.close()
