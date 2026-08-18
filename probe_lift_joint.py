"""Find the lift joint's prim path and its authored travel limits.

Lists every prismatic joint under the forklift with its limits.  The runner
binds ``{FORKLIFT}/lift_joint`` from this measurement -- the joint sits
directly under the articulation root, not under a lift_joints/ group.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from isaacsim import SimulationApp  # noqa: E402

_app = SimulationApp({"headless": True})

from pxr import Usd, UsdPhysics  # noqa: E402
import omni.usd  # noqa: E402

HERE = Path(__file__).resolve().parent
COLLECTOR = Path(os.environ.get(
    "FORKSENTINEL_COLLECTOR_DIR",
    r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION"))
FORKLIFT = "/World/forklift_b_ROS"


def main() -> None:
    scene = COLLECTOR / "full_warehouse.usd"
    if not scene.is_file():
        raise SystemExit(f"scene not found: {scene}")

    omni.usd.get_context().open_stage(str(scene))
    for _ in range(20):
        _app.update()
    stage = omni.usd.get_context().get_stage()

    rows = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not path.startswith(FORKLIFT):
            continue
        type_name = str(prim.GetTypeName())
        if "Joint" not in type_name:
            continue
        entry = {"path": path, "type": type_name}
        if type_name == "PhysicsPrismaticJoint":
            joint = UsdPhysics.PrismaticJoint(prim)
            entry["axis"] = str(joint.GetAxisAttr().Get())
            entry["lower"] = joint.GetLowerLimitAttr().Get()
            entry["upper"] = joint.GetUpperLimitAttr().Get()
        rows.append(entry)

    report = HERE / "runs" / "lift_joint.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({"scene": str(scene), "joints": rows},
                                 indent=1), encoding="utf-8")
    _app.close()


if __name__ == "__main__":
    main()
