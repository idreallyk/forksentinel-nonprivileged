"""Inventory the ROS 2 OmniGraphs already authored on the forklift.

The collector deactivates every one of them so their publishers do not fight
its in-process step() control.  For a Nav2-driven run they have to come back,
so this reports what each graph would publish or subscribe and under which
topic -- the interface Nav2 on the WSL side actually sees.

Nothing is enabled here; the stage is opened read-only.

    C:\\isaacsim\\python.bat probe_ros2_graphs.py
"""

from __future__ import annotations

import json
import os

COLLECTOR_DIR = r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION"
SCENE = os.path.join(COLLECTOR_DIR, "full_warehouse.usd")
FORKLIFT = "/World/forklift_b_ROS"

from isaacsim import SimulationApp  # noqa: E402

sim = SimulationApp({"headless": True})

from pxr import Usd  # noqa: E402
import omni.usd  # noqa: E402

omni.usd.get_context().open_stage(SCENE)
stage = omni.usd.get_context().get_stage()

INTERESTING = (
    "topicname", "topicName", "nodenamespace", "nodeNamespace",
    "framename", "frameId", "frameid", "queuesize", "type",
    "chassisframeid", "odomframeid", "targetprim",
)

graphs: dict = {}
for prim in stage.Traverse():
    path = str(prim.GetPath())
    if not (path.startswith(FORKLIFT) or path.startswith("/World/ROS")):
        continue
    type_name = str(prim.GetTypeName())
    if type_name not in ("OmniGraph", "OmniGraphNode"):
        continue
    if type_name == "OmniGraph":
        graphs.setdefault(path, {"active": bool(prim.IsActive()), "nodes": []})
        continue

    owner = path.rsplit("/", 1)[0]
    while owner and owner not in graphs:
        parent = stage.GetPrimAtPath(owner)
        if parent and str(parent.GetTypeName()) == "OmniGraph":
            graphs.setdefault(
                owner, {"active": bool(parent.IsActive()), "nodes": []})
            break
        owner = owner.rsplit("/", 1)[0] if "/" in owner else ""
    if owner not in graphs:
        continue

    node: dict = {"node": path.rsplit("/", 1)[-1]}
    node_type = prim.GetAttribute("node:type")
    if node_type and node_type.Get():
        node["node_type"] = str(node_type.Get())
    for attribute in prim.GetAttributes():
        name = attribute.GetName()
        short = name.rsplit(":", 1)[-1]
        if short.lower() not in {key.lower() for key in INTERESTING}:
            continue
        value = attribute.Get()
        if value in (None, ""):
            continue
        node[short] = str(value)
    graphs[owner]["nodes"].append(node)

report = {
    "scene": SCENE,
    "note": "graphs are active in the asset; the collector disables them per run",
    "graphs": graphs,
}
with open("ros2_graphs.json", "w", encoding="utf-8") as handle:
    json.dump(report, handle, indent=2, ensure_ascii=False)

sim.close()
