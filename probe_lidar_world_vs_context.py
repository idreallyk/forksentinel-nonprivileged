"""Bisect why the lidar reads correctly in a probe but freezes in the run.

Eight attempts inside the collector -- varying attach timing, render-product
rebuilds, render cadence, ROS graphs and timeline play -- all returned a frozen
first frame showing only the truck's own body (max range 0.6-1.3 m, constant
beam count).  The standalone probe on the same sensor reads 0.9-30 m.

The probe and the run differ in many ways at once.  This isolates one: the
probe drives the sim with SimulationContext, the collector uses World.  Both
paths are exercised here on the same untouched scene, with identical attach
order (create render product, attach, play, step), and the range distribution
is reported for each.

    C:\\isaacsim\\python.bat probe_lidar_world_vs_context.py
"""

from __future__ import annotations

import json
import os

COLLECTOR_DIR = r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION"
SCENE = os.path.join(COLLECTOR_DIR, "full_warehouse.usd")
LIDAR = "/World/forklift_b_ROS/body/sensors/front_2d_lidar/RPLidar_S2E"
DT = 1.0 / 60.0

from isaacsim import SimulationApp  # noqa: E402

sim = SimulationApp({"headless": True, "renderer": "RayTracedLighting"})

import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402

omni.usd.get_context().open_stage(SCENE)


def summarise(ranges: np.ndarray) -> dict:
    valid = ranges[ranges > 0.05]
    return {
        "beams": int(ranges.size),
        "valid": int(valid.size),
        "min_m": round(float(valid.min()), 3) if valid.size else None,
        "max_m": round(float(valid.max()), 3) if valid.size else None,
        "beyond_5m": int((ranges > 5.0).sum()),
    }


def run(driver: str) -> dict:
    """Exercise one driver; identical ordering in both branches."""
    if driver == "SimulationContext":
        from isaacsim.core.api import SimulationContext

        engine = SimulationContext(physics_dt=DT, rendering_dt=DT)
        engine.initialize_physics()
        step = lambda: engine.step(render=True)  # noqa: E731
        play = engine.play
    else:
        from isaacsim.core.api import World

        engine = World(stage_units_in_meters=1.0, physics_dt=DT, rendering_dt=DT)
        engine.reset()
        step = lambda: engine.step(render=True)  # noqa: E731
        import omni.timeline

        play = omni.timeline.get_timeline_interface().play

    product = rep.create.render_product(LIDAR, resolution=(1, 1))
    annotator = rep.AnnotatorRegistry.get_annotator("IsaacComputeRTXLidarFlatScan")
    annotator.attach([product])
    play()

    frames = []
    for index in range(60):
        step()
        if index in (19, 39, 59):
            data = annotator.get_data() or {}
            ranges = np.asarray(data.get("linearDepthData", ()), dtype=np.float32)
            frames.append(
                {"step": index + 1, **(summarise(ranges) if ranges.size else {"empty": True})}
            )
    annotator.detach()
    return {"driver": driver, "frames": frames}


report = {"scene": SCENE, "results": []}
for driver in ("SimulationContext", "World"):
    try:
        report["results"].append(run(driver))
    except Exception as exc:  # noqa: BLE001
        report["results"].append({"driver": driver, "error": repr(exc)})

with open("lidar_world_vs_context.json", "w", encoding="utf-8") as handle:
    json.dump(report, handle, indent=2, ensure_ascii=False)

sim.close()
