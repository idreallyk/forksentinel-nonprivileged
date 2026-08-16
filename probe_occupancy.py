"""Dump every collidable prim's world bounds so a costmap can be built offline.

The earlier scene probe kept only rack-like prims, which is enough to pick a
target for rack damage but not enough to plan a path. This one captures
everything with geometry, tagged by whether it obstructs a forklift at driving
height, so the occupancy grid can be built and inspected without Isaac.

    C:\\isaacsim\\python.bat probe_occupancy.py --out occupancy_prims.json
"""

from __future__ import annotations

import argparse
import json
import os

parser = argparse.ArgumentParser()
parser.add_argument("--scene", default=None)
parser.add_argument("--out", default="occupancy_prims.json")
parser.add_argument("--vehicle-height", type=float, default=2.5,
                    help="mast height; anything below this can be hit")
args = parser.parse_args()

COLLECTOR_DIR = r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION"
SCENE = args.scene or os.path.join(COLLECTOR_DIR, "full_warehouse.usd")

from isaacsim import SimulationApp  # noqa: E402

sim = SimulationApp({"headless": True})

import omni.usd  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

omni.usd.get_context().open_stage(SCENE)
for _ in range(60):
    sim.update()
stage = omni.usd.get_context().get_stage()
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])

FLOORISH = ("floor", "ground", "asphalt", "concrete", "road", "decal",
            "line", "paint", "marking")

rows = []
skipped = 0
for prim in Usd.PrimRange(stage.GetPrimAtPath("/World")):
    if not prim.IsA(UsdGeom.Gprim) and not prim.GetChildren():
        continue
    name = prim.GetName()
    lowered = name.lower()
    try:
        rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    except Exception:
        continue
    if rng.IsEmpty():
        continue
    lo, hi = rng.GetMin(), rng.GetMax()
    size = [float(hi[i] - lo[i]) for i in range(3)]
    # a prim only blocks the vehicle if it occupies space below the mast and
    # is not simply the floor plane itself
    is_floor = any(k in lowered for k in FLOORISH) or (
        size[2] < 0.03 and (size[0] > 1.5 or size[1] > 1.5)
    )
    top, bottom = float(hi[2]), float(lo[2])
    blocks = (not is_floor) and top > 0.05 and bottom < args.vehicle_height
    if not blocks:
        skipped += 1
        continue
    # keep only the outermost prim of each subtree: children duplicate bounds
    parent = prim.GetParent()
    if parent and parent.GetPath() != stage.GetPseudoRoot().GetPath():
        try:
            prng = cache.ComputeWorldBound(parent).ComputeAlignedRange()
            if not prng.IsEmpty():
                plo, phi = prng.GetMin(), prng.GetMax()
                same = all(abs(float(plo[i]) - float(lo[i])) < 1e-4
                           and abs(float(phi[i]) - float(hi[i])) < 1e-4
                           for i in range(3))
                if same:
                    continue
        except Exception:
            pass
    rows.append({
        "path": str(prim.GetPath()),
        "name": name,
        "min": [round(float(v), 4) for v in lo],
        "max": [round(float(v), 4) for v in hi],
        "size": [round(v, 4) for v in size],
    })

payload = {
    "schema": "forksentinel_occupancy_prims_v1",
    "scene": SCENE,
    "vehicle_height_m": args.vehicle_height,
    "blocking_prims": len(rows),
    "skipped_non_blocking": skipped,
    "prims": rows,
}
with open(args.out, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, indent=1)

xs = [r["min"][0] for r in rows] + [r["max"][0] for r in rows]
ys = [r["min"][1] for r in rows] + [r["max"][1] for r in rows]
print(f"blocking prims: {len(rows)}   skipped: {skipped}")
if xs:
    print(f"world extent  x [{min(xs):.1f}, {max(xs):.1f}]   "
          f"y [{min(ys):.1f}, {max(ys):.1f}]")
print(f"wrote {args.out}")

sim.close()
