"""Find what the destination slot can actually receive a pallet on.

The floor placement is blocked: the lift joint bottoms out at -0.150, which
leaves a set-down pallet ~10 mm above its resting height, still on the tines.
Placing onto the first rack beam instead needs three facts this probe reports:

* the lift joint's travel limits (can the mast reach beam height at all);
* every rack surface stacked above the B4 slot column, with its top z;
* the free vertical gap above each of those surfaces.

Run inside Isaac's python; the scene is opened read-only.

    C:\\isaacsim\\python.bat probe_place_geometry.py --out place_geometry.json
"""

from __future__ import annotations

import argparse
import json
import os

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="place_geometry.json")
parser.add_argument("--dst-slot", type=int, default=4)
parser.add_argument("--column-half-width", type=float, default=0.45)
args = parser.parse_args()

COLLECTOR_DIR = r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION"
SCENE = os.path.join(COLLECTOR_DIR, "full_warehouse.usd")

from isaacsim import SimulationApp  # noqa: E402

sim = SimulationApp({"headless": True})

from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402
import omni.usd  # noqa: E402

omni.usd.get_context().open_stage(SCENE)
stage = omni.usd.get_context().get_stage()

# Same slot geometry the collector uses.
SLOT_Y = {n: round(13.68 + (n - 4) * 4.0 / 3, 3) for n in range(1, 13)}
DST_ENV = (4.41, SLOT_Y[args.dst_slot])
dst_x = DST_ENV[0] + 1.60
dst_y = DST_ENV[1] + 1.95

cache = UsdGeom.BBoxCache(
    Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
)

half = float(args.column_half_width)
surfaces = []
for prim in stage.Traverse():
    if not prim.IsA(UsdGeom.Boundable):
        continue
    try:
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    except Exception:
        continue
    if box.IsEmpty():
        continue
    low, high = box.GetMin(), box.GetMax()
    # Keep only geometry that spans the pallet's footprint centre.
    if not (low[0] - half <= dst_x <= high[0] + half):
        continue
    if not (low[1] - half <= dst_y <= high[1] + half):
        continue
    if high[2] > 4.0 or high[2] < 0.0:
        continue
    surfaces.append({
        "path": str(prim.GetPath()),
        "type": prim.GetTypeName(),
        "x": [round(float(low[0]), 4), round(float(high[0]), 4)],
        "y": [round(float(low[1]), 4), round(float(high[1]), 4)],
        "z": [round(float(low[2]), 4), round(float(high[2]), 4)],
        "top_z": round(float(high[2]), 4),
        "has_collision": bool(prim.HasAPI(UsdPhysics.CollisionAPI)),
    })

surfaces.sort(key=lambda item: item["top_z"])

# Vertical gap above each candidate top surface, so a placement height can be
# chosen that actually clears the next level.
for index, item in enumerate(surfaces):
    above = [other["z"][0] for other in surfaces if other["z"][0] > item["top_z"]]
    item["clear_above_m"] = (
        round(min(above) - item["top_z"], 4) if above else None
    )

report = {
    "scene": SCENE,
    "destination_world_xy": [round(dst_x, 4), round(dst_y, 4)],
    "column_half_width_m": half,
    "surfaces": surfaces,
}

with open(args.out, "w", encoding="utf-8") as handle:
    json.dump(report, handle, indent=2, ensure_ascii=False)

print(f"destination column ({dst_x:.3f}, {dst_y:.3f}); {len(surfaces)} surfaces")
for item in surfaces:
    print(
        f"  top_z={item['top_z']:7.3f}  clear_above={item['clear_above_m']}  "
        f"collision={item['has_collision']}  {item['path']}"
    )
print(f"wrote {args.out}")

sim.close()
