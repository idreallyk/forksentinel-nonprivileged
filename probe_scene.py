"""Scene discovery for anomaly injection. Run once inside Isaac's python.

Dumps everything the anomaly injector needs to know before it can be written:
which rack prims exist and where they are, whether human/character assets are
reachable, what the drive corridor looks like, and which prims already carry
physics APIs. Writes a JSON report; changes nothing in the scene.

    C:\\isaacsim\\python.bat probe_scene.py --out scene_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--scene", default=None, help="defaults to the collector's full_warehouse.usd")
parser.add_argument("--out", default="scene_report.json")
parser.add_argument("--headless", action="store_true", default=True)
args = parser.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
COLLECTOR_DIR = r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION"
SCENE = args.scene or os.path.join(COLLECTOR_DIR, "full_warehouse.usd")

from isaacsim import SimulationApp  # noqa: E402

sim = SimulationApp({"headless": True, "renderer": "RayTracedLighting"})

import omni.usd  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics, Gf  # noqa: E402

omni.usd.get_context().open_stage(SCENE)
for _ in range(60):
    sim.update()
stage = omni.usd.get_context().get_stage()
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])


def bounds(prim):
    try:
        rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if rng.IsEmpty():
            return None
        lo, hi = rng.GetMin(), rng.GetMax()
        return {
            "min": [round(float(v), 4) for v in lo],
            "max": [round(float(v), 4) for v in hi],
            "size": [round(float(hi[i] - lo[i]), 4) for i in range(3)],
            "center": [round(float((lo[i] + hi[i]) / 2), 4) for i in range(3)],
        }
    except Exception:
        return None


def apis(prim):
    out = []
    for name, api in (
        ("RigidBody", UsdPhysics.RigidBodyAPI),
        ("Collision", UsdPhysics.CollisionAPI),
        ("Mass", UsdPhysics.MassAPI),
    ):
        try:
            if api.Get(stage, prim.GetPath()):
                out.append(name)
        except Exception:
            pass
    return out


report = {"scene": SCENE, "stage_root_children": [], "racks": [], "candidates": {}}

root = stage.GetPrimAtPath("/World/full_warehouse")
if not root or not root.IsValid():
    print("!! /World/full_warehouse not found; listing /World instead")
    root = stage.GetPrimAtPath("/World")

report["stage_root_children"] = [
    p.GetName() for p in stage.GetPrimAtPath("/World").GetChildren()
]

# ---------------------------------------------------------------- racks
# The collector skips prims whose name contains "rack" when it clears cargo,
# so rack geometry is authored as named children. Enumerate them with bounds
# so the injector can pick an upright or beam to displace.
rack_like = ("rack", "shelf", "beam", "upright", "pillar", "frame")
for prim in Usd.PrimRange(root):
    name = prim.GetName().lower()
    if not any(k in name for k in rack_like):
        continue
    b = bounds(prim)
    if b is None:
        continue
    report["racks"].append({
        "path": str(prim.GetPath()),
        "name": prim.GetName(),
        "type": prim.GetTypeName(),
        "instanceable": bool(prim.IsInstanceable()),
        "children": len(prim.GetChildren()),
        "physics_apis": apis(prim),
        **b,
    })
report["racks"].sort(key=lambda r: (r["center"][0], r["center"][1]))
print(f"rack-like prims: {len(report['racks'])}")

# ------------------------------------------------------- floor / corridor
floors = []
for prim in Usd.PrimRange(root):
    n = prim.GetName().lower()
    if not any(k in n for k in ("floor", "ground", "asphalt", "concrete")):
        continue
    b = bounds(prim)
    if b and b["size"][0] > 2 and b["size"][1] > 2:
        floors.append({"path": str(prim.GetPath()), **b})
report["floors"] = floors[:20]
print(f"floor prims: {len(floors)}")

# ------------------------------------------------------- character assets
# A pedestrian anomaly needs a prim a VLM will actually read as a person.
asset_root_candidates = []
try:
    from isaacsim.storage.native import get_assets_root_path
    asset_root_candidates.append(get_assets_root_path())
except Exception:
    try:
        from omni.isaac.nucleus import get_assets_root_path
        asset_root_candidates.append(get_assets_root_path())
    except Exception:
        pass
local_assets = os.path.join(COLLECTOR_DIR, "assets", "Isaac").replace("\\", "/")
if os.path.isdir(local_assets):
    asset_root_candidates.append(local_assets)

people = {}
for base in [c for c in asset_root_candidates if c]:
    for rel in ("Isaac/People/Characters", "People/Characters",
                "Isaac/Props/Mounts", "Isaac/People"):
        url = f"{base.rstrip('/')}/{rel}"
        if url.startswith(("omniverse://", "http")):
            people[url] = "remote (verify by listing in the Content browser)"
        else:
            people[url] = "present" if os.path.isdir(url) else "missing"
report["asset_roots"] = [c for c in asset_root_candidates if c]
report["people_asset_paths"] = people
report["omni_anim_people"] = False
try:
    import omni.anim.people  # noqa: F401
    report["omni_anim_people"] = True
except Exception:
    pass
print(f"asset roots: {report['asset_roots']}")
print(f"omni.anim.people importable: {report['omni_anim_people']}")

# ------------------------------------------------- physics scene settings
scene_prim = None
for prim in Usd.PrimRange(stage.GetPseudoRoot()):
    if prim.GetTypeName() == "PhysicsScene":
        scene_prim = prim
        break
report["physics_scene"] = str(scene_prim.GetPath()) if scene_prim else None

# ------------------------------------------------------ injection anchors
# Slot and row geometry copied from collect_episode.py so the report is
# directly usable by the injector without re-deriving anything.
SLOT_Y = {n: round(13.68 + (n - 4) * 4.0 / 3, 3) for n in range(1, 13)}
ROWS_ENV_X = [-25.30, -20.40, -15.50, -10.46, -5.60, -0.60, 4.41]
report["anchors"] = {
    "slot_y_env": SLOT_Y,
    "rows_env_x": ROWS_ENV_X,
    "env_to_world": {"x_offset": 1.60, "y_offset": 1.95},
    "note": "world = env + offset; see collect_episode.py env2world",
}

with open(args.out, "w", encoding="utf-8") as fh:
    json.dump(report, fh, indent=2)
print(f"\nwrote {args.out}")
print(f"  racks {len(report['racks'])}  floors {len(report['floors'])}")
if report["racks"]:
    print("  first 5 rack prims:")
    for r in report["racks"][:5]:
        print(f"    {r['path']}  size={r['size']}  center={r['center']}  apis={r['physics_apis']}")

sim.close()
