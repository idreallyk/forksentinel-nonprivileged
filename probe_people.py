"""Decide how the pedestrian anomaly gets its geometry.

The scene probe showed no local People assets and no omni.anim.people. This
script settles the only remaining unknown by actually trying to reference
candidate character assets and checking whether they resolve and have bounds.
Falls back to reporting which humanoid-ish props are reachable instead.

    C:\\isaacsim\\python.bat probe_people.py --out people_report.json
"""

from __future__ import annotations

import argparse
import json

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="people_report.json")
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

sim = SimulationApp({"headless": True})

import omni.usd  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

try:
    from isaacsim.storage.native import get_assets_root_path
except Exception:
    from omni.isaac.nucleus import get_assets_root_path

ROOT = (get_assets_root_path() or "").rstrip("/")
print(f"assets root: {ROOT}")

# Isaac ships character assets under a few different layouts across versions.
CANDIDATES = []
for folder in ("Isaac/People/Characters", "People/Characters"):
    for name in (
        "male_adult_construction_01", "male_adult_construction_02",
        "male_adult_construction_05", "female_adult_business_02",
        "male_adult_police_04", "F_Business_02", "M_Business_02",
    ):
        CANDIDATES.append(f"{ROOT}/{folder}/{name}/{name}.usd")
        CANDIDATES.append(f"{ROOT}/{folder}/{name}.usd")
# non-character fallbacks that still read as an obstacle a VLM can name
CANDIDATES += [
    f"{ROOT}/Isaac/Props/Mounts/thorlabs_table.usd",
    f"{ROOT}/Isaac/Environments/Simple_Warehouse/Props/S_TrafficCone.usd",
    f"{ROOT}/Isaac/Environments/Simple_Warehouse/Props/SM_PushCart_A1.usd",
    f"{ROOT}/Isaac/Environments/Simple_Warehouse/Props/S_WetFloorSign.usd",
]

omni.usd.get_context().new_stage()
for _ in range(20):
    sim.update()
stage = omni.usd.get_context().get_stage()
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])

results = []
for index, url in enumerate(CANDIDATES):
    path = f"/probe_{index}"
    ok, size, err = False, None, None
    try:
        prim = stage.DefinePrim(path, "Xform")
        prim.GetReferences().AddReference(url)
        for _ in range(6):
            sim.update()
        if prim.IsValid() and prim.GetChildren():
            rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if not rng.IsEmpty():
                lo, hi = rng.GetMin(), rng.GetMax()
                size = [round(float(hi[i] - lo[i]), 3) for i in range(3)]
                ok = True
    except Exception as exc:
        err = str(exc)[:160]
    finally:
        try:
            stage.RemovePrim(path)
        except Exception:
            pass
    results.append({"url": url, "loaded": ok, "size": size, "error": err})
    flag = "OK " if ok else "-- "
    print(f"  {flag} {url.replace(ROOT, '<root>')}  size={size}")

loaded = [r for r in results if r["loaded"]]
# a person is roughly 0.4-0.8 m wide and 1.5-2.0 m tall
people = [
    r for r in loaded
    if r["size"] and 1.4 <= r["size"][2] <= 2.1 and max(r["size"][0], r["size"][1]) <= 1.2
]
report = {
    "assets_root": ROOT,
    "tested": len(results),
    "loaded": len(loaded),
    "person_shaped": people,
    "all": results,
}
with open(args.out, "w", encoding="utf-8") as fh:
    json.dump(report, fh, indent=2)

print(f"\nloaded {len(loaded)}/{len(results)};  person-shaped {len(people)}")
for r in people:
    print(f"  PERSON  {r['url']}  size={r['size']}")
if not people:
    print("  no character asset resolved -- pedestrian must use a prop or a")
    print("  locally authored humanoid; see the fallbacks that did load above.")
print(f"wrote {args.out}")

sim.close()
