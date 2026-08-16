"""Dump world-space mesh vertices in the driving height band, for a true costmap.

Axis-aligned bounding boxes cannot represent a rack: a prim named
SM_PillarPartA_9M6 reports a 9.1 x 0.55 m box because it holds a whole row of
uprights, and rasterising that box seals the aisle the real vehicle drives
through. Vertices only exist where material actually is, so rasterising points
keeps the gaps between uprights open.

Only vertices between `--z-min` and `--z-max` are kept -- the band the vehicle
and its mast sweep -- which also throws away roof trusses and floor decals.

    C:\\isaacsim\\python.bat probe_mesh_points.py --out mesh_points.npz
"""

from __future__ import annotations

import argparse
import os

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--scene", default=None)
parser.add_argument("--out", default="mesh_points.npz")
parser.add_argument("--z-min", type=float, default=0.08)
parser.add_argument("--z-max", type=float, default=2.50)
parser.add_argument("--max-points-per-mesh", type=int, default=20000)
args = parser.parse_args()

COLLECTOR_DIR = r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION"
SCENE = args.scene or os.path.join(COLLECTOR_DIR, "full_warehouse.usd")

from isaacsim import SimulationApp  # noqa: E402

sim = SimulationApp({"headless": True})

import omni.usd  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

omni.usd.get_context().open_stage(SCENE)
for _ in range(60):
    sim.update()
stage = omni.usd.get_context().get_stage()

EXCLUDE = ("/World/forklift_b_ROS", "/World/cargo_pallet", "/World/cargo_box",
           "/World/follow_cam", "/World/warehouse_view_cam", "/World/anomaly_")

xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
chunks = []
meshes = kept = 0

for prim in Usd.PrimRange(stage.GetPrimAtPath("/World")):
    path = str(prim.GetPath())
    if any(path.startswith(e) for e in EXCLUDE):
        continue
    if not prim.IsA(UsdGeom.Mesh):
        continue
    meshes += 1
    mesh = UsdGeom.Mesh(prim)
    points = mesh.GetPointsAttr().Get()
    if points is None or len(points) == 0:
        continue
    local = np.asarray(points, dtype=np.float64)
    if len(local) > args.max_points_per_mesh:
        step = int(np.ceil(len(local) / args.max_points_per_mesh))
        local = local[::step]
    matrix = np.asarray(
        xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
    homogeneous = np.hstack([local, np.ones((len(local), 1))])
    world = homogeneous @ matrix          # USD uses row-vector convention
    world = world[:, :3]
    band = world[(world[:, 2] >= args.z_min) & (world[:, 2] <= args.z_max)]
    if len(band):
        chunks.append(band[:, :2].astype(np.float32))
        kept += len(band)

points_xy = (np.vstack(chunks) if chunks
             else np.zeros((0, 2), dtype=np.float32))
np.savez_compressed(args.out, points=points_xy,
                    z_min=args.z_min, z_max=args.z_max)
print(f"meshes visited {meshes}   vertices kept {kept}")
if len(points_xy):
    print(f"extent x [{points_xy[:,0].min():.1f}, {points_xy[:,0].max():.1f}]  "
          f"y [{points_xy[:,1].min():.1f}, {points_xy[:,1].max():.1f}]")
print(f"wrote {args.out}")

sim.close()
