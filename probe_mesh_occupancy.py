"""Build a face-aware 2-D occupancy raster directly from the USD meshes.

The earlier AABB map seals real aisles because one USD mesh can contain many
disconnected rack uprights.  The intermediate vertex-only dump has the
opposite failure mode: a wall with vertices below and above the vehicle height
band can disappear completely, and sparse vertices do not represent the faces
between them.

This probe clips every authored mesh face against the vehicle's vertical sweep
band, projects the clipped polygon into XY, and rasterises both its interior
and boundary.  Disconnected pieces stay disconnected while continuous walls
remain continuous.

    C:\\isaacsim\\python.bat probe_mesh_occupancy.py \
        --out mesh_occupancy.npz --resolution 0.10
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np


parser = argparse.ArgumentParser()
parser.add_argument("--scene", default=None)
parser.add_argument("--out", default="mesh_occupancy.npz")
parser.add_argument("--resolution", type=float, default=0.10)
parser.add_argument("--margin", type=float, default=2.0)
parser.add_argument("--z-min", type=float, default=0.08)
parser.add_argument("--z-max", type=float, default=2.50)
args = parser.parse_args()

if args.resolution <= 0:
    raise ValueError("resolution must be positive")
if args.z_max <= args.z_min:
    raise ValueError("z-max must be greater than z-min")

COLLECTOR_DIR = r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION"
SCENE = args.scene or os.path.join(COLLECTOR_DIR, "full_warehouse.usd")
EXCLUDE = (
    "/World/forklift_b_ROS",
    "/World/cargo_pallet",
    "/World/cargo_box",
    "/World/follow_cam",
    "/World/warehouse_view_cam",
    "/World/anomaly_",
)

from isaacsim import SimulationApp  # noqa: E402

sim = SimulationApp({"headless": True})

import cv2  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402


def clip_halfspace(poly: np.ndarray, axis: int, bound: float,
                   keep_greater: bool) -> np.ndarray:
    """Sutherland-Hodgman clip of a 3-D polygon against one Z plane."""
    if len(poly) == 0:
        return poly
    output = []

    def inside(point):
        value = float(point[axis])
        return value >= bound - 1e-9 if keep_greater else value <= bound + 1e-9

    previous = poly[-1]
    previous_inside = inside(previous)
    for current in poly:
        current_inside = inside(current)
        if current_inside != previous_inside:
            denominator = float(current[axis] - previous[axis])
            if abs(denominator) > 1e-12:
                fraction = (bound - float(previous[axis])) / denominator
                output.append(previous + fraction * (current - previous))
        if current_inside:
            output.append(current)
        previous = current
        previous_inside = current_inside
    if not output:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(output, dtype=np.float64)


def clip_z_slab(poly: np.ndarray) -> np.ndarray:
    clipped = clip_halfspace(poly, 2, args.z_min, True)
    return clip_halfspace(clipped, 2, args.z_max, False)


omni.usd.get_context().open_stage(SCENE)
for _ in range(60):
    sim.update()
stage = omni.usd.get_context().get_stage()
xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())

polygons: list[np.ndarray] = []
mesh_count = 0
face_count = 0
clipped_face_count = 0
malformed_faces = 0

for prim in Usd.PrimRange(stage.GetPrimAtPath("/World")):
    path = str(prim.GetPath())
    if any(path.startswith(prefix) for prefix in EXCLUDE):
        continue
    if not prim.IsA(UsdGeom.Mesh):
        continue
    mesh = UsdGeom.Mesh(prim)
    points = mesh.GetPointsAttr().Get()
    counts = mesh.GetFaceVertexCountsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    if not points or not counts or not indices:
        continue
    mesh_count += 1
    local = np.asarray(points, dtype=np.float64)
    matrix = np.asarray(
        xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
    homogeneous = np.hstack([local, np.ones((len(local), 1))])
    world = (homogeneous @ matrix)[:, :3]  # USD row-vector convention
    flat_indices = np.asarray(indices, dtype=np.int64)

    offset = 0
    for raw_count in counts:
        count = int(raw_count)
        face_count += 1
        face_indices = flat_indices[offset:offset + count]
        offset += count
        if count < 2 or len(face_indices) != count:
            malformed_faces += 1
            continue
        if np.any(face_indices < 0) or np.any(face_indices >= len(world)):
            malformed_faces += 1
            continue
        polygon = clip_z_slab(world[face_indices])
        if len(polygon) < 2:
            continue
        projected = polygon[:, :2]
        if not np.isfinite(projected).all():
            malformed_faces += 1
            continue
        polygons.append(projected.astype(np.float32))
        clipped_face_count += 1

if not polygons:
    sim.close()
    raise RuntimeError("no mesh faces intersect the requested vehicle-height band")

all_min = np.min(np.vstack([poly.min(axis=0) for poly in polygons]), axis=0)
all_max = np.max(np.vstack([poly.max(axis=0) for poly in polygons]), axis=0)
x0 = math.floor((float(all_min[0]) - args.margin) / args.resolution) * args.resolution
y0 = math.floor((float(all_min[1]) - args.margin) / args.resolution) * args.resolution
x1 = math.ceil((float(all_max[0]) + args.margin) / args.resolution) * args.resolution
y1 = math.ceil((float(all_max[1]) + args.margin) / args.resolution) * args.resolution
cols = int(round((x1 - x0) / args.resolution))
rows = int(round((y1 - y0) / args.resolution))
occupancy = np.zeros((rows, cols), dtype=np.uint8)

for polygon in polygons:
    cells = np.empty((len(polygon), 2), dtype=np.int32)
    cells[:, 0] = np.floor((polygon[:, 0] - x0) / args.resolution).astype(np.int32)
    cells[:, 1] = np.floor((polygon[:, 1] - y0) / args.resolution).astype(np.int32)
    cells[:, 0] = np.clip(cells[:, 0], 0, cols - 1)
    cells[:, 1] = np.clip(cells[:, 1], 0, rows - 1)
    contour = cells.reshape((-1, 1, 2))
    # fillPoly preserves horizontal/oblique surfaces; polylines also preserves
    # vertical faces whose XY projection degenerates to a line.
    if len(cells) >= 3:
        cv2.fillPoly(occupancy, [contour], 1)
    cv2.polylines(occupancy, [contour], True, 1, 1, cv2.LINE_8)

metadata = {
    "schema": "forksentinel_mesh_occupancy_v1",
    "scene": os.path.abspath(SCENE),
    "resolution_m": args.resolution,
    "origin_xy": [x0, y0],
    "z_range_m": [args.z_min, args.z_max],
    "margin_m": args.margin,
    "shape_rows_cols": [rows, cols],
    "meshes_visited": mesh_count,
    "faces_visited": face_count,
    "faces_intersecting_band": clipped_face_count,
    "malformed_faces": malformed_faces,
    "occupied_cells": int(occupancy.sum()),
    "excluded_prefixes": list(EXCLUDE),
    "method": "z-clipped USD mesh faces projected and rasterised in XY",
}

np.savez_compressed(
    args.out,
    occupancy=occupancy,
    origin=np.asarray([x0, y0], dtype=np.float64),
    resolution=np.asarray(args.resolution, dtype=np.float64),
    z_min=np.asarray(args.z_min, dtype=np.float64),
    z_max=np.asarray(args.z_max, dtype=np.float64),
    metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
)
print(json.dumps(metadata, ensure_ascii=False, indent=2))
print(f"wrote {Path(args.out).resolve()}")
sim.close()
