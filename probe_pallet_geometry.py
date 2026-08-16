"""Measure the pallet mesh in the frame the damage injector will work in.

The asset turns out to be a single mesh -- there are no per-board prims to
delete -- so damage has to be authored on the point and face arrays themselves.
That only works if the mesh's own frame is known exactly, which is what this
measures: the transform chain down to the mesh, the point cloud's extent, and
slice histograms that show where the deck boards and the runners actually sit.

Runs headless against the USD file; no simulation, no rendering.  Output goes
to a file because Isaac swallows a standalone app's stdout.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from isaacsim import SimulationApp  # noqa: E402

_app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402
from pxr import Gf, Usd, UsdGeom  # noqa: E402

HERE = Path(__file__).resolve().parent
COLLECTOR = Path(os.environ.get(
    "FORKSENTINEL_COLLECTOR_DIR",
    r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION"))
PALLET = COLLECTOR / "assets" / "Isaac" / "Props" / "Pallet" / "pallet.usd"


def main() -> None:
    report_path = HERE / "runs" / "pallet_geometry.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def emit(text: object = "") -> None:
        lines.append(str(text))

    stage = Usd.Stage.Open(str(PALLET))
    if stage is None:
        raise SystemExit(f"cannot open {PALLET}")

    emit(f"up axis {UsdGeom.GetStageUpAxis(stage)}  "
         f"metersPerUnit {UsdGeom.GetStageMetersPerUnit(stage)}")

    for prim in stage.Traverse():
        xformable = UsdGeom.Xformable(prim)
        if not xformable:
            continue
        ops = xformable.GetOrderedXformOps()
        if ops:
            emit(f"{prim.GetPath()}: "
                 + ", ".join(f"{o.GetOpName()}={o.Get()}" for o in ops))

    mesh_prim = stage.GetPrimAtPath("/Root/Xform/Mesh_015")
    mesh = UsdGeom.Mesh(mesh_prim)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())

    to_world = UsdGeom.XformCache().GetLocalToWorldTransform(mesh_prim)
    world = np.array([to_world.Transform(Gf.Vec3d(*p)) for p in points])

    emit(f"points {points.shape}  faces {counts.size}  "
         f"vertex counts {sorted(set(counts.tolist()))}")
    for name, array in (("local", points), ("asset-world", world)):
        lo, hi = array.min(axis=0), array.max(axis=0)
        emit(f"{name:12s} min {np.round(lo, 4)}  max {np.round(hi, 4)}  "
             f"size {np.round(hi - lo, 4)}")

    # Where the material actually is along each axis: read through these
    # histograms a pallet shows its deck slabs as dense bands and its fork
    # openings as empty ones, which is what damage regions are expressed against.
    for axis, label in enumerate("xyz"):
        values = world[:, axis]
        hist, edges = np.histogram(values, bins=24)
        emit("")
        emit(f"{label} histogram over {values.min():.3f}..{values.max():.3f}")
        for count, lo in zip(hist, edges[:-1]):
            bar = "#" * int(40 * count / max(1, hist.max()))
            emit(f"  {lo:+.4f} {count:5d} {bar}")

    emit("")
    emit(json.dumps({
        "mesh_path": "/Root/Xform/Mesh_015",
        "point_count": int(points.shape[0]),
        "face_count": int(counts.size),
        "asset_world_min": [round(float(v), 5) for v in world.min(axis=0)],
        "asset_world_max": [round(float(v), 5) for v in world.max(axis=0)],
    }, indent=1))

    report_path.write_text("\n".join(lines), encoding="utf-8")
    _app.close()


if __name__ == "__main__":
    main()
