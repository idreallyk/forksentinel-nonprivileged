"""Render the pallet damage catalogue: healthy, then each NWPCA §7.1 clause.

Two viewpoints per case, because they answer different questions:

* a three-quarter view, which shows what the damage *is*;
* the fork-entry view -- camera on the tine line, at tine height, looking down
  the insertion axis -- which shows what the depth head would actually be given.

Depth is captured alongside RGB for the second view, since that is the head's
real input and several of these clauses are far more obvious in depth than in
colour.

The pallet is spawned on its own, on a ground plane, rather than inside the
warehouse: the point here is to see the damage, and rack clutter behind it only
makes the contact sheet harder to read.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Parsed before SimulationApp boots, because the app consumes argv.
_parser = argparse.ArgumentParser()
_parser.add_argument("--level", type=int, default=None,
                     help="render one severity level only (1-4)")
_args, _rest = _parser.parse_known_args()
sys.argv = [sys.argv[0]] + _rest

from isaacsim import SimulationApp  # noqa: E402

_app = SimulationApp({"headless": True, "renderer": "RayTracedLighting"})

import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics  # noqa: E402

import omni.usd  # noqa: E402

from pallet_damage import SEVERITY, build_graded_catalogue, PalletDamage  # noqa: E402

HERE = Path(__file__).resolve().parent
COLLECTOR = Path(os.environ.get(
    "FORKSENTINEL_COLLECTOR_DIR",
    r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION"))
PALLET_URL = COLLECTOR / "assets" / "Isaac" / "Props" / "Pallet" / "pallet.usd"
OUT = HERE / "runs" / "pallet_damage_graded"

# Matches the collector's hand-built collider layout, so the damage injector
# finds the same prim names it does in a real run.
COLLIDER_BOXES = [
    ("bottom_deck", (0.0015, 0.001, 0.010), (1.213, 0.802, 0.020)),
    ("top_deck", (0.0015, 0.001, 0.1175), (1.213, 0.802, 0.051)),
    ("runner_l", (-0.521, 0.001, 0.056), (0.178, 0.802, 0.072)),
    ("runner_c", (0.000, 0.001, 0.056), (0.204, 0.802, 0.072)),
    ("runner_r", (0.521, 0.001, 0.056), (0.178, 0.802, 0.072)),
]

WIDTH, HEIGHT = 960, 640
FORK_HALF_SPACING = 0.267


def build_scene():
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    world = UsdGeom.Xform.Define(stage, "/World")

    ground = UsdGeom.Cube.Define(stage, "/World/ground")
    ground.GetSizeAttr().Set(1.0)
    gx = UsdGeom.Xformable(ground.GetPrim())
    gx.ClearXformOpOrder()
    gx.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.05))
    gx.AddScaleOp().Set(Gf.Vec3f(8.0, 8.0, 0.1))

    key = UsdLux.DistantLight.Define(stage, "/World/key")
    key.CreateIntensityAttr(2600.0)
    kx = UsdGeom.Xformable(key.GetPrim())
    kx.ClearXformOpOrder()
    kx.AddRotateXYZOp().Set(Gf.Vec3f(-38.0, 0.0, 35.0))

    fill = UsdLux.DomeLight.Define(stage, "/World/fill")
    fill.CreateIntensityAttr(420.0)

    pallet = stage.DefinePrim("/World/cargo_pallet", "Xform")
    pallet.GetReferences().AddReference(str(PALLET_URL))
    px = UsdGeom.Xformable(pallet)
    px.ClearXformOpOrder()
    px.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0))
    px.AddOrientOp().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

    for name, centre, size in COLLIDER_BOXES:
        cube = UsdGeom.Cube.Define(stage, f"/World/cargo_pallet/col_{name}")
        cube.GetSizeAttr().Set(1.0)
        cxf = UsdGeom.Xformable(cube.GetPrim())
        cxf.ClearXformOpOrder()
        cxf.AddTranslateOp().Set(Gf.Vec3d(*centre))
        cxf.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdGeom.Imageable(cube.GetPrim()).MakeInvisible()

    return stage


def make_camera(stage, path: str, eye, target, focal: float = 24.0):
    camera = UsdGeom.Camera.Define(stage, path)
    camera.CreateFocalLengthAttr(focal)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
    xf = UsdGeom.Xformable(camera.GetPrim())
    xf.ClearXformOpOrder()
    translate = xf.AddTranslateOp()
    orient = xf.AddOrientOp()
    look_at(translate, orient, eye, target)
    return camera


def look_at(translate_op, orient_op, eye, target) -> None:
    eye_v = Gf.Vec3d(*eye)
    matrix = Gf.Matrix4d()
    matrix.SetLookAt(eye_v, Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
    quat = matrix.GetInverse().ExtractRotationQuat()
    translate_op.Set(eye_v)
    orient_op.Set(Gf.Quatf(quat))


def capture(annotators, path_rgb: Path, render, path_depth: Path | None = None,
            attempts: int = 6) -> None:
    """Read one frame, insisting it is actually a frame.

    Two of the thirteen fork captures came back uniformly black on the first
    pass while their companion view rendered fine, so the annotator can hand
    back a buffer the renderer has not filled yet.  An empty-array check does
    not catch that -- the array is the right shape, just all zeros -- so the
    test is on the content, and a miss costs another render rather than a
    silently blank tile in the contact sheet.
    """
    for attempt in range(attempts):
        rgb = annotators["rgb"].get_data()
        if rgb is not None and rgb.size and int(np.asarray(rgb[..., :3]).max()) > 8:
            break
        render(1)
    else:
        raise RuntimeError(f"render never produced colour data for {path_rgb.name}")

    Image.fromarray(rgb[..., :3]).save(path_rgb)
    if path_depth is not None:
        for attempt in range(attempts):
            depth = annotators["depth"].get_data()
            metres = np.nan_to_num(np.asarray(depth, dtype=np.float32),
                                   nan=0.0, posinf=0.0)
            if metres.size and float(metres.max()) > 0.01:
                break
            render(1)
        else:
            raise RuntimeError(f"render never produced depth for {path_depth.name}")
        millimetres = np.clip(metres * 1000.0, 0, 65535).astype(np.uint16)
        Image.fromarray(millimetres, mode="I;16").save(path_depth)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stage = build_scene()

    # Three-quarter view: what the damage is.
    make_camera(stage, "/World/cam_hero", eye=(1.35, -1.45, 0.95),
                target=(0.0, 0.0, 0.06), focal=28.0)
    # Fork-entry view: what the depth head is given.  On the tine line, at the
    # height the tines run, looking down the insertion axis.
    make_camera(stage, "/World/cam_fork",
                eye=(-FORK_HALF_SPACING, -1.05, 0.055),
                target=(-FORK_HALF_SPACING, 0.0, 0.055), focal=24.0)

    products = {}
    annotators = {}
    for name, camera_path in (("hero", "/World/cam_hero"),
                              ("fork", "/World/cam_fork")):
        product = rep.create.render_product(camera_path, (WIDTH, HEIGHT))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        rgb.attach([product])
        depth.attach([product])
        products[name] = product
        annotators[name] = {"rgb": rgb, "depth": depth}

    # Annotators stay empty until Replicator actually drives a render; app
    # updates alone do not.  rt_subframes lets the path tracer settle before
    # the frame is read, which matters for the depth pass more than the colour.
    def render(times: int = 1) -> None:
        for _ in range(times):
            rep.orchestrator.step(rt_subframes=8, delta_time=0.0)

    render(4)

    damage = PalletDamage(stage, UsdGeom, UsdPhysics, Gf,
                          logger=lambda message: report_lines.append(str(message)))
    report_lines: list[str] = []
    reports = {}

    graded = build_graded_catalogue()
    if _args.level is not None:
        graded = {k: v for k, v in graded.items()
                  if k.endswith(f"@L{_args.level}")}
    # Ordered clause-major so a contact sheet reads one damage across its four
    # severities rather than four damages at one severity.
    ordered = sorted(graded, key=lambda k: (k.split("@")[0], k.split("@L")[1]))
    # One process per severity: past about fifteen cases the renderer stops
    # filling the annotator buffers and no number of retries brings it back,
    # so the batch is split rather than nursed.
    cases = ([("00_healthy", None)] if _args.level in (None, 1) else []) + [
        (f"{index + 1:02d}_{key.replace('@', '_')}", key)
        for index, key in enumerate(ordered)
    ]

    for label, key in cases:
        if key is not None:
            reports[label] = damage.apply(key, catalogue=graded)
        render(2)
        capture(annotators["hero"], OUT / f"{label}_hero.png", render)
        capture(annotators["fork"], OUT / f"{label}_fork.png", render,
                OUT / f"{label}_fork_depth.png")
        if key is not None:
            damage.clear()
            render(1)

    suffix = "" if _args.level is None else f"_L{_args.level}"
    (OUT / f"damage_report{suffix}.json").write_text(
        json.dumps({"cases": reports, "log": report_lines}, indent=1,
                   ensure_ascii=False),
        encoding="utf-8")
    _app.close()


if __name__ == "__main__":
    main()
