"""Anomaly injection for ForkSentinel Expert-Verifier training data.

Injects one environmental anomaly into an otherwise normal expert rollout, so
each episode is a complete trajectory that *encounters* the anomaly rather than
a static image of it. The anomaly is authored, so its type, parameters, world
position and onset are ground truth -- no human annotation.

Five types, all verified reachable in this scene by probe_scene.py /
probe_people.py:

  pallet_skewed    perturb the pallet's rest orientation in its slot
  cargo_shifted    slide the box toward/over the pallet edge
  rack_damaged     rotate + displace a real rack pillar or beam near the slot
  pedestrian       place an Isaac character asset in the drive corridor
  uneven_terrain   spawn a low collidable bump in the drive path
  none             control episode, no anomaly

The module is deliberately free of Isaac imports at module scope: the caller
passes the live USD handles in, because the collector runs inside an exec'd
namespace that already owns them.
"""

from __future__ import annotations

import json
import math
import os

ANOMALY_TYPES = (
    "none",
    "pallet_skewed",
    "cargo_shifted",
    "rack_damaged",
    "pedestrian",
    "uneven_terrain",
)

# verified loadable by probe_people.py against the 5.1 asset root
CHARACTER_ASSETS = (
    "Isaac/People/Characters/male_adult_police_04/male_adult_police_04.usd",
    "Isaac/People/Characters/F_Business_02/F_Business_02.usd",
)
PROP_ASSETS = (
    "Isaac/Environments/Simple_Warehouse/Props/S_TrafficCone.usd",
    "Isaac/Environments/Simple_Warehouse/Props/S_WetFloorSign.usd",
)

EGO_HFOV_DEG = 87.0
# NOTE: validated against rendered frames -- this cone over-reports ego
# visibility. The fork-mounted camera is low, narrow and aimed at the slot,
# so pedestrians and rack damage register in the follow view only. Treat
# in_ego_fov as "within the horizontal cone", not "renders in the ego image".
VISIBLE_MAX_RANGE_M = 12.0


def choose_type(seed: int, weights=None) -> str:
    """Deterministic anomaly type for a seed. 1/6 of episodes are controls."""
    order = list(ANOMALY_TYPES)
    return order[seed % len(order)]


class AnomalyInjector:
    """Owns one anomaly for one episode: set it up, log it, tear it down."""

    def __init__(self, context: dict, seed: int, anomaly_type: str | None = None):
        self.ctx = context
        self.seed = int(seed)
        self.type = anomaly_type or choose_type(self.seed)
        self.params: dict = {}
        self.prim_path: str | None = None
        self.world_xy = None
        self.onset_frame = 0          # static anomalies are present from t=0
        self.first_visible_frame = None
        self._restore = []            # [(prim_path, op_index, original_value)]
        self._spawned = []            # prim paths to remove on teardown
        self._rng = __import__("numpy").random.RandomState(self.seed ^ 0xA17)

    # ------------------------------------------------------------------ setup

    def setup(self) -> dict:
        """Apply the anomaly. Call once, right after reset_cargo()."""
        if self.type == "none":
            return self.record()
        handler = getattr(self, f"_setup_{self.type}")
        try:
            handler()
        except Exception as exc:                                  # fail loud
            self.params["setup_error"] = f"{type(exc).__name__}: {exc}"
            self.type = f"{self.type}_FAILED"
        return self.record()

    def _setup_pallet_skewed(self):
        Gf = self.ctx["Gf"]
        UsdGeom = self.ctx["UsdGeom"]
        stage = self.ctx["stage"]
        pallet_prim = self.ctx["pallet_prim"]
        rest_pos, rest_quat = self.ctx["REST_PALLET"]

        # A contact sheet at approach range showed 8-25 deg reads as "almost
        # straight"; a verifier needs the skew to be unambiguous in RGB.
        yaw = math.radians(self._rng.uniform(18.0, 38.0) * self._sign())
        tilt = math.radians(self._rng.uniform(5.0, 12.0) * self._sign())
        # compose tilt about x with yaw about z onto the rest orientation
        qz = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        qx = (math.cos(tilt / 2), math.sin(tilt / 2), 0.0, 0.0)
        quat = _qmul(_qmul(qz, qx), tuple(float(v) for v in rest_quat))
        pos = [float(v) for v in rest_pos]
        pos[2] += abs(math.sin(tilt)) * 0.30      # a tilted pallet rides higher

        pallet_prim.set_world_pose(
            self.ctx["np"].array(pos), self.ctx["np"].array(quat)
        )
        ops = UsdGeom.Xformable(
            stage.GetPrimAtPath("/World/cargo_pallet")
        ).GetOrderedXformOps()
        ops[0].Set(Gf.Vec3d(*pos))
        ops[1].Set(Gf.Quatf(*[float(v) for v in quat]))

        self.prim_path = "/World/cargo_pallet"
        self.world_xy = (pos[0], pos[1])
        self.params = {
            "yaw_deg": round(math.degrees(yaw), 3),
            "tilt_deg": round(math.degrees(tilt), 3),
            "z_lift_m": round(pos[2] - float(rest_pos[2]), 4),
        }

    def _setup_cargo_shifted(self):
        Gf = self.ctx["Gf"]
        UsdGeom = self.ctx["UsdGeom"]
        stage = self.ctx["stage"]
        box_prim = self.ctx["box_prim"]
        rest_pos, rest_quat = self.ctx["REST_BOX"]

        # slide along the pallet's long axis toward (and sometimes over) the edge
        offset = self._rng.uniform(0.18, 0.42) * self._sign()
        lateral = self._rng.uniform(0.0, 0.12) * self._sign()
        yaw = math.radians(self._rng.uniform(0.0, 20.0) * self._sign())
        pos = [float(v) for v in rest_pos]
        pos[0] += lateral
        pos[1] += offset
        quat = _qmul(
            (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)),
            tuple(float(v) for v in rest_quat),
        )
        box_prim.set_world_pose(
            self.ctx["np"].array(pos), self.ctx["np"].array(quat)
        )
        ops = UsdGeom.Xformable(
            stage.GetPrimAtPath("/World/cargo_box")
        ).GetOrderedXformOps()
        ops[0].Set(Gf.Vec3d(*pos))
        ops[1].Set(Gf.Quatf(*[float(v) for v in quat]))

        self.prim_path = "/World/cargo_box"
        self.world_xy = (pos[0], pos[1])
        self.params = {
            "along_pallet_m": round(offset, 4),
            "lateral_m": round(lateral, 4),
            "yaw_deg": round(math.degrees(yaw), 3),
        }

    def _setup_rack_damaged(self):
        Gf = self.ctx["Gf"]
        UsdGeom = self.ctx["UsdGeom"]
        stage = self.ctx["stage"]
        src = self.ctx["SRC"]

        # Real rack damage is overwhelmingly forklift impact on the lower
        # upright, so prefer frames/pillars below ~2.5 m and fall back to any
        # rack member near the slot.
        target = _nearest_rack_prim(
            self.ctx["rack_catalog"], src[0], src[1],
            kinds=("SM_RackFrame", "SM_PillarA_M", "SM_PillarPartA_M",
                   "SM_BracketBeam", "SM_BeamA_M"),
            rng=self._rng, max_z=2.6, max_range=2.6, pool=3,
        ) or _nearest_rack_prim(
            self.ctx["rack_catalog"], src[0], src[1],
            kinds=("SM_Rack", "SM_Beam", "SM_Pillar", "SM_Bracket"),
            rng=self._rng, max_range=3.2, pool=3,
        )
        if target is None:
            raise RuntimeError("no rack prim found near the source slot")
        prim = stage.GetPrimAtPath(target["path"])
        if not prim or not prim.IsValid():
            raise RuntimeError(f"rack prim not on stage: {target['path']}")

        xf = UsdGeom.Xformable(prim)
        # Restoring by op index is wrong: the injected ops differ in kind and
        # count from whatever the asset authored, so teardown must put the
        # original xformOpOrder back. A leaked rack shove collides with the
        # pallet and silently corrupts every later episode in the process.
        self._restore.append(
            (target["path"], xf.GetXformOpOrderAttr().Get())
        )

        # The ego camera looks along -x at the slot, so a bend that stays
        # inside the rack line is invisible. Push the upright out into the
        # aisle (+x, toward the vehicle) and bend it far enough to read.
        bend = self._rng.uniform(12.0, 26.0) * self._sign()
        shove = self._rng.uniform(0.22, 0.55)
        c = target["center"]
        # append suffixed ops instead of clearing, so restoring the original
        # order attribute fully removes them
        xf.AddTranslateOp(opSuffix="anomaly").Set(Gf.Vec3d(shove, 0.0, 0.0))
        xf.AddRotateXYZOp(opSuffix="anomaly").Set(Gf.Vec3f(0.0, float(bend), 0.0))

        self.prim_path = target["path"]
        self.world_xy = (c[0], c[1])
        self.params = {
            "target_name": target["name"],
            "bend_deg": round(bend, 3),
            "shove_m": round(shove, 4),
            "distance_to_slot_m": round(target["distance"], 3),
        }

    def _setup_pedestrian(self):
        stage = self.ctx["stage"]
        asset_root = self.ctx["ASSET_ROOT"].rstrip("/")
        url = f"{asset_root}/{CHARACTER_ASSETS[self.seed % len(CHARACTER_ASSETS)]}"
        # The forklift starts near src_x + 3.5 and drives to src_x + 1.9 facing
        # -x, so an anomaly only stays in the ego frustum if it sits *ahead* of
        # that, i.e. between the vehicle and the rack face.
        ahead = self._rng.uniform(0.2, 1.1)
        lateral = self._rng.uniform(0.9, 1.9) * self._sign()
        x, y = self.ctx["SRC"][0] + ahead, self.ctx["SRC"][1] + lateral
        facing = self._rng.uniform(-math.pi, math.pi)
        path = "/World/anomaly_pedestrian"
        self._spawn_reference(path, url, (x, y, 0.0), facing)
        self.prim_path = path
        self.world_xy = (x, y)
        self.params = {
            "asset": url.split("/Characters/")[-1],
            "ahead_of_slot_m": round(ahead, 3),
            "lateral_m": round(lateral, 3),
            "facing_rad": round(facing, 3),
            "in_drive_lane": bool(abs(lateral) < 0.7),
        }

    def _setup_uneven_terrain(self):
        Gf = self.ctx["Gf"]
        UsdGeom = self.ctx["UsdGeom"]
        UsdPhysics = self.ctx["UsdPhysics"]
        stage = self.ctx["stage"]

        ahead = self._rng.uniform(0.8, 2.4)
        lateral = self._rng.uniform(-0.40, 0.40)
        height = self._rng.uniform(0.07, 0.14)
        length = self._rng.uniform(0.30, 0.65)
        width = self._rng.uniform(0.5, 1.1)
        x, y = self.ctx["SRC"][0] + ahead, self.ctx["SRC"][1] + lateral

        path = "/World/anomaly_bump"
        cube = UsdGeom.Cube.Define(stage, path)
        cube.GetSizeAttr().Set(1.0)
        xf = UsdGeom.Xformable(cube.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(x, y, height / 2.0))
        xf.AddScaleOp().Set(Gf.Vec3f(length, width, height))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        self._spawned.append(path)

        self.prim_path = path
        self.world_xy = (x, y)
        self.params = {
            "ahead_of_slot_m": round(ahead, 3),
            "lateral_m": round(lateral, 3),
            "height_m": round(height, 4),
            "length_m": round(length, 3),
            "width_m": round(width, 3),
        }

    # ------------------------------------------------------------- per frame

    def per_frame(self, frame_index: int, pose) -> dict:
        """Telemetry for one recorded frame. `pose` is (x, y, yaw, heading)."""
        if self.world_xy is None:
            return {"type": self.type, "present": self.type != "none"}
        x, y, _yaw, heading = pose
        dx = self.world_xy[0] - x
        dy = self.world_xy[1] - y
        distance = math.hypot(dx, dy)
        bearing = _wrap(math.atan2(dy, dx) - heading)
        visible = (
            distance <= VISIBLE_MAX_RANGE_M
            and abs(bearing) <= math.radians(EGO_HFOV_DEG / 2.0)
        )
        if visible and self.first_visible_frame is None:
            self.first_visible_frame = int(frame_index)
        return {
            "type": self.type,
            "present": True,
            "distance_m": round(distance, 4),
            "bearing_rad": round(bearing, 4),
            "in_ego_fov": bool(visible),
        }

    # --------------------------------------------------------------- records

    def record(self) -> dict:
        return {
            "schema": "forksentinel_anomaly_v1",
            "type": self.type,
            "seed": self.seed,
            "params": self.params,
            "prim_path": self.prim_path,
            "world_xy": (
                [round(float(v), 4) for v in self.world_xy]
                if self.world_xy else None
            ),
            "onset_frame": self.onset_frame if self.type != "none" else None,
            "first_visible_frame": self.first_visible_frame,
            "label_source": "authored_in_simulator",
        }

    def teardown(self):
        """Undo everything so the next episode in this process starts clean."""
        stage = self.ctx["stage"]
        UsdGeom = self.ctx["UsdGeom"]
        for path in self._spawned:
            try:
                stage.RemovePrim(path)
            except Exception:
                pass
        self._spawned.clear()
        for path, original_order in self._restore:
            try:
                xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
                if original_order is None:
                    xf.ClearXformOpOrder()
                else:
                    xf.GetXformOpOrderAttr().Set(original_order)
            except Exception:
                pass
        self._restore.clear()

    # --------------------------------------------------------------- helpers

    def _sign(self) -> float:
        return 1.0 if self._rng.randint(0, 2) else -1.0

    def _spawn_reference(self, path, url, xyz, yaw):
        Gf = self.ctx["Gf"]
        UsdGeom = self.ctx["UsdGeom"]
        stage = self.ctx["stage"]
        prim = stage.DefinePrim(path, "Xform")
        prim.GetReferences().AddReference(url)
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(float(xyz[0]), float(xyz[1]), float(xyz[2])))
        xf.AddRotateZOp().Set(float(math.degrees(yaw)))
        self._spawned.append(path)


# ------------------------------------------------------------------ utilities


def load_rack_catalog(report_path: str) -> list:
    """Rack prims with world bounds, from probe_scene.py's report."""
    with open(report_path, "r", encoding="utf-8") as fh:
        report = json.load(fh)
    catalog = []
    for row in report.get("racks", []):
        # keep only leaf-free top-level prims: they have no physics API of their
        # own, so transforming them does not fight the collider on the leaf
        if row.get("physics_apis"):
            continue
        if row["path"].count("/") != 3:
            continue
        catalog.append(row)
    return catalog


def _nearest_rack_prim(catalog, x, y, kinds, rng, max_z=None,
                       max_range=9.0, pool=6):
    """Pick a rack member near the slot.

    The radius matters: the ego camera looks at the slot from ~3.5 m in front
    of it, so a member more than ~3 m from the slot is never in the frustum and
    the episode would carry a rack_damaged label with nothing visible in it.
    """
    scored = []
    for row in catalog:
        if not any(k.lower() in row["name"].lower() for k in kinds):
            continue
        c = row["center"]
        if max_z is not None and c[2] > max_z:
            continue
        d = math.hypot(c[0] - x, c[1] - y)
        if d > max_range:
            continue
        scored.append((d, row))
    if not scored:
        return None
    scored.sort(key=lambda t: t[0])
    top = scored[: min(pool, len(scored))]
    distance, row = top[rng.randint(0, len(top))]
    out = dict(row)
    out["distance"] = distance
    return out


def _qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi
