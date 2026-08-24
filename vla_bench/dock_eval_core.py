"""Paired-initial-condition dock evaluation, executed inside the collector namespace.

Injected by ``run_dock_eval.py`` as the collector's ``run_task``.  Each trial:

1. resets cargo to its rest pose and the fork to height 0;
2. teleports the forklift to a sampled pre-dock pose (the same seeded-perturbation
   idiom the collector's ``run_segment`` uses), identical across policies because
   the IC list is generated from a fixed seed;
3. hands control to the policy at 15 Hz (ego RGB 256x256 + proprio ->
   ``step(v, steer, lift)``, action chunks executed open-loop), or to the
   scripted depth-dock baseline;
4. terminates on stop-plane crossing, sustained standstill, runaway, or timeout;
5. scores physically: pickup -> scripted mast lift + carry gate; place ->
   scripted release/withdraw + delivery gate.  Rear-box occupancy is counted
   per control frame with the gold-standard box (strict rear=0.90 recorded,
   hard rear=0.85 disqualifies -- same two-tier rule the training data used).

Ground truth is consumed for scoring and trial management only, never by the
policy input.
"""

from __future__ import annotations

import io
import json
import math
import os
import time
from collections import deque

import numpy as np

PICKUP_INSTRUCTION = "Drive forward and insert the fork tines into the pallet pockets."
PLACE_INSTRUCTION = "Drive forward and place the pallet into the rack slot."
INSERT_INSTRUCTION = (
    "Align with ground slot {slot} of rack row R3, insert the forks, "
    "and lift the loaded pallet clear of the floor."
)

VLA_INSERT_LIFT = -0.145
VLA_LIFT_COMMAND_MAX = 0.05
VLA_DT = 1.0 / 60.0
INSERT_IC_RANGES = {
    "easy": ((0.025, 0.04), (1.0, 1.5), (0.58, 0.62)),
    "medium": ((0.04, 0.055), (1.5, 2.0), (0.60, 0.64)),
    "hard": ((0.055, 0.07), (2.0, 2.5), (0.62, 0.66)),
}

REAR_BOX = {"front": 0.0, "rear": 0.90, "half_width": 0.65, "clearance": 0.0}
REAR_BOX_HARD = {"front": 0.0, "rear": 0.85, "half_width": 0.65, "clearance": 0.0}

DEFAULT_IC = {
    "pickup": {"remaining": [0.81, 0.91], "lateral": [-0.08, 0.08],
               "heading_deg": [-8.0, 8.0]},
    "place": {"remaining": [0.81, 0.91], "lateral": [-0.08, 0.08],
              "heading_deg": [-8.0, 8.0]},
}

INSERT_HEIGHT = -0.141
RELEASE_HEIGHT = -0.170
RELEASE_RELAX = 0.008
CARRY_FORWARD = 1.98          # pallet centre ahead of base at full insert (verify_carry)
PALLET_Z_ON_LIFT = 0.1475     # pallet origin above the lift joint when carried


def wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def quat_yaw(quaternion) -> float:
    w, x, y, z = (float(v) for v in quaternion)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])


# --------------------------------------------------------------- namespace glue
class Sim:
    """Thin typed facade over the collector exec namespace."""

    def __init__(self, ns):
        self.ns = ns
        self.log = ns["log"]
        self.robot = ns["robot"]
        self.pallet = ns["pallet_prim"]
        self.box = ns["box_prim"]

    # live namespace reads -------------------------------------------------
    @property
    def sim_time(self) -> float:
        return float(self.ns["sim_time"])

    @property
    def step_count(self) -> int:
        return int(self.ns["step_count"])

    def step(self, v=0.0, steer=0.0, lift=None, n=1):
        self.ns["step"](v, steer, lift=lift, n=n)

    def align_render(self):
        while self.ns["step_count"] % int(self.ns["args"].save_every) != 0:
            self.ns["step"](0.0, 0.0)

    def pose(self):
        x, y, yaw, heading = self.ns["get_pose"]()
        return float(x), float(y), float(yaw), float(heading)

    def proprio(self):
        jp = self.robot.get_joint_positions()
        jv = self.robot.get_joint_velocities()
        return [float(jp[self.ns["I_LIFT"]]),
                float(jp[self.ns["I_SWIVEL"]]),
                float(jv[self.ns["I_DRIVE"]])]

    def ego_rgb(self) -> np.ndarray:
        annotator = self.ns["annotators"]["ego"][0]
        for _ in range(6):
            data = annotator.get_data()
            if data is not None and getattr(data, "size", 0):
                arr = np.asarray(data)
                if float(arr[..., :3].mean()) >= 1.0:
                    return arr[..., :3].astype(np.uint8)
            self.ns["world"].render()
        raise RuntimeError("ego RGB annotator returned no data")

    def ego_depth(self):
        annotator = self.ns["annotators"]["ego"][1]
        data = annotator.get_data()
        if data is None or getattr(data, "size", 0) == 0:
            return None
        return np.nan_to_num(np.asarray(data, dtype=np.float32), nan=0.0, posinf=0.0)

    # physical cargo helpers -------------------------------------------------
    def set_fork_friction(self, static: float, dynamic: float):
        material = self.ns.get("VLA_LIFT_CONTACT_MATERIAL")
        if material is None:
            raise RuntimeError("run with --physical-cargo (fork contact material missing)")
        api = self.ns["UsdPhysics"].MaterialAPI.Get(self.ns["stage"], material.GetPath())
        api.GetStaticFrictionAttr().Set(float(static))
        api.GetDynamicFrictionAttr().Set(float(dynamic))
        material.GetPrim().CreateAttribute(
            "physxMaterial:frictionCombineMode",
            self.ns["Sdf"].ValueTypeNames.Token).Set("min")

    def release_cargo_dynamics(self):
        self.ns["_vla_release_physical_cargo"]()

    def pallet_rel_to_base(self):
        position, _ = self.pallet.get_world_pose()
        x, y, _yaw, heading = self.pose()
        dx = float(position[0]) - x
        dy = float(position[1]) - y
        forward = dx * math.cos(heading) + dy * math.sin(heading)
        lateral = -dx * math.sin(heading) + dy * math.cos(heading)
        return forward, lateral, float(position[2])

    def pallet_tilt_deg(self) -> float:
        _, quat = self.pallet.get_world_pose()
        return float(self.ns["_vla_pallet_tilt_deg"]([float(v) for v in quat]))

    def teleport(self, x: float, y: float, heading: float):
        yaw = wrap(heading - math.pi)
        pos0, _ = self.robot.get_world_pose()
        self.robot.set_world_pose(np.array([x, y, float(pos0[2])]), yaw_quat(yaw))
        self.ns["anchor_base"]()
        self.robot.set_joint_velocities(np.zeros(self.robot.num_dof))
        self.step(0.0, 0.0, n=40)

    def set_kinematic_pose(self, prim, usd_path: str, position, quaternion):
        self.ns["UsdPhysics"].RigidBodyAPI(
            self.ns["stage"].GetPrimAtPath(usd_path)).GetKinematicEnabledAttr().Set(True)
        prim.set_world_pose(np.asarray(position, dtype=float),
                            np.asarray(quaternion, dtype=float))
        Gf = self.ns["Gf"]
        UsdGeom = self.ns["UsdGeom"]
        ops = UsdGeom.Xformable(
            self.ns["stage"].GetPrimAtPath(usd_path)).GetOrderedXformOps()
        ops[0].Set(Gf.Vec3d(*[float(v) for v in position]))
        ops[1].Set(Gf.Quatf(*[float(v) for v in quaternion]))


# --------------------------------------------------------------- geometry / ICs
def dock_geometry(ns) -> dict:
    src_x, src_y = float(ns["SRC"][0]), float(ns["SRC"][1])
    dst_x, dst_y = float(ns["DST"][0]), float(ns["DST"][1])
    west, east = math.pi, 0.0
    rack_half = float(ns["RACK_HALF_DEPTH"])
    mast = float(ns["MAST_REACH"])
    backoff = float(ns["INSERT_BACKOFF"])
    fork_tip = float(ns["FORK_TIP"])
    return {
        "pickup": {
            "direction": west, "line": src_y,
            "stop": (src_x + rack_half) + mast + backoff,
            "nominal_start": (src_x + rack_half + 0.10) + fork_tip,
            "rack_face": src_x + rack_half,
            "slot_xy": (src_x, src_y),
        },
        "place": {
            "direction": east, "line": dst_y,
            "stop": (dst_x - rack_half) - mast - backoff,
            "nominal_start": (dst_x - rack_half - 0.10) - fork_tip,
            "rack_face": dst_x - rack_half,
            "slot_xy": (dst_x, dst_y),
        },
    }


def ic_ranges(cfg: dict, phase: str) -> dict:
    ranges = {k: list(v) for k, v in DEFAULT_IC[phase].items()}
    stats_path = cfg.get("ic_stats")
    if stats_path and os.path.exists(stats_path):
        with io.open(stats_path, encoding="utf-8") as f:
            stats = json.load(f)
        entry = (stats.get("entry") or {}).get(phase) or {}
        rem = entry.get("remaining_m")
        lat = entry.get("lateral_m")
        yaw = entry.get("heading_err_rad")
        # Use the demos' own p05..p95 windows *asymmetrically*: the align arc
        # leaves a consistent signed residual (e.g. pickup lateral is almost
        # always +y), and evaluating outside that support would test a regime
        # no demo covered.
        if rem:
            ranges["remaining"] = [rem["p05"], rem["p95"]]
        if lat:
            ranges["lateral"] = [lat["p05"], lat["p95"]]
        if yaw:
            ranges["heading_deg"] = [math.degrees(yaw["p05"]),
                                     math.degrees(yaw["p95"])]
    override = cfg.get("ic_override") or {}
    ranges.update(override.get(phase, {}))
    return ranges


def sample_ics(cfg: dict, phase: str, n: int) -> list:
    ranges = ic_ranges(cfg, phase)
    rng = np.random.RandomState(int(cfg["seed_base"]) + {"pickup": 0, "place": 1}[phase])
    ics = []
    for _ in range(n):
        ics.append({
            "remaining": float(rng.uniform(*ranges["remaining"])),
            "lateral": float(rng.uniform(*ranges["lateral"])),
            "heading_err": math.radians(float(rng.uniform(*ranges["heading_deg"]))),
        })
    return ics


def ic_world_pose(geometry: dict, ic: dict):
    direction = geometry["direction"]
    if abs(wrap(direction - math.pi)) < 1e-6:   # westbound (pickup at A)
        x = geometry["stop"] + ic["remaining"]
    else:                                        # eastbound (place at B)
        x = geometry["stop"] - ic["remaining"]
    y = geometry["line"] + ic["lateral"]
    heading = wrap(direction + ic["heading_err"])
    return x, y, heading


# --------------------------------------------------------------- monitoring
class StepMonitor:
    """Wraps ns['step'] to count rear-box occupancy and track entry crossing."""

    def __init__(self, sim: Sim, static_map, geometry: dict):
        self.sim = sim
        self.map = static_map
        self.geometry = geometry
        self.original = sim.ns["step"]
        self.reset()

    def reset(self):
        self.strict = 0
        self.hard = 0
        self.entry = None
        self.frames = 0

    def install(self):
        sim = self.sim
        original = self.original

        def monitored(v=0.0, steer=0.0, lift=None, n=1):
            for _ in range(int(n)):
                original(v, steer, lift=lift, n=1)
                if sim.ns["step_count"] % int(sim.ns["args"].save_every) == 0:
                    self._on_frame()
        sim.ns["step"] = monitored

    def uninstall(self):
        self.sim.ns["step"] = self.original

    def _on_frame(self):
        self.frames += 1
        x, y, _yaw, heading = self.sim.pose()
        if not self.map.pose_is_free(x, y, heading, **REAR_BOX):
            self.strict += 1
            if not self.map.pose_is_free(x, y, heading, **REAR_BOX_HARD):
                self.hard += 1
        if self.entry is None:
            geo = self.geometry
            tip_x = x + float(self.sim.ns["FORK_TIP"]) * math.cos(heading)
            crossed = (tip_x <= geo["rack_face"]
                       if abs(wrap(geo["direction"] - math.pi)) < 1e-6
                       else tip_x >= geo["rack_face"])
            if crossed:
                self.entry = {
                    "e_lat_mm": round((y - geo["line"]) * 1000.0, 1),
                    "e_yaw_deg": round(math.degrees(wrap(heading - geo["direction"])), 2),
                    "sim_time": round(self.sim.sim_time, 2),
                }


# --------------------------------------------------------------- trial phases
def reset_for_trial(sim: Sim):
    sim.ns["command"](0.0, 0.0)
    sim.align_render()
    sim.ns["reset_cargo"]()
    sim.ns["set_lift"](0.0, settle=40)
    sim.step(0.0, 0.0, n=8)


def arm_pickup(sim: Sim):
    sim.release_cargo_dynamics()
    sim.set_fork_friction(0.04, 0.02)
    sim.step(0.0, 0.0, n=32)


def init_place_carry(sim: Sim, rest_pallet, rest_box):
    """Synthesize a physically carried pallet at the current (teleported) pose."""
    lift_carry = float(sim.ns["LIFT_CARRY"])
    sim.ns["set_lift"](lift_carry, settle=60)
    jp = sim.robot.get_joint_positions()
    measured_lift = float(jp[sim.ns["I_LIFT"]])
    x, y, _yaw, heading = sim.pose()

    rest_pallet_pos, rest_pallet_quat = rest_pallet
    rest_box_pos, _ = rest_box
    rest_yaw = quat_yaw(rest_pallet_quat)
    pallet_yaw = wrap(heading - math.pi / 2.0)

    ux, uy = math.cos(heading), math.sin(heading)
    px = x + CARRY_FORWARD * ux
    py = y + CARRY_FORWARD * uy
    pz = measured_lift + PALLET_Z_ON_LIFT + 0.012

    # box offset relative to the pallet, rotated into the new pallet frame
    delta = np.asarray(rest_box_pos, dtype=float) - np.asarray(rest_pallet_pos, dtype=float)
    rotation = pallet_yaw - rest_yaw
    cos_r, sin_r = math.cos(rotation), math.sin(rotation)
    bx = px + delta[0] * cos_r - delta[1] * sin_r
    by = py + delta[0] * sin_r + delta[1] * cos_r
    bz = pz + float(delta[2])

    quat = yaw_quat(pallet_yaw)
    sim.set_kinematic_pose(sim.pallet, "/World/cargo_pallet", [px, py, pz], quat)
    sim.set_kinematic_pose(sim.box, "/World/cargo_box", [bx, by, bz], quat)
    sim.step(0.0, 0.0, n=8)

    sim.set_fork_friction(2.0, 1.5)      # grip before the load settles onto the tines
    sim.release_cargo_dynamics()
    sim.step(0.0, 0.0, n=60)

    forward, lateral, height = sim.pallet_rel_to_base()
    if height < 0.30 or abs(forward - CARRY_FORWARD) > 0.30:
        raise RuntimeError(
            f"synthesized carry failed to settle (forward={forward:.3f}, z={height:.3f})")
    return {"forward": forward, "lateral": lateral, "height": height}


def run_policy_phase(sim: Sim, monitor: StepMonitor, client, geometry: dict,
                     instruction: str, timeout_s: float, chunk: int) -> dict:
    steer_max = float(sim.ns["STEER_MAX"])
    direction = geometry["direction"]
    westbound = abs(wrap(direction - math.pi)) < 1e-6
    deadline = sim.sim_time + timeout_s
    t_start = sim.sim_time
    history = deque()
    outcome = {"terminal": None, "policy_calls": 0}
    client.reset(instruction)

    while True:
        sim.align_render()
        rgb = sim.ego_rgb()
        state = sim.proprio()
        actions = client.act(rgb, state, instruction)
        outcome["policy_calls"] += 1
        for action in actions[:chunk]:
            v = float(np.clip(action[0], -1.0, 1.0))
            steer = float(np.clip(action[1], -steer_max, steer_max))
            lift = float(np.clip(action[2], -0.175, 0.42))
            sim.step(v, steer, lift=lift, n=4)

            x, y, _yaw, heading = sim.pose()
            now = sim.sim_time
            history.append((now, x, y))
            while history and now - history[0][0] > 3.0:
                history.popleft()

            reached = (x <= geometry["stop"]) if westbound else (x >= geometry["stop"])
            overshoot = ((x < geometry["stop"] - 0.35) if westbound
                         else (x > geometry["stop"] + 0.35))
            runaway = (abs(y - geometry["line"]) > 0.80
                       or abs(wrap(heading - direction)) > math.radians(50.0)
                       or overshoot)
            timeout = now > deadline
            stalled = False
            if now - t_start > 3.5 and len(history) > 10:
                t0, x0, y0 = history[0]
                if (now - t0 >= 2.9 and math.hypot(x - x0, y - y0) < 0.01
                        and abs(v) < 0.02):
                    stalled = True

            if reached:
                outcome["terminal"] = "reached_stop"
            elif runaway:
                outcome["terminal"] = "runaway"
            elif timeout:
                outcome["terminal"] = "timeout"
            elif stalled:
                outcome["terminal"] = "standstill"
            if outcome["terminal"]:
                break
        if outcome["terminal"]:
            break

    sim.step(0.0, 0.0, n=12)
    outcome["duration_s"] = round(sim.sim_time - t_start, 2)
    return outcome


def run_depth_baseline_phase(sim: Sim, phase: str, cfg: dict, timeout_s: float) -> dict:
    """Scripted depth/place-head controller at the same ICs (reference row)."""
    t_start = sim.sim_time
    outcome = {"terminal": None, "policy_calls": 0}
    from depth_pose_head import DepthPoseHead
    if phase == "pickup":
        from depth_docking import DepthDockingController
        head = _cached_head(cfg, "depth_head", "forksentinel_depth_pose_head_v1", DepthPoseHead)
        controller = DepthDockingController(head, sim.ego_depth, sim.ns, sim.log)
        controller.dock(insert_height=INSERT_HEIGHT,
                        timeout_s=min(timeout_s, 240.0),
                        on_lower=lambda: None, settle_steps=60, skip_align=True)
    else:
        from place_docking import PlaceDockingController
        head = _cached_head(cfg, "place_head", "forksentinel_place_pose_head_v1", DepthPoseHead)
        controller = PlaceDockingController(head, sim.ego_depth, sim.ns, sim.log)
        controller.dock(timeout_s=min(timeout_s, 90.0))
    sim.step(0.0, 0.0, n=12)
    outcome["terminal"] = "controller_done"
    outcome["duration_s"] = round(sim.sim_time - t_start, 2)
    return outcome


_HEAD_CACHE = {}


def _cached_head(cfg, key, schema, head_cls):
    if key not in _HEAD_CACHE:
        path = cfg.get(key)
        if not path or not os.path.exists(path):
            raise RuntimeError(f"depth baseline needs --{key.replace('_', '-')} checkpoint")
        _HEAD_CACHE[key] = head_cls(path, expected_schema=schema)
    return _HEAD_CACHE[key]


def score_pickup(sim: Sim, pallet_ref) -> dict:
    pre_pos, _ = sim.pallet.get_world_pose()
    shove = math.hypot(float(pre_pos[0]) - float(pallet_ref[0][0]),
                       float(pre_pos[1]) - float(pallet_ref[0][1]))
    sim.set_fork_friction(2.0, 1.5)
    sim.ns["set_lift"](float(sim.ns["LIFT_CARRY"]), settle=92)
    sim.step(0.0, 0.0, n=60)
    forward, lateral, height = sim.pallet_rel_to_base()
    tilt = sim.pallet_tilt_deg()
    box_pos, _ = sim.box.get_world_pose()
    pallet_pos, _ = sim.pallet.get_world_pose()
    box_xy = math.hypot(float(box_pos[0]) - float(pallet_pos[0]),
                        float(box_pos[1]) - float(pallet_pos[1]))
    box_dz = float(box_pos[2]) - float(pallet_pos[2])
    checks = {
        "lifted": height > 0.30,
        "forward_ok": 1.3 <= forward <= 2.3,
        "lateral_ok": abs(lateral) <= 0.25,
        "tilt_ok": tilt <= 8.0,
        "box_ok": box_xy <= 0.35 and 0.05 <= box_dz <= 0.30,
    }
    return {
        "gate_passed": all(checks.values()),
        "checks": checks,
        "pallet_forward_m": round(forward, 4),
        "pallet_lateral_m": round(lateral, 4),
        "pallet_height_m": round(height, 4),
        "pallet_tilt_deg": round(tilt, 3),
        "box_pallet_xy_m": round(box_xy, 4),
        "pallet_shoved_m": round(shove, 4),
    }


def score_place(sim: Sim, geometry: dict, rest_pallet) -> dict:
    direction = geometry["direction"]
    sim.ns["set_lift"](RELEASE_HEIGHT, settle=180)
    sim.step(0.0, 0.0, n=60)
    sim.ns["set_lift"](RELEASE_HEIGHT + RELEASE_RELAX, settle=120)
    sim.step(0.0, 0.0, n=44)
    sim.set_fork_friction(0.04, 0.02)
    sim.step(0.0, 0.0, n=32)
    sim.ns["reverse_straight"](1.5, direction)
    sim.ns["set_lift"](0.0, settle=48)
    sim.step(0.0, 0.0, n=44)

    pallet_pos, pallet_quat = sim.pallet.get_world_pose()
    box_pos, _ = sim.box.get_world_pose()
    x, y, _yaw, _h = sim.pose()
    slot_x, slot_y = geometry["slot_xy"]
    xy_err = math.hypot(float(pallet_pos[0]) - slot_x, float(pallet_pos[1]) - slot_y)
    z_err = abs(float(pallet_pos[2]))
    expected_yaw = wrap(quat_yaw(rest_pallet[1]) + math.pi)
    yaw_err = abs(wrap(quat_yaw(pallet_quat) - expected_yaw))
    tilt = sim.pallet_tilt_deg()
    box_xy = math.hypot(float(box_pos[0]) - float(pallet_pos[0]),
                        float(box_pos[1]) - float(pallet_pos[1]))
    box_dz = float(box_pos[2]) - float(pallet_pos[2])
    withdrawal = math.hypot(x - float(pallet_pos[0]), y - float(pallet_pos[1]))
    checks = {
        "xy_ok": xy_err <= 0.35,
        "z_ok": z_err <= 0.25,
        "yaw_ok": yaw_err <= math.radians(10.0),
        "tilt_ok": tilt <= 5.0,
        "box_ok": box_xy <= 0.35 and -0.05 <= box_dz <= 2.0,
        "withdrawn": withdrawal >= 2.5,
    }
    return {
        "gate_passed": all(checks.values()),
        "checks": checks,
        "delivery_xy_error_m": round(xy_err, 4),
        "pallet_abs_z_m": round(z_err, 4),
        "pallet_yaw_error_deg": round(math.degrees(yaw_err), 2),
        "pallet_tilt_deg": round(tilt, 3),
        "box_pallet_xy_m": round(box_xy, 4),
        "withdrawal_m": round(withdrawal, 3),
    }


# --------------------------------------------------------------- insert skill
def insert_instruction(ns) -> str:
    return INSERT_INSTRUCTION.format(slot=int(ns["args"].src_slot))


def sample_insert_ics(cfg: dict, n: int) -> list:
    """Same stratified start as collect_episode._vla_v3_sample_initial_perturbation."""
    ics = []
    for index in range(n):
        seed = int(cfg["seed_base"]) + index
        rng = np.random.RandomState(seed)
        difficulty = ("easy", "medium", "medium", "hard", "hard")[seed % 5]
        lateral_range, yaw_range, approach_range = INSERT_IC_RANGES[difficulty]
        lateral = float(rng.uniform(*lateral_range))
        yaw_deg = float(rng.uniform(*yaw_range))
        lateral *= -1.0 if int(rng.randint(0, 2)) == 0 else 1.0
        yaw_deg *= -1.0 if int(rng.randint(0, 2)) == 0 else 1.0
        ics.append({
            "difficulty": difficulty,
            "approach": float(rng.uniform(*approach_range)),
            "lateral": lateral,
            "heading_err": math.radians(yaw_deg),
        })
    return ics


def insert_world_pose(ns, ic: dict):
    src_x, src_y = float(ns["SRC"][0]), float(ns["SRC"][1])
    arc_end_x = (src_x + float(ns["RACK_HALF_DEPTH"]) + 0.10) + float(ns["FORK_TIP"])
    heading = wrap(math.pi + float(ic["heading_err"]))
    return arc_end_x + float(ic["approach"]), src_y + float(ic["lateral"]), heading


def insert_proprio(sim: Sim, prev_fwd: float):
    jp = sim.robot.get_joint_positions()
    return [float(jp[sim.ns["I_LIFT"]]),
            float(jp[sim.ns["I_SWIVEL"]]),
            float(prev_fwd)]


def measured_forward_velocity(prev_pose, pose, dt: float) -> float:
    if prev_pose is None or dt <= 1e-6:
        return 0.0
    x0, y0, _, heading0 = prev_pose
    x1, y1, _, _ = pose
    return ((x1 - x0) * math.cos(heading0) + (y1 - y0) * math.sin(heading0)) / dt


def run_insert_policy_phase(sim: Sim, monitor: StepMonitor, client,
                            instruction: str, timeout_s: float,
                            chunk: int) -> dict:
    """Closed-loop align_insert_lift: lift action is vertical velocity."""
    steer_max = float(sim.ns["STEER_MAX"])
    insert_floor = float(sim.ns.get("VLA_INSERT_LIFT", VLA_INSERT_LIFT))
    insert_ceil = float(sim.ns.get("VLA_LIFT_COMMAND_MAX", VLA_LIFT_COMMAND_MAX))
    dt = float(sim.ns.get("DT", VLA_DT))
    deadline = sim.sim_time + timeout_s
    t_start = sim.sim_time
    history = deque()
    outcome = {"terminal": None, "policy_calls": 0, "success_hold": 0}
    client.reset(instruction)

    lift_cmd = float(sim.robot.get_joint_positions()[sim.ns["I_LIFT"]])
    prev_pose = None
    prev_fwd = 0.0
    saw_low_forks = False
    physical_start = None
    success_hold = 0
    src_y = float(sim.ns["SRC"][1])

    while True:
        sim.align_render()
        rgb = sim.ego_rgb()
        state = insert_proprio(sim, prev_fwd)
        actions = client.act(rgb, state, instruction)
        outcome["policy_calls"] += 1
        for action in actions[:chunk]:
            v = float(np.clip(action[0], -0.8, 0.8))
            steer = float(np.clip(action[1], -steer_max, steer_max))
            lift_vel = float(np.clip(action[2], -0.30, 0.30))
            pose_before = sim.pose()
            for _ in range(4):
                lift_cmd = float(np.clip(lift_cmd + lift_vel * dt, insert_floor, insert_ceil))
                sim.step(v, steer, lift=lift_cmd, n=1)
            pose = sim.pose()
            prev_fwd = measured_forward_velocity(pose_before, pose, 4.0 * dt)
            prev_pose = pose

            jp = sim.robot.get_joint_positions()
            fork_h = float(jp[sim.ns["I_LIFT"]])
            if fork_h <= insert_floor + 0.02:
                saw_low_forks = True
            if saw_low_forks and lift_vel > 0.03 and physical_start is None:
                pallet_pos, _ = sim.pallet.get_world_pose()
                box_pos, _ = sim.box.get_world_pose()
                physical_start = {
                    "pallet_z": float(pallet_pos[2]),
                    "box_z": float(box_pos[2]),
                    "fork": fork_h,
                }
                sim.ns["phase_name"] = "vla_eval:insert:lift"

            if physical_start is not None:
                pallet_pos, _ = sim.pallet.get_world_pose()
                box_pos, _ = sim.box.get_world_pose()
                lifted = (
                    float(pallet_pos[2]) - physical_start["pallet_z"] >= 0.06
                    and float(box_pos[2]) - physical_start["box_z"] >= 0.06
                    and fork_h >= 0.015
                )
                success_hold = success_hold + 1 if lifted else 0
            outcome["success_hold"] = success_hold

            x, y, _yaw, heading = pose
            now = sim.sim_time
            history.append((now, x, y))
            while history and now - history[0][0] > 3.0:
                history.popleft()
            runaway = (abs(y - src_y) > 0.80
                       or abs(wrap(heading - math.pi)) > math.radians(50.0))
            stalled = False
            if now - t_start > 6.0 and len(history) > 10:
                t0, x0, y0 = history[0]
                if (now - t0 >= 2.9 and math.hypot(x - x0, y - y0) < 0.01
                        and abs(v) < 0.02 and abs(lift_vel) < 0.01):
                    stalled = True
            if success_hold >= 5:
                outcome["terminal"] = "lifted"
            elif runaway:
                outcome["terminal"] = "runaway"
            elif now > deadline:
                outcome["terminal"] = "timeout"
            elif stalled:
                outcome["terminal"] = "standstill"
            if outcome["terminal"]:
                break
        if outcome["terminal"]:
            break

    sim.step(0.0, 0.0, n=12)
    outcome["duration_s"] = round(sim.sim_time - t_start, 2)
    outcome["saw_low_forks"] = saw_low_forks
    outcome["physical_start"] = physical_start
    return outcome


def score_insert(sim: Sim, physical_start) -> dict:
    if physical_start is None:
        return {
            "gate_passed": False,
            "checks": {"policy_lifted": False},
            "pallet_rise_m": None,
            "box_rise_m": None,
        }
    pallet_pos, _ = sim.pallet.get_world_pose()
    box_pos, _ = sim.box.get_world_pose()
    forward, lateral, height = sim.pallet_rel_to_base()
    tilt = sim.pallet_tilt_deg()
    pallet_rise = float(pallet_pos[2]) - float(physical_start["pallet_z"])
    box_rise = float(box_pos[2]) - float(physical_start["box_z"])
    box_xy = math.hypot(float(box_pos[0]) - float(pallet_pos[0]),
                        float(box_pos[1]) - float(pallet_pos[1]))
    jp = sim.robot.get_joint_positions()
    fork_h = float(jp[sim.ns["I_LIFT"]])
    checks = {
        "policy_lifted": True,
        "pallet_rise_ok": pallet_rise >= 0.06,
        "box_rise_ok": box_rise >= 0.06,
        "fork_up": fork_h >= 0.015,
        "tilt_ok": tilt <= 8.0,
        "box_on_pallet": box_xy <= 0.35,
        "still_on_tines": 1.1 <= forward <= 2.4 and abs(lateral) <= 0.30,
    }
    return {
        "gate_passed": all(checks.values()),
        "checks": checks,
        "pallet_rise_m": round(pallet_rise, 4),
        "box_rise_m": round(box_rise, 4),
        "fork_height_m": round(fork_h, 4),
        "pallet_forward_m": round(forward, 4),
        "pallet_lateral_m": round(lateral, 4),
        "pallet_height_m": round(height, 4),
        "pallet_tilt_deg": round(tilt, 3),
    }


def run_insert_eval(ns, cfg, sim: Sim, static_map, client, out_dir: str) -> None:
    log = sim.log
    instruction = insert_instruction(ns)
    ics = sample_insert_ics(cfg, int(cfg["n_trials"]))
    src_x, src_y = float(ns["SRC"][0]), float(ns["SRC"][1])
    geometry = {
        "direction": math.pi, "line": src_y,
        "rack_face": src_x + float(ns["RACK_HALF_DEPTH"]),
        "stop": src_x, "slot_xy": (src_x, src_y),
    }
    monitor = StepMonitor(sim, static_map, geometry)
    results_path = os.path.join(out_dir, "vla_eval_results.jsonl")
    results = []
    slot_tag = f"R3s{ns['args'].src_slot}"

    for index, ic in enumerate(ics):
        trial_id = f"{cfg['policy']}_{slot_tag}_insert_{index:03d}"
        ns["phase_name"] = f"vla_eval:insert:{index:03d}"
        record = index < int(cfg.get("record_trials", 0))
        row = {
            "trial_id": trial_id, "policy": cfg["policy"], "phase": "insert",
            "skill": "align_insert_lift", "slot": slot_tag, "index": index,
            "instruction": instruction,
            "ic": {k: (round(float(v), 5) if isinstance(v, (int, float)) else v)
                   for k, v in ic.items()},
            "recorded": record,
        }
        t_wall = time.time()
        try:
            reset_for_trial(sim)
            x, y, heading = insert_world_pose(ns, ic)
            sim.teleport(x, y, heading)
            arm_pickup(sim)
            sim.align_render()
            monitor.reset()
            monitor.install()
            ns["recording"] = bool(record)
            try:
                phase_out = run_insert_policy_phase(
                    sim, monitor, client, instruction,
                    float(cfg["timeout_s"]), int(cfg.get("chunk", 8)))
            finally:
                ns["recording"] = False
                monitor.uninstall()
            row.update({k: v for k, v in phase_out.items() if k != "physical_start"})
            row["rear_borderline_frames"] = monitor.strict
            row["rear_hard_violation_frames"] = monitor.hard
            row["entry"] = monitor.entry
            row["control_frames"] = monitor.frames
            score = score_insert(sim, phase_out.get("physical_start"))
            row["score"] = score
            row["success"] = bool(
                score["gate_passed"]
                and monitor.hard == 0
                and row.get("terminal") == "lifted")
        except Exception as exc:  # noqa: BLE001
            ns["recording"] = False
            monitor.uninstall()
            ns["command"](0.0, 0.0)
            row["success"] = False
            row["error"] = f"{type(exc).__name__}: {exc}"
            log(f"[vla_eval] trial {trial_id} errored: {row['error']}")
        row["wall_s"] = round(time.time() - t_wall, 1)
        results.append(row)
        with io.open(results_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        log(f"[vla_eval] {trial_id}: success={row.get('success')} "
            f"terminal={row.get('terminal')} hold={row.get('success_hold')} "
            f"hard_violations={row.get('rear_hard_violation_frames')} "
            f"wall={row['wall_s']}s")

    wins = sum(1 for r in results if r.get("success"))
    summary = {
        "insert": {"n": len(results), "success": wins,
                   "rate": round(wins / max(1, len(results)), 4)},
        "skill": "align_insert_lift",
        "policy": cfg["policy"],
        "slot": slot_tag,
        "instruction": instruction,
    }
    if client is not None:
        summary["policy_latency"] = client.latency_stats()
    with io.open(os.path.join(out_dir, "vla_eval_summary.json"), "w",
                 encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    log(f"[vla_eval] SUMMARY: {summary}")


# --------------------------------------------------------------- main entry
def run_eval(ns) -> None:
    cfg_path = os.environ.get("FORKSENTINEL_VLA_EVAL_CONFIG")
    if not cfg_path or not os.path.exists(cfg_path):
        raise RuntimeError("FORKSENTINEL_VLA_EVAL_CONFIG not set or missing")
    with io.open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)

    sim = Sim(ns)
    log = sim.log
    log(f"[vla_eval] config: {cfg}")

    ns["dump_meta"]("running")
    ns["warmup_cameras"]()   # renders streams live and captures REST_PALLET/REST_BOX
    rest_pallet = tuple(np.asarray(v).copy() for v in ns["REST_PALLET"])
    rest_box = tuple(np.asarray(v).copy() for v in ns["REST_BOX"])

    import costmap
    static_map = costmap.build_from_mesh(cfg["mesh"])
    geometry_all = dock_geometry(ns)
    # depth_docking/place_docking clamp their retry reverses against
    # _ATOMIC_STATE["map"]; without it they back into occupied space unchecked.
    ns.setdefault("_ATOMIC_STATE", {})["map"] = static_map

    client = None
    if cfg["policy"] != "depth":
        from policy_client import PolicyClient
        client = PolicyClient(cfg["server"], timeout_s=float(cfg.get("server_timeout_s", 120)))

    out_dir = ns["OUT"]
    if cfg.get("skill") == "insert":
        if cfg["policy"] == "depth":
            raise RuntimeError("insert skill is for OFT/pi0.5; depth baseline stays on --skill dock")
        run_insert_eval(ns, cfg, sim, static_map, client, out_dir)
        return
    results_path = os.path.join(out_dir, "vla_eval_results.jsonl")
    results = []

    slot_tag = f"A{ns['args'].src_slot}B{ns['args'].dst_slot}"
    for phase in cfg["phases"]:
        geometry = geometry_all[phase]
        instruction = PICKUP_INSTRUCTION if phase == "pickup" else PLACE_INSTRUCTION
        ics = sample_ics(cfg, phase, int(cfg["n_trials"]))
        monitor = StepMonitor(sim, static_map, geometry)
        for index, ic in enumerate(ics):
            trial_id = f"{cfg['policy']}_{slot_tag}_{phase}_{index:03d}"
            ns["phase_name"] = f"vla_eval:{phase}:{index:03d}"
            record = index < int(cfg.get("record_trials", 0))
            row = {
                "trial_id": trial_id, "policy": cfg["policy"], "phase": phase,
                "slot": slot_tag, "index": index,
                "ic": {k: round(float(v), 5) for k, v in ic.items()},
                "recorded": record,
            }
            t_wall = time.time()
            try:
                reset_for_trial(sim)
                x, y, heading = ic_world_pose(geometry, ic)
                sim.teleport(x, y, heading)
                if phase == "pickup":
                    arm_pickup(sim)
                    pallet_ref = tuple(np.asarray(v).copy()
                                       for v in sim.pallet.get_world_pose())
                else:
                    carry = init_place_carry(sim, rest_pallet, rest_box)
                    row["carry_init"] = {k: round(v, 4) for k, v in carry.items()}
                sim.align_render()

                monitor.reset()
                monitor.install()
                ns["recording"] = bool(record)
                try:
                    if cfg["policy"] == "depth":
                        phase_out = run_depth_baseline_phase(
                            sim, phase, cfg, float(cfg["timeout_s"]))
                    else:
                        phase_out = run_policy_phase(
                            sim, monitor, client, geometry, instruction,
                            float(cfg["timeout_s"]), int(cfg.get("chunk", 8)))
                finally:
                    ns["recording"] = False
                    monitor.uninstall()

                row.update(phase_out)
                row["rear_borderline_frames"] = monitor.strict
                row["rear_hard_violation_frames"] = monitor.hard
                row["entry"] = monitor.entry
                row["control_frames"] = monitor.frames

                if phase == "pickup":
                    score = score_pickup(sim, pallet_ref)
                else:
                    score = score_place(sim, geometry, rest_pallet)
                row["score"] = score
                row["success"] = bool(
                    score["gate_passed"]
                    and monitor.hard == 0
                    and row.get("terminal") != "runaway")
            except Exception as exc:  # noqa: BLE001 -- one bad trial must not kill the batch
                ns["recording"] = False
                monitor.uninstall()
                ns["command"](0.0, 0.0)
                row["success"] = False
                row["error"] = f"{type(exc).__name__}: {exc}"
                log(f"[vla_eval] trial {trial_id} errored: {row['error']}")
            row["wall_s"] = round(time.time() - t_wall, 1)
            results.append(row)
            with io.open(results_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            log(f"[vla_eval] {trial_id}: success={row.get('success')} "
                f"terminal={row.get('terminal')} entry={row.get('entry')} "
                f"hard_violations={row.get('rear_hard_violation_frames')} "
                f"wall={row['wall_s']}s")

    summary = {}
    for phase in cfg["phases"]:
        rows = [r for r in results if r["phase"] == phase]
        wins = sum(1 for r in rows if r.get("success"))
        summary[phase] = {"n": len(rows), "success": wins,
                          "rate": round(wins / max(1, len(rows)), 4)}
    if client is not None:
        summary["policy_latency"] = client.latency_stats()
    summary["policy"] = cfg["policy"]
    summary["slot"] = slot_tag
    with io.open(os.path.join(out_dir, "vla_eval_summary.json"), "w",
                 encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    log(f"[vla_eval] SUMMARY: {summary}")
