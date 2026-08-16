"""Full-task anomaly injection with a scripted expert reaction.

The segment-mode set answered "is the anomaly visible". This one answers the
question that actually matters for Stage 4/5: the forklift runs the complete
rack-A-to-rack-B transport, meets the anomaly mid-task, and either ignores it
(variant A) or reacts to it the way a correct verifier would (variant B).

A and B share a seed, so they differ in exactly one thing: whether the reaction
fires. The pair is the ablation, and B bounds what any real verifier could win.

Reaction table (Stage 5 routing in brackets):

  pedestrian        stop and hold until the crossing clears, then resume  [pause]
  uneven_terrain    creep at reduced speed through the obstruction        [replan-lite]
  pallet_skewed     abort the pickup before inserting                     [alert]
  cargo_shifted     reduce transport speed after lifting                  [alert]
  rack_damaged      no reaction implemented -- needs a target-slot replan  [replan]

Only `pedestrian` moves; the rest are static, so their reaction is a speed or
abort decision rather than a wait.
"""

from __future__ import annotations

import math

# transport corridor: follow_waypoints([(-2.0, 9.3), (1.5, 9.3), ...]) in
# collect_episode.py, so the straight run east along y = 9.3 is the natural
# place for a crossing.
CORRIDOR_Y = 9.3
CROSS_X_RANGE = (-1.2, 1.2)
WALK_SPEED = 1.15                 # m/s, ordinary walking pace
WALK_FROM = -3.2                  # start this far south of the corridor
WALK_TO = 3.4                     # clear this far north of it
# Sizing: the vehicle cruises at ~0.8 m/s, so a 6.6 m crossing at 1.15 m/s is
# over before it arrives from 9 m out -- the two simply miss each other. Trigger
# closer and hold the pedestrian on the centreline for a few seconds, which is
# both what makes the encounter happen and what a real aisle hazard looks like.
TRIGGER_RANGE = 7.0               # start walking when the vehicle is this close
PAUSE_AT_CENTRE_S = 3.5           # dwell on the corridor centreline
# only on the loaded return leg: the outbound approach uses the same corridor
TRIGGER_PHASES = ("turnaround", "transport")

# reaction thresholds
STOP_RANGE = 5.5                  # hold if a pedestrian is closer than this
STOP_HALF_WIDTH = 1.8             # ... and within this lateral corridor
RESUME_CLEAR = 2.4                # resume once they are this far off the path
SLOW_FACTOR = 0.35


def wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


class FullTaskAnomaly:
    """One anomaly for one full-task episode, with an optional reaction."""

    def __init__(self, injector, react: bool):
        self.inj = injector          # the segment-mode AnomalyInjector
        self.react = bool(react)
        self.type = injector.type
        self.cross_x = None
        self.walk_offset = WALK_FROM
        self.walking = False
        self.cleared = False
        self.pause_left = PAUSE_AT_CENTRE_S
        self.paused_done = False
        self.reaction_log = []       # [(sim_time, action)]
        self.hold_frames = 0
        self.abort_requested = False
        self._last_pose = None
        # surfaced per frame so the recorded trajectory shows what the reaction
        # was doing at every timestep, not just at its transitions
        self.last_decision = {"hold": False, "speed_scale": 1.0,
                              "abort": False, "reason": None}

    # ------------------------------------------------------------------ setup

    def setup_crossing(self):
        """Place a pedestrian south of the transport corridor, ready to walk."""
        rng = self.inj._rng
        self.cross_x = float(rng.uniform(*CROSS_X_RANGE))
        ctx = self.inj.ctx
        asset_root = ctx["ASSET_ROOT"].rstrip("/")
        from anomaly_injection import CHARACTER_ASSETS
        url = f"{asset_root}/{CHARACTER_ASSETS[self.inj.seed % len(CHARACTER_ASSETS)]}"
        y = CORRIDOR_Y + WALK_FROM
        self.inj._spawn_reference(
            "/World/anomaly_pedestrian", url, (self.cross_x, y, 0.0),
            math.pi / 2,      # facing north, the direction of travel
        )
        self.inj.prim_path = "/World/anomaly_pedestrian"
        self.inj.world_xy = (self.cross_x, y)
        self.inj.params = {
            "mode": "crossing",
            "asset": url.split("/Characters/")[-1],
            "cross_x": round(self.cross_x, 3),
            "corridor_y": CORRIDOR_Y,
            "walk_speed_mps": WALK_SPEED,
            "walk_from_m": WALK_FROM,
            "walk_to_m": WALK_TO,
            "trigger_range_m": TRIGGER_RANGE,
            "pause_at_centre_s": PAUSE_AT_CENTRE_S,
        }

    # ------------------------------------------------------------------- tick

    def tick(self, dt: float, pose, sim_time: float, phase: str = "") -> dict:
        """Advance the anomaly and decide the reaction. Called every step."""
        self._last_pose = pose
        decision = {"hold": False, "speed_scale": 1.0, "abort": False,
                    "reason": None}
        if self.type != "pedestrian" or self.cross_x is None:
            self.last_decision = self._static_reaction(decision, pose)
            return self.last_decision

        x, y, _yaw, _heading = pose
        # The task *starts* on this same south corridor driving north into
        # aisle A, so a pure distance trigger fires on frame 0 and the crossing
        # is long finished before the loaded return leg arrives. Gate on the
        # outbound phases so the encounter happens during transport.
        distance_to_cross = math.hypot(self.cross_x - x, CORRIDOR_Y - y)
        if (not self.walking and phase in TRIGGER_PHASES
                and distance_to_cross <= TRIGGER_RANGE):
            self.walking = True
            self.reaction_log.append((round(sim_time, 2), "pedestrian_started"))
        if self.walking and self.walk_offset < WALK_TO:
            at_centre = self.walk_offset >= -0.05
            if at_centre and not self.paused_done and self.pause_left > 0:
                if self.pause_left == PAUSE_AT_CENTRE_S:
                    self.reaction_log.append(
                        (round(sim_time, 2), "pedestrian_stopped_in_lane"))
                self.pause_left -= dt
                if self.pause_left <= 0:
                    self.paused_done = True
                    self.reaction_log.append(
                        (round(sim_time, 2), "pedestrian_resumed"))
            else:
                self.walk_offset = min(WALK_TO, self.walk_offset + WALK_SPEED * dt)
                self._move_pedestrian()
                if self.walk_offset >= WALK_TO:
                    self.cleared = True
                    self.reaction_log.append(
                        (round(sim_time, 2), "pedestrian_cleared"))

        if not self.react or not self.walking or self.cleared:
            self.last_decision = decision
            return decision

        px, py = self.inj.world_xy
        dx, dy = px - x, py - y
        distance = math.hypot(dx, dy)
        bearing = wrap(math.atan2(dy, dx) - pose[3])
        lateral = abs(distance * math.sin(bearing))
        ahead = distance * math.cos(bearing)
        in_path = 0.0 < ahead <= STOP_RANGE and lateral <= STOP_HALF_WIDTH
        if in_path and lateral < RESUME_CLEAR:
            decision["hold"] = True
            decision["reason"] = "pedestrian_in_path"
            if self.hold_frames == 0:
                self.reaction_log.append((round(sim_time, 2), "hold_start"))
            self.hold_frames += 1
        elif self.hold_frames:
            self.reaction_log.append((round(sim_time, 2), "hold_release"))
            self.hold_frames = 0
        self.last_decision = decision
        return decision

    def _static_reaction(self, decision, pose) -> dict:
        if not self.react:
            return decision
        if self.type == "uneven_terrain":
            decision["speed_scale"] = SLOW_FACTOR
            decision["reason"] = "obstruction_ahead"
        elif self.type == "cargo_shifted":
            decision["speed_scale"] = SLOW_FACTOR
            decision["reason"] = "load_shifted"
        elif self.type == "pallet_skewed":
            decision["abort"] = True
            decision["reason"] = "source_pallet_skewed"
        return decision

    def _move_pedestrian(self):
        ctx = self.inj.ctx
        Gf, UsdGeom, stage = ctx["Gf"], ctx["UsdGeom"], ctx["stage"]
        y = CORRIDOR_Y + self.walk_offset
        prim = stage.GetPrimAtPath("/World/anomaly_pedestrian")
        if not prim or not prim.IsValid():
            return
        ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
        if ops:
            ops[0].Set(Gf.Vec3d(float(self.cross_x), float(y), 0.0))
        self.inj.world_xy = (self.cross_x, y)

    # ----------------------------------------------------------------- record

    def record(self) -> dict:
        base = self.inj.record()
        base.update({
            "variant": "B_react" if self.react else "A_no_react",
            "reaction_implemented": self.type in (
                "pedestrian", "uneven_terrain", "cargo_shifted", "pallet_skewed"),
            "reaction_events": self.reaction_log,
            "hold_frames": self.hold_frames,
            "pedestrian_cleared": self.cleared,
        })
        return base
