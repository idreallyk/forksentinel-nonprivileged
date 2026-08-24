"""Dock the forks from ego depth instead of from the simulator's pose.

This is the one step no other sensor can serve.  Facing a rack the truck's
cross-track error -- the millimetre that decides whether the tines enter the
pockets -- lies along the aisle, and that is precisely the axis scan matching
cannot resolve.  The depth head measures it directly (1.54 mm RMSE on e_lat,
retrained on row 3) because it looks at the pallet rather than at the
warehouse.

Neither the control law nor the phase thresholds are invented here.  Both are
the v3 configuration already validated closed-loop over the frozen paired-50:
the law was regressed off the expert's own recorded commands
(``steer = 2.0048*e_lat - 2.4967*e_yaw``, R^2 = 0.9982) and the switch points
were measured on the training split.  Only the source of (e_lat, e_yaw, e_long)
changes, from privileged geometry to the network, so a closed-loop difference
attributes to the sensor and not to retuning.

The fork-lowering atom of the v3 phase machine is reproduced here rather than
left to the preceding ``set_fork_height`` skill, because the ego camera is
mounted on the lift carriage (``/forklift_b_ROS/lift/ego_cam``): the mast
height *is* the viewpoint.  Measured on the collected episodes, every training
approach flies at fork height -0.0035 and drops to -0.148 at a standstill at
e_long = -0.548.  Docking the whole way at insertion height puts the camera
139 mm below anything the head has seen, and it shows: in runs/fullnonpriv2 the
head reported 188 mm of cross-track from the very first frame, saturated the
steering at 20 deg, and the truck never advanced.

This was tried once before (runs/depthdock3) and measured worse, so it was
reverted.  That measurement could not have decided anything: the head in use
then was trained on rows 0 and 2 and deployed on row 3, so both configurations
were far outside its distribution and the comparison was noise against noise.
With a row-3 head the mast height is the only variable left.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional

import numpy as np

import insert_gate
from costmap import VEHICLE_HALF_WIDTH, VEHICLE_REAR

# --- v3 constants, copied from the validated policy ------------------------
# Phase switches, measured on the training split; identical across all ten
# rack/slot configurations.  e_long grows as the truck advances.
STOP_ALIGN_E_LONG = -0.5481
STOP_INSERT_E_LONG = 0.2206

ALIGN_SPEED = 0.15
ALIGN_TIP_GAIN = 3.0
ALIGN_HEADING_GAIN = 2.0
ALIGN_MAX_STEER = math.radians(20.0)

INSERT_SPEED = 0.18
INSERT_TIP_GAIN = 2.0
INSERT_HEADING_GAIN = 2.5
INSERT_MAX_STEER = math.radians(12.0)

SPEED_FLOOR = 0.08
SPEED_GAIN = 0.65
STEER_MAX = math.radians(58.0)

POLICY_HZ = 15.0

# Training-split support of the head, from the cached test targets.  Outside
# this the prediction is extrapolation and the run should say so rather than
# steer on it.
E_LONG_TRAINED = (-1.3617, 0.2516)

# How much cross-track may be carried into the pockets is measured from the
# runs, in insert_gate.py, not set here.  Every literal this file used to carry
# was argued from the same two episodes -- 3.1 mm worked, 23.4 mm drove into
# the rack -- and each tightening cost more than it bought: at 10 mm eleven
# runs bounced off the gate three to seven times and timed out without ever
# lowering the forks, while the 34 insertions that did complete handed over
# anywhere from 0.7 to 19.9 mm with no trend in what they delivered.

# What actually loses an insertion is the estimate, not the hand-over.  In all
# three episodes that ended 0.75 m past the pallet the head's e_long collapsed
# by ~0.14 m after the mast came down and stayed there, and because the phase
# was keyed on e_long alone the controller quietly reverted to the align law --
# 20 deg of lock against 12, on a reading that was no longer measuring the
# pallet -- and drove on it until the timeout.  Two observations catch that.
# The mast is down and the truck is between the pockets, so the phase is
# latched at the hand-over rather than re-derived from a number that can move.
# And the truck only ever drives forward across the insertion, so e_long can
# only rise: a sustained fall is proof the estimate is gone, not that the
# pallet moved.  The head's own e_long p95 is 15.6 mm, so 50 mm is three times
# the noise it admits to, against the 140 mm the lost runs actually fell.
LOST_ESTIMATE_DROP_M = 0.050
LOST_ESTIMATE_READS = 3

# What the truck can actually correct before the hand-over.  It arrives 0.70 m
# from the pallet and the insertion itself needs 0.77 m of that, leaving 0.15 m
# of align runway -- against 0.77 m in every training episode.  At 20 deg of
# lock that buys about 64 mm of tip correction, and the pose it inherits comes
# from the scan matcher, which is worth 0.10-0.23 m.  So a bad entry is not a
# rare event to be tolerated; it is the expected case, and the runway has to be
# bought back.  Standing further off was tried and the aisle has no room for it
# (runs/fullnonpriv7).  Reversing 0.85 m along the dock axis does *not* have
# room: facing west at the A4 mouth it puts the rear into the opposite pallet
# (wide_one_8104e at (-5.41, 15.64)).  The accepted hand-off
# (wide_noalign3_seed8104) inserts on the first in-ceiling read and never
# reverses.  A retry only runs when the rear box stays free after the retreat.
RETRY_BACKOFF_M = 0.85
RETRY_SPEED = 0.25
# The reverse leg holds the dock line instead of retreating straight.  Rear
# steering responds directly in reverse -- the steered wheel leads the motion
# -- which is why the collector's own reverse_line holds a line over 6 m legs
# (skill 008).  These are its constants: lateral error maps to a heading
# offset into the line (0.25 rad/m, capped 0.15 rad) and the heading loop
# closes on that.  A straight retreat re-prints the entry error and each
# forward approach only removes ~35% of it (reval6_8104: 110 -> 75 -> 58 mm),
# so the convergence has to come from somewhere; reversing at 0.25 m/s with
# the offset capped buys up to ~12 cm of cross-track per retreat.
BACKOFF_LINE_GAIN = 0.25
BACKOFF_LINE_MAX_RAD = 0.15
BACKOFF_STEER_GAIN = 1.5
# Combined align law cancels here: with residual yaw the steer zeroes at
# e_lat = (2/3)*e_yaw, and reval3_8104 parked exactly there -- 2.26 deg of
# yaw, 26.1 mm of cross-track, four identical approaches.  Yaw below 0.4 deg
# moves that equilibrium under 5 mm, inside the 8 mm hand-over, so the trim
# repeats until the head reads the residual inside this tolerance.
YAW_TRIM_TOLERANCE_RAD = math.radians(0.4)
YAW_TRIM_SHUTTLE_M = 0.14
YAW_TRIM_SPEED = 0.18
# A single pass moved the heading 0.11 deg instead of the kinematic 1.3
# (reval3_8104, and reval4_8104 even measured it going backwards): each leg
# lasts 0.78 s and the steering actuator spends most of it still swinging
# toward the commanded angle, so the mirrored legs mostly cancel.  Pre-set
# the steering at a standstill before each leg and size the angle from the
# shuttle geometry: one pass turns 2*(shuttle/L)*tan(steer), L = 1.9 m from
# the measured 1.19 m full-lock radius, so tan(steer) ~= e_yaw * L / (2 *
# shuttle).  The gain is 80% of that to approach from one side; the loop's
# own re-reads absorb the rest.
YAW_TRIM_PRESET_STEPS = 30
YAW_TRIM_GAIN = 5.4
YAW_TRIM_MAX_STEER = math.radians(20.0)
YAW_TRIM_MAX_PASSES = 6


class DepthDockingController:
    """Drive the fine approach and the insertion from predicted pose error."""

    def __init__(self, head: Any, depth_reader: Callable[[], Optional[np.ndarray]],
                 namespace: dict, logger: Callable[[str], None]) -> None:
        self.head = head
        self.read_depth = depth_reader
        self.ns = namespace
        self.log = logger
        self.samples: list[dict] = []
        self.misses = 0
        self.out_of_support = 0
        self.lowered_at: Optional[dict] = None
        self.retries: list[dict] = []
        self.yaw_trims: list[dict] = []
        self.gate = insert_gate.load()
        self.lost_estimate: Optional[dict] = None
        self.arrivals: list[list[float]] = []
        self.pass_cost_s: dict[str, list[float]] = {"trim": [], "backoff": []}
        self.pass_taken: Optional[tuple[str, float]] = None
        self.entered_on_budget: Optional[dict] = None
        self.skip_align = False

    # -- cadence -----------------------------------------------------------

    def _stride(self) -> int:
        """Physics steps per command, landing on a render so depth is fresh.

        The collector only renders on the steps it saves, so reading the depth
        annotator off-cadence returns the previous frame.  15 Hz is the rate the
        policy was validated at; when the save cadence does not divide into it
        evenly, round up to the save cadence rather than act on a stale frame.
        """
        target = max(1, int(round(1.0 / (POLICY_HZ * float(self.ns["DT"])))))
        if not self.ns.get("recording"):
            return target
        save_every = max(1, int(self.ns["args"].save_every))
        return max(save_every, save_every * round(target / save_every))

    # -- control -----------------------------------------------------------

    def command(self, e_lat: float, e_yaw: float, e_long: float,
                inserting: bool = False) -> tuple[float, float]:
        """One v3 command: the expert's law, with the head supplying the state.

        ``inserting`` latches the phase once the forks are down.  Deriving it
        from e_long alone let a collapsed estimate hand the truck back to the
        align law with the mast already between the pockets.
        """
        if inserting or e_long >= STOP_ALIGN_E_LONG:
            remaining = max(STOP_INSERT_E_LONG - e_long, 0.0)
            steer = INSERT_TIP_GAIN * e_lat - INSERT_HEADING_GAIN * e_yaw
            steer = float(np.clip(steer, -INSERT_MAX_STEER, INSERT_MAX_STEER))
            speed = min(INSERT_SPEED, max(SPEED_FLOOR, SPEED_GAIN * remaining))
        else:
            remaining = max(STOP_ALIGN_E_LONG - e_long, 0.0)
            lat_term = ALIGN_TIP_GAIN * e_lat
            yaw_term = ALIGN_HEADING_GAIN * e_yaw
            # Expert combined law is kept for the well-aligned case.  Outside
            # the hand-over the two terms cancel and another approach
            # reprints the same 24 mm / 3° (reval2_8104).
            if (abs(e_lat) > self.gate.envelope_m
                    and abs(yaw_term) > abs(lat_term)):
                steer = -yaw_term
            else:
                steer = lat_term - yaw_term
            steer = float(np.clip(steer, -ALIGN_MAX_STEER, ALIGN_MAX_STEER))
            speed = min(ALIGN_SPEED, max(SPEED_FLOOR, SPEED_GAIN * remaining))
        return speed, float(np.clip(steer, -STEER_MAX, STEER_MAX))

    # -- budget ------------------------------------------------------------

    def _insertion_reserve_s(self, settle_steps: int) -> float:
        """Seconds the hand-over itself still needs after the last approach.

        Geometry rather than history: the mast comes down over ``settle_steps``
        at a standstill, then the truck covers the fixed 0.77 m between the
        phase switch and the stop.  Priced at the speed floor, the slowest the
        profile can fly it, so the reserve is never less than the spend.
        """
        push_s = (STOP_INSERT_E_LONG - STOP_ALIGN_E_LONG) / SPEED_FLOOR
        return settle_steps * float(self.ns["DT"]) + push_s

    def _affordable(self, remaining_s: float, kind: str,
                    settle_steps: int) -> bool:
        """Is there budget left for one more pass of this kind, and the insert?

        Priced from this run's own passes rather than from a figure carried in
        the file, because what a pass costs is set by the hand-off it inherits
        and the runs disagree by half about it (reval13_9033 spent 22 s a
        cycle, reval14_1517 26 s).  The widest one seen is the estimate: the
        point of asking is not to be right on average but to not start a pass
        that cannot finish.  Unmeasured kinds are affordable if the reserve
        fits -- the budget was sized for several, and refusing the first pass
        on no evidence would hand over at the nav error every time.
        """
        costs = self.pass_cost_s[kind]
        return remaining_s > (max(costs) if costs else 0.0) + \
            self._insertion_reserve_s(settle_steps)

    def _free_reverse_distance(self, desired_m: float,
                               minimum_m: float = 0.35) -> Optional[float]:
        """Longest dock-axis retreat (up to ``desired_m``) with the rear free.

        The 0.85 m retreat that converges best does not always fit: facing
        west at the A4 mouth the opposite pallet starts ~0.5-0.9 m behind
        the rear (wide_one_8104e backed into it).  Refusing to retreat at
        all was tried in the settle1 batch and priced: insertions handed
        over at 35-42 mm doubled the delivery error and dropped one load.
        So clamp the retreat to the free space instead -- the historical
        0.55 m retreat walked 34 -> 19 mm from exactly these arrivals.

        Returns None when even ``minimum_m`` does not fit (or the rear is
        already inside occupancy).  The unit-test plant has no map, so this
        stays open there.
        """
        costmap = (self.ns.get("_ATOMIC_STATE") or {}).get("map")
        pose_fn = self.ns.get("get_pose")
        if costmap is None or pose_fn is None:
            return float(desired_m)
        x, y, _yaw, heading = pose_fn()
        rear = dict(front=0.0, rear=VEHICLE_REAR,
                    half_width=VEHICLE_HALF_WIDTH, clearance=0.0)
        if not costmap.pose_is_free(x, y, heading, **rear):
            return None
        distance = float(desired_m)
        while distance >= float(minimum_m) - 1e-9:
            nx = x - distance * math.cos(heading)
            ny = y - distance * math.sin(heading)
            if costmap.pose_is_free(nx, ny, heading, **rear):
                return distance
            distance -= 0.05
        return None

    def _back_off(self, e_lat: float, e_yaw: float, e_long: float,
                  stride: int, distance_m: float = RETRY_BACKOFF_M) -> None:
        """Reverse along the dock axis, holding the dock line, to buy another
        approach.

        Measured by the head's own e_long, so the retry is as non-privileged as
        the approach it is repeating.  The retreat used to hold the steering
        straight, which preserved the cross-track error for the next approach
        to shave 35% off (reval6_8104: 110 -> 75 -> 58 mm, then the clock ran
        out).  Rear steering responds directly in reverse -- the steered wheel
        leads the motion -- so the retreat itself can close on the line.  The
        law is the collector's own reverse_line, signs verified against its
        forward twin dock_straight: cross-track maps to a heading offset into
        the line and the heading loop closes on that with the reversed gain.
        """
        ns = self.ns
        steer_sign = float(ns["steer_sign"])
        target = e_long - float(distance_m)
        start_time = float(ns["sim_time"])
        last_lat, last_yaw = e_lat, e_yaw
        while True:
            if float(ns["sim_time"]) - start_time > 20.0:
                break
            depth = self.read_depth()
            prediction = self.head.predict(depth) if depth is not None else None
            if prediction is not None:
                if float(prediction["e_long_m"]) <= target:
                    last_lat = float(prediction["e_lat_m"])
                    last_yaw = float(prediction["e_yaw_rad"])
                    break
                last_lat = float(prediction["e_lat_m"])
                last_yaw = float(prediction["e_yaw_rad"])
            offset = float(np.clip(
                BACKOFF_LINE_GAIN * last_lat,
                -BACKOFF_LINE_MAX_RAD, BACKOFF_LINE_MAX_RAD))
            # Sign measured on gate arrivals, which are read well inside the
            # head's support.  (e_yaw + offset) walked arrivals 58 -> 42 -> 20
            # -> 18 -> 10 mm and docked in 126 s (reval8_8104); flipping it to
            # (e_yaw - offset) slowed them to 65 -> 63 -> 45 -> 34 -> 22 mm and
            # timed out (reval9_8104).  The e_lat rise both report *during* the
            # retreat (~+40 mm at e_long -1.35, the support edge) is the head
            # extrapolating, not the base moving, so it does not pick the sign.
            steer = float(np.clip(
                BACKOFF_STEER_GAIN * (last_yaw + offset),
                -ALIGN_MAX_STEER, ALIGN_MAX_STEER))
            ns["step"](-RETRY_SPEED, steer_sign * steer, n=stride)
        ns["step"](0.0, 0.0, n=10)
        self.retries.append({
            "at_e_long_m": round(e_long, 4),
            "at_e_lat_mm": round(e_lat * 1000.0, 3),
            "at_e_yaw_deg": round(math.degrees(e_yaw), 4),
            "backed_off_to_e_long_m": round(target, 4),
            "backoff_end_e_lat_mm": round(last_lat * 1000.0, 3),
            "backoff_end_e_yaw_deg": round(math.degrees(last_yaw), 4),
        })
        self.log(f"深度制导对接: 横向误差 {e_lat * 1000.0:+.1f}mm 超出插入段支撑, "
                 f"沿线倒车 {float(distance_m):.2f}m 重新接近 "
                 f"(第 {len(self.retries)} 次, 倒车末横向 {last_lat * 1000.0:+.1f}mm)")

    def _finish_on_travel(self, trusted: dict, steer: float,
                          stride: int) -> None:
        """Push the rest of the insertion on commanded travel, not on the head.

        Reached only once the estimate has been shown to be gone, and only
        after the mast is down, which is the one stretch of the approach where
        dead reckoning is enough: the truck is already lined up on the pockets,
        the remaining travel is a straight 0.77 m along the dock axis, and the
        insertions that completed barely move e_lat over it at all (16.5 mm in,
        13.8 mm out on batch1_seed7538; 19.9 in, 17.3 out on batch1_seed9033).
        So the last trusted steering is held and the expert's own speed profile
        is flown against the distance still owed, rather than against a reading
        that is no longer measuring the pallet.
        """
        ns = self.ns
        step_m = float(ns["DT"]) * stride
        e_long = float(trusted["e_long_m"])
        travelled = 0.0
        while e_long < STOP_INSERT_E_LONG:
            speed = min(INSERT_SPEED,
                        max(SPEED_FLOOR,
                            SPEED_GAIN * (STOP_INSERT_E_LONG - e_long)))
            ns["step"](speed, float(ns["steer_sign"]) * steer, n=stride)
            e_long += speed * step_m
            travelled += speed * step_m
        ns["step"](0.0, 0.0, n=10)
        self.lost_estimate["finished_travel_m"] = round(travelled, 4)
        self.log(f"深度制导对接: 估计失效后按里程补足插入 {travelled:.3f}m "
                 f"(保持转向 {math.degrees(steer):+.2f}deg)")

    def _trim_yaw(self, e_yaw: float, stride: int) -> None:
        """Null heading in place from the head, without spending dock runway.

        Forward then reverse the same distance with mirrored steer: rear-steer
        yaw adds and translation cancels.  Same geometry as the privileged
        ``fine_heading_trim``, but the error is the head's e_yaw and the pass
        repeats on the head's own re-read until the residual is inside
        tolerance.  Each leg starts with the steering pre-swung at a
        standstill: at 0.14 m the leg is shorter than the actuator's travel,
        which is why the old single moving pass changed the heading by
        0.1 deg instead of the kinematic 1.3.
        """
        ns = self.ns
        steer_sign = float(ns["steer_sign"])
        leg_steps = max(1, int(
            YAW_TRIM_SHUTTLE_M / (YAW_TRIM_SPEED * float(ns["DT"]))))
        for _ in range(YAW_TRIM_MAX_PASSES):
            if abs(e_yaw) <= YAW_TRIM_TOLERANCE_RAD:
                break
            steer = float(np.clip(
                -YAW_TRIM_GAIN * e_yaw,
                -YAW_TRIM_MAX_STEER, YAW_TRIM_MAX_STEER))
            for velocity, applied in (
                    (YAW_TRIM_SPEED, steer), (-YAW_TRIM_SPEED, -steer)):
                ns["step"](0.0, steer_sign * applied, n=YAW_TRIM_PRESET_STEPS)
                ns["step"](velocity, steer_sign * applied, n=leg_steps)
            ns["step"](0.0, 0.0, n=stride)
            depth = self.read_depth()
            prediction = self.head.predict(depth) if depth is not None else None
            trimmed_to = (float(prediction["e_yaw_rad"])
                          if prediction is not None else None)
            self.yaw_trims.append({
                "at_e_yaw_deg": round(math.degrees(e_yaw), 4),
                "steer_deg": round(math.degrees(steer), 2),
                "after_e_yaw_deg": (round(math.degrees(trimmed_to), 4)
                                    if trimmed_to is not None else None),
            })
            self.log(
                f"深度制导对接: 插入门前航向精修 {math.degrees(e_yaw):+.2f}deg"
                + (f" -> {math.degrees(trimmed_to):+.2f}deg"
                   if trimmed_to is not None else " (无深度读数, 中止)"))
            if trimmed_to is None:
                break
            e_yaw = trimmed_to

    def dock(self, insert_height: float, timeout_s: float = 45.0,
             on_lower: Optional[Callable[[], None]] = None,
             settle_steps: int = 60,
             skip_align: bool = False) -> dict:
        """Close the approach under depth guidance.

        The stop test is the head's own e_long, so no part of this consults the
        simulator's pose -- not the steering, not the speed, not the endpoint.
        The mast comes down at the phase boundary, at a standstill, which is
        where every training episode lowered it.

        ``skip_align`` is the experiment after ``align_to_pose``: if the head
        already reads inside the insertion ceiling, do not spend the remaining
        runway on the align law or another pass.  Lower now and insert.  Wider
        than that still uses the existing approach, because nothing in the
        runs has inserted there.
        """
        ns = self.ns
        start_time = float(ns["sim_time"])
        stride = self._stride()
        last: Optional[dict] = None
        trusted: Optional[dict] = None
        best_e_long = -math.inf
        drops = 0
        self.skip_align = bool(skip_align)

        while True:
            if float(ns["sim_time"]) - start_time > timeout_s:
                raise RuntimeError(
                    f"depth docking timed out after {timeout_s:.0f}s; "
                    f"last prediction {last}")

            depth = self.read_depth()
            prediction = self.head.predict(depth) if depth is not None else None
            if prediction is None:
                # Hold the last command rather than invent a pose: a dropped
                # frame is not evidence that the pallet moved.  With nothing to
                # hold yet, sit still and wait for the first usable frame.
                self.misses += 1
                if last is None:
                    ns["step"](0.0, 0.0, n=stride)
                    continue
                prediction = last
            last = prediction

            e_lat = float(prediction["e_lat_m"])
            e_yaw = float(prediction["e_yaw_rad"])
            e_long = float(prediction["e_long_m"])
            if not (E_LONG_TRAINED[0] <= e_long <= E_LONG_TRAINED[1]):
                self.out_of_support += 1

            if e_long >= STOP_INSERT_E_LONG:
                ns["step"](0.0, 0.0, n=10)
                break

            if self.lowered_at is not None:
                # Across the insertion the truck only drives forward and the
                # pallet does not move, so e_long can only rise.  A fall that
                # outlasts the head's own noise is therefore not a measurement,
                # and steering on it is what put three runs 0.75 m past the
                # pallet.  Finish the push on the distance still owed instead.
                if e_long > best_e_long:
                    best_e_long = e_long
                    trusted = prediction
                    drops = 0
                elif e_long < best_e_long - LOST_ESTIMATE_DROP_M:
                    drops += 1
                    if drops >= LOST_ESTIMATE_READS:
                        self.lost_estimate = {
                            "at_sim_time_s": round(float(ns["sim_time"]), 3),
                            "best_e_long_m": round(best_e_long, 4),
                            "fell_to_e_long_m": round(e_long, 4),
                            "trusted_e_lat_mm": round(
                                float(trusted["e_lat_m"]) * 1000.0, 3),
                        }
                        self.log(
                            f"深度制导对接: 插入中 e_long 由 {best_e_long:+.3f} "
                            f"跌至 {e_long:+.3f}m, 判定估计失效")
                        _speed, steer = self.command(
                            float(trusted["e_lat_m"]),
                            float(trusted["e_yaw_rad"]),
                            float(trusted["e_long_m"]), inserting=True)
                        self._finish_on_travel(trusted, steer, stride)
                        break

            at_phase_boundary = e_long >= STOP_ALIGN_E_LONG
            direct_insert = (skip_align and self.lowered_at is None
                             and self.gate.tolerates(e_lat))
            if self.lowered_at is None and (at_phase_boundary or direct_insert):
                now = float(ns["sim_time"])
                if self.pass_taken is not None:
                    kind, began = self.pass_taken
                    self.pass_cost_s[kind].append(now - began)
                    self.pass_taken = None
                self.arrivals.append([round(now, 3),
                                      round(e_lat * 1000.0, 2),
                                      round(math.degrees(e_yaw), 3)])
                if direct_insert and not at_phase_boundary:
                    self.log(
                        f"深度制导对接: align_to_pose 后直接插入 "
                        f"{e_lat * 1000.0:+.1f}mm @ e_long={e_long:+.3f}m "
                        f"(上限 {self.gate.ceiling_m * 1e3:.1f}mm)")
                if (not self.gate.tolerates(e_lat)
                        and not direct_insert):
                    # Only back off wider than the ceiling.  23 mm is inside
                    # what the runs have already inserted (ceiling 23.11 mm);
                    # another pass used to shave 16-23 mm down to 8-12 mm and
                    # cost 25 s each time.  Insert here instead.
                    kind = ("trim" if abs(e_yaw) > YAW_TRIM_TOLERANCE_RAD
                            else "backoff")
                    remaining_s = timeout_s - (now - start_time)
                    # Out of budget only stops the loop inside the range that
                    # has been demonstrated.  Wider than anything ever
                    # inserted, keep working and let the clock decide: running
                    # out of time is a failed episode, driving the tines into
                    # the rack edge is a damaged one.
                    if (self._affordable(remaining_s, kind, settle_steps)
                            or not self.gate.tolerates(e_lat)):
                        # The retreat must fit the free space behind the
                        # rear.  The trim shuttles 0.14 m; the backoff wants
                        # 0.85 m but converges from 0.35 m too, just slower.
                        desired = (YAW_TRIM_SHUTTLE_M + 0.06
                                   if kind == "trim" else RETRY_BACKOFF_M)
                        room = self._free_reverse_distance(
                            desired, minimum_m=(YAW_TRIM_SHUTTLE_M + 0.06
                                                if kind == "trim" else 0.35))
                        if room is not None:
                            self.pass_taken = (kind, now)
                            if kind == "trim":
                                self._trim_yaw(e_yaw, stride)
                            else:
                                self._back_off(e_lat, e_yaw, e_long, stride,
                                               distance_m=room)
                            continue
                        if self.gate.tolerates(e_lat):
                            self.log(
                                f"深度制导对接: 车尾无{kind}空间, "
                                f"{e_lat * 1000.0:+.1f}mm 在上限内, 直接插入")
                        else:
                            # No room to converge and wider than anything
                            # demonstrated: burn clock, not tines.  settle1
                            # priced the insert-anyway branch at double the
                            # delivery error and one dropped load.
                            self.log(
                                f"深度制导对接: 车尾无空间且 "
                                f"{e_lat * 1000.0:+.1f}mm 超上限, 原地等待")
                            ns["step"](0.0, 0.0, n=stride)
                            continue
                    # Timing out at the door is how these approaches now end:
                    # the nav hand-off is running 2-3x wider than the batch
                    # this gate is measured from and a pass only takes a
                    # quarter off, so the loop converges but slowly
                    # (reval14_1517 walked 137 -> 105 -> 103 -> 76 -> 58 -> 58
                    # -> 53 -> 21 mm and lost the clock at 21).  Spending what
                    # is left on the insertion beats spending it on a pass
                    # that cannot finish: no insertion has been lost for being
                    # handed over too wide, only for losing the estimate, and
                    # that is now watched for.
                    self.entered_on_budget = {
                        "e_lat_mm": round(e_lat * 1000.0, 3),
                        "envelope_mm": round(self.gate.envelope_m * 1e3, 3),
                        "ceiling_mm": round(self.gate.ceiling_m * 1e3, 3),
                        "arrivals": len(self.arrivals),
                        "remaining_s": round(remaining_s, 2),
                    }
                    self.log(
                        f"深度制导对接: 预算不足以再走一次{kind}, "
                        f"按本次最好结果 {e_lat * 1000.0:+.1f}mm 交接 "
                        f"(常规门 {self.gate.envelope_m * 1e3:.1f}mm, "
                        f"上限 {self.gate.ceiling_m * 1e3:.1f}mm, "
                        f"剩余 {remaining_s:.1f}s)")
                elif (not self.gate.admits(e_lat)
                        and self.gate.tolerates(e_lat)):
                    self.log(
                        f"深度制导对接: 门口 {e_lat * 1000.0:+.1f}mm 在上限 "
                        f"{self.gate.ceiling_m * 1e3:.1f}mm 内, 直接插入")
                # The approach ends here.  Stop, hand the load to PhysX, lower
                # the mast, and only then enter the pockets -- the same order,
                # at the same e_long, as every episode the head was trained on.
                ns["step"](0.0, 0.0, n=10)
                if on_lower is not None:
                    on_lower()
                ns["set_lift"](insert_height, settle=settle_steps)
                measured = float(
                    ns["robot"].get_joint_positions()[ns["I_LIFT"]])
                self.lowered_at = {
                    "e_long_m": round(e_long, 4),
                    "e_lat_mm": round(e_lat * 1000.0, 3),
                    "e_yaw_deg": round(math.degrees(e_yaw), 4),
                    "target_height_m": insert_height,
                    "measured_height_m": round(measured, 4),
                }
                self.log(f"深度制导对接: 相位切换处降叉 {self.lowered_at}")
                # The gate has just accepted this read, so it is the one state
                # in the insertion that is trusted by construction.  Seeding
                # the monitor with it means a collapse on the very first frame
                # after the mast drops is caught too, not only one that comes
                # after the estimate has advanced.
                best_e_long = e_long
                trusted = prediction
                drops = 0
                continue

            inserting = self.lowered_at is not None
            speed, steer = self.command(e_lat, e_yaw, e_long,
                                        inserting=inserting)
            self.samples.append({
                "e_lat_m": e_lat, "e_yaw_rad": e_yaw, "e_long_m": e_long,
                "speed": speed, "steer_rad": steer,
                "phase": "insert" if inserting else "align",
                "sim_time_s": float(ns["sim_time"]),
            })
            ns["step"](speed, float(ns["steer_sign"]) * steer, n=stride)

        return self.report()

    # -- reporting ---------------------------------------------------------

    def report(self) -> dict:
        report = {
            "commands": len(self.samples),
            "prediction_misses": self.misses,
            "e_long_out_of_training_support": self.out_of_support,
            "lowered_at": self.lowered_at,
            "retries": self.retries,
            "retry_count": len(self.retries),
            "yaw_trims": self.yaw_trims,
            "insert_gate": self.gate.report(),
            # Every read the gate judged, in order: the convergence walk that
            # decides whether a run docks is otherwise only in the log text.
            "gate_arrivals": self.arrivals,
            "gate_arrival_columns": ["sim_time_s", "e_lat_mm", "e_yaw_deg"],
            "pass_cost_s": {k: [round(c, 2) for c in v]
                            for k, v in self.pass_cost_s.items()},
            "entered_on_budget": self.entered_on_budget,
            "lost_estimate": self.lost_estimate,
            "skip_align": self.skip_align,
            # The per-command trace, not just its summary.  Three runs ended
            # 0.75 m past the pallet and left nothing behind but aggregates, so
            # the reconstruction had to be guessed at from replays that did not
            # reproduce the live input.  At 15 Hz a dock is a few hundred rows.
            "trace": [
                [round(s["sim_time_s"], 3), round(s["e_long_m"], 4),
                 round(s["e_lat_m"] * 1000.0, 2),
                 round(math.degrees(s["e_yaw_rad"]), 3),
                 round(s["speed"], 3), round(math.degrees(s["steer_rad"]), 2)]
                for s in self.samples
            ],
            "trace_columns": ["sim_time_s", "e_long_m", "e_lat_mm",
                              "e_yaw_deg", "speed_mps", "steer_deg"],
        }
        if not self.samples:
            return report
        final = self.samples[-1]
        lateral = np.abs([s["e_lat_m"] for s in self.samples])
        insert = [s for s in self.samples if s["phase"] == "insert"]
        report.update({
            "align_commands": len(self.samples) - len(insert),
            "insert_commands": len(insert),
            "final_e_lat_mm": round(final["e_lat_m"] * 1000.0, 3),
            "final_e_yaw_deg": round(math.degrees(final["e_yaw_rad"]), 4),
            "final_e_long_mm": round(final["e_long_m"] * 1000.0, 3),
            "max_abs_e_lat_mm": round(float(lateral.max()) * 1000.0, 3),
            "steer_saturated_frac": round(float(np.mean(
                [abs(s["steer_rad"]) >= (INSERT_MAX_STEER - 1e-6)
                 if s["phase"] == "insert"
                 else abs(s["steer_rad"]) >= (ALIGN_MAX_STEER - 1e-6)
                 for s in self.samples])), 4),
        })
        if insert:
            entry = insert[0]
            report["insert_entry_e_lat_mm"] = round(entry["e_lat_m"] * 1000.0, 3)
            report["insert_entry_e_yaw_deg"] = round(
                math.degrees(entry["e_yaw_rad"]), 4)
        return report
