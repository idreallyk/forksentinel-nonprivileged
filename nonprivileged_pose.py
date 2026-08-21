"""Serve the navigation skills an estimated pose instead of the simulator's.

The atomic skills all read the collector's ``get_pose()``, and so do the
control primitives inside the collector itself (``dock_straight``,
``turn_to_heading``, ``reverse_straight``, ``reverse_line``).  Rather than
patch sixteen call sites and miss the ones inside the collector, this replaces
``get_pose`` in the collector namespace with a wrapper: navigation skills get
the scan-matched estimate, everything else keeps ground truth.

Scoped on purpose.  Docking needs millimetre cross-track, which the lidar
cannot supply -- the aisle runs along the very axis the scan cannot resolve
(measured: 0.10 m of along-aisle offset costs under 1% of match score, and
2.0 m partly re-aligns on the rack bay pitch).  That is the depth head's job.
Keeping the two swaps separate also means a closed-loop failure points at one
change, not two.

The estimator itself runs every checkpoint regardless of the active skill, so
it stays tracked through the privileged phases instead of being re-seeded.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np

from amcl_localizer import Amcl, AmclParams, LikelihoodField

HERE = Path(__file__).resolve().parent

# Skills driven by the estimate.  dock_linear is deliberately absent: it is the
# millimetre-precision step and belongs to the depth head.
NAV_SKILLS = frozenset({
    "nav_to_pose",
    "align_to_pose",
    "turn_to_heading",
    "reverse_line_to",
    "reverse_distance",
})


class NonPrivilegedPose:
    """Wraps get_pose so navigation reads an estimate, not the simulator."""

    def __init__(self, namespace: dict, calibration: Path, occupancy: Path,
                 lidar_reader: Any, logger: Callable[[str], None]) -> None:
        self.ns = namespace
        self.log = logger
        self.lidar = lidar_reader
        self.truth = namespace["get_pose"]

        cal = json.loads(Path(calibration).read_text(encoding="utf-8"))
        grid = np.load(occupancy, allow_pickle=True)
        field = LikelihoodField(
            np.asarray(grid["occupancy"]).astype(bool),
            (float(grid["origin"][0]), float(grid["origin"][1])),
            float(grid["resolution"]),
            2.0,
        )
        self.params = AmclParams(
            lidar_forward=float(cal["lidar_forward_m"]),
            lidar_lateral=float(cal["lidar_lateral_m"]),
            lidar_yaw_offset=math.radians(float(cal["lidar_yaw_offset_deg"])),
        )
        self.filter = Amcl(field_map=field, params=self.params)

        self.azimuth: np.ndarray | None = None
        self.estimate = None
        self._last_odom = None
        self.active_skill: Callable[[], str | None] | None = None
        self.updates = 0
        self.enabled = False
        # Physics runs at 60 Hz, the lidar at 10 Hz: refine every sixth step.
        self.refine_every = 6
        self._since_refine = 0
        # Nav2's AMCL refuses to update the filter until the robot has actually
        # moved (update_min_d / update_min_a), and skipping that is what broke
        # the first full non-privileged run: parked inside a destination rack
        # bay for 7.75 s of release_cargo, the matcher refined ~78 times against
        # a scan that never changed and random-walked to 94.6 deg of heading
        # error.  A degenerate view does not become more informative by being
        # matched again.  Thresholds are tighter than Nav2's 0.25 m / 0.2 rad
        # because this truck's odometry slips badly (M1: 7.7-13 m of drift over
        # 48 m), so it cannot be trusted as far between fixes.
        self.update_min_d = 0.10
        self.update_min_a = 0.05
        self._moved_d = 0.0
        self._moved_a = 0.0
        self.refines_skipped_stationary = 0
        # The same reasoning as the motion gate above, applied to the sensor
        # instead of the truck: matching a scan that has already been matched
        # is not an observation.  Standing still was only the case where that
        # was easy to see.  When the annotator falls behind its nominal 10 Hz
        # -- which it does, and silently -- the truck drives on while the
        # buffer repeats, and every re-match drags the estimate back to where
        # the scan was taken.  Measured across 71 runs: those whose opening
        # scans repeat stop 162.7 mm from the nav goal against 52.6 mm for
        # those whose scans are live, which is most of the way to explaining
        # why the docking approach now needs four times the retries.
        self._last_scan: np.ndarray | None = None
        self.scans_repeated = 0

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        """Seed at the true pose: the robot is given its start, not the map."""
        x, y, _yaw, heading = self.truth()
        self.filter.initialise((float(x), float(y), float(heading)))
        self.estimate = (float(x), float(y), float(heading))
        self._last_odom = self._odometry_pose()
        self.enabled = True
        self.log(f"非特权位姿已启用: 初始位姿 ({x:.3f}, {y:.3f}, "
                 f"{math.degrees(heading):.1f}deg), 导航技能改用扫描匹配估计")

    # -- odometry ----------------------------------------------------------

    def _odometry_pose(self) -> tuple[float, float, float]:
        """Dead-reckoned pose used only for the filter's motion increment."""
        if self.estimate is None:
            x, y, _yaw, heading = self.truth()
            return float(x), float(y), float(heading)
        return self.estimate

    def _motion_increment(self) -> tuple[float, float, float]:
        robot = self.ns["robot"]
        velocities = robot.get_joint_velocities()
        positions = robot.get_joint_positions()
        wheel = float(velocities[self.ns["I_DRIVE"]])
        swivel = float(positions[self.ns["I_SWIVEL"]])
        dt = float(self.ns["DT"])
        # Calibrated in M1: radius 0.13691 m, and the measured swivel joint maps
        # to curvature with 0.6587, not the controller's 0.549 which relates yaw
        # to the *semantic* steering command.
        arc = -0.13691 * wheel * dt
        return arc, 0.6587 * math.tan(swivel) * arc, dt

    # -- per-step ----------------------------------------------------------

    def checkpoint(self) -> None:
        """Dead-reckon every physics step; scan match at the sensor's own rate.

        Refining at 60 Hz was both ruinous and pointless: the first attempt
        managed 39 of 1967 frames before it had to be killed, and the lidar
        spins at 10 Hz so five of every six refinements would re-match a scan
        that had not changed.  Odometry carries the pose between updates, which
        is what it is good at over 0.1 s -- its failure mode is accumulation
        over tens of metres, not the next few centimetres.
        """
        if not self.enabled:
            return
        arc, dyaw, _dt = self._motion_increment()
        x, y, heading = self.estimate
        heading = heading + dyaw
        x += arc * math.cos(heading)
        y += arc * math.sin(heading)
        self.estimate = (x, y, heading)
        self._moved_d += abs(arc)
        self._moved_a += abs(dyaw)

        self._since_refine += 1
        if self._since_refine < self.refine_every:
            return
        self._since_refine = 0
        # Standing still is not new information.  Without this the filter walks
        # away from a correct pose whenever the truck pauses -- which it does
        # for seconds at a time, at exactly the spots where the view is most
        # degenerate (inside a rack bay, mast down, releasing the load).
        if self._moved_d < self.update_min_d and self._moved_a < self.update_min_a:
            self.refines_skipped_stationary += 1
            return

        ranges = self.lidar.latest()
        if ranges is None:
            return
        if self._last_scan is not None and np.array_equal(ranges, self._last_scan):
            self.scans_repeated += 1
            return
        self._last_scan = ranges
        # Cleared only now that a scan is actually going to be matched: a
        # missing or repeated frame should postpone the fix, not consume the
        # motion that had earned it.
        self._moved_d = 0.0
        self._moved_a = 0.0
        self._ensure_azimuth(ranges)
        # Much tighter than the offline search.  Between refinements the pose
        # has moved at most ~0.12 m (0.1 s at cruise), so the correction is an
        # increment, not a re-acquisition: the offline defaults evaluate ~4900
        # candidate poses per call, which is fine for a strided replay and far
        # too slow to sit inside a 60 Hz control loop.
        self.estimate = self.filter.refine(
            self.estimate, ranges, self.azimuth,
            spans=((0.12, 0.04), (0.03, 0.01)),
            yaw_spans=(0.06, 0.015))
        self.updates += 1

    def _ensure_azimuth(self, ranges: np.ndarray) -> None:
        if self.azimuth is not None:
            return
        geometry = self.lidar.geometry or {}
        lo, hi = geometry.get("azimuth_range_rad", (-180.0, 179.8875))
        self.azimuth = np.deg2rad(
            np.linspace(float(lo), float(hi), ranges.size, endpoint=True))

    # -- pre-plan settle ----------------------------------------------------

    def settle(self, max_refines: int = 10, step_frames: int = 6):
        """Re-acquire the pose at a standstill before a transit is planned.

        The motion gate above is right for the steady state -- matching an
        unchanged scan is not an observation -- but it also freezes whatever
        error a fast turn accrued: during a full-lock 90 deg arc the scan is
        smeared, a third of frames repeat, and each running refine can move
        yaw by at most 0.06 rad, so the estimate can finish the turn tens of
        degrees out and then never update while the truck stands at the
        transit start.  Three of 25 batch seeds then tracked a hard-right
        arc into the rack island at (-4.7, 9.7).

        A settle is a bounded number of refinements against scans that are
        *fresh* (the repeated-scan gate still applies, which is what made
        stationary matching a random walk before), with a yaw window wide
        enough to re-acquire a post-turn error.  It stops as soon as the
        correction is small, so a healthy estimate costs one refine.
        """
        if not self.enabled or self.estimate is None:
            return None
        wrap = self.ns["wrap"]
        refines = 0
        total_yaw = 0.0
        total_xy = 0.0
        for _ in range(int(max_refines) * 3):
            if refines >= int(max_refines):
                break
            self.ns["step"](0.0, 0.0, n=int(step_frames))
            ranges = self.lidar.latest()
            if ranges is None:
                continue
            if (self._last_scan is not None
                    and np.array_equal(ranges, self._last_scan)):
                continue
            self._last_scan = ranges
            self._ensure_azimuth(ranges)
            before = self.estimate
            self.estimate = self.filter.refine(
                self.estimate, ranges, self.azimuth,
                spans=((0.30, 0.05), (0.08, 0.015)),
                yaw_spans=(0.70, 0.05))
            self.updates += 1
            refines += 1
            dyaw = abs(float(wrap(self.estimate[2] - before[2])))
            dxy = math.hypot(self.estimate[0] - before[0],
                             self.estimate[1] - before[1])
            total_yaw += dyaw
            total_xy += dxy
            if dxy < 0.02 and dyaw < math.radians(0.4):
                break
        self._moved_d = 0.0
        self._moved_a = 0.0
        return {
            "refines": refines,
            "moved_xy_m": round(total_xy, 4),
            "moved_yaw_deg": round(math.degrees(total_yaw), 2),
        }

    # -- pose source -------------------------------------------------------

    def get_pose(self):
        """Estimate for navigation skills, ground truth for the rest."""
        if not self.enabled or self.estimate is None:
            return self.truth()
        skill = self.active_skill() if self.active_skill else None
        name = skill.split(":", 1)[-1] if skill else None
        if name not in NAV_SKILLS:
            return self.truth()
        x, y, heading = self.estimate
        return (x, y, self.ns["wrap"](heading - math.pi), heading)

    def report(self) -> dict:
        tx, ty, _tyaw, theading = self.truth()
        if self.estimate is None:
            return {"enabled": False}
        ex, ey, eheading = self.estimate
        return {
            "enabled": True,
            "updates": self.updates,
            "refines_skipped_stationary": self.refines_skipped_stationary,
            "refines_skipped_repeated_scan": self.scans_repeated,
            "update_min_d_m": self.update_min_d,
            "update_min_a_rad": self.update_min_a,
            "final_position_error_m": round(math.hypot(ex - tx, ey - ty), 4),
            "final_heading_error_deg": round(
                math.degrees(abs(float(self.ns["wrap"](eheading - theading)))), 3),
            "nav_skills": sorted(NAV_SKILLS),
        }
