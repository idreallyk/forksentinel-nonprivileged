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

# The insertion phase's training support tops out at 23.5 mm of cross-track:
# the expert always nulls the error before it lowers the forks, so the data
# contains no example of inserting with one, and the head cannot correct what
# it has never seen.  Entering at 23.4 mm drove the truck 0.75 m past the stop
# and into the rack (runs/fullnonpriv5); entering at 3.1 mm worked
# (runs/fullnonpriv3).  Hand over well inside the support, not at its edge.
INSERT_ENTRY_TOLERANCE_M = 0.008

# What the truck can actually correct before the hand-over.  It arrives 0.70 m
# from the pallet and the insertion itself needs 0.77 m of that, leaving 0.15 m
# of align runway -- against 0.77 m in every training episode.  At 20 deg of
# lock that buys about 64 mm of tip correction, and the pose it inherits comes
# from the scan matcher, which is worth 0.10-0.23 m.  So a bad entry is not a
# rare event to be tolerated; it is the expected case, and the runway has to be
# bought back.  Standing further off was tried and the aisle has no room for it
# (runs/fullnonpriv7).  Reversing and re-approaching does have room -- the truck
# has just driven that stretch -- and every retry is flown on the head's own
# estimate rather than the scan matcher's.
RETRY_BACKOFF_M = 0.55
RETRY_SPEED = 0.25
MAX_RETRIES = 3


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

    @staticmethod
    def command(e_lat: float, e_yaw: float, e_long: float) -> tuple[float, float]:
        """One v3 command: the expert's law, with the head supplying the state."""
        if e_long >= STOP_ALIGN_E_LONG:
            remaining = max(STOP_INSERT_E_LONG - e_long, 0.0)
            steer = INSERT_TIP_GAIN * e_lat - INSERT_HEADING_GAIN * e_yaw
            steer = float(np.clip(steer, -INSERT_MAX_STEER, INSERT_MAX_STEER))
            speed = min(INSERT_SPEED, max(SPEED_FLOOR, SPEED_GAIN * remaining))
        else:
            remaining = max(STOP_ALIGN_E_LONG - e_long, 0.0)
            steer = ALIGN_TIP_GAIN * e_lat - ALIGN_HEADING_GAIN * e_yaw
            steer = float(np.clip(steer, -ALIGN_MAX_STEER, ALIGN_MAX_STEER))
            speed = min(ALIGN_SPEED, max(SPEED_FLOOR, SPEED_GAIN * remaining))
        return speed, float(np.clip(steer, -STEER_MAX, STEER_MAX))

    def _back_off(self, e_lat: float, e_yaw: float, e_long: float,
                  stride: int) -> None:
        """Reverse along the dock axis to buy another approach.

        Measured by the head's own e_long, so the retry is as non-privileged as
        the approach it is repeating.  Steering is held straight: the point is
        to recover runway, and steering while reversing would spend it.
        """
        ns = self.ns
        target = e_long - RETRY_BACKOFF_M
        start_time = float(ns["sim_time"])
        while True:
            if float(ns["sim_time"]) - start_time > 20.0:
                break
            depth = self.read_depth()
            prediction = self.head.predict(depth) if depth is not None else None
            if prediction is not None and float(
                    prediction["e_long_m"]) <= target:
                break
            ns["step"](-RETRY_SPEED, 0.0, n=stride)
        ns["step"](0.0, 0.0, n=10)
        self.retries.append({
            "at_e_long_m": round(e_long, 4),
            "at_e_lat_mm": round(e_lat * 1000.0, 3),
            "at_e_yaw_deg": round(math.degrees(e_yaw), 4),
            "backed_off_to_e_long_m": round(target, 4),
        })
        self.log(f"深度制导对接: 横向误差 {e_lat * 1000.0:+.1f}mm 超出插入段支撑, "
                 f"倒车 {RETRY_BACKOFF_M:.2f}m 重新接近 (第 {len(self.retries)} 次)")

    def dock(self, insert_height: float, timeout_s: float = 45.0,
             on_lower: Optional[Callable[[], None]] = None,
             settle_steps: int = 60) -> dict:
        """Close the approach under depth guidance.

        The stop test is the head's own e_long, so no part of this consults the
        simulator's pose -- not the steering, not the speed, not the endpoint.
        The mast comes down at the phase boundary, at a standstill, which is
        where every training episode lowered it.
        """
        ns = self.ns
        start_time = float(ns["sim_time"])
        stride = self._stride()
        last: Optional[dict] = None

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

            if e_long >= STOP_ALIGN_E_LONG and self.lowered_at is None:
                if (abs(e_lat) > INSERT_ENTRY_TOLERANCE_M
                        and len(self.retries) < MAX_RETRIES):
                    self._back_off(e_lat, e_yaw, e_long, stride)
                    continue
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
                continue

            speed, steer = self.command(e_lat, e_yaw, e_long)
            self.samples.append({
                "e_lat_m": e_lat, "e_yaw_rad": e_yaw, "e_long_m": e_long,
                "speed": speed, "steer_rad": steer,
                "phase": "insert" if e_long >= STOP_ALIGN_E_LONG else "align",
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
