"""Dock at the destination bay from ego depth instead of the simulator's pose.

The pickup head cannot serve this segment.  Its target is the pallet in front
of the camera, and at the destination that pallet is the one already on the
forks -- rigidly attached, so it says "fully inserted, 0.22 m" for the whole
approach.  Measured on runs/nonpriv_full2: over 0.90 m of travel its e_long
moved 117 mm and was not monotonic, against 983 mm on the pickup dock.  Wired
in, it would stop the truck immediately and drop the load in the aisle.

The placement head answers the right question -- where are the tines relative
to the destination bay -- and it turns out the bay is observable even with the
carried load filling most of the frame, from the rack structure around it:
3.40 mm e_lat RMSE over held-out episodes.

Simpler than the pickup controller because the segment is simpler: the load is
already on the tines, so there is no pocket to enter and no fork-lowering atom.
One set of gains, one speed taper, one stop test.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional

import numpy as np

# The law the collection episodes were flown with, so the head sees the action
# distribution it was trained under.  Same shape as the pickup expert's, with
# the cross-track sign taken in the direction-of-travel frame.
PLACE_SPEED = 0.15
PLACE_TIP_GAIN = 3.0
PLACE_HEADING_GAIN = 2.0
PLACE_MAX_STEER = math.radians(20.0)
SPEED_FLOOR = 0.08
SPEED_GAIN = 0.65

# Measured over the collected episodes, not derived from scene constants: the
# expert's own dock stop lands at e_long = +0.1723 with sd 0.0023.
STOP_PLACE_E_LONG = 0.1723

# Training-split support; outside it the prediction is extrapolation.
E_LONG_TRAINED = (-1.3621, 0.1757)

POLICY_HZ = 15.0


class PlaceDockingController:
    """Drive the destination approach from predicted pose error."""

    def __init__(self, head: Any, depth_reader: Callable[[], Optional[np.ndarray]],
                 namespace: dict, logger: Callable[[str], None]) -> None:
        self.head = head
        self.read_depth = depth_reader
        self.ns = namespace
        self.log = logger
        self.samples: list[dict] = []
        self.misses = 0
        self.out_of_support = 0

    def _stride(self) -> int:
        """Physics steps per command, landing on a render so depth is fresh."""
        target = max(1, int(round(1.0 / (POLICY_HZ * float(self.ns["DT"])))))
        if not self.ns.get("recording"):
            return target
        save_every = max(1, int(self.ns["args"].save_every))
        return max(save_every, save_every * round(target / save_every))

    @staticmethod
    def command(e_lat: float, e_yaw: float, e_long: float) -> tuple[float, float]:
        """One command from the expert's law, with the head supplying state."""
        remaining = max(STOP_PLACE_E_LONG - e_long, 0.0)
        steer = -PLACE_TIP_GAIN * e_lat + PLACE_HEADING_GAIN * e_yaw
        steer = float(np.clip(steer, -PLACE_MAX_STEER, PLACE_MAX_STEER))
        speed = min(PLACE_SPEED, max(SPEED_FLOOR, SPEED_GAIN * remaining))
        return speed, steer

    def dock(self, timeout_s: float = 60.0) -> dict:
        """Close the destination approach under depth guidance.

        Steering, speed and the stop test all come from the head, so no part of
        this consults the simulator's pose.
        """
        ns = self.ns
        start_time = float(ns["sim_time"])
        stride = self._stride()
        last: Optional[dict] = None

        while True:
            if float(ns["sim_time"]) - start_time > timeout_s:
                raise RuntimeError(
                    f"place docking timed out after {timeout_s:.0f}s; "
                    f"last prediction {last}")

            depth = self.read_depth()
            prediction = self.head.predict(depth) if depth is not None else None
            if prediction is None:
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

            if e_long >= STOP_PLACE_E_LONG:
                ns["step"](0.0, 0.0, n=10)
                break

            speed, steer = self.command(e_lat, e_yaw, e_long)
            self.samples.append({
                "e_lat_m": e_lat, "e_yaw_rad": e_yaw, "e_long_m": e_long,
                "speed": speed, "steer_rad": steer,
                "sim_time_s": float(ns["sim_time"]),
            })
            ns["step"](speed, float(ns["steer_sign"]) * steer, n=stride)

        return self.report()

    def report(self) -> dict:
        report = {
            "commands": len(self.samples),
            "prediction_misses": self.misses,
            "e_long_out_of_training_support": self.out_of_support,
        }
        if not self.samples:
            return report
        final = self.samples[-1]
        lateral = np.abs([s["e_lat_m"] for s in self.samples])
        report.update({
            "final_e_lat_mm": round(final["e_lat_m"] * 1000.0, 3),
            "final_e_yaw_deg": round(math.degrees(final["e_yaw_rad"]), 4),
            "final_e_long_mm": round(final["e_long_m"] * 1000.0, 3),
            "max_abs_e_lat_mm": round(float(lateral.max()) * 1000.0, 3),
            "steer_saturated_frac": round(float(np.mean(
                [abs(s["steer_rad"]) >= (PLACE_MAX_STEER - 1e-6)
                 for s in self.samples])), 4),
        })
        return report
