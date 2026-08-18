"""Measure what a working lidar stream looks like, instead of asserting it.

The RTX lidar does not always come up at the rate it advertises.  Across the
recorded runs its delivered rate falls into a few discrete states -- frozen,
a quarter of nominal, nominal, or frame-locked to the renderer faster than
nominal -- and which one an episode gets is decided at startup, before
anything downstream can see it.  It matters more than any other single number
in the non-privileged stack: the scan matcher's search is local, so a pose
biased by the sensor's own lag stays biased, and the whole docking regression
follows from it.

The floor this module returns is read off the runs rather than chosen.  Sorted
by delivered rate, the corpus is not a spread but two clumps with a wide empty
band between them, so the floor is put in the middle of that band -- the widest
gap in the observed distribution.  Nothing is near it, which is the point: a
threshold placed where no run has ever landed cannot be the reason a run is
rejected.

The split is checked against what the localizer did with the scans, since a
rate that does not change the estimate would not be worth gating on:

    python scan_rate_gate.py            # recompute and show the working
    python scan_rate_gate.py --write    # refresh the cached calibration
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

HERE = Path(__file__).resolve().parent
CALIBRATION_PATH = HERE / "scan_rate_calibration.json"

SCHEMA = "forksentinel_scan_rate_gate_v1"

# Skills served by the scan-matched estimate; only during these does the
# recorded pose differ from truth, which is what makes the error measurable.
NAV_SKILLS = frozenset({
    "nav_to_pose", "align_to_pose", "turn_to_heading",
    "reverse_line_to", "reverse_distance",
})


def _delivery(run: Path) -> Optional[dict]:
    """Delivered scan rate for one run, and what the localizer did with it."""
    frames, scans, meta_path = (run / "frames.jsonl", run / "lidar_scans.npz",
                                run / "meta.json")
    if not (frames.exists() and scans.exists() and meta_path.exists()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        stored = np.load(scans)
        ranges, index = stored["ranges"], stored["frame_index"]
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    if len(ranges) < 30:
        return None

    times: dict[int, float] = {}
    errors: list[float] = []
    with frames.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            times[int(record["idx"])] = float(record["sim_time"])
            skill = (record.get("atomic_skill") or {}).get("active_skill")
            if skill in NAV_SKILLS:
                # The frame's pose is whatever get_pose returned, which during a
                # navigation skill is the estimate; the lift link is truth.
                ex, ey, _ = record["base_xy_yaw"]
                tx, ty = record["lift_link_pose"][0][:2]
                errors.append(math.hypot(ex - tx, ey - ty))

    stamped = [k for k, i in enumerate(index) if int(i) in times]
    if len(stamped) < 30:
        return None
    span = times[int(index[stamped[-1]])] - times[int(index[stamped[0]])]
    if span <= 0:
        return None
    changes = sum(1 for a, b in zip(stamped, stamped[1:])
                  if not np.array_equal(ranges[a], ranges[b]))
    geometry = (meta.get("lidar_recording") or {}).get("geometry") or {}
    return {
        "run": run.name,
        "rate_hz": round(changes / span, 3),
        "records_hz": round((len(stamped) - 1) / span, 3),
        "nominal_hz": float(geometry.get("rotation_rate_hz") or 0.0),
        "estimator_error_mm": (round(statistics.median(errors) * 1000.0, 1)
                               if errors else None),
    }


def deliveries(root: Path = HERE) -> list[dict]:
    found = []
    for run in sorted(p for p in (root / "runs").iterdir() if p.is_dir()):
        measured = _delivery(run)
        if measured is not None:
            found.append(measured)
    return found


def _widest_gap(values: list[float]) -> tuple[float, float]:
    """The empty band the observations leave behind, as (low, high)."""
    ordered = sorted(values)
    pairs = list(zip(ordered, ordered[1:]))
    if not pairs:
        raise ValueError("need at least two observations")
    return max(pairs, key=lambda pair: pair[1] - pair[0])


def learn(root: Path = HERE) -> dict:
    observed = deliveries(root)
    if len(observed) < 20:
        raise SystemExit(
            f"only {len(observed)} runs with a recorded scan under {root}; "
            "not enough to measure a floor from")

    low, high = _widest_gap([o["rate_hz"] for o in observed])
    floor_hz = (low + high) / 2.0

    def _error(group: list[dict]) -> Optional[float]:
        errors = [o["estimator_error_mm"] for o in group
                  if o["estimator_error_mm"] is not None]
        return round(statistics.median(errors), 1) if errors else None

    live = [o for o in observed if o["rate_hz"] >= floor_hz]
    slow = [o for o in observed if o["rate_hz"] < floor_hz]
    nominal = [o["nominal_hz"] for o in observed if o["nominal_hz"]]

    return {
        "schema": SCHEMA,
        "computed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "floor_hz": round(floor_hz, 2),
        "gap": {"below": low, "above": high},
        "nominal_hz": statistics.median(nominal) if nominal else 10.0,
        "runs": len(observed),
        "live": {
            "runs": len(live),
            "slowest_hz": min((o["rate_hz"] for o in live), default=None),
            "estimator_error_mm": _error(live),
        },
        "slow": {
            "runs": len(slow),
            "fastest_hz": max((o["rate_hz"] for o in slow), default=None),
            "estimator_error_mm": _error(slow),
        },
    }


class ScanRateGate:
    """The startup decision, carrying the evidence it was measured from."""

    def __init__(self, calibration: dict) -> None:
        if calibration.get("schema") != SCHEMA:
            raise ValueError(
                f"unexpected scan rate calibration: {calibration.get('schema')!r}")
        self.calibration = calibration
        self.floor_hz = float(calibration["floor_hz"])
        self.nominal_hz = float(calibration["nominal_hz"])

    def admits(self, rate_hz: float) -> bool:
        return rate_hz >= self.floor_hz

    def report(self) -> dict:
        return {
            "floor_hz": self.floor_hz,
            "measured_from_runs": self.calibration["runs"],
            "gap": self.calibration["gap"],
            "live_estimator_error_mm":
                self.calibration["live"]["estimator_error_mm"],
            "slow_estimator_error_mm":
                self.calibration["slow"]["estimator_error_mm"],
            "computed_utc": self.calibration["computed_utc"],
        }


def load(root: Path = HERE) -> ScanRateGate:
    """Read the cached calibration, measuring one when it is missing or stale."""
    path = root / CALIBRATION_PATH.name
    cached = None
    if path.exists():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached = None
    if not isinstance(cached, dict) or cached.get("schema") != SCHEMA:
        cached = learn(root)
        path.write_text(json.dumps(cached, indent=1), encoding="utf-8")
    return ScanRateGate(cached)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--write", action="store_true",
                        help="refresh the cached calibration file")
    args = parser.parse_args()

    observed = sorted(deliveries(args.root), key=lambda o: o["rate_hz"])
    calibration = learn(args.root)

    print(f"{'run':<24}{'records/s':>11}{'new scans/s':>13}"
          f"{'estimator err':>15}")
    for o in observed:
        error = ("" if o["estimator_error_mm"] is None
                 else f"{o['estimator_error_mm']:.0f} mm")
        print(f"{o['run']:<24}{o['records_hz']:>11.2f}"
              f"{o['rate_hz']:>13.2f}{error:>15}")

    gap = calibration["gap"]
    print(f"\n{calibration['runs']} runs, nominal "
          f"{calibration['nominal_hz']:.1f} Hz")
    print(f"widest gap in the delivered rate: "
          f"{gap['below']:.2f} -> {gap['above']:.2f} Hz")
    print(f"floor (middle of that gap): {calibration['floor_hz']:.2f} Hz")
    for label, side in (("above", calibration["live"]),
                        ("below", calibration["slow"])):
        edge = side.get("slowest_hz" if label == "above" else "fastest_hz")
        print(f"  {label}: {side['runs']:>3} runs, nearest {edge:.2f} Hz, "
              f"localizer error {side['estimator_error_mm']} mm")

    if args.write:
        (args.root / CALIBRATION_PATH.name).write_text(
            json.dumps(calibration, indent=1), encoding="utf-8")
        print(f"\nwrote {args.root / CALIBRATION_PATH.name}")


if __name__ == "__main__":
    main()
