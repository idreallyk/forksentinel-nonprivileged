"""Measure the fork hand-over gate from finished runs instead of asserting it.

The cross-track error the truck is allowed to carry into the pallet pockets
used to be a literal in ``depth_docking``.  It was picked from two episodes --
one that inserted at 3.1 mm and worked, one that inserted at 23.4 mm and drove
into the rack -- and every tightening since was argued from the same pair.  By
now 37 episodes have lowered the forks and recorded both the state they handed
over at and whether the insertion reached its stop, so the boundary can be read
off the runs rather than chosen.

What those runs say is that the hand-over value does not decide the outcome.
Insertions that completed handed over anywhere from 0.7 to 19.9 mm, with no
trend in the delivery error they ended up with; the three that ended 0.75 m
past the pallet handed over at 10.6, 18.0 and 23.4 mm, interleaved with
completions at 10.4, 18.4 and 19.9.  So the gate's job is only to refuse
hand-overs wider than anything that has ever worked -- and a gate set at 10 mm,
half the demonstrated range, is not buying safety, it is spending the clock:
eleven runs bounced off it three to seven times and timed out without ever
lowering the forks.

The number this module returns is therefore the observed edge of what has
worked, not a target.  It is recomputed from the run tree, cached with the
episodes it came from, and re-read by the controller at load, so it moves as
the evidence moves:

    python insert_gate.py            # recompute and show the working
    python insert_gate.py --write    # refresh the cached calibration
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

HERE = Path(__file__).resolve().parent
CALIBRATION_PATH = HERE / "insert_gate_calibration.json"

SCHEMA = "forksentinel_insert_gate_v2"

# An insertion is judged by whether it reached its own stop, which is the last
# thing the dock controls and the first thing that fails: a completed insertion
# ends with the head reading e_long at STOP_INSERT_E_LONG, a lost one ends
# wherever the timeout caught it.  Judging by delivery instead would score the
# hand-over on skills that run minutes later.
STOP_INSERT_E_LONG_MM = 220.6
COMPLETED_MARGIN_MM = 10.0

# The sample edge is one draw, not a limit.  A quantile steps back from it by
# about the spacing of the observations up there, which is the resolution the
# evidence actually has.
ENVELOPE_QUANTILE = 0.90


def _metas(root: Path) -> Iterator[tuple[str, Path]]:
    for path in sorted((root / "results").glob("*.meta.json")):
        yield path.stem.replace(".meta", ""), path
    for path in sorted((root / "runs").glob("*/meta.json")):
        yield path.parent.name, path


def arrivals(root: Path = HERE) -> list[dict]:
    """Every episode that lowered the forks, and how its insertion ended."""
    found: dict[str, dict] = {}
    for name, path in _metas(root):
        if name in found:
            continue
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        dock = meta.get("depth_docking") or {}
        lowered = dock.get("lowered_at") or {}
        if lowered.get("e_lat_mm") is None:
            continue
        final_long = dock.get("final_e_long_mm")
        head = (meta.get("depth_pose_head") or {}).get("checkpoint_metrics") or {}
        found[name] = {
            "run": name,
            "e_lat_mm": float(lowered["e_lat_mm"]),
            "e_yaw_deg": float(lowered.get("e_yaw_deg") or 0.0),
            "final_e_long_mm": final_long,
            "retries": dock.get("retry_count") or 0,
            "head_e_lat_p95_mm": head.get("e_lat_p95_mm"),
            "completed": (final_long is not None
                          and final_long >= STOP_INSERT_E_LONG_MM
                          - COMPLETED_MARGIN_MM),
        }
    return list(found.values())


def _quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("no observations")
    position = q * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def learn(root: Path = HERE) -> dict:
    """Derive the hand-over envelope from the run tree."""
    observed = arrivals(root)
    completed = [a for a in observed if a["completed"]]
    lost = [a for a in observed if not a["completed"]]
    if len(completed) < 5:
        raise SystemExit(
            f"only {len(completed)} completed insertions in {root}; "
            "not enough to measure a gate from")

    widths = [abs(a["e_lat_mm"]) for a in completed]
    envelope_mm = _quantile(widths, ENVELOPE_QUANTILE)
    widest = max(completed, key=lambda a: abs(a["e_lat_mm"]))
    narrowest_lost = (min(lost, key=lambda a: abs(a["e_lat_mm"]))
                      if lost else None)

    # The ceiling is where the evidence runs out rather than where a failure
    # was seen, because no insertion has been lost for being handed over too
    # wide: the three that were lost all reported the same collapsed estimate,
    # at 10.6, 18.0 and 23.4 mm, interleaved with completions at 10.4, 18.4
    # and 19.9.  So it sits one measurement uncertainty past the widest that
    # has completed -- far enough that an arrival whose true error is still
    # inside the demonstrated range is not refused over the head's own noise.
    p95 = sorted(a["head_e_lat_p95_mm"] for a in completed
                 if a["head_e_lat_p95_mm"])
    head_p95_mm = p95[len(p95) // 2] if p95 else 0.0
    ceiling_mm = abs(widest["e_lat_mm"]) + head_p95_mm

    return {
        "schema": SCHEMA,
        "computed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "envelope_mm": round(envelope_mm, 3),
        "ceiling_mm": round(ceiling_mm, 3),
        "head_e_lat_p95_mm": round(head_p95_mm, 3),
        "quantile": ENVELOPE_QUANTILE,
        "completed_insertions": len(completed),
        "lost_insertions": len(lost),
        "widest_completed": {"run": widest["run"],
                             "e_lat_mm": widest["e_lat_mm"],
                             "e_yaw_deg": widest["e_yaw_deg"]},
        "narrowest_lost": (None if narrowest_lost is None else
                           {"run": narrowest_lost["run"],
                            "e_lat_mm": narrowest_lost["e_lat_mm"],
                            "e_yaw_deg": narrowest_lost["e_yaw_deg"]}),
        "episodes": sorted(a["run"] for a in completed),
    }


class InsertGate:
    """The hand-over decision, carrying the evidence it was measured from."""

    def __init__(self, calibration: dict) -> None:
        if calibration.get("schema") != SCHEMA:
            raise ValueError(
                f"unexpected insert gate calibration: {calibration.get('schema')!r}")
        self.calibration = calibration
        self.envelope_m = float(calibration["envelope_mm"]) / 1000.0
        self.ceiling_m = float(calibration["ceiling_mm"]) / 1000.0

    def admits(self, e_lat: float) -> bool:
        """Routine hand-over: well inside what has been shown to work."""
        return abs(e_lat) <= self.envelope_m

    def tolerates(self, e_lat: float) -> bool:
        """Hand-over of last resort: no evidence against, but no margin."""
        return abs(e_lat) <= self.ceiling_m

    def report(self) -> dict:
        return {
            "envelope_mm": round(self.envelope_m * 1000.0, 3),
            "ceiling_mm": round(self.ceiling_m * 1000.0, 3),
            "measured_from_episodes": self.calibration["completed_insertions"],
            "computed_utc": self.calibration["computed_utc"],
            "widest_completed_mm": (
                self.calibration["widest_completed"]["e_lat_mm"]),
        }


def load(root: Path = HERE) -> InsertGate:
    """Read the cached calibration, measuring one when it is missing or stale.

    Re-measuring rather than refusing keeps a schema change from stopping a
    run mid-episode; the calibration is a summary of the run tree, so it can
    always be rebuilt from it.
    """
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
    return InsertGate(cached)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--write", action="store_true",
                        help="refresh the cached calibration file")
    args = parser.parse_args()

    observed = sorted(arrivals(args.root), key=lambda a: abs(a["e_lat_mm"]))
    calibration = learn(args.root)

    print(f"{'run':<24}{'hand-over':>11}{'yaw':>8}{'retry':>6}"
          f"{'insertion ended at':>20}")
    for a in observed:
        ended = ("stop" if a["completed"]
                 else f"{a['final_e_long_mm']:.0f} mm")
        print(f"{a['run']:<24}{a['e_lat_mm']:>9.1f}mm{a['e_yaw_deg']:>7.2f}d"
              f"{a['retries']:>6}{ended:>20}")

    print(f"\n{calibration['completed_insertions']} completed, "
          f"{calibration['lost_insertions']} lost")
    print(f"widest that completed: {calibration['widest_completed']['e_lat_mm']:+.1f} mm "
          f"({calibration['widest_completed']['run']})")
    if calibration["narrowest_lost"]:
        print(f"narrowest that was lost: "
              f"{calibration['narrowest_lost']['e_lat_mm']:+.1f} mm "
              f"({calibration['narrowest_lost']['run']}) -- note this is inside "
              f"the completed range, so the hand-over is not what lost it")
    print(f"envelope (p{ENVELOPE_QUANTILE:.0%} of completed): "
          f"{calibration['envelope_mm']:.1f} mm")
    print(f"ceiling (widest completed + head p95 "
          f"{calibration['head_e_lat_p95_mm']:.1f} mm): "
          f"{calibration['ceiling_mm']:.1f} mm")

    if args.write:
        (args.root / CALIBRATION_PATH.name).write_text(
            json.dumps(calibration, indent=1), encoding="utf-8")
        print(f"\nwrote {args.root / CALIBRATION_PATH.name}")


if __name__ == "__main__":
    main()
