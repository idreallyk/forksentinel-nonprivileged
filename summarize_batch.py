"""Summarise a non-privileged batch: what completed, how well, and why not.

Success here is a physical fact, not a gate verdict: the batch runs with every
ground-truth gate demoted to a recorder, so a run "succeeds" when the pallet
actually ends up in the destination slot, flat, with the truck clear of it.

Also reports what the gates *would* have said, so the cost of removing them is
measurable rather than assumed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(run: Path) -> dict | None:
    meta = run / "meta.json"
    if not meta.is_file():
        return None
    try:
        return json.loads(meta.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def summarise(meta: dict) -> dict:
    trace = meta["atomic_skills"]["trace"]
    delivery = next(
        (r["details"] for r in trace if r["skill_id"].endswith("verify_delivery")),
        None)
    depth = meta.get("depth_docking", {})
    place = meta.get("place_docking", {})
    estimator = meta.get("nonprivileged_pose", {})
    failed = [r for r in trace if r["status"] != "success"]
    return {
        "status": meta.get("status"),
        "skills_ok": sum(1 for r in trace if r["status"] == "success"),
        "skills_run": len(trace),
        "failed_skill": failed[0]["skill_id"] if failed else None,
        "failed_reason": failed[0]["reason"] if failed else None,
        "assist_events": meta.get("atomic_integration", {}).get(
            "assist_event_count"),
        "delivery_mm": (delivery["delivery_xy_error_m"] * 1e3
                        if delivery else None),
        "pallet_tilt_deg": delivery["pallet_tilt_deg"] if delivery else None,
        "pallet_z_mm": (delivery["pallet_abs_z_m"] * 1e3 if delivery else None),
        "pickup_retries": depth.get("retry_count"),
        "pickup_final_e_lat_mm": depth.get("final_e_lat_mm"),
        "place_final_e_lat_mm": place.get("final_e_lat_mm"),
        "estimator_pos_m": estimator.get("final_position_error_m"),
        "estimator_hdg_deg": estimator.get("final_heading_error_deg"),
        "advisory_events": len(meta.get("advisory_gate_events", [])),
        # What the stripped pose gates would have rejected, had they been live.
        "would_have_failed": would_have_failed(trace),
    }


def would_have_failed(trace: list[dict]) -> list[str]:
    """Re-apply the tolerances the batch stripped, to price their removal."""
    # The tolerances the specs carry when the gates are live.  Taken from the
    # gated configuration rather than restated, so the two cannot drift.
    gated = HERE / "runs" / "fullnonpriv8" / "meta.json"
    if not gated.is_file():
        return []
    reference = {
        r["skill_id"]: (r["spec"]["position_tolerance_m"],
                        r["spec"]["heading_tolerance_rad"])
        for r in json.loads(gated.read_text(encoding="utf-8"))
        ["atomic_skills"]["trace"]
    }
    rejected = []
    for row in trace:
        tol = reference.get(row["skill_id"])
        if not tol:
            continue
        position_tol, heading_tol = tol
        position = row.get("goal_position_error_m")
        heading = row.get("goal_heading_error_rad")
        if position_tol is not None and position is not None and position > position_tol:
            rejected.append(f"{row['skill_id']} pos {position:.3f}>{position_tol:.3f}")
        if heading_tol is not None and heading is not None and heading > heading_tol:
            rejected.append(
                f"{row['skill_id']} hdg {math.degrees(heading):.1f}>"
                f"{math.degrees(heading_tol):.1f}")
    return rejected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="batch1")
    args = parser.parse_args()

    rows = []
    for run in sorted((HERE / "runs").glob(f"{args.tag}_seed*")):
        if not run.is_dir():
            continue
        meta = load(run)
        if meta is None:
            continue
        row = summarise(meta)
        row["seed"] = run.name.split("seed")[-1]
        rows.append(row)

    if not rows:
        raise SystemExit(f"no completed runs for tag {args.tag}")

    done = [r for r in rows if r["status"] != "running"]
    complete = [r for r in done if r["skills_ok"] == 18]

    print(f"{'seed':>6} {'skills':>7} {'deliv_mm':>9} {'tilt_deg':>9} "
          f"{'retries':>8} {'pick_mm':>8} {'place_mm':>9} {'est_m':>7} "
          f"{'est_deg':>8}  failure")
    for r in rows:
        print(f"{r['seed']:>6} {r['skills_ok']:>3}/{r['skills_run']:<3} "
              f"{r['delivery_mm'] if r['delivery_mm'] is not None else float('nan'):9.1f} "
              f"{r['pallet_tilt_deg'] if r['pallet_tilt_deg'] is not None else float('nan'):9.2e} "
              f"{str(r['pickup_retries']):>8} "
              f"{r['pickup_final_e_lat_mm'] if r['pickup_final_e_lat_mm'] is not None else float('nan'):8.1f} "
              f"{r['place_final_e_lat_mm'] if r['place_final_e_lat_mm'] is not None else float('nan'):9.1f} "
              f"{r['estimator_pos_m'] if r['estimator_pos_m'] is not None else float('nan'):7.2f} "
              f"{r['estimator_hdg_deg'] if r['estimator_hdg_deg'] is not None else float('nan'):8.1f}  "
              f"{r['failed_skill'] or ''} {r['failed_reason'] or ''}"[:190])

    def stats(values):
        a = np.array([v for v in values if v is not None], dtype=float)
        if not a.size:
            return "n/a"
        return (f"n={a.size} mean {a.mean():.1f} sd {a.std():.1f} "
                f"min {a.min():.1f} p50 {np.percentile(a, 50):.1f} "
                f"p95 {np.percentile(a, 95):.1f} max {a.max():.1f}")

    print()
    print(f"runs finished        : {len(done)} / {len(rows)}")
    print(f"18/18 skill完成      : {len(complete)} ({100*len(complete)/max(1,len(done)):.0f}%)")
    print(f"assist events        : {sorted({r['assist_events'] for r in done})}")
    print(f"delivery error mm    : {stats([r['delivery_mm'] for r in complete])}")
    print(f"pickup retries       : {stats([r['pickup_retries'] for r in complete])}")
    print(f"pickup final e_lat mm: {stats([abs(r['pickup_final_e_lat_mm']) for r in complete if r['pickup_final_e_lat_mm'] is not None])}")
    print(f"place final e_lat mm : {stats([abs(r['place_final_e_lat_mm']) for r in complete if r['place_final_e_lat_mm'] is not None])}")
    print(f"estimator final m    : {stats([r['estimator_pos_m'] for r in done])}")
    print(f"estimator final deg  : {stats([r['estimator_hdg_deg'] for r in done])}")

    advisory = [r for r in done if r["advisory_events"]]
    print(f"footprint advisories : {len(advisory)} run(s) touched the collision map")
    rejected = [(r["seed"], r["would_have_failed"]) for r in done if r["would_have_failed"]]
    print(f"gates would have failed: {len(rejected)} run(s)")
    for seed, reasons in rejected:
        print(f"   seed {seed}: {'; '.join(reasons)}")
    failures = [r for r in done if r["skills_ok"] != 18]
    if failures:
        print("\nfailures:")
        for r in failures:
            print(f"   seed {r['seed']}: {r['failed_skill']} -- {r['failed_reason']}")


if __name__ == "__main__":
    main()
