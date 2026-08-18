"""Mine what the truck has actually observed at the insertion hand-over.

The gate that decides whether the forks may enter the pockets used to be a
literal millimetre count.  Every run since has recorded the state it handed
over at and what the pallet did afterwards, so the boundary can be measured
instead of asserted.  This reads every finished episode -- the batch that ran
with the gate wide open, and the reruns since -- and reports the entry states
that delivered against the ones that did not.

    python mine_insert_support.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

# A delivery is judged by where the pallet ended up, not by a gate verdict.
# The slot is 1.0 m wide against a 1.0 m pallet, so the tolerance the task
# itself imposes is small; 120 mm is the widest miss any successful run in
# results/ recorded.
DELIVERED_MM = 120.0


def episodes():
    for path in sorted((HERE / "results").glob("*.meta.json")):
        yield path.stem.replace(".meta", ""), path
    for path in sorted((HERE / "runs").glob("*/meta.json")):
        yield path.parent.name, path


def delivery_of(meta: dict) -> dict | None:
    trace = meta.get("atomic_skills", {}).get("trace", [])
    for row in trace:
        if row["skill_id"].endswith("verify_delivery"):
            return row.get("details")
    return None


def failure_of(meta: dict) -> str:
    """Which skill ended the episode -- the dock, or something after it."""
    trace = meta.get("atomic_skills", {}).get("trace", [])
    for row in trace:
        if row.get("status") not in ("ok", "success", None):
            reason = str(row.get("error") or row.get("status"))
            return f"{row['skill_id']}: {reason[:70]}"
    return str(meta.get("error") or "")[:70]


def main() -> None:
    rows = []
    for name, path in episodes():
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if meta.get("status") == "running":
            continue
        dock = meta.get("depth_docking") or {}
        entry_lat = dock.get("insert_entry_e_lat_mm")
        lowered = dock.get("lowered_at") or {}
        delivery = delivery_of(meta)
        rows.append({
            "run": name,
            "status": "ok" if meta.get("status") == "success" else "fail",
            "entry_lat_mm": entry_lat,
            "entry_yaw_deg": dock.get("insert_entry_e_yaw_deg"),
            "lowered_lat_mm": lowered.get("e_lat_mm"),
            "lowered_yaw_deg": lowered.get("e_yaw_deg"),
            "retries": dock.get("retry_count"),
            "delivery_mm": (delivery["delivery_xy_error_m"] * 1e3
                            if delivery else None),
            "tilt_deg": delivery.get("pallet_tilt_deg") if delivery else None,
            "failed_at": failure_of(meta),
        })

    # De-duplicate: results/ and runs/ hold the same episode under one name.
    unique = {}
    for r in rows:
        unique.setdefault(r["run"], r)
    rows = list(unique.values())

    # The gate reads e_lat *before* the mast comes down; insert_entry is the
    # first frame after, from a viewpoint 139 mm lower.  The decision is made
    # on the former, so that is the column the boundary lives in.
    gated = [r for r in rows if r["lowered_lat_mm"] is not None]
    gated.sort(key=lambda r: abs(r["lowered_lat_mm"]))
    print(f"{len(rows)} episodes, {len(gated)} lowered the forks\n")
    print(f"{'run':<24}{'gate_lat':>9}{'gate_yaw':>9}{'retry':>6}"
          f"{'delivery':>10}  failed_at")
    for r in gated:
        print(f"{r['run']:<24}{r['lowered_lat_mm']:>9.1f}"
              f"{(r['lowered_yaw_deg'] or 0):>9.2f}{(r['retries'] or 0):>6}"
              f"{(r['delivery_mm'] if r['delivery_mm'] is not None else -1):>10.1f}"
              f"  {r['failed_at']}")

    delivered = [r for r in gated
                 if r["delivery_mm"] is not None
                 and r["delivery_mm"] <= DELIVERED_MM]
    missed = [r for r in gated if r not in delivered]
    print()
    if delivered:
        widest = max(delivered, key=lambda r: abs(r["lowered_lat_mm"]))
        print(f"delivered: {len(delivered)}, widest gate "
              f"{widest['lowered_lat_mm']:+.1f} mm / "
              f"{widest['lowered_yaw_deg']:+.2f} deg ({widest['run']})")
    for r in missed:
        print(f"not delivered: {r['run']:<20} gate {r['lowered_lat_mm']:+6.1f} mm"
              f" / {(r['lowered_yaw_deg'] or 0):+.2f} deg  {r['failed_at']}")

    # Episodes that never reached the insert phase are the cost of the gate:
    # each one stood at the door and was sent back until the clock ran out.
    blocked = [r for r in rows if r["entry_lat_mm"] is None
               and (r["retries"] or 0) > 0]
    if blocked:
        print(f"\nnever entered ({len(blocked)}):")
        for r in blocked:
            print(f"  {r['run']:<22} retries={r['retries']}")


if __name__ == "__main__":
    main()
