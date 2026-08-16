"""Extract the publishable evidence from runs/ into results/.

``runs/`` holds tens of gigabytes of image sequences and lidar archives and is
not committed.  What makes the claims checkable is much smaller: each run's
meta.json minus its per-frame path arrays, plus one summary table.  A reader
should be able to verify every number in the README from this directory alone.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
OUT = HERE / "results"

# The runs the README cites.  Named explicitly rather than globbed so the
# published evidence cannot drift as new experiments land in runs/.
BATCH_PREFIX = "batch1_seed"
NAMED = ["fullnonpriv8", "fullnonpriv9", "nonpriv_full2", "nonpriv_full3",
         "depthdock2", "nonpriv_nav5"]


def trim(meta: dict) -> dict:
    """Drop the per-frame arrays; keep every number the README quotes."""
    skills = meta.get("atomic_skills", {})
    for row in skills.get("trace", []):
        for key in ("path", "planned_path"):
            if key in row:
                row[key] = f"<{len(row[key])} points, dropped>"
    return meta


def main() -> None:
    OUT.mkdir(exist_ok=True)
    kept = []
    for run in sorted(RUNS.glob("*")):
        if not run.is_dir():
            continue
        if not (run.name.startswith(BATCH_PREFIX) or run.name in NAMED):
            continue
        meta_path = run / "meta.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if meta.get("status") == "running":
            continue
        target = OUT / f"{run.name}.meta.json"
        target.write_text(json.dumps(trim(meta), ensure_ascii=False, indent=1),
                          encoding="utf-8")
        kept.append(run.name)

    # The damage catalogue's own reports, which are small and are the evidence
    # that each NWPCA clause actually changed geometry.
    damage = OUT / "pallet_damage"
    damage.mkdir(exist_ok=True)
    for report in sorted((RUNS / "pallet_damage_graded").glob("damage_report*.json")):
        shutil.copy(report, damage / report.name)
    healthy = RUNS / "pallet_damage" / "damage_report.json"
    if healthy.is_file():
        shutil.copy(healthy, damage / "damage_report_threshold_only.json")

    (OUT / "INDEX.md").write_text(
        "# results\n\n"
        "Per-run `meta.json`, with the per-frame path arrays removed.  Every\n"
        "number quoted in the README can be recomputed from these files with\n"
        "`summarize_batch.py`.\n\n"
        f"- {len([k for k in kept if k.startswith(BATCH_PREFIX)])} runs from the "
        "25-seed zero-privilege batch (`batch1_seed*`)\n"
        + "".join(f"- `{name}`\n" for name in kept if not name.startswith(BATCH_PREFIX))
        + "- `pallet_damage/` — the injection reports for the NWPCA §7.1 catalogue\n",
        encoding="utf-8")
    print(f"kept {len(kept)} runs -> {OUT}")


if __name__ == "__main__":
    main()
