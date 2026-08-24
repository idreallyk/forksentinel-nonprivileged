"""Replay recorded runs through RulePolicy without Isaac.

Feeds each skill's recorded start state (pose + load sensor) to the policy
and requires the chosen skill to match what the validated run actually
executed, over every skill of every replayed run.  This checks the decision
table against real geometry, not against a synthetic walk.

    python validate_skill_policy.py [run_dir ...]
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from atomic_skills import SkillSpec
from skill_policy import (
    DTSelectorPolicy, Observation, POOL_ROLES, RulePolicy, classify_pool,
)

HERE = Path(__file__).resolve().parent
DEFAULT_RUNS = (
    "runs/wide_one_8104f",
    "runs/wide_noalign3_seed8104",
    "runs/wide_noalign3_seed9033",
    "runs/wide_noalign3_seed1517",
)


def spec_from_trace(row: dict) -> SkillSpec:
    spec = row["spec"]
    goal = spec.get("goal_pose")
    return SkillSpec(
        name=spec["name"],
        goal_pose=(None if goal is None
                   else (goal["x"], goal["y"], goal["heading"])),
        params=spec.get("params") or {},
        position_tolerance_m=None,
        heading_tolerance_rad=None,
        enforce_goal=False,
        require_cargo_before=spec.get("require_cargo_before"),
        require_cargo_after=spec.get("require_cargo_after"),
    )


def replay(run: Path, model: str | None = None) -> int:
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    trace = meta["atomic_skills"]["trace"]
    if len(trace) != len(POOL_ROLES):
        raise SystemExit(
            f"{run.name}: expected a full {len(POOL_ROLES)}-skill run, "
            f"got {len(trace)}")
    pool = classify_pool([spec_from_trace(row) for row in trace])
    if model:
        task = meta["task"]
        policy = DTSelectorPolicy(
            pool, model,
            task["source_slot"]["world_xy"], task["target_slot"]["world_xy"])
    else:
        policy = RulePolicy(pool)
    last_role = None
    mismatches = 0
    for row, actual_role in zip(trace, POOL_ROLES):
        start = row["start_pose"]
        obs = Observation(
            x=float(start["x"]), y=float(start["y"]),
            heading=float(start["heading"]),
            cargo=bool(row["cargo_attached_before"]),
            last_role=last_role,
        )
        chosen = policy.decide(obs)
        marker = "" if chosen == actual_role else "  <-- MISMATCH"
        if chosen != actual_role:
            mismatches += 1
        print(f"  {row['skill_id']:>22}  pose=({obs.x:+7.2f},{obs.y:+6.2f},"
              f"{math.degrees(obs.heading):+7.1f}deg) cargo={obs.cargo!s:>5} "
              f"-> {chosen}{marker}")
        last_role = actual_role
    done = policy.decide(Observation(
        x=0.0, y=0.0, heading=0.0, cargo=False, last_role="verify_delivery"))
    if done is not None:
        print(f"  post-delivery decision should be None, got {done}")
        mismatches += 1
    return mismatches


def main() -> None:
    arguments = sys.argv[1:]
    model = None
    if "--model" in arguments:
        index = arguments.index("--model")
        model = arguments[index + 1]
        del arguments[index:index + 2]
    runs = [Path(arg) for arg in arguments] or [
        HERE / name for name in DEFAULT_RUNS]
    total = 0
    for run in runs:
        if not (run / "meta.json").is_file():
            print(f"{run}: no meta.json, skipped")
            continue
        print(f"== {run.name} ==")
        total += replay(run, model=model)
    if total:
        raise SystemExit(f"{total} mismatch(es)")
    print("all replayed decisions match the executed skills")


if __name__ == "__main__":
    main()
