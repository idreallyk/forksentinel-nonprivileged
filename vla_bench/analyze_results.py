r"""Aggregate paired dock-eval results: rates, Wilson CIs, McNemar, breakdowns.

Consumes one or more ``vla_eval_results.jsonl`` files (or directories that
contain them) produced by run_dock_eval.py and writes a markdown report.

    python vla_bench\analyze_results.py runs\vla_eval_oft_A4B4 runs\vla_eval_pi05_A4B4 ^
        runs\vla_eval_depth_A4B4 --out vla_bench\report_A4B4.md
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
from collections import defaultdict


def wilson_ci(wins: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value on the discordant pair counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def load_rows(paths):
    rows = []
    for path in paths:
        if os.path.isdir(path):
            path = os.path.join(path, "vla_eval_results.jsonl")
        with io.open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def fail_reason(row) -> str:
    if row.get("success"):
        return "-"
    if row.get("error"):
        return "error"
    if row.get("terminal") == "runaway":
        return "runaway"
    if row.get("rear_hard_violation_frames", 0) > 0:
        return "rear_collision"
    checks = (row.get("score") or {}).get("checks") or {}
    failed = [k for k, v in checks.items() if not v]
    if failed:
        return "+".join(sorted(failed))
    return row.get("terminal") or "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    rows = load_rows(args.inputs)
    if not rows:
        raise SystemExit("no rows loaded")

    groups = defaultdict(list)
    for row in rows:
        groups[(row["policy"], row["slot"], row["phase"])].append(row)

    lines = ["# Forklift dock eval report", ""]

    lines += ["## Success rates", "",
              "| policy | slot | phase | n | success | rate | wilson 95% CI |",
              "|---|---|---|---|---|---|---|"]
    for key in sorted(groups):
        policy, slot, phase = key
        rs = groups[key]
        wins = sum(1 for r in rs if r.get("success"))
        lo, hi = wilson_ci(wins, len(rs))
        lines.append(f"| {policy} | {slot} | {phase} | {len(rs)} | {wins} | "
                     f"{wins / len(rs):.1%} | [{lo:.1%}, {hi:.1%}] |")
    lines.append("")

    # paired McNemar on identical (slot, phase, index) trials
    policies = sorted({k[0] for k in groups})
    lines += ["## Paired comparison (McNemar exact, identical initial conditions)", ""]
    for i, pa in enumerate(policies):
        for pb in policies[i + 1:]:
            for slot in sorted({k[1] for k in groups}):
                for phase in sorted({k[2] for k in groups if k[1] == slot}):
                    ra = {r["index"]: r for r in groups.get((pa, slot, phase), [])}
                    rb = {r["index"]: r for r in groups.get((pb, slot, phase), [])}
                    common = sorted(set(ra) & set(rb))
                    if not common:
                        continue
                    b = sum(1 for k in common
                            if ra[k].get("success") and not rb[k].get("success"))
                    c = sum(1 for k in common
                            if rb[k].get("success") and not ra[k].get("success"))
                    p = mcnemar_exact(b, c)
                    lines.append(
                        f"- {slot} {phase}: **{pa}** vs **{pb}** on {len(common)} "
                        f"paired trials -> only-{pa}-wins {b}, only-{pb}-wins {c}, "
                        f"p = {p:.4f}")
    lines.append("")

    # breakdown by initial-condition difficulty
    lines += ["## Success rate by initial lateral offset |lateral| (m)", "",
              "| policy | slot | phase | <=0.03 | 0.03-0.06 | >0.06 |",
              "|---|---|---|---|---|---|"]
    for key in sorted(groups):
        policy, slot, phase = key
        bins = {"<=0.03": [], "0.03-0.06": [], ">0.06": []}
        for r in groups[key]:
            lat = abs((r.get("ic") or {}).get("lateral", 0.0))
            name = "<=0.03" if lat <= 0.03 else ("0.03-0.06" if lat <= 0.06 else ">0.06")
            bins[name].append(1 if r.get("success") else 0)
        cells = []
        for name in ("<=0.03", "0.03-0.06", ">0.06"):
            xs = bins[name]
            cells.append(f"{sum(xs)}/{len(xs)}" if xs else "-")
        lines.append(f"| {policy} | {slot} | {phase} | " + " | ".join(cells) + " |")
    lines.append("")

    lines += ["## Failure reasons", "",
              "| policy | slot | phase | reason | count |", "|---|---|---|---|---|"]
    for key in sorted(groups):
        policy, slot, phase = key
        reasons = defaultdict(int)
        for r in groups[key]:
            if not r.get("success"):
                reasons[fail_reason(r)] += 1
        for reason, count in sorted(reasons.items(), key=lambda kv: -kv[1]):
            lines.append(f"| {policy} | {slot} | {phase} | {reason} | {count} |")
    lines.append("")

    # entry precision + timing for successful trials
    lines += ["## Successful-trial metrics (mean)", "",
              "| policy | slot | phase | entry e_lat mm | entry e_yaw deg | "
              "duration s | borderline frames |", "|---|---|---|---|---|---|---|"]
    for key in sorted(groups):
        policy, slot, phase = key
        ok = [r for r in groups[key] if r.get("success")]
        if not ok:
            continue

        def mean(fn):
            vals = [fn(r) for r in ok if fn(r) is not None]
            return f"{sum(vals) / len(vals):.2f}" if vals else "-"

        lines.append(
            f"| {policy} | {slot} | {phase} | "
            f"{mean(lambda r: abs(r['entry']['e_lat_mm']) if r.get('entry') else None)} | "
            f"{mean(lambda r: abs(r['entry']['e_yaw_deg']) if r.get('entry') else None)} | "
            f"{mean(lambda r: r.get('duration_s'))} | "
            f"{mean(lambda r: r.get('rear_borderline_frames'))} |")
    lines.append("")

    report = "\n".join(lines)
    print(report)
    if args.out:
        with io.open(args.out, "w", encoding="utf-8") as f:
            f.write(report + "\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
