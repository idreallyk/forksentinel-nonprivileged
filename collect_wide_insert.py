"""Collect pickup insert frames past the coach's current support.

The row-3 expert starts 25-70 mm / 1.0-2.5 deg off the line, then the align
law nulls that before the mast comes down.  Insert-phase frames therefore
top out at 26 mm / 2.0 deg -- the same envelope the head refuses.  This
runner leaves the collector file untouched and widens two things in memory:

  * the spawn curriculum, adding wide (70-100 mm, 2.5-4 deg) and edge
    (100-120 mm, 4-5 deg) so the start is past the old 70 mm / 2.5 deg cap;
  * the pre-insert gate (30 mm / 2 deg -> 80 mm / 4 deg) so those residuals
    survive into insert_forks, which is the viewpoint the head actually uses.

    C:\\isaacsim\\python.bat collect_wide_insert.py --segment --vla-v2 --vla-v3 \\
        --row 3 --src-slot 4 --seed 20000 --num-episodes 20 --save-every 4 \\
        --width 848 --height 480 --no-assist --no-video
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLLECTOR = Path(os.environ.get(
    "FORKSENTINEL_COLLECTOR_DIR",
    r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION",
))
SOURCE = COLLECTOR / "collect_episode.py"


def replace_once(source: str, old: str, new: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"collector drift: expected one occurrence, got {count}: {old[:90]!r}"
        )
    return source.replace(old, new, 1)


def transformed_source() -> str:
    source = SOURCE.read_text(encoding="utf-8")
    source = replace_once(
        source,
        '            "episodes_vla_v3"\n'
        "            if args.vla_v3\n",
        '            "episodes_pickup_r3_wide"\n'
        "            if args.vla_v3\n",
    )
    source = replace_once(
        source,
        '                        "vla_v3"\n'
        "                        if args.vla_v3\n",
        '                        "vla_v3_wide"\n'
        "                        if args.vla_v3\n",
    )
    source = replace_once(
        source,
        '    difficulty = ("easy", "medium", "medium", "hard", "hard")[seed % 5]\n'
        "    ranges = {\n"
        '        "easy": ((0.025, 0.04), (1.0, 1.5), (0.58, 0.62)),\n'
        '        "medium": ((0.04, 0.055), (1.5, 2.0), (0.60, 0.64)),\n'
        '        "hard": ((0.055, 0.07), (2.0, 2.5), (0.62, 0.66)),\n'
        "    }\n",
        '    difficulty = ("hard", "wide", "wide", "edge", "edge")[seed % 5]\n'
        "    ranges = {\n"
        '        "easy": ((0.025, 0.04), (1.0, 1.5), (0.58, 0.62)),\n'
        '        "medium": ((0.04, 0.055), (1.5, 2.0), (0.60, 0.64)),\n'
        '        "hard": ((0.055, 0.07), (2.0, 2.5), (0.62, 0.66)),\n'
        '        "wide": ((0.07, 0.10), (2.5, 4.0), (0.62, 0.70)),\n'
        '        "edge": ((0.10, 0.12), (4.0, 5.0), (0.64, 0.72)),\n'
        "    }\n",
    )
    source = replace_once(
        source,
        "                tip_tolerance=0.030,\n"
        "                heading_tolerance_deg=2.0,\n"
        "                tip_gain=3.0,\n"
        "                heading_gain=2.0,\n"
        "                max_steer_deg=20.0,\n"
        '                fine_phase_name="fine_align_pickup",\n',
        "                tip_tolerance=0.080,\n"
        "                heading_tolerance_deg=4.0,\n"
        "                tip_gain=3.0,\n"
        "                heading_gain=2.0,\n"
        "                max_steer_deg=20.0,\n"
        '                fine_phase_name="fine_align_pickup",\n',
    )
    # Insert used to stop the episode at 25 mm / 1.5 deg -- the old support.
    # Wide starts land at 30-40 mm; keep those frames instead of aborting.
    source = replace_once(
        source,
        "            tip_tolerance=0.025,\n"
        "            heading_tolerance_deg=1.5,\n"
        "            tip_gain=2.0,\n"
        "            heading_gain=2.5,\n"
        "            max_steer_deg=12.0,\n",
        "            tip_tolerance=0.045,\n"
        "            heading_tolerance_deg=3.0,\n"
        "            tip_gain=2.0,\n"
        "            heading_gain=2.5,\n"
        "            max_steer_deg=12.0,\n",
    )
    source = replace_once(
        source,
        "                        or (streak >= 2 and not args.policy_endpoint)):\n",
        "                        or (streak >= 20 and not args.policy_endpoint)):\n",
    )
    # The 9-minute step cap is process-wide.  Reset it each episode so a
    # 40-episode chunk does not spend its tail writing empty directories.
    source = replace_once(
        source,
        "    global OUT, frames_fp, frame_idx, phase_name\n",
        "    global OUT, frames_fp, frame_idx, phase_name, step_count, sim_time\n",
    )
    source = replace_once(
        source,
        "    frame_idx = 0\n"
        "    phase_name = \"init\"\n",
        "    frame_idx = 0\n"
        "    step_count = 0\n"
        "    sim_time = 0.0\n"
        "    phase_name = \"init\"\n",
    )
    return source


def main() -> None:
    if str(COLLECTOR) not in sys.path:
        sys.path.insert(0, str(COLLECTOR))
    source = transformed_source()
    namespace = {
        "__name__": "__main__",
        "__file__": str(SOURCE),
        "__package__": None,
        "__cached__": None,
    }
    exec(compile(source, str(SOURCE), "exec"), namespace, namespace)


if __name__ == "__main__":
    main()
