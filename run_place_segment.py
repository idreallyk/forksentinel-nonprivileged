"""Collect placement-dock episodes from the pinned collector, unmodified.

Same discipline as run_atomic_fulltask.py: the collector is SHA256-pinned and
never edited, only transformed at load time by exact-once string replacement
and executed in a private namespace.

The collector's ``--segment`` mode collects the pickup dock.  This swaps the
segment body for the destination-side one in place_segment.py, so the episodes
come out in exactly the schema the pose-head trainer already reads -- 15 Hz
transitions, ego depth at 848x480, ``privileged_sim`` per frame -- and differ
only in which dock they record.

    python run_place_segment.py --dst-slot 4 --seed 5000 --num-episodes 20

Every collector flag it needs is forced here, so the caller cannot produce a
dataset that silently disagrees with the pickup one.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

from place_segment import (
    BOX_ABOVE_PALLET_M,
    CARRY_FORWARD_M,
    CARRY_LATERAL_M,
    CARRY_Z_M,
    PLACE_SEGMENT_SOURCE,
)

HERE = Path(__file__).resolve().parent
COLLECTOR_DIR = Path(os.environ.get(
    "FORKSENTINEL_COLLECTOR_DIR",
    r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION",
))
SOURCE = COLLECTOR_DIR / "collect_episode.py"
EXPECTED_COLLECTOR_SHA256 = (
    "bec8b9a9feaff2948d29dbf0c826a1cf"
    "145a7f9fa40c612a785cfd55ee2d3a13"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def replace_once(source: str, old: str, new: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"expected exactly one occurrence of {old!r}, found {count}")
    return source.replace(old, new)


def transformed_source() -> str:
    actual = sha256_file(SOURCE)
    if actual != EXPECTED_COLLECTOR_SHA256:
        raise RuntimeError(
            f"bound collector SHA256 drift: {actual}; expected "
            f"{EXPECTED_COLLECTOR_SHA256}")
    source = SOURCE.read_text(encoding="utf-8")

    # The VLA transition wrapper clamps the mast command to 0.05 m, because the
    # pickup segment it was written for never raises the forks above 0.04.  The
    # placement segment carries a load at transport height, so under that clamp
    # every recorded frame came out 30 cm below where the truck actually docks
    # -- and the ego camera rides the carriage, so the head learned the wrong
    # viewpoint entirely (runs/fullnonpriv3: e_long compressed 7x, the truck
    # drove 0.88 m past the stop and into the rack).  Raised to the transport
    # height so the data matches the deployment.
    source = replace_once(
        source,
        "VLA_LIFT_COMMAND_MAX = 0.05",
        "VLA_LIFT_COMMAND_MAX = 0.36",
    )

    # The pickup segment's own preconditions stay in force (--no-assist, 15 Hz,
    # 848x480); only which dock gets flown changes.
    source = replace_once(
        source,
        "args = parser.parse_args()\n",
        "args = parser.parse_args()\n"
        "args.segment = True\n"
        "args.vla_v2 = True\n"
        "args.vla_v3 = True\n"
        "args.no_assist = True\n"
        "args.save_every = 4\n"
        "args.width, args.height = 848, 480\n"
        "args.no_video = True\n",
    )

    # Injected after the pickup segment's helpers exist, before the dispatch
    # that will call into it.
    source = replace_once(
        source,
        "def run_segment_vla(seed):\n",
        PLACE_SEGMENT_SOURCE.format(
            carry_forward=CARRY_FORWARD_M,
            carry_lateral=CARRY_LATERAL_M,
            carry_z=CARRY_Z_M,
            box_above=BOX_ABOVE_PALLET_M,
        )
        + "\n\ndef run_segment_vla(seed):\n",
    )

    source = replace_once(
        source,
        "                        run_segment_vla(sd)\n",
        "                        run_place_segment(sd)\n",
    )

    # Episode naming and location: the pickup tag and directory would make the
    # two datasets easy to mix, and they answer different questions.
    source = replace_once(
        source,
        '                        "vla_v3"\n',
        '                        "place_v1"\n',
    )
    source = replace_once(
        source,
        '            "episodes_vla_v3"\n',
        '            "episodes_place_v1"\n',
    )
    source = replace_once(
        source,
        'nm = (f"ep_{tag}_R{args.row}s{args.src_slot}_seed{sd}_"\n',
        'nm = (f"ep_{tag}_D{args.dst_slot}_seed{sd}_"\n',
    )

    # The destination frame the labels are expressed in.  Written per episode so
    # the trainer never has to re-derive it from scene constants.
    source = replace_once(
        source,
        '    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:\n',
        '    meta["place_reference"] = {\n'
        '        "schema": "forksentinel_place_reference_v1",\n'
        '        "destination_xy": [float(DST[0]), float(DST[1])],\n'
        '        "destination_yaw": float(wrap(\n'
        '            2.0 * math.atan2(float(REST_PALLET[1][3]),\n'
        '                             float(REST_PALLET[1][0])) + math.pi)),\n'
        '        "dst_slot": int(args.dst_slot),\n'
        '        "dock_stop_x": float(\n'
        '            (DST[0] - RACK_HALF_DEPTH) - MAST_REACH - INSERT_BACKOFF),\n'
        '        "fork_tip_m": float(FORK_TIP),\n'
        '    }\n'
        '    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:\n',
    )
    return source


def main() -> None:
    if str(COLLECTOR_DIR) not in sys.path:
        sys.path.insert(0, str(COLLECTOR_DIR))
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
