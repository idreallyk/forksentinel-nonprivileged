"""Run the FULL rack-A-to-rack-B task with one anomaly and an optional reaction.

Differences from run_anomaly_episode.py (which ran the pickup segment only):

  * no --segment, so all 14 phases run: pickup, exit, transport, placement
  * force JPEG and drop the third camera -- full-task mode defaults to PNG plus
    a third stream, which costs 3.8 GB per episode instead of ~0.4 GB
  * the anomaly is placed for the transport corridor, not the pickup slot
  * step() is gated so the expert can hold, slow, or abort in reaction

Variant is chosen by FORKSENTINEL_REACT: "1" runs B (reacting), anything else
runs A (ignoring). A and B share the seed, so the pair differs only in whether
the reaction fires.

    set FORKSENTINEL_REACT=0
    C:\\isaacsim\\python.bat run_fulltask_anomaly.py --vla-v2 --row 3 \\
        --src-slot 4 --dst-slot 4 --num-episodes 1 --seed 7000 --no-video
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLLECTOR_DIR = Path(
    os.environ.get("FORKSENTINEL_COLLECTOR_DIR",
                   r"C:\Users\70650\Desktop\Forklift_DATACOLLECTION")
)
SOURCE = COLLECTOR_DIR / "collect_episode.py"
EXPECTED_SHA256 = (
    "bec8b9a9feaff2948d29dbf0c826a1cf"
    "145a7f9fa40c612a785cfd55ee2d3a13"
)
RACK_CATALOG = Path(
    os.environ.get("FORKSENTINEL_SCENE_REPORT", str(HERE / "scene_report.json"))
)
FORCED_TYPE = os.environ.get("FORKSENTINEL_ANOMALY_TYPE") or None
REACT = os.environ.get("FORKSENTINEL_REACT", "0") == "1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def replace_once(source: str, old: str, new: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"collector drift: expected 1 occurrence, got {count}: {old[:70]!r}"
        )
    return source.replace(old, new, 1)


PREAMBLE = '''
# ---- full-task anomaly injection (added by run_fulltask_anomaly.py) ----
import sys as _sys
_sys.path.insert(0, r"{kit}")
from anomaly_injection import AnomalyInjector as _AnomalyInjector
from anomaly_injection import load_rack_catalog as _load_rack_catalog
from anomaly_fulltask import FullTaskAnomaly as _FullTaskAnomaly
_ANOMALY = None
_FULLTASK = None
_RACK_CATALOG = _load_rack_catalog(r"{catalog}")
_FORCED_ANOMALY_TYPE = {forced!r}
_REACT = {react!r}


def _make_anomaly(seed):
    context = {{
        "stage": stage, "Gf": Gf, "UsdGeom": UsdGeom, "UsdPhysics": UsdPhysics,
        "np": np, "pallet_prim": pallet_prim, "box_prim": box_prim,
        "REST_PALLET": REST_PALLET, "REST_BOX": REST_BOX, "SRC": SRC,
        "rack_catalog": _RACK_CATALOG,
        "ASSET_ROOT": ISAAC_ASSET.rsplit("/Isaac", 1)[0],
    }}
    injector = _AnomalyInjector(context, seed, _FORCED_ANOMALY_TYPE)
    full = _FullTaskAnomaly(injector, _REACT)
    if injector.type == "pedestrian":
        full.setup_crossing()          # crossing walk, not a static figure
        record = injector.record()
    else:
        record = injector.setup()
    return full, record
# ---- end full-task anomaly injection ----
'''

STEP_GATE = '''def step(v=0.0, steer=0.0, lift=None, n=1):
    global step_count, sim_time
    for _ in range(n):
        _cmd_v = v
        if _FULLTASK is not None:
            try:
                _decision = _FULLTASK.tick(DT, get_pose(), sim_time, phase_name)
                if _decision["abort"]:
                    raise RuntimeError(
                        "anomaly reaction: aborted -- " + str(_decision["reason"]))
                if _decision["hold"]:
                    _cmd_v = 0.0
                else:
                    _cmd_v = v * _decision["speed_scale"]
            except RuntimeError:
                raise
            except Exception:
                pass
        command(_cmd_v, steer, lift)
'''


def transformed_source() -> str:
    actual = sha256_file(SOURCE)
    if actual != EXPECTED_SHA256:
        raise RuntimeError(f"bound collector SHA256 drift: {actual}")
    source = SOURCE.read_text(encoding="utf-8")

    # full-task mode defaults to PNG plus a third camera stream: 3.8 GB per
    # episode. Force the segment-mode recording budget without touching the
    # task logic.
    source = replace_once(
        source,
        'RGB_EXT = ".jpg" if args.segment else ".png"',
        'RGB_EXT = ".jpg"  # forced by run_fulltask_anomaly.py',
    )
    source = replace_once(
        source,
        "if not args.segment:   # 量产片段砍掉 third 俯瞰流(省磁盘/渲染)\n",
        "if False:   # third stream disabled by run_fulltask_anomaly.py\n",
    )

    # module state, once the cargo prims and rest poses exist
    anchor = '    log(f"货物已生成: 托盘#{args.pallet}(顶z={pallet_top:.3f}) + 纸箱#{args.box}")\n'
    source = replace_once(
        source,
        anchor,
        anchor + PREAMBLE.format(
            kit=str(HERE), catalog=str(RACK_CATALOG),
            forced=FORCED_TYPE, react=REACT,
        ),
    )

    # gate every motion command through the reaction decision
    source = replace_once(
        source,
        "def step(v=0.0, steer=0.0, lift=None, n=1):\n"
        "    global step_count, sim_time\n"
        "    for _ in range(n):\n"
        "        command(v, steer, lift)\n",
        STEP_GATE,
    )

    # build the anomaly at the start of the full task, before recording begins
    source = replace_once(
        source,
        '    log("=== 开始录制 ===")\n',
        '    global _ANOMALY, _FULLTASK\n'
        '    _FULLTASK, _anomaly_record = _make_anomaly(\n'
        '        args.seed if args.seed is not None else 0)\n'
        '    _ANOMALY = _FULLTASK.inj\n'
        '    log(f"anomaly injected: {_anomaly_record[\'type\']} "\n'
        '        f"react={_FULLTASK.react} {_anomaly_record[\'params\']}")\n'
        '    log("=== 开始录制 ===")\n',
    )

    # Per-frame telemetry. The full task writes through its own recorder with a
    # different schema from the segment one, so the hook belongs there.
    source = replace_once(
        source,
        '        "joints": {"swivel": round(float(jp[I_SWIVEL]), 4),\n'
        '                   "wheel_vel": round(float(jv[I_DRIVE]), 3)},\n'
        '    }\n',
        '        "joints": {"swivel": round(float(jp[I_SWIVEL]), 4),\n'
        '                   "wheel_vel": round(float(jv[I_DRIVE]), 3)},\n'
        '        "anomaly": (\n'
        '            _ANOMALY.per_frame(frame_idx, get_pose())\n'
        '            if _ANOMALY is not None else None\n'
        '        ),\n'
        '        "reaction": (\n'
        '            _FULLTASK.last_decision if _FULLTASK is not None else None\n'
        '        ),\n'
        '    }\n',
    )

    # ground truth in meta.json
    source = replace_once(
        source,
        '    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:\n',
        '    if _FULLTASK is not None:\n'
        '        meta["anomaly"] = _FULLTASK.record()\n'
        '    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:\n',
    )

    # Own output directory. The full task runs the non-segment branch, which
    # ignores --vla-v2, so it would otherwise land in the shared episodes/ dir
    # alongside the original expert corpus.
    source = replace_once(
        source,
        '            else ("episodes_vla_v2" if args.vla_v2 else "episodes")\n',
        '            else "episodes_anomaly_full"\n',
    )
    # Make the variant and seed legible from the directory name alone.
    variant = "B" if REACT else "A"
    source = replace_once(
        source,
        'f"ep_task{args.task_id:02d}_A{args.src_slot}toB{args.dst_slot}'
        '_%Y%m%d_%H%M%S")',
        'f"ep_anofull_' + variant + '_A{args.src_slot}toB{args.dst_slot}'
        '_seed{args.seed}_%Y%m%d_%H%M%S")',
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
