r"""Launch the paired dock evaluation inside Isaac Sim.

Same architecture as run_atomic_fulltask.py: the hash-locked collector is
transformed in memory (physical cargo, JPEG frames, no third stream), but
``run_task`` is replaced with the VLA dock evaluator (vla_bench/dock_eval_core.py)
and the render cadence is fixed to the 15 fps frame boundary so the policy sees
exactly the cadence the training data was recorded at.

Examples (policy server reachable through an SSH tunnel on localhost)::

    C:\isaacsim\python.bat vla_bench\run_dock_eval.py --policy oft ^
        --server http://127.0.0.1:8000 --n-trials 30 --record-trials 2 ^
        --row 3 --src-slot 4 --dst-slot 4 --seed 0 ^
        --out runs\vla_eval_oft_A4B4 --no-video --no-assist

    C:\isaacsim\python.bat vla_bench\run_dock_eval.py --policy pi05 ^
        --server http://127.0.0.1:8001 --n-trials 20 ^
        --row 3 --src-slot 7 --dst-slot 7 --seed 0 ^
        --out runs\vla_eval_pi05_A7B7 --no-video --no-assist

    C:\isaacsim\python.bat vla_bench\run_dock_eval.py --policy depth ^
        --n-trials 30 --row 3 --src-slot 4 --dst-slot 4 --seed 0 ^
        --out runs\vla_eval_depth_A4B4 --no-video --no-assist
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent          # vla_bench/
REPO = HERE.parent                              # Forklift_ANOMALY/
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import run_atomic_fulltask as raf  # noqa: E402  (reuses transforms + hash gate)


EVAL_INSTALL = '''
# ---- VLA dock eval binding (in-memory; collector file remains untouched) ----
import sys as _vla_sys
for _vla_path in (r"{vla_bench}", r"{repo}"):
    if _vla_path not in _vla_sys.path:
        _vla_sys.path.insert(0, _vla_path)
if args.segment or args.vla_v2 or args.vla_v3 or args.cam_sweep or args.smoke:
    raise RuntimeError("vla dock eval only supports the full-task scene setup")
_VLA_EMPTY_BAYS = (4, 7, 10)
if args.row != 3 or args.src_slot not in _VLA_EMPTY_BAYS or args.dst_slot not in _VLA_EMPTY_BAYS:
    raise RuntimeError("vla dock eval is locked to row 3 and empty bays 4/7/10")
# ---- end VLA dock eval binding ----
'''

EVAL_RUN_TASK = '''def run_task():
    global phase_name, recording
    import dock_eval_core as _dock_eval_core
    _dock_eval_core.run_eval(globals())


'''


def transformed_source() -> str:
    actual = raf.sha256_file(raf.SOURCE)
    if actual != raf.EXPECTED_COLLECTOR_SHA256:
        raise RuntimeError(f"bound collector SHA256 drift: {actual}")
    source = raf.SOURCE.read_text(encoding="utf-8")

    # Physical (contact-only) cargo, exactly as in the training episodes.
    source = raf.physical_cargo_transform(source, True)

    source = raf.replace_once(
        source,
        'RGB_EXT = ".jpg" if args.segment else ".png"',
        'RGB_EXT = ".jpg"  # forced by run_dock_eval.py',
    )
    source = raf.replace_once(
        source,
        "if not args.segment:   # 量产片段砍掉 third 俯瞰流(省磁盘/渲染)\n",
        "if False:   # third stream disabled by run_dock_eval.py\n",
    )
    source = raf.replace_once(
        source,
        '            else ("episodes_vla_v2" if args.vla_v2 else "episodes")\n',
        '            else "episodes_vla_eval"\n',
    )
    source = raf.replace_once(
        source,
        'f"ep_task{args.task_id:02d}_A{args.src_slot}toB{args.dst_slot}_%Y%m%d_%H%M%S")',
        'f"vla_eval_A{args.src_slot}toB{args.dst_slot}_%Y%m%d_%H%M%S")',
    )

    # Render on the 15 fps frame boundary even when not recording, so the
    # policy's observation cadence matches training and wall clock stays sane.
    source = raf.replace_once(
        source,
        "        will_render = (not recording) or "
        "((step_count + 1) % args.save_every == 0)\n",
        "        will_render = ((step_count + 1) % args.save_every == 0)"
        "  # vla eval: fixed 15 fps cadence\n",
    )

    # A single eval process runs dozens of trials; lift the 9-sim-minute cap.
    source = raf.replace_once(
        source,
        "        if step_count > 60 * 60 * 9:\n",
        "        if step_count > 60 * 60 * 600:\n",
    )

    # Replace run_task with the evaluator, same anchors as the atomic runner.
    task_start = source.find("\ndef run_task():\n")
    task_end = source.find("\ndef dump_meta(status):\n", task_start)
    if task_start < 0 or task_end < 0:
        raise RuntimeError("collector drift: run_task/dump_meta boundaries missing")
    source = (
        source[:task_start + 1]
        + EVAL_INSTALL.format(vla_bench=str(HERE), repo=str(REPO))
        + "\n"
        + EVAL_RUN_TASK
        + source[task_end + 1:]
    )
    return source


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--policy", required=True, choices=("oft", "pi05", "depth"))
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument("--skill", default="dock", choices=("dock", "insert"),
                        help="dock=old pre-dock slices; insert=full align_insert_lift")
    parser.add_argument("--phases", default="pickup,place")
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--timeout-s", type=float, default=60.0)
    parser.add_argument("--record-trials", type=int, default=2,
                        help="record frames for the first K trials of each phase")
    parser.add_argument("--chunk", type=int, default=8)
    parser.add_argument("--seed-base", type=int, default=20260822,
                        help="IC sampling seed; keep identical across policies")
    parser.add_argument("--server-timeout-s", type=float, default=180.0)
    parser.add_argument("--ic-stats",
                        default=str(HERE / "data" / "forklift_dock_v1" / "stats.json"))
    parser.add_argument("--depth-head", default=str(raf.DEPTH_POSE_HEAD))
    parser.add_argument("--place-head", default=str(raf.PLACE_POSE_HEAD))
    custom, remaining = parser.parse_known_args(sys.argv[1:])

    if "--out" not in remaining:
        raise SystemExit("--out is required (passed through to the collector)")
    out_dir = Path(remaining[remaining.index("--out") + 1])
    out_dir.mkdir(parents=True, exist_ok=True)

    if custom.skill == "insert":
        phases = ["insert"]
    else:
        phases = [p.strip() for p in custom.phases.split(",") if p.strip()]
        if not phases or any(p not in ("pickup", "place") for p in phases):
            raise SystemExit(f"bad --phases: {custom.phases}")

    config = {
        "policy": custom.policy,
        "skill": custom.skill,
        "server": custom.server,
        "phases": phases,
        "n_trials": custom.n_trials,
        "timeout_s": custom.timeout_s,
        "record_trials": custom.record_trials,
        "chunk": custom.chunk,
        "seed_base": custom.seed_base,
        "server_timeout_s": custom.server_timeout_s,
        "ic_stats": str(Path(custom.ic_stats).resolve()) if custom.ic_stats else None,
        "mesh": str(raf.MESH.resolve()),
        "depth_head": str(Path(custom.depth_head).resolve()),
        "place_head": str(Path(custom.place_head).resolve()),
    }
    config_path = out_dir / "vla_eval_config.json"
    config_path.write_text(json.dumps(config, indent=1), encoding="utf-8")
    os.environ["FORKSENTINEL_VLA_EVAL_CONFIG"] = str(config_path)

    # Hand the remaining (collector) args over and execute the transformed source.
    sys.argv = [sys.argv[0]] + remaining
    if str(raf.COLLECTOR_DIR) not in sys.path:
        sys.path.insert(0, str(raf.COLLECTOR_DIR))
    source = transformed_source()
    namespace = {
        "__name__": "__main__",
        "__file__": str(raf.SOURCE),
        "__package__": None,
        "__cached__": None,
    }
    exec(compile(source, str(raf.SOURCE), "exec"), namespace, namespace)


if __name__ == "__main__":
    main()
