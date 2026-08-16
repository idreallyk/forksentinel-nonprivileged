"""Run the expert collector with one environmental anomaly injected per episode.

Patches four hook points into the collector source at load time, the same
mechanism the existing run_collect_episode_* entrypoints use, so the collector
file itself is never modified:

  H1  after reset_cargo()      build and apply the episode's anomaly
  H2  in the per-frame record  append anomaly telemetry (distance/bearing/FOV)
  H3  before meta.json         write the anomaly ground-truth record
  H4  after each episode       tear the anomaly down so the next one is clean

Anomaly type cycles with the seed, so a contiguous seed range covers all types
evenly and reproducibly.

    C:\\isaacsim\\python.bat run_anomaly_episode.py --vla-v2 --vla-v3 --segment \\
        --row 3 --src-slot 4 --num-episodes 6 --seed 0 --no-video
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
            f"collector drift: expected 1 occurrence, got {count}: {old[:60]!r}"
        )
    return source.replace(old, new, 1)


PREAMBLE = '''
# ---- anomaly injection (added by run_anomaly_episode.py) ----
import sys as _sys
_sys.path.insert(0, r"{kit}")
from anomaly_injection import AnomalyInjector as _AnomalyInjector
from anomaly_injection import load_rack_catalog as _load_rack_catalog
_ANOMALY = None
_RACK_CATALOG = _load_rack_catalog(r"{catalog}")
_FORCED_ANOMALY_TYPE = {forced!r}


def _make_anomaly(seed):
    context = {{
        "stage": stage, "Gf": Gf, "UsdGeom": UsdGeom, "UsdPhysics": UsdPhysics,
        "np": np, "pallet_prim": pallet_prim, "box_prim": box_prim,
        "REST_PALLET": REST_PALLET, "REST_BOX": REST_BOX, "SRC": SRC,
        "rack_catalog": _RACK_CATALOG,
        "ASSET_ROOT": ISAAC_ASSET.rsplit("/Isaac", 1)[0],
    }}
    return _AnomalyInjector(context, seed, _FORCED_ANOMALY_TYPE)
# ---- end anomaly injection ----
'''


def transformed_source() -> str:
    actual = sha256_file(SOURCE)
    if actual != EXPECTED_SHA256:
        raise RuntimeError(
            f"bound collector SHA256 drift: {actual}"
        )
    source = SOURCE.read_text(encoding="utf-8")

    # H0: module-level state, inserted after the cargo prims and rest poses exist
    anchor = '    log(f"货物已生成: 托盘#{args.pallet}(顶z={pallet_top:.3f}) + 纸箱#{args.box}")\n'
    source = replace_once(
        source,
        anchor,
        anchor + PREAMBLE.format(
            kit=str(HERE), catalog=str(RACK_CATALOG), forced=FORCED_TYPE
        ),
    )

    # H1: build and apply the anomaly right after the cargo is reset
    source = replace_once(
        source,
        "    reset_cargo()\n"
        "    set_lift(0.0, settle=20)  # setup only; recording starts at the "
        "first vla_policy_step\n",
        "    reset_cargo()\n"
        "    global _ANOMALY\n"
        "    if _ANOMALY is not None:\n"
        "        _ANOMALY.teardown()\n"
        "    _ANOMALY = _make_anomaly(seed)\n"
        "    _anomaly_record = _ANOMALY.setup()\n"
        "    step(0, 0, n=8)\n"
        "    log(f\"anomaly injected: {_anomaly_record['type']} \"\n"
        "        f\"{_anomaly_record['params']}\")\n"
        "    set_lift(0.0, settle=20)  # setup only; recording starts at the "
        "first vla_policy_step\n",
    )

    # H2: per-frame anomaly telemetry alongside the privileged record
    source = replace_once(
        source,
        '        "assist_active": False,\n'
        '        "recoverable": True,\n'
        '        "failure_type": failure_type,\n',
        '        "assist_active": False,\n'
        '        "anomaly": (\n'
        '            _ANOMALY.per_frame(frame_idx, get_pose())\n'
        '            if _ANOMALY is not None else None\n'
        '        ),\n'
        '        "recoverable": True,\n'
        '        "failure_type": failure_type,\n',
    )

    # H3: ground-truth anomaly record in meta.json
    source = replace_once(
        source,
        '    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:\n',
        '    if _ANOMALY is not None:\n'
        '        meta["anomaly"] = _ANOMALY.record()\n'
        '    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:\n',
    )

    # H4: tear down so the next episode in this process starts from a clean scene
    source = replace_once(
        source,
        '            log(f"[{i + 1}/{args.num_episodes}] '
        '{os.path.basename(OUT)} -> {st}")\n',
        '            log(f"[{i + 1}/{args.num_episodes}] '
        '{os.path.basename(OUT)} -> {st}")\n'
        '            if _ANOMALY is not None:\n'
        '                _ANOMALY.teardown()\n'
        '                _ANOMALY = None\n',
    )

    # The collector aborts a batch after two consecutive failures. That guard
    # protects clean expert collection, but anomaly episodes are *supposed* to
    # fail sometimes -- a skewed pallet or a bump in the aisle legitimately
    # breaks the task -- so it truncates anomaly batches. Keep the renderer
    # check, drop the streak check.
    source = replace_once(
        source,
        '                        "渲染器不可用" in st\n'
        '                        or (streak >= 2 and not args.policy_endpoint)):\n',
        '                        "渲染器不可用" in st):\n',
    )

    # episodes land in their own directory so the anomaly set never mixes with
    # the expert or evaluation corpora
    source = replace_once(source, '"vla_v3"\n', '"anomaly_v1"\n')
    source = replace_once(
        source, '"episodes_vla_v3"\n', '"episodes_anomaly_v1"\n'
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
