"""Offline self-test for the vla_bench toolchain (no Isaac Sim needed).

Checks:
1. run_dock_eval.transformed_source() -- every collector anchor resolves and the
   transformed source (with the injected eval binding) compiles.
2. dock_eval_core / policy_client import cleanly and IC sampling is
   deterministic and identical across two invocations (pairing guarantee).
3. analyze_results produces a report from synthetic paired results.
4. The extracted package (if present) is internally consistent: split ids exist,
   jsonl frame counts match the manifest, actions/state have the right shape.

Run with the normal anaconda python from the repo root::

    python vla_bench\\selftest.py
"""

import io
import json
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

failures = []


def check(name, fn):
    try:
        fn()
        print(f"[ok]   {name}")
    except Exception as exc:  # noqa: BLE001
        failures.append((name, exc))
        print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")


def test_transform():
    import run_dock_eval
    source = run_dock_eval.transformed_source()
    compile(source, "<transformed_collector>", "exec")
    for token in ("dock_eval_core", "vla eval: fixed 15 fps cadence",
                  "60 * 60 * 600", "episodes_vla_eval"):
        assert token in source, f"missing token in transformed source: {token}"


def test_core_imports_and_ic_pairing():
    import dock_eval_core as core
    cfg = {"seed_base": 20260822, "ic_stats": os.path.join(
        HERE, "data", "forklift_dock_v1", "stats.json")}
    a1 = core.sample_ics(cfg, "pickup", 30)
    a2 = core.sample_ics(cfg, "pickup", 30)
    b1 = core.sample_ics(cfg, "place", 30)
    assert a1 == a2, "IC sampling not deterministic"
    assert a1 != b1, "pickup/place ICs unexpectedly identical"
    assert all(0.5 < ic["remaining"] < 1.2 for ic in a1)
    assert all(abs(ic["lateral"]) < 0.30 for ic in a1)
    assert all(abs(ic["heading_err"]) < math.radians(20) for ic in a1)
    # geometry round-trip with a fake namespace
    ns = {"SRC": [-8.862, 15.628], "DST": [6.008, 15.628],
          "RACK_HALF_DEPTH": 0.6, "MAST_REACH": 1.26, "INSERT_BACKOFF": 0.12,
          "FORK_TIP": 2.146}
    geo = core.dock_geometry(ns)
    assert abs(geo["pickup"]["stop"] - (-6.882)) < 1e-3
    assert abs(geo["pickup"]["nominal_start"] - (-6.016)) < 1e-3
    assert abs(geo["place"]["stop"] - 4.028) < 1e-3
    x, y, heading = core.ic_world_pose(geo["pickup"],
                                       {"remaining": 0.866, "lateral": 0.02,
                                        "heading_err": 0.0})
    assert abs(x - geo["pickup"]["nominal_start"]) < 1e-6
    assert abs(y - (15.628 + 0.02)) < 1e-9
    assert abs(abs(heading) - math.pi) < 1e-9
    i1 = core.sample_insert_ics({"seed_base": 0}, 5)
    i2 = core.sample_insert_ics({"seed_base": 0}, 5)
    assert i1 == i2, "insert IC sampling not deterministic"
    assert i1[0]["difficulty"] == "easy"
    ns2 = {"SRC": [-8.862, 15.628], "RACK_HALF_DEPTH": 0.6, "FORK_TIP": 2.146}
    x, y, heading = core.insert_world_pose(ns2, {
        "approach": 0.60, "lateral": 0.03, "heading_err": 0.0})
    assert abs(x - ((-8.862 + 0.6 + 0.10) + 2.146 + 0.60)) < 1e-6
    assert abs(y - (15.628 + 0.03)) < 1e-9


def test_policy_client_encoding():
    import numpy as np
    from policy_client import PolicyClient
    rgb = (np.random.rand(480, 848, 3) * 255).astype("uint8")
    encoded = PolicyClient.encode_image(rgb)
    import base64
    from PIL import Image
    decoded = Image.open(io.BytesIO(base64.b64decode(encoded)))
    assert decoded.size == (256, 256)


def test_analyze_results():
    rows = []
    for policy, rate in (("oft", 0.8), ("pi05", 0.6)):
        for phase in ("pickup", "place"):
            for index in range(20):
                rows.append({
                    "trial_id": f"{policy}_A4B4_{phase}_{index:03d}",
                    "policy": policy, "slot": "A4B4", "phase": phase,
                    "index": index,
                    "ic": {"remaining": 0.85, "lateral": 0.01 * (index % 8),
                           "heading_err": 0.01},
                    "success": (index % 10) < rate * 10,
                    "terminal": "reached_stop",
                    "duration_s": 15.0, "rear_borderline_frames": 0,
                    "rear_hard_violation_frames": 0,
                    "entry": {"e_lat_mm": 10.0, "e_yaw_deg": 1.0, "sim_time": 5.0},
                    "score": {"gate_passed": True, "checks": {}},
                })
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "vla_eval_results.jsonl")
        with io.open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        out = os.path.join(tmp, "report.md")
        result = subprocess.run(
            [sys.executable, os.path.join(HERE, "analyze_results.py"), path,
             "--out", out],
            capture_output=True, text=True)
        assert result.returncode == 0, result.stderr[-2000:]
        report = io.open(out, encoding="utf-8").read()
        assert "McNemar" in report and "oft" in report and "pi05" in report


def test_package_consistency():
    package = os.path.join(HERE, "data", "forklift_dock_v1")
    manifest_path = os.path.join(package, "manifest.json")
    if not os.path.exists(manifest_path):
        print("       (package not built yet; skipping)")
        return
    with io.open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    splits = manifest["splits"]
    seg_meta = manifest["segments"]
    all_ids = set(splits["train"]) | set(splits["val"])
    assert all_ids == set(seg_meta), "split ids != segment ids"
    assert not (set(splits["train"]) & set(splits["val"])), "split overlap"
    # val seeds must not appear in train
    val_seeds = {seg_meta[i]["seed"] for i in splits["val"]}
    train_seeds = {seg_meta[i]["seed"] for i in splits["train"]}
    assert not (val_seeds & train_seeds), "seed leakage across splits"
    checked = 0
    for segment_id in list(splits["train"])[:5] + list(splits["val"])[:2]:
        path = os.path.join(package, "segments", f"{segment_id}.jsonl")
        with io.open(path, encoding="utf-8") as f:
            frames = [json.loads(line) for line in f]
        assert len(frames) == seg_meta[segment_id]["num_frames"]
        for frame in frames[:3]:
            assert len(frame["state"]) == 3 and len(frame["action"]) == 3
        checked += 1
    assert checked > 0


check("transformed collector source (anchors + compile)", test_transform)
check("dock_eval_core imports, IC pairing, geometry", test_core_imports_and_ic_pairing)
check("policy client image encoding", test_policy_client_encoding)
check("analyze_results on synthetic paired data", test_analyze_results)
check("extracted package consistency", test_package_consistency)

if failures:
    sys.exit(f"{len(failures)} self-test(s) failed")
print("all self-tests passed")
