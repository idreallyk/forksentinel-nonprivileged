# AGENTS.md

## Cursor Cloud specific instructions

### What this repo is
`forksentinel-nonprivileged` is a research codebase for an autonomous forklift
pallet-move stack that normally runs **inside NVIDIA Isaac Sim 5.1**. It is a flat
collection of Python scripts (no package manifest); on the author's machine they
are launched with Isaac Sim's bundled Python (`C:\isaacsim\python.bat`). See
`README.md` for the product and run commands, and `README_anomaly_dataset.md` for
the anomaly-dataset mode.

### Hard constraint: the full simulation cannot run in this container
The end-to-end pallet task and every scene/render script hard-require things that
are **not available here and cannot be installed**:
- A licensed, GPU-backed **NVIDIA Isaac Sim 5.1** (`isaacsim`, `omni.*`, `pxr`, `carb`) — no GPU in this VM.
- An external, SHA256-pinned collector package `Forklift_DATACOLLECTION/collect_episode.py` and its `full_warehouse.usd` scene (`FORKSENTINEL_COLLECTOR_DIR`) — not in the repo.
- An external ablation kit providing `depth_geometry_probe.py` (`FORKSENTINEL_ABLATION_KIT`) — not in the repo.

Do **not** try to run these; they will fail on missing modules/assets:
`run_atomic_fulltask.py`, `run_fulltask_anomaly.py`, `run_anomaly_episode.py`,
`run_place_segment.py`, all `probe_*.py`, `render_pallet_damage.py`,
`lidar_recorder.py`, `depth_pose_head.py`, `train_place_head.py`,
`validate_*_head_under_isaac.py`.

### What DOES run here (the offline surface)
The pure `numpy`/`scipy` localizer / planner / costmap / executor logic runs
offline. Dependencies are installed to the user site by the startup update script
(`numpy`, `scipy`, `Pillow`, `opencv-python-headless`, CPU-only `torch`); just call
`python3` directly — no virtualenv or activation is needed.

Smoke test / hello-world for the core non-privileged navigation stack (Hybrid A*
planner in `nav_planner.py`, swept-footprint costmap in `costmap.py`, pure-pursuit
controller). It builds the warehouse costmap from the committed `mesh_occupancy.npz`,
plans two real handoff routes, and runs a closed-loop replay. Exits non-zero on any
failure:

```bash
python3 validate_atomic_navigation.py --mesh mesh_occupancy.npz --out atomic_navigation_gate.json
```

### Scripts that need recorded episode data (not in the repo)
These are offline (no Isaac) but read a recorded episode directory under `runs/`
(gitignored, absent here): `scan_map_alignment.json`, `lidar_scans.npz`,
`frames.jsonl`. Without an episode directory they cannot run:
`evaluate_amcl.py`, `evaluate_scan_matcher.py`, `probe_localizability.py`,
`validate_scan_map_alignment.py`, `calibrate_wheel_odometry.py`.
Batch/analysis scripts (`summarize_batch.py`, `summarize_anomaly_set.py`,
`collect_results.py`, `make_severity_sheet.py`, `make_damage_sheet.py`) likewise
expect `runs/` output that is not committed. The trimmed evidence in `results/`
is not laid out the way `summarize_batch.py` globs (`runs/<tag>_seed*/meta.json`).

### Lint / build
There is no configured linter or build system. The compile check for the whole
tree is `python3 -m py_compile *.py`. Isaac-dependent scripts still byte-compile
(imports are deferred), so a clean compile does not mean they can execute here.
