# forksentinel-nonprivileged

A forklift completes a full pallet-move task in Isaac Sim — navigate, pick,
transport, place — **driving only on its own sensors**. No skill reads the
simulator's pose to decide what to do.

The robot is given three things: where it starts, where the pallet goes, and a
map of the warehouse. Everything after that comes from a 2D lidar and one
depth camera.

```
18 atomic skills   ·   0 kinematic assists   ·   24/25 runs completed
delivery error     ·   mean 48.5 mm, p50 43.5, p95 84.7 over 24 runs
```

---

## Status — read this first

| component | state |
|---|---|
| Pickup dock head (depth → tine pose vs pallet) | **validated**, 1.54 mm e_lat RMSE |
| Placement dock head (depth → tine pose vs bay) | **validated**, 3.40 mm e_lat RMSE |
| Scan-matching localiser | works, **diverges in ~15–20% of runs** (see Limitations) |
| Atomic skill executor, planner, controllers | validated over 25+ runs |
| Pallet damage catalogue (NWPCA §7.1 × 4 severities) | validated, 48 cases render |
| `run_atomic_fulltask.py` | **partially reconstructed — see below** |

### The runner was reconstructed and is not yet re-validated

On 2026-08-16 an editing mistake truncated `run_atomic_fulltask.py`, losing
three load-time transforms. Six of the nine lost functions were restored
verbatim; **`physical_cargo_transform` and `lidar_recording_transform` were
re-derived**, not recovered, from the collector's anchors, the log lines the
earlier runs emitted, and the effects recorded in the work log.

Two defects in that reconstruction have been found and fixed by running it
(a missing cardbox collider gate, and the outer `vla_v2` gate on the lift
collision block). Two known gaps remain, neither of which blocks a run:

- the lift joint's lower-limit relaxation (−0.150 → −0.175) does not fire; the
  joint prim path in the reconstruction is a guess and fails its validity check.
  Expect the placed pallet to hang ~9.5 mm rather than seat flat until fixed;
- `LidarRecorder.prime()` reads 0 beams instead of 3200. The recorded scans
  themselves match the baseline frame for frame, so this is a few frames of
  warm-up, not a dead sensor — but that first read is documented as part of the
  contract, so it should be restored rather than tolerated.

**The results in this README were produced by the pre-truncation runner**, whose
SHA256 is recorded in every file under `results/` as
`atomic_provenance.runner_sha256`. The current file will not match it. A
re-validation run reproducing the baseline is the next commit.

---

## What "non-privileged" means here, precisely

Claims about autonomy are easy to overstate, so this is the exact accounting.

**Never reads simulator truth** — every control decision: steering, speed, when
to stop, when to lower the forks, when to back off and re-approach.

**Reads truth, and why**

| use | frequency | note |
|---|---|---|
| initial pose seed | once, at spawn | the robot is *given* its start pose; this is the problem statement, not global relocalisation |
| per-skill postcondition | 18× per run | scoring only — a drifted filter is self-consistent, so it must not grade its own work |
| footprint collision gate | 60 Hz during navigation | **simulation scaffolding**; a real truck has no such oracle and would need to sense this itself |
| cargo / delivery verification | at the gates | physical facts (did the pallet actually land flat?), the measurement of success |

`--no-truth-gates` demotes the postconditions and the footprint gate to
recorders: they still compute their verdict and write it to the trace, but no
longer halt the run. Over the 25-run batch this changed nothing — **0 footprint
violations, and only the run that failed on its own would have been rejected**.
The gates were not load-bearing.

---

## Results

25 seeds, zero-privilege configuration, all truth gates demoted to recorders.
Success is a physical fact: the pallet ends up in the destination slot, flat,
with the truck clear of it.

| metric | n | mean | sd | p50 | p95 | max |
|---|---|---|---|---|---|---|
| delivery error (mm) | 24 | 48.5 | 18.2 | 43.5 | 84.7 | 108.7 |
| pickup dock final cross-track (mm) | 24 | 10.5 | 3.5 | 9.6 | 17.1 | 19.1 |
| placement dock final cross-track (mm) | 24 | 4.3 | 3.5 | 3.1 | 12.0 | 12.5 |
| localiser final error (m) | 25 | 0.5 | 1.0 | 0.2 | 1.8 | 5.0 |
| localiser final heading (deg) | 25 | 21.4 | 35.8 | 6.8 | 106.7 | 133.7 |

**24/25 completed.** The one failure is the known mode: the pickup dock entered
with 167 mm of cross-track, far outside the head's training support, and timed
out rather than inserting.

Cost of removing privilege, same task and seed family:

| configuration | delivery error |
|---|---|
| privileged pose throughout | 28.8 mm |
| SLAM navigation, privileged docks | 40.4 mm |
| SLAM navigation + depth pickup dock | 48.7 mm |
| **fully non-privileged** | **37.3 / 37.8 mm** (2 seeds), 48.5 mm mean over 25 |

Reproduce any row with `python summarize_batch.py --tag batch1`.

---

## How it works

### 18 atomic skills, fail-closed

The task is a fixed sequence of bounded skills. Each declares its own budget
and postconditions; the executor halts on any breach rather than continuing
into an undefined state. `run_task` is AST-gated: it may call the executor and
nothing else, so no low-level controller can be reached behind the abstraction.

| skill | pose source |
|---|---|
| 001 nav_to_pose, 002 align_to_pose | scan matching |
| 003 set_fork_height | joint feedback |
| **004 dock_linear (pickup)** | **pickup depth head** |
| 005 acquire_cargo | contact physics |
| 006–012 reverse, turn, nav, align | scan matching |
| **013 dock_linear (placement)** | **placement depth head** |
| 014 release_cargo, 015–017 | joint feedback |
| 018 verify_delivery | physical measurement |

### Two depth heads, not one

The obvious economy — reuse the pickup head at the destination — does not work,
and the reason is worth stating because it is not a precision issue.

The pickup head answers *"where are my tines relative to the pallet in front of
me?"*. At the destination, the pallet in front of the camera is **the one
already on the forks**. Measured over a real placement approach: the truck
travelled 0.90 m while the head's longitudinal output moved 117 mm and was not
monotonic — against 983 mm on the pickup dock. It reports "fully inserted,
0.22 m" for the whole approach, which is *literally true about the wrong
pallet*. Wired in, it stops the truck immediately and drops the load in the
aisle.

The placement head is trained against the destination bay instead. The bay
turns out to be observable from the rack structure around the carried load:
3.40 mm cross-track RMSE with most of the frame blocked.

### Re-approach instead of a longer runway

The insertion phase's training support tops out at **23.5 mm** of cross-track —
the expert always nulls the error before it lowers the forks, so the data
contains no example of inserting with one, and the head cannot correct what it
has never seen. Deployment gives the align phase only 0.15 m of runway against
0.77 m in training, while the pose it inherits comes from scan matching, worth
0.10–0.23 m.

Standing further back was tried and the aisle has no room for it — facing the
rack, the truck plus forks spans most of the width, and the swept turn hits the
opposite rack. So the truck **backs off 0.55 m and re-approaches**, up to three
times, measuring the retreat with the head's own output. Errors converge across
attempts (26 → 15 → 13 mm in a typical run).

---

## Running it

Requires Isaac Sim 5.1 and the bound collector, which is SHA256-pinned and
**never edited** — this repo transforms it in memory at load time and executes
it in a private namespace.

```bash
C:\isaacsim\python.bat run_atomic_fulltask.py \
    --row 3 --src-slot 4 --dst-slot 4 --seed 8104 \
    --out runs/my_run --no-assist --no-video \
    --physical-cargo --nonprivileged-nav --depth-dock --place-dock \
    --no-truth-gates
```

| flag | effect |
|---|---|
| `--no-assist` | forbid every kinematic assist; controllers must actually drive |
| `--physical-cargo` | carry the pallet by friction and fork geometry, not by attachment |
| `--nonprivileged-nav` | navigation skills read the scan-matched estimate |
| `--depth-dock` / `--place-dock` | each dock reads its own depth head |
| `--no-truth-gates` | demote truth-derived gates to recorders |
| `--pallet-damage KEY` | inject one NWPCA §7.1 damage, e.g. `7.1.5_notch_full_width_split@L4` |

Batch: `powershell -File run_batch_nonprivileged.ps1 -Count 25 -Tag batch1`,
then `python summarize_batch.py --tag batch1`.

Paths default to this machine's layout and are overridable:
`FORKSENTINEL_COLLECTOR_DIR`, `FORKSENTINEL_MESH_OCCUPANCY`,
`FORKSENTINEL_DEPTH_POSE_HEAD`, `FORKSENTINEL_PLACE_POSE_HEAD`.

---

## Pallet damage catalogue

All eleven repair-triggering conditions of **NWPCA §7.1**, each at four
severities, injected at runtime on the real asset — visual mesh *and* the
primitive colliders the tines hit, because a hole the camera sees but the forks
pass through teaches the wrong lesson.

Severity is the standard's own ladder (Table 3 grades splits at 1/4, 1/3, 1/2,
3/4 of the part), so L2 is exactly the line at which a warehouse must pull the
pallet from service:

| level | meaning |
|---|---|
| L1 minor | below the §7.1 repair line — still serviceable |
| L2 threshold | at the line — repair or scrap |
| L3 severe | Table 3 Utility, 3/4 of the part |
| L4 critical | component all but separated |

```bash
C:\isaacsim\python.bat render_pallet_damage.py --level 4
python make_severity_sheet.py
```

Only 2 of 12 clauses sit inside the volume the tines sweep. The other 10 change
the pallet's *load-bearing* behaviour without blocking insertion — so most
pallet damage will not show up at the dock, but at the carry gates. Thresholds
and citation: [`refs/NWPCA_thresholds.md`](refs/NWPCA_thresholds.md). The
standard itself is copyrighted and is not redistributed here.

---

## Limitations

**The localiser diverges.** Final heading error has p50 6.8° but p95 106.7° —
bimodal, not noisy. Roughly one run in five ends badly wrong. The root cause is
in `M2`: along the aisle the scan is nearly unobservable (0.10 m of offset costs
under 1% of match score, and 2.0 m partly re-aligns on the rack bay pitch), so
the filter can slide along it freely. The task usually survives because the
divergence lands after the last navigation skill. **That is luck, not a clean
bill of health**, and it is the top open item.

**The pickup head is scoped to rack row 3.** An earlier head trained on rows 0
and 2 scored 2.17 mm on its own split but carried a −33 mm bias on row 3, and
that bias put the *sign* of the correction wrong at a 54 mm entry — the tines
missed, the view left the training distribution, and the truck drove 1.665 m
instead of 0.855 m, through the pallet and into the rack. Two earlier runs had
survived it only because their entry error happened to be small. Out-of-
distribution deployment here is a failure mode, not a precision caveat.

**The retry budget is saturated.** Mean 2.5 of 3 retries, and the final
cross-track never reaches the 8 mm hand-over target (mean 10.5 mm) — every run
hands over on exhaustion rather than convergence. More retries or a longer
back-off should tighten delivery further; untested.

**Success is measured, not sensed.** Delivery verification reads prim poses. A
real truck needs its own way to know the pallet landed flat.

---

## Layout

```
run_atomic_fulltask.py     load-time transform of the pinned collector + CLI
atomic_collector_adapter.py  the 18 skills, bound to collector primitives
atomic_skills.py           fail-closed executor, specs, telemetry
nav_planner.py             Hybrid A* + pure pursuit (rear-steer plant)
costmap.py                 swept-footprint collision queries
nonprivileged_pose.py      scan-matched pose, scoped to navigation skills
amcl_localizer.py          likelihood-field matcher
lidar_recorder.py          in-process 2D lidar capture
depth_pose_head.py         inference wrapper for both heads
depth_docking.py           pickup dock controller (+ re-approach)
place_docking.py           placement dock controller
place_segment.py           placement episode collector (injected)
train_place_head.py        trainer for either head
pallet_damage.py           NWPCA §7.1 injector, 4 severities
results/                   per-run meta.json for every number quoted above
refs/                      standard thresholds and citation
```

Trained weights: `pose_head_r3_isaac.pt` (pickup, row 3),
`place_head_isaac.pt` (placement). Re-serialised for Isaac's numpy 1.x —
the training environment pickles under numpy 2.3, which Isaac cannot read.
Weights verified identical by hashing tensor values on both sides.

---

## Notes on method

Three habits did most of the work here and are visible throughout the code:

**Measure, don't assume.** Turn displacements, fork-tip geometry, phase
thresholds, the pallet's own board layout — all read off the running system or
the asset, never inferred. Comments cite the measurement.

**Fail closed and record the verdict.** Every gate that fires names what it saw.
Several of the hardest defects were found because a gate refused something that
looked fine.

**Negative results stay in the file.** Approaches that were tried and measured
worse are kept as comments with their numbers, so nobody re-runs them. The
0.62 m stand-off, the fork-height protocol restoration, and the from-scratch vs
fine-tune comparison are all recorded where the next reader will look.

Full engineering log (Chinese, ~1500 lines, 39 numbered defects with root
causes): `运动学辅助剥离_工作记录.md`.
