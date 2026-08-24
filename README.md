# forksentinel-nonprivileged

A forklift completes a full pallet-move task in Isaac Sim — navigate, pick,
transport, place — **driving only on its own sensors**. No skill reads the
simulator's pose to decide what to do.

The robot is given three things: where it starts, where the pallet goes, and a
map of the warehouse. Everything after that comes from a 2D lidar and one
depth camera.

```
18 atomic skills, chosen at runtime   ·   0 kinematic assists
A4→B4 batch (dt1)  25/25   ·   held-out A7→B7  18/18
```

Follow-camera clips (same stack, no privileged pose after spawn):

- [A4 → B4](videos/dt1_A4_to_B4_follow.mp4) — selector trained on this pair
- [A7 → B7](videos/unseen_A7_to_B7_follow.mp4) — pair the selector never saw

---

## Status — read this first

| component | state |
|---|---|
| Pickup dock head (wide-handoff, row 3) | **validated** on A4/A7/A10 |
| Placement dock head | **validated** on B4/B7/B10 |
| Scan-matching localiser | **validated**; `settle()` before every `nav_to_pose` |
| Skill selector (Decision-Transformer classifier) | **validated** 25/25 on A4→B4; 1/1 on A7→B7 |
| Rear-safe dock retreat | **validated**; retreat clamps to free space behind the truck |
| Atomic skill executor, planner, controllers | validated |
| Pallet damage catalogue (NWPCA §7.1 × 4 severities) | validated, 48 cases render |
| `run_atomic_fulltask.py` | current runner (empty bays 4/7/10 on row 3) |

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

**Current stack** (`--nonprivileged-nav --depth-dock --place-dock --no-truth-gates --no-align --skill-policy`, wide pickup head, DT selector):

| run | pair | result |
|---|---|---|
| `dt1` batch, 25 seeds | A4 → B4 | **25/25**, 18/18 skills, 0 veto, 0 assist |
| `unseen_A7B7_s2026` | A7 → B7 (held-out pair) | **18/18**; pickup 18 mm one-shot; place −9.5 mm |

The selector is trained only on successful A4→B4 traces. Skills are instantiated from the two slot coordinates, so the same 18-role vocabulary transfers when the pair changes. Ground empty bays are 4/7/10; other indices still hold warehouse pallets.

Historical 25-seed batch under the older fixed sequence (tag `batch1`), zero-privilege, truth gates demoted to recorders.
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

### 18 atomic skills, chosen at runtime

The 18 skills are a *vocabulary*, parameterised from the map and the two
slots. `--skill-policy` picks the next one from the SLAM pose, the load
sensor, and the previous skill — nothing indexes a scripted 18-step list.
A Decision-Transformer classifier (`skill_selector_dt.pt`) ranks the
vocabulary; a veto layer rejects cargo-precondition and unreachable-goal
proposals. `--no-align` skips only the insert-phase align law; the 90° aisle
turn stays on `align_to_pose` so the rear never yaws into the opposite rack.

Each skill declares its own budget and postconditions; the executor halts on
any breach. `run_task` is AST-gated: it may call the executor and nothing
else.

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
opposite rack. So the truck **backs off and re-approaches**, measuring the
retreat with the head's own output, **clamped to the free space behind the
rear**. A fixed 0.85 m backoff hit the opposite pallet; refusing to retreat
at all doubled delivery error. If even 0.35 m does not fit and the reading
is outside the demonstrated ceiling, the truck waits out the clock rather
than driving the tines in.

---

## Running it

Requires Isaac Sim 5.1 and the bound collector, which is SHA256-pinned and
**never edited** — this repo transforms it in memory at load time and executes
it in a private namespace.

```powershell
$env:FORKSENTINEL_DEPTH_POSE_HEAD = (Resolve-Path "pose_head_r3_wide_isaac.pt").Path
$env:FORKSENTINEL_SKILL_SELECTOR = (Resolve-Path "skill_selector_dt.pt").Path
C:\isaacsim\python.bat run_atomic_fulltask.py `
    --row 3 --src-slot 4 --dst-slot 4 --seed 8104 `
    --out runs/my_run --no-assist --no-video `
    --physical-cargo --nonprivileged-nav --depth-dock --place-dock `
    --no-truth-gates --no-align --skill-policy
```

`--src-slot` / `--dst-slot` may be any empty bay `4`, `7`, or `10` on row 3
(A7→B7 is the held-out clip above). Encode a follow video afterwards with
`python encode_episode_video.py runs/my_run follow`.

| flag | effect |
|---|---|
| `--no-assist` | forbid every kinematic assist; controllers must actually drive |
| `--physical-cargo` | carry the pallet by friction and fork geometry, not by attachment |
| `--nonprivileged-nav` | navigation skills read the scan-matched estimate |
| `--depth-dock` / `--place-dock` | each dock reads its own depth head |
| `--no-truth-gates` | demote truth-derived gates to recorders |
| `--no-align` | skip insert-phase align; keep the aisle pre-turn arc |
| `--skill-policy` | pick the next skill from observations (DT if `FORKSENTINEL_SKILL_SELECTOR` is set) |
| `--pallet-damage KEY` | inject one NWPCA §7.1 damage, e.g. `7.1.5_notch_full_width_split@L4` |

Batch: `powershell -File run_batch_nonprivileged.ps1 -Count 25 -Tag dt1 -ExtraArgs "--no-align --skill-policy"`,
then `python summarize_batch.py --tag dt1`.

Paths default to this machine's layout and are overridable:
`FORKSENTINEL_COLLECTOR_DIR`, `FORKSENTINEL_MESH_OCCUPANCY`,
`FORKSENTINEL_DEPTH_POSE_HEAD`, `FORKSENTINEL_PLACE_POSE_HEAD`,
`FORKSENTINEL_SKILL_SELECTOR`.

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

**The localiser can freeze a heading error after a fast turn.** Along the aisle
the scan is nearly unobservable (0.10 m of offset costs under 1% of match
score). After `010:turn_to_heading` the motion gate used to freeze that error
and `011` would plan from a biased pose into a rack island (~12% of seeds).
`settle()` now forces bounded wide-window refinements on fresh scans before
every `nav_to_pose`. The `dt1` batch did not repeat that failure mode. The
along-aisle unobservability is still there.

**The pickup head is scoped to rack row 3.** An earlier head trained on rows 0
and 2 scored 2.17 mm on its own split but carried a −33 mm bias on row 3, and
that bias put the *sign* of the correction wrong at a 54 mm entry — the tines
missed, the view left the training distribution, and the truck drove 1.665 m
instead of 0.855 m, through the pallet and into the rack. Two earlier runs had
survived it only because their entry error happened to be small. Out-of-
distribution deployment here is a failure mode, not a precision caveat.

**Dock retreat is limited by the opposite rack, not by the controller's
favourite 0.85 m.** The clamp is the current answer. Insertions handed off
wider than the demonstrated ceiling with no rear room still time out rather
than force the tines in.

**Success is measured, not sensed.** Delivery verification reads prim poses. A
real truck needs its own way to know the pallet landed flat.

---

## Layout

```
run_atomic_fulltask.py     load-time transform of the pinned collector + CLI
atomic_collector_adapter.py  the 18 skills, bound to collector primitives
atomic_skills.py           fail-closed executor, specs, telemetry
skill_policy.py            runtime propose → veto → execute loop
skill_selector.py          Decision-Transformer skill classifier
train_skill_selector.py    behaviour-clone the selector from successful traces
nav_planner.py             Hybrid A* + pure pursuit (rear-steer plant)
costmap.py                 swept-footprint collision queries
nonprivileged_pose.py      scan-matched pose + settle-before-nav
amcl_localizer.py          likelihood-field matcher
lidar_recorder.py          in-process 2D lidar capture
depth_pose_head.py         inference wrapper for both heads
depth_docking.py           pickup dock controller (clamped retreat)
place_docking.py           placement dock controller
place_segment.py           placement episode collector (injected)
train_place_head.py        trainer for either head
pallet_damage.py           NWPCA §7.1 injector, 4 severities
videos/                    follow-camera clips of the current stack
results/                   per-run meta.json for every number quoted above
refs/                      standard thresholds and citation
```

Trained weights: `pose_head_r3_wide_isaac.pt` (pickup, wide hand-off),
`place_head_isaac.pt` (placement), `skill_selector_dt.pt` (skill order).
Re-serialised for Isaac's numpy 1.x — the training environment pickles under
numpy 2.3, which Isaac cannot read. Weights verified identical by hashing
tensor values on both sides.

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
