# Insert eval: OpenVLA-OFT vs π0.5

Date: 2026-08-24. Isaac on the laptop, policies on AutoDL through an SSH tunnel
(`OFT :8000`, `π0.5 :8001`). Skill is **align_insert_lift**, not the old pre-dock
`--skill dock`. Seed base `20260822` (paired ICs). Timeout 60 s, chunk 8.

Official success needs all of: `terminal=lifted`, physical lift gate, and
**zero hard rear-occupancy frames**. Most failures below are rear-hard frames
on trials that still inserted and lifted the pallet.

## Official success

| policy | slot | n | success | rate |
|---|---|---:|---:|---:|
| OFT 40k | R3 slot 4 (seen empty bay) | 30 | 1 | 3.3% |
| OFT 40k | R3 slot 7 (held-out bay) | 20 | 0 | 0% |
| π0.5 LoRA 20k | R3 slot 4 | 30 | 0 | 0% |
| π0.5 LoRA 20k | R3 slot 7 | 20 | 0 | 0% |

Smoke (1 trial, same IC as A4 index 0): OFT `standstill`, pipeline OK,
policy latency mean 0.21 s.

## What actually happened on the forks

| policy | slot | lifted (`terminal=lifted`) | physical gate passed | hard-rear = 0 |
|---|---|---:|---:|---:|
| OFT | A4 | 24 / 30 | 24 | 1 |
| OFT | A7 | 18 / 20 | 18 | 0 |
| π0.5 | A4 | 30 / 30 | 30 | 0 |
| π0.5 | A7 | 19 / 20 | 19 | 0 |

π0.5 almost always completes insert+lift (~18 cm pallet rise on the A4 set).
OFT does the same on most trials. The official metric then fails because the
rear occupancy box records 7–10 hard frames on a typical success-looking run
(one OFT A4 timeout hit 904). Only OFT A4 trial 022 cleared hard-rear = 0.

OFT A4 other terminals: standstill 4, timeout 2. π0.5 A4: no standstill/timeout.

## Latency

| policy | calls | mean | p95 |
|---|---:|---:|---:|
| OFT A4 | 1110 | 0.32 s | 0.69 s |
| OFT A7 | 625 | 0.30 s | 0.61 s |
| π0.5 A4 | 1004 | 0.23 s | 0.47 s |
| π0.5 A7 | 693 | 0.23 s | 0.47 s |

## Raw files

- `vla_eval_*_results.jsonl` — one row per trial
- `vla_eval_*_summary.json` — rates + latency
- `aggregate.json` — the table above
- `oft_insert_smoke.json` — first connected trial

Training hyperparameters and launch scripts: `vla_bench/training/TRAINING_NOTES.md`.
Weights stay on AutoDL (OFT ~15 GB, π0.5 orbax `run1/19999`).
