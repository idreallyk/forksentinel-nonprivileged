# OpenVLA-OFT vs π0.5 training notes

Fair comparison on the same **382 successful VLA-v3 `align_insert_lift` episodes**
(train 344 / val 38, 101894 frames). Action is `[v, steer, fork_vertical_velocity]`,
proprio is `[fork_height, steering_angle, measured_forward_velocity]`,
observation `t` → action `t`. Instruction is slot-specific, e.g.

> Align with ground slot {N} of rack row R3, insert the forks, and lift the loaded pallet clear of the floor.

TFDS / LeRobot name stays `forklift_dock` so the existing OFT / openpi patches apply.
Package on AutoDL: `FORKLIFT_DOCK_DATA=/root/autodl-tmp/forklift_insert_v1`.

Not trained on `forklift_dock_v1` / scripted `dock_linear`.

## OpenVLA-OFT

| item | value |
|---|---|
| base | `openvla/openvla-7b` |
| method | LoRA + L1 regression action head, proprio projector, image aug |
| batch | 8 × grad_accum 2 (effective 16) |
| lr | 5e-4, decay after 30k |
| steps | 40 000 (checkpoints every 5k, val every 2.5k) |
| chunk / dims | 8 × action 3 / proprio 3, bounds q01/q99 |
| lora | r32 (run id), dropout 0 |
| GPU | AutoDL A800 80GB |
| finished | 2026-08-23 ~20:12 |
| final ckpt | `...--image_aug--40000_chkpt` |
| late train loss (log tail) | ~0.001–0.027 |

Launch (from `start_oft_insert.sh`):

```text
torchrun --standalone --nnodes 1 --nproc-per-node 1 vla-scripts/finetune.py
  --vla_path openvla/openvla-7b
  --dataset_name forklift_dock
  --use_l1_regression True --use_proprio True --image_aug True
  --batch_size 8 --grad_accumulation_steps 2
  --learning_rate 5e-4 --num_steps_before_decay 30000 --max_steps 40000
  --save_freq 5000 --use_val_set True --val_freq 2500
  --shuffle_buffer_size 80000
```

Action q01/q99 (from `dataset_statistics.json`): v `[0, 0.18]`,
steer `[-0.91, 0.90]`, lift_vel `[-0.10, 0.10]`.

## π0.5 LoRA

| item | value |
|---|---|
| config | `pi05_forklift_lora` |
| base | `pi05_base` (`gs://openpi-assets/checkpoints/pi05_base/params`) |
| model | PaliGemma 2B LoRA + action expert gemma 300M LoRA, `pi05=True` |
| action horizon | 8 (matched to OFT chunk) |
| batch | 32 |
| lr | cosine, warmup 1k, peak 2.5e-5, decay 20k → 2.5e-6 |
| steps | 20 000 (save / keep every 2.5k) |
| GPU | same A800, after OFT finished |
| wall | 17h 21m (`6.0 s/it`) |
| finished | 2026-08-24 13:48 |
| final ckpt | `/root/autodl-tmp/pi05_runs/pi05_forklift_lora/run1/19999` |
| intermediates | 2500, 5000, 7500, 10000, 12500, 15000, 17500 |
| late train loss | ~0.0018–0.0023 |

Launch (from `pi05_chain.sh`): wait for OFT 40k → LeRobot convert of train split →
`compute_norm_stats.py --config-name pi05_forklift_lora` →

```text
uv run scripts/train.py pi05_forklift_lora
  --exp-name run1 --overwrite --no-wandb-enabled
  --checkpoint-base-dir /root/autodl-tmp/pi05_runs
  --assets-base-dir /root/autodl-tmp/src/openpi/assets
```

## Eval contract

Closed-loop `--skill insert` (not the old pre-dock `--skill dock`).
Isaac stays on the laptop; policies serve on AutoDL (`OFT :8000`, `π0.5 :8001`).
Success = policy lowers forks, then lift_vel, pallet/box rise, no hard rear occupancy.
No scripted full carry lift.
