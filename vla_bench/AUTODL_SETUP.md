# AutoDL 训练与评测手册：OpenVLA-OFT vs π0.5 对接(insert)对比

单卡 80G（A800/A100-80G SXM 均可，H800 更快），系统盘无所谓，**数据盘 ≥ 200 GB**。
镜像随便选一个 CUDA 12.x 的（两套环境都自己建，互不依赖镜像自带的东西）。

## 0. 公平性契约（两边完全一致的部分）

| 项 | 值 |
|---|---|
| 数据 | 同一个 `forklift_dock_v1` 包，同一个按 seed 的 train/val 划分，train 上训练 |
| 输入 | 单路 ego RGB（848×480 → 256×256 squash → 各自官方 pipeline 到 224）+ 3 维本体 `[lift, swivel, wheel_vel]` |
| 动作 | 3 维绝对指令 `[v, steer_rad, lift_m]`，两边都是 q01/q99 分位归一化（各自 pipeline 从同一 train split 计算） |
| chunk | 8（OFT `NUM_ACTIONS_CHUNK=8`；π0.5 `action_horizon=8`），评测整块开环执行 |
| 训练预算 | **≈ 640k 样本**：OFT 40k 步 × 有效 batch 16；π0.5 20k 步 × batch 32 |
| 微调方式 | 都是 LoRA（OFT 官方即 LoRA；π0.5 用 gemma_2b_lora + gemma_300m_lora，EMA 关） |
| 选点 | 都取预算耗尽时的**最终 checkpoint**（中间点也存了，作备用分析） |
| 各按官方配方 | OFT：L1 回归动作头 + 图像增广 + lr 5e-4；π0.5：flow matching + lr 2.5e-5 |

## 1. 上传数据

本地打包产物（repo 里 `vla_bench/data/forklift_dock_v1.tar.gz`）+ `vla_bench/` 目录本身：

```bash
# 本地 PowerShell（端口/地址在 AutoDL 控制台"SSH登录指令"里）
scp -P <PORT> vla_bench\data\forklift_dock_v1.tar.gz root@<region>.autodl.com:/root/autodl-tmp/
scp -P <PORT> -r vla_bench root@<region>.autodl.com:/root/
```

实例上：

```bash
source /etc/network_turbo            # AutoDL 学术加速（github/hf）
export HF_ENDPOINT=https://hf-mirror.com
cd /root/autodl-tmp && tar xzf forklift_dock_v1.tar.gz
```

建议全程开 `tmux`，断线不丢训练。

## 2. OpenVLA-OFT：环境 → 数据 → 训练

```bash
conda create -n oft python=3.10 -y && conda activate oft
git clone https://github.com/moojink/openvla-oft.git ~/openvla-oft && cd ~/openvla-oft
pip install torch==2.2.0 torchvision==0.17.0
pip install -e .
pip install packaging ninja
pip install "flash-attn==2.5.5" --no-build-isolation   # 编译约10-20分钟

# 注册 forklift_dock 数据集（4 个锚点补丁，幂等，失败会打印手改说明）
python /root/vla_bench/remote/apply_oft_patches.py --oft-root ~/openvla-oft

# 构建 RLDS（train + val 两个 split）
export FORKLIFT_DOCK_DATA=/root/autodl-tmp/forklift_dock_v1
cd /root/vla_bench/remote/rlds_builder/forklift_dock
tfds build --data_dir /root/autodl-tmp/tensorflow_datasets
```

训练（约 45-55 GB 显存，40k 步在 A800 上约 12-17 h）：

```bash
cd ~/openvla-oft && export WANDB_MODE=offline
torchrun --standalone --nnodes 1 --nproc-per-node 1 vla-scripts/finetune.py \
  --vla_path openvla/openvla-7b \
  --data_root_dir /root/autodl-tmp/tensorflow_datasets \
  --dataset_name forklift_dock \
  --run_root_dir /root/autodl-tmp/oft_runs \
  --use_l1_regression True \
  --num_images_in_input 1 \
  --use_proprio True \
  --batch_size 8 \
  --grad_accumulation_steps 2 \
  --learning_rate 5e-4 \
  --num_steps_before_decay 30000 \
  --max_steps 40000 \
  --save_freq 5000 \
  --use_val_set True --val_freq 2500 \
  --image_aug True \
  --shuffle_buffer_size 60000
```

说明：
- 命令行里有 "forklift"（dataset_name），补丁后的 `constants.py` 会自动选 `ACTION_DIM=3 / PROPRIO_DIM=3 / CHUNK=8`，启动时会打印确认。
- 显存不够就 `--batch_size 4 --grad_accumulation_steps 4`（有效 batch 不变）。
- 第一次会从 HF 拉 `openvla/openvla-7b`（约 15 GB，走 hf-mirror）。
- val L1 只用来监控，不做选点。

## 3. π0.5 (openpi)：环境 → 数据 → 训练

```bash
git clone https://github.com/Physical-Intelligence/openpi.git ~/openpi && cd ~/openpi
pip install uv
GIT_LFS_SKIP_SMUDGE=1 uv sync

# 装入 forklift 任务（拷 2 个文件 + config.py 两行锚点补丁）
python /root/vla_bench/remote/apply_openpi_patches.py --openpi-root ~/openpi

# LeRobot 数据（只转 train split）
export HF_LEROBOT_HOME=/root/autodl-tmp/lerobot
uv run python /root/vla_bench/remote/convert_lerobot.py --package /root/autodl-tmp/forklift_dock_v1

# 归一化统计（q01/q99，来自同一 train split）
uv run scripts/compute_norm_stats.py --config-name pi05_forklift_lora
```

训练（LoRA 约 23-30 GB 显存，20k 步约 8-12 h）：

```bash
cd ~/openpi
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_forklift_lora \
  --exp-name run1 --overwrite --no-wandb-enabled
```

说明：
- 基座权重 `gs://openpi-assets/checkpoints/pi05_base/params`（约 13 GB）从 Google Cloud Storage 下载；学术加速通常可达 `storage.googleapis.com`，若不行就本地下载后 scp 到 `~/.cache/openpi/` 对应路径，或给终端挂代理。
- OOM 的话确认 `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9` 已设置。
- 想加一组全参对照（次要实验，>70 GB 显存）：`uv run scripts/train.py pi05_forklift_full --exp-name run1`。

两套训练**顺序跑**（同一张卡）。先 OFT 后 π0.5 或反过来都行。

## 4. 起策略服务 + SSH 隧道

两个服务推理显存合计约 25 GB，可同时挂在同一张卡上：

```bash
# 终端 A（oft 环境，在 openvla-oft 仓库根目录里跑，保证 import 路径）
conda activate oft && cd ~/openvla-oft
python /root/vla_bench/remote/serve_openvla_oft.py \
  --checkpoint /root/autodl-tmp/oft_runs/<run_id>--40000_chkpt --port 8000

# 终端 B（openpi）
cd ~/openpi
XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 uv run python /root/vla_bench/remote/serve_pi05.py \
  --config pi05_forklift_lora \
  --checkpoint checkpoints/pi05_forklift_lora/run1/19999 --port 8001
```

两个服务都会先做一次 warmup 推理（π0.5 JIT 编译要几分钟），打印 listening 后才可用。

本地 Windows 开隧道（保持窗口不关）：

```powershell
ssh -CNg -L 8000:127.0.0.1:8000 -L 8001:127.0.0.1:8001 root@<region>.autodl.com -p <PORT>
```

## 5. 本地评测（Isaac Sim 这台机器）

三个策略 × 两组货位，初始条件由固定种子生成、三者完全配对：

```powershell
# 见过的货位 A4->B4，取货+放货各 30 组
C:\isaacsim\python.bat vla_bench\run_dock_eval.py --policy oft   --server http://127.0.0.1:8000 --n-trials 30 --row 3 --src-slot 4 --dst-slot 4 --seed 0 --out runs\vla_eval_oft_A4B4   --no-video --no-assist
C:\isaacsim\python.bat vla_bench\run_dock_eval.py --policy pi05  --server http://127.0.0.1:8001 --n-trials 30 --row 3 --src-slot 4 --dst-slot 4 --seed 0 --out runs\vla_eval_pi05_A4B4  --no-video --no-assist
C:\isaacsim\python.bat vla_bench\run_dock_eval.py --policy depth --n-trials 30 --row 3 --src-slot 4 --dst-slot 4 --seed 0 --out runs\vla_eval_depth_A4B4 --no-video --no-assist

# 未见过的货位 A7->B7，各 20 组
C:\isaacsim\python.bat vla_bench\run_dock_eval.py --policy oft   --server http://127.0.0.1:8000 --n-trials 20 --row 3 --src-slot 7 --dst-slot 7 --seed 0 --out runs\vla_eval_oft_A7B7   --no-video --no-assist
C:\isaacsim\python.bat vla_bench\run_dock_eval.py --policy pi05  --server http://127.0.0.1:8001 --n-trials 20 --row 3 --src-slot 7 --dst-slot 7 --seed 0 --out runs\vla_eval_pi05_A7B7  --no-video --no-assist
C:\isaacsim\python.bat vla_bench\run_dock_eval.py --policy depth --n-trials 20 --row 3 --src-slot 7 --dst-slot 7 --seed 0 --out runs\vla_eval_depth_A7B7 --no-video --no-assist
```

每次运行 = 一个 Isaac 进程连续跑 `n-trials × 2`（pickup + place）个 trial，单 trial 约 2-4 分钟；
每个 phase 前 2 个 trial 会录帧（`--record-trials 2`），可复查视频帧。
判据（与训练数据过滤一致）：取货 = 举升后物理载货门通过 + 硬性车尾占用帧 0；
放货 = 脚本化放下+撤出后 delivery 门通过 + 硬占用帧 0。

汇总报告（成功率 + Wilson 95% CI + 配对 McNemar + 误差分箱）：

```powershell
python vla_bench\analyze_results.py runs\vla_eval_oft_A4B4 runs\vla_eval_pi05_A4B4 runs\vla_eval_depth_A4B4 runs\vla_eval_oft_A7B7 runs\vla_eval_pi05_A7B7 runs\vla_eval_depth_A7B7 --out vla_bench\report.md
```

## 6. 预算与时间线（单卡 A800-80G，约 ¥6-8/h）

| 阶段 | 时长 | 备注 |
|---|---|---|
| 环境 + 数据准备 | 2-3 h | flash-attn 编译最慢 |
| OFT 训练 40k 步 | 12-17 h | ~45-55 GB |
| π0.5 LoRA 20k 步 | 8-12 h | ~23-30 GB |
| 评测挂服务 | 6-10 h（本地跑，卡只做推理） | 可关训练进程 |
| 合计 | ≈ 1.5-2 天租期 | ≈ ¥250-400 |

## 7. 常见坑

- **训练中途断线**：一切都在 `tmux` 里跑；OFT 用 `--resume True --resume_step N` 续训，openpi 用 `--resume`。
- **OFT 步数含义**：以 wandb/进度条的 gradient step 为准对齐 40k；若发现按 micro-batch 计数（进度条一步=一个 micro-batch），把 `--max_steps` 翻倍为 80000。
- **tfds build 找不到数据**：确认 `FORKLIFT_DOCK_DATA` 指向解压后的目录（里面直接是 manifest.json）。
- **serve_openvla_oft 报 AttributeError: cfg 缺字段**：在 `SimpleNamespace` 里补上该字段即可（不同 commit 的 `get_vla` 读的字段略有差异）。
- **π0.5 推理慢**：首次调用是 JIT 编译，warmup 后单 chunk 推理 ~0.1-0.3 s。
- **评测时 policy server 超时**：先 `curl -X POST http://127.0.0.1:8000/reset -d '{"instruction":"x"}'` 验证隧道通了再启动 Isaac。
