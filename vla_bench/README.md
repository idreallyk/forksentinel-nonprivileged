# vla_bench：OpenVLA-OFT vs π0.5 对接(insert)对比实验

用同一批 `dock_linear` 演示段微调两个 VLA，在 Isaac Sim 里按配对初始条件评测
insert 成功率，另带现有 depth-dock 脚本栈作参照。完整操作顺序见
[AUTODL_SETUP.md](AUTODL_SETUP.md)。

## 流水线

```
runs/ (144 条成功回合)
  └─ extract_dock_segments.py       本地：切段/过滤/按seed划分/入口误差统计/打包
       └─ data/forklift_dock_v1(.tar.gz)
            ├─ remote/rlds_builder + apply_oft_patches.py    → RLDS → OFT LoRA 微调
            └─ remote/convert_lerobot.py + apply_openpi_patches.py → LeRobot → π0.5 LoRA 微调
                 └─ remote/serve_openvla_oft.py / serve_pi05.py   （AutoDL 上挂 HTTP 服务）
                      └─ run_dock_eval.py（本地 Isaac Sim，经 SSH 隧道调用服务）
                           └─ analyze_results.py → report.md
```

## 文件

| 文件 | 跑在哪 | 作用 |
|---|---|---|
| `extract_dock_segments.py` | 本地 anaconda | 数据包生成（含 `--pack`） |
| `run_dock_eval.py` | 本地 Isaac python | 评测启动器（改造采集器、注入评测器） |
| `dock_eval_core.py` | （被注入 Isaac 进程） | 配对 IC 传送评测 + 物理评分 |
| `policy_client.py` | （同上） | 统一 HTTP 客户端（256×256 JPEG q90，与训练一致） |
| `analyze_results.py` | 本地 anaconda | 成功率/CI/McNemar/分箱报告 |
| `remote/apply_oft_patches.py` | AutoDL | openvla-oft 四处锚点补丁（3维动作/3维本体/chunk8） |
| `remote/rlds_builder/` | AutoDL (oft env) | `tfds build` 出 RLDS |
| `remote/apply_openpi_patches.py` | AutoDL | openpi 装入 forklift 配置（2 文件 + 2 行补丁） |
| `remote/openpi_files/` | AutoDL | `ForkliftInputs/Outputs` + `pi05_forklift_lora` 配置 |
| `remote/convert_lerobot.py` | AutoDL (openpi env) | LeRobot 数据集（仅 train split） |
| `remote/serve_openvla_oft.py` | AutoDL (oft env) | OFT 动作服务 :8000 |
| `remote/serve_pi05.py` | AutoDL (openpi env) | π0.5 动作服务 :8001 |

## 判据（与训练数据过滤共用一套）

- **取货 insert 成功**：策略控车结束后，脚本化举升 → 物理载货门通过
  （托盘被叉起 z>0.30、纵向位于叉上、倾角≤8°、纸箱未掉）且策略阶段
  **硬性车尾占用帧 = 0**（rear=0.85 盒，0.90 盒的临界帧只记录不判负）。
- **放货成功**：脚本化放下+撤出后 delivery 门通过（XY≤0.35 m、|z|≤0.25、
  yaw≤10°、倾角≤5°、纸箱在托盘上、撤离≥2.5 m）且硬占用帧 = 0。

数据侧关键约定：`obs[i] → action[i+1]`（采集器记录的 action 是产生该帧的指令，
已在提取时移位）；动作为绝对指令 `[v, steer, lift]`；两模型各自用 q01/q99
归一化，统计均来自同一 train split。
