# ForkSentinel 异常轨迹数据集 v1

> 为 Stage 4 Expert Verifier 生成的训练/评测数据
> 生成日期:2026-08-10
> 位置:`C:\Users\70650\Desktop\Forklift_DATACOLLECTION\episodes_anomaly_v1\`

---

## 1. 这是什么

**100 条完整专家轨迹,每条注入一个环境异常。** 不是异常的静态图片,而是
"叉车正常执行取货任务、途中遭遇异常"的完整 episode。

异常是**我们自己放进场景的**,所以类型、参数、世界坐标、出现时刻**全部是
ground truth,无人工标注**。这是仿真数据相对真实数据最大的优势。

---

## 2. 六种类别

| 类别 | 注入方式 | 参数范围 |
|---|---|---|
| `none` | 对照组,不注入 | — |
| `pallet_skewed` | 扰动托盘静置朝向 | yaw 18–38°,tilt 5–12° |
| `cargo_shifted` | 纸箱沿托盘长轴滑向边缘 | 偏移 0.18–0.42 m,yaw 0–20° |
| `rack_damaged` | 真实货架立柱 `SM_RackFrame` 弯折 + 推入巷道 | 弯 12–26°,推 0.22–0.55 m |
| `pedestrian` | Isaac 人物资产置于行驶走廊 | 货位前 0.2–1.1 m,侧向 ±0.9–1.9 m |
| `uneven_terrain` | 带碰撞的凸起置于行驶路径 | 高 7–14 cm,长 0.30–0.65 m |

异常类型 = `seed % 6`,所以连续 seed 区间自动覆盖全部六类且分布均匀。

**人物资产**(已验证可从 Isaac 5.1 远程资产根加载):
```
Isaac/People/Characters/male_adult_police_04/male_adult_police_04.usd   1.92 m
Isaac/People/Characters/F_Business_02/F_Business_02.usd                 1.73 m
```

---

## 3. 数据格式

每条 episode 一个目录,包含:

```
ego/rgb/{000000..}.jpg      货叉相机 RGB   848×480
ego/depth/{000000..}.png    货叉相机深度   uint16 mm
follow/rgb/{000000..}.jpg   第三人称跟随相机 RGB
frames.jsonl                逐帧记录
meta.json                   任务、相机参数、异常 ground truth
```

### meta.json 的异常记录

```json
"anomaly": {
  "schema": "forksentinel_anomaly_v1",
  "type": "pedestrian",
  "seed": 904,
  "params": {"asset": "male_adult_police_04/...", "ahead_of_slot_m": 0.936,
             "lateral_m": -2.189, "in_drive_lane": false},
  "prim_path": "/World/anomaly_pedestrian",
  "world_xy": [-6.04, 15.48],
  "onset_frame": 0,
  "first_visible_frame": 0,
  "label_source": "authored_in_simulator"
}
```

### frames.jsonl 每帧新增

```json
"anomaly": {"type": "pedestrian", "present": true,
            "distance_m": 2.43, "bearing_rad": 0.37, "in_ego_fov": true}
```

**`in_ego_fov` 这个字段不可信,见第 5 节。** 用 `ego_visibility.json` 里的
重算结果。

---

## 4. 关键结论:ego 相机看不见环境异常

用**录下来的相机投影矩阵**重算可见性,并与渲染图逐条核对:

```
ego 真实视场   HFOV 73.6°   VFOV 45.9°
```

| 类别 | ego 可见帧占比 | 结论 |
|---|---:|---|
| `pallet_skewed` | **1.000** | ego 可直接训练 |
| `cargo_shifted` | **1.000** | ego 可直接训练 |
| `uneven_terrain` | 0.078 | ego 仅末段可见,建议走第三人称 |
| **`pedestrian`** | **0.000** | **ego 完全看不见** |
| **`rack_damaged`** | **0.000** | **ego 完全看不见** |

**原因是相机几何,不是放置问题**:货叉相机装在升降架上,位置低、视场窄
(垂直仅 45.9°)、瞄准货位。它只看得见"正前方那个托盘"。
1.9 m 高的人在 2–3 m 处上半身直接出画;货架立柱在画面边缘之外。

### 对 Stage 4 架构的直接影响

**Expert 1(环境异常)的输入不能只有 ego 视角。**
原架构写的 "front + side + warehouse" 三路相机是必要的,现在有量化依据。

数据里 **follow(第三人称)流每条都录了**,`pedestrian` 和 `rack_damaged`
在其中清晰可辨(见 `cam_compare.jpg`)。

**建议的 verifier 输入划分:**

| 组 | 类别 | 相机 |
|---|---|---|
| A | `pallet_skewed`、`cargo_shifted` | ego RGB(+depth) |
| B | `pedestrian`、`rack_damaged`、`uneven_terrain` | follow / 仓库相机 |

---

## 4.5 对照组验证:一个被剔除的货位配置

**每个 config 的 `none` 对照组是这个数据集的健全性检查。** 如果没有任何异常
的 episode 也大量失败,那么"失败"就不是异常的干净信号,而且画面里可能出现
非注入的伪异常。

第一轮 5 个 config 的对照组通过率:

| config | 全部 | 对照组 | 判定 |
|---|---:|---:|---|
| R0s2 | 12/20 | 3/3 | 可用 |
| R1s6 | 9/20 | 1/3 | 边缘,保留但标注 |
| **R2s9** | **0/20** | **0/4** | **剔除** |
| R3s4 | 13/20 | 3/3 | 可用 |
| R4s11 | 12/20 | 3/3 | 可用 |

**R2s9 完全不可用。** 对照组报
`pallet settled 0.217m before insertion` —— 托盘在插入开始前就自行漂移 21 cm。
这是该货位的场景几何问题,不是异常造成的。后果是**标签污染**:一个 `none`
episode 画面里托盘却在自己歪斜,看起来就是 `pallet_skewed`。

**根因**:我最初挑的 5 个 config 中,R2s9 / R0s2 / R1s6 / R4s11 都**不在原始
1000 条数据验证过的配置集内**(原始集是 R0 的 slot 1/4/7/10 与 R2 的 slot
1/4/7)。R2s9 恰好落在一个放不稳的货位上。

**处置**:R2s9 的 20 条移入 `_anomaly_rejected_R2s9/`(**保留不删除**),
改用验证过的 **R2s7** 重新生成 20 条。

**给后续扩充数据的人**:优先使用原始验证过的 config,或者**先跑 3–5 条纯
`none` 对照确认该货位可用**,再投入生成。

---

## 5. 已知限制

1. **`frames.jsonl` 里的 `in_ego_fov` 高估。**
   注入时用的是手estimate 的 87° 水平锥,**且完全没做垂直检查**。
   它对 `pedestrian` 报 0.918、`rack_damaged` 报 0.831,而实际是 0。
   **请使用 `ego_visibility.json`**,那是用录下的投影矩阵重算的。

2. **重算的可见性是 frustum 判定,不含遮挡。**
   目标在视锥内但被托盘挡住仍记为可见。这是**上界**。

3. **follow 相机的可见性未量化。**
   目前只有人工核对(`cam_compare.jpg`)。跟随相机带平滑追踪,
   逐帧外参未记录,要量化需要额外工作。

4. **异常存在 ≠ 任务失败。**
   数据里两种情况都有(见 `anomaly_set_summary.json` 的 `expert ok` 列)。
   verifier 要学的是"识别异常",不是"预测失败",这两件事在数据里是解耦的。

5. **仅覆盖地面层货位。** 全部 episode 都是 `level: ground`。

6. **深度是仿真真值**(`distance_to_image_plane`),无传感器噪声、无空洞。

---

## 6. 工具

| 文件 | 作用 |
|---|---|
| `anomaly_injection.py` | 异常注入模块(注入 / 逐帧遥测 / 恢复) |
| `run_anomaly_episode.py` | 打 4 个 hook 进 collector 的入口,collector 本身不改动 |
| `run_batch_100.sh` | 5 个货架配置 × 20 条 |
| `probe_scene.py` | 场景探测:货架 prim、地板、资产根 |
| `probe_people.py` | 人物资产可用性验证 |
| `recompute_visibility.py` | **用真实内参重算 ego 可见性** |
| `summarize_anomaly_set.py` | 汇总统计 + 抽样拼图 |

### 复现

```bash
C:/isaacsim/python.bat probe_scene.py --out scene_report.json
bash run_batch_100.sh
python recompute_visibility.py
python summarize_anomaly_set.py
```

---

## 7. 生成过程中发现并修掉的问题

**货架损伤泄漏到后续 episode。** teardown 按 xform op 索引恢复,但
`ClearXformOpOrder()` 之后 op 的种类和数量都变了,按索引写回是错的。
后果是被推进巷道 0.4 m 的立柱撞到托盘和纸箱,**污染同一进程内所有后续
episode**(表现为无关 episode 报 "box settled 0.341m")。
改为保存并恢复 `xformOpOrder` 属性。

**可见性判据与渲染不一致。** 见第 5 节第 1 条。
这条是靠**渲染图人工核对**发现的——几何判据自己不会报错。
教训:凡是"模型能不能看见"的标签,必须和实际渲染核对过再用。

**collector 的连续失败保护中止了批次。** collector 在连续 2 条失败后 `break`
整个批次(`streak >= 2 and not args.policy_endpoint`)。这个保护对干净的专家
采集是对的,但**异常采集里失败是预期行为**,于是 100 条只产出了 65 条
(R2s9 只出 2 条)。入口脚本已加 hook 移除 streak 判据,**保留渲染器故障判据**,
再从每个批次断掉的 seed 继续补,`seed % 6` 的类型循环因此不变。

**一个货位配置本身不可用。** 见第 4.5 节。靠 `none` 对照组发现,
这也是为什么每个 config 都必须有对照组。

### 教训

三个问题里,**只有第一个是靠自动检查发现的**。第二个靠人工看渲染图,
第三个靠数一数产出条数,第四个靠对照组。
**自动化的判据只能验证它自己相信的东西**——数据集的健全性需要
对照组 + 实际渲染核对,两者都不能省。
