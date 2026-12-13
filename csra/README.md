# csra/ — CSRA W1 骨架（五模块）

课题规格：`docs/CSRA-handoff-v3.md`（§1.1 数据流、§1.2 模块表、§1.3 方案 C、
§1.4.1 标签定义、§1.5 有效期与前方段原则）。
纯 Python 包，ROS2 humble / rclpy。各模块**可独立 import**，模块间不互相
import，边界一律用 dict / tuple / 鸭子类型传递。

## 模块关系图

```
RGB /camera/color/image/compressed ──► ┌──────────────┐
                                       │ vlm_auditor  │ (ROS 节点, Qwen3-VL-4B)
                                       │ 两问制 prompt │  inject_delay 可注入
                                       └──────┬───────┘
                                              ▼ /vlm_grid (String/JSON)
                                        {grid 8×8, open_flags,
                                         timestamp, vlm_ts, confidence}
                                              │
                                              ▼
                          ┌───────────────────────────────┐
                          │ mask_to_disk  (纯函数, 无 ROS) │
                          │ 风险格→射线×地面求交→最小外接圆 │
                          │ ×inflation 过覆盖             │
                          └──────┬────────────────────────┘
                                 ▼ [{center_x,center_y,radius,r}]
                          ┌───────────────────────────────┐
                          │ sra_builder   (纯 Python)      │
                          │ 圆盘→world SRA, t_expire 管理  │
                          └──────┬────────────────────────┘
                                 ▼ 活跃 SRA 列表
YOPO 候选 {τ_i} (base 系) ─► ┌───────────────────────────────┐
                             │ risk_intersector (纯 Python)   │
                             │ 前方剩余段(s>0)求交 → R(τ_i)   │
                             └──────┬────────────────────────┘
                                    ▼ (R_i, c_i) × 全部 5 条 + chosen_idx
                             ┌───────────────────────────────┐
                             │ metrics_logger (ROS 节点)      │
                             │ 每决策帧一行 JSONL（全候选！） │
                             └───────────────────────────────┘
                                    ▼ data/csra_logs/*.jsonl → replay 校准(W4)
```

（W1 只交付骨架：决策闭环主节点、replay_calibrator、retreat_anchor 属后续 W 次。）

## 输入输出契约

| 模块 | 输入 | 输出 |
|---|---|---|
| `vlm_auditor.py` | `/camera/color/image/compressed`；参数 `inject_delay`(s, 默认 0)、`model_id`、`image_topic` | `/vlm_grid` (std_msgs/String JSON)：`{grid: 8×8 (float∈[0,1]｜null), open_flags: [{desc,row,col,risk}], timestamp(图像采集时刻), vlm_ts(推理完成时刻), inject_delay, confidence}`；JSON 解析失败静默跳过不发布 |
| `mask_to_disk.py` | `grid_to_disks(grid, robot_pose=None, inflation=1.08, terrain_height_fn=None, intrinsics_override=None)`；grid 为 8×8 嵌套列表（null=非地形/不可见） | `[{center_x, center_y, radius, r, row, col}]`，body 系（`robot_pose=None`）或 world 系 |
| `sra_builder.py` | `SRABuilder(delta_vlm_95=2.0, v_min=0.5)`；`add_disks(disks, robot_pos, v_robot, t_now)` | `SRA(center_x, center_y, radius, r, t_expire, t_created)`；`active(t_now)` 返回未过期列表并剔除过期项 |
| `risk_intersector.py` | `trajectory_risk(traj_base, sras, robot_pose, v, t_now=None, t_ref=0.3)`；traj_base 为 base_link 系 2D 点列 | R ∈ [0,1]，无接触为 0 |
| `metrics_logger.py` | 订阅 `/odom`、`/vlm_grid`；决策层调 `update_decision(candidates, chosen_idx, retreat_flag, sra_list)`；参数 `output_dir`、`record_hz` | `output_dir/csra_*.jsonl`，每帧一行：`frame_id, timestamp, pose{x,y,yaw}, vlm_ts, inject_delay, candidates[[R_i,c_i]...], chosen_idx, retreat_flag, sra_list` |

## 与 CSRA-handoff-v3 §1.2 模块表对应

| handoff §1.2 | 本目录实现 | 状态 |
|---|---|---|
| `vlm_auditor`（异步推理，延迟可注入） | `vlm_auditor.py`（prompt/解析/推理已抽到无 ROS 的 `vlm_common.py`，与离线门禁共用） | ✅ W1 骨架 |
| `mask_to_disk`（地面投影→最小外接圆，膨胀系数参数） | `mask_to_disk.py`（含 `grid_cell_ground_quad` 精确四边形接口） | ✅ W1 骨架 |
| `sra_builder`（world SRA，t_expire） | `sra_builder.py` | ✅ W1 骨架 |
| `risk_intersector`（前方段求交，R(τ)） | `risk_intersector.py` | ✅ W1 骨架 |
| `metrics_logger`（**必须记录全部候选**） | `metrics_logger.py` | ✅ W1 骨架 |
| `replay_calibrator`（离线 replay 校准，W4） | — | ⏳ 未实现 |
| `retreat_anchor`（空集回退） | — | ⏳ 未实现 |
| 决策闭环主节点（30 Hz，§1.1 决策层） | — | ⏳ 未实现（W1 只出可组合模块） |

## W1 门禁（A/B/C 离线批量评测）

**2026-12-13 正式结果：三方案均未通过，详见 `docs/W1-门禁报告.md`。**
逐帧原始回答与汇总保存在 `eval/results/w1/`。

对应 handoff §4 W1 / W2b（F9 的 IoU 定义）。VLM 风险网格或 VLM+SAM
区域 → 地面圆盘，与 GT 地面投影在统一栅格上计算 IoU，报告逐帧 bootstrap
95% CI、延迟 p95、JSON 成功率和 RGB/GT 渲染完整性。门禁：IoU CI 下界
≥ 0.4 且延迟 p95 ≤ 2.5 s。

```bash
PY=/home/admin0/YOPO-Rally-Whole/YOPO-Rally/.venv/bin/python
RUN=<W1Data/run_* 目录>
$PY csra/w1_gate.py --data-dir "$RUN" --out-dir data/csra_w1/C
$PY csra/w1_regions.py --data-dir "$RUN" --out-dir data/csra_w1_regions --method both
$PY csra/w1_gate.py --data-dir "$RUN" --no-vlm  # 只验证几何/GT
$PY csra/w1_gate.py --data-dir "$RUN" --vlm-cache <上一轮w1_frames.jsonl>
```

输入格式（`--format auto` 自动检测，发现 `metadata.jsonl` 即走新管线）：

**A. W1Capture 真实采集格式（主用，几何在 `w1_world.py`）**：
`W1Data/run_*/frames/rgb_0000.png` + `gt_0000.png`（黑底白色危险区，
白=全通道 ≥128）+ `metadata.jsonl`（逐帧 Unity 相机世界位置/四元数、
vfov/hfov、target_kind、gt_hazard_pixels、RGB 纯黑/纯白占比）+
`terrain.json`/`terrain_height.f32`（row_major_z_then_x 相对高度米，
绝对高度 = origin.y + 值，双线性采样）。全部投影与 IoU **直接在 Unity
world XZ 平面**进行（不经过 ROS body 系，避免左右手系歧义），用
metadata 实际内外参 + 地形高度场做射线求交（不再用默认 70°/平地）。
射线-地形求交为**水平步进 bracket + 二分**（步长 0.5×地形格距），
保证取首个交点且 t∈[0, t_cap]——旧的不动点迭代对近水平射线会跳根/
收敛到 t<0（真实 frame44 复现，GT 面积曾虚增到 576 m²）；GT 投影为
**逐像素四角射线 → 地面小 quad 填充**（相邻像素共享角点天然连续，
不用行 run + 线宽近似），quad 横跨地形剪影只按阈值计数诊断、不删。
记账规则：所有 GT 非空帧（含背景有真水的混淆帧）都进 IoU 均值/
bootstrap/门禁；混淆误报只计算 `pred \ GT` 面积，正确检测背景真水不算
误报；空-空不计入 IoU 均值。
上翘射线按 D_MAX=30 m 截断（与 mask_to_disk 一致），含截断角的格记入
逐帧 `horizon_cells` 诊断（圆盘不删，只被 `--eval-range` 评测窗口裁剪）。

**B. legacy（ImageSampler / build_semantic_dataset 约定）**：
`<data_dir>/Scene_*/Textures/rgb_<n>.png|jpg|exr` + `seg_<n>.png`（颜色掩膜，
蓝=水/黄=沙/棕=泥）或 `cls_<n>.png`（类别索引图，seg 优先）；扁平目录亦可。
`data.toml` 位姿只记录、不参与 IoU（IoU 在 body 系计算，不需要位姿）。

关键约定：
- GT 投影与 mask_to_disk 用**同一相机内参**，逐行 run 端点投影画自适应
  粗线（远处像素地面间距拉大时线宽跟着大，保证区域连续）；
- GT < 0.5 m² 碎片连通域过滤（F9）；GT 过滤后为空的帧不计 IoU，
  pred 非空的记入 `false_alarm_frames`（不稀释定位指标）；
- `iou_quant_ub` 是历史字段名：实际为 GT 引导的贪心选格可实现 IoU
  参考值，**不是严格数学上限**，不参与门禁通过判定；
- GT 危险类默认只测水（`--gt-classes 1`），可加 2=沙 3=泥；
- 风险格阈值默认 r > 0（`--risk-threshold` 可配）。

## 关键设计决策

- **投影不依赖深度图**（深度相机 FOV ~30° < RGB ~70°，水面反射工况深度不可信）：
  像素射线 × 地面高度场求交。`terrain_height_fn(x,y)->z` 默认平地 z=0，
  有高度场时不动点迭代；越地平线的射线按 `D_MAX=30 m` 截断取点（保过覆盖）。
- **内参**：vfov 70° + 640×480 方形像素假设推出 fx=fy≈342.8（hfov≈86.1°）。
  注意 M5 用 D435 标称 hfov=69.4°，两者不一致——若实测确认为 69.4°，
  用 `intrinsics_override` 传入 fx，W2 标定后冻结。
- **圆盘过覆盖**：4 角点最小外接圆 × `inflation`（默认 1.08，handoff §1.5
  要求 5–10%，同时吃掉 MPC 跟踪偏差）。
- **R 聚合**（W1 暂定，W2 可修订）：`R(τ) = max_i( r_i · min(1, Δt_i/T_REF) )`，
  `Δt_i = 接触弦长 / v`（匀速假设），`T_REF = 0.3 s`——与 §1.4.1 标签定义中
  「连续重叠 ≥ 0.3 s 才算碰撞」同构的时间加权最大值。
- **前方段截断**：弧长零点锚在轨迹折线上离机器人最近的投影点，只对 s>0
  求交（F6/F7）。
- **t_expire**：`t_now + ‖center−robot‖/max(v, 0.5) + Δ_vlm_95`，
  `Δ_vlm_95` 默认 2.0 s（W2 实测后改）。
- **metrics_logger 记全部 5 条候选 (R,c)**，不只 chosen——离线 replay
  校准（F1/§1.4.2）成立的前提，代码内有醒目注释。

## 冒烟测试

```bash
python3 csra/test_smoke.py                 # 纯 Python（系统 python3 即可）
$PY csra/test_w1_gate.py                   # W1 门禁测试（legacy 格式）
$PY csra/test_w1_world.py                  # W1Capture 世界系管线测试
$PY csra/test_w1_regions.py                # A/B + SAM 区域管线测试
```

不依赖 ROS：合成数据验证投影几何、前方段截断、SRA 过期剔除、GT 投影 /
IoU / bootstrap / 解析 / 帧发现，以及世界系地形高度场（双线性/起伏地形）、
四元数旋转、非零俯仰/yaw 射线求交、horizon_cells 诊断、
positive/confuser 记账、run 目录端到端。ROS 节点（vlm_auditor /
metrics_logger）需 `source /opt/ros/humble/setup.bash` 后用 `$PY` 运行。
