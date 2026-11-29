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
| `vlm_auditor`（异步推理，延迟可注入） | `vlm_auditor.py` | ✅ W1 骨架 |
| `mask_to_disk`（地面投影→最小外接圆，膨胀系数参数） | `mask_to_disk.py` | ✅ W1 骨架 |
| `sra_builder`（world SRA，t_expire） | `sra_builder.py` | ✅ W1 骨架 |
| `risk_intersector`（前方段求交，R(τ)） | `risk_intersector.py` | ✅ W1 骨架 |
| `metrics_logger`（**必须记录全部候选**） | `metrics_logger.py` | ✅ W1 骨架 |
| `replay_calibrator`（离线 replay 校准，W4） | — | ⏳ 未实现 |
| `retreat_anchor`（空集回退） | — | ⏳ 未实现 |
| 决策闭环主节点（30 Hz，§1.1 决策层） | — | ⏳ 未实现（W1 只出可组合模块） |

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
python3 csra/test_smoke.py
```

不依赖 ROS：合成数据验证投影几何、前方段截断、SRA 过期剔除。
ROS 节点（vlm_auditor / metrics_logger）需 `source /opt/ros/humble/setup.bash` 后运行。
