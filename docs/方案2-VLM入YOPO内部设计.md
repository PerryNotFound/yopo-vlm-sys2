# 方案 2：VLM 注入 YOPO 内部 — 设计文档

> 日期：2026-12-03
> 状态：方案设计，待决策
> 关联：`CSRA-handoff-v3.md`（方案 1 = 在线锚定校准，CSRA 主线）

## 0. 问题

现有 M3/CSRA 路线里 VLM 是 YOPO 的**外部审计器**（松耦合 System-2）。本方案探讨：把 VLM 直接加进 YOPO 内部的"一张深度图 → 5 条候选轨迹 → 选一条"链路，是否合理、怎么做。

## 1. YOPO 内部链路现状（代码核实）

- 网络 `YOPONet`（ResNet18 backbone + head）输入 1×32×160 深度图 + 4 维状态（vx, vy, gx, gy），输出 5 列，每列 = 一条候选的 (末端距离, 末端角度, vx, vy, **cost**)。
  - `YOPO-Rally/package/diablo_python/src/diablo_python/network/blocks/yopo_blocks.py`
- **cost 是网络回归出来的，推理端没有任何几何/碰撞重评估**。选轨迹 = `argmin(cost)` + 20% 相对滞回。
  - `YOPO-Rally/src/ros_pkgs/diablo_ros_wrapper/diablo_ros_wrapper/yopo_node.py:429-491`
- 真正的几何代价函数只在**离线训练标签生成**时用：`poly_traj_optimizer._setup_optim_cost`（沿 Hermite 样条采样 30 点查 costmap LUT + 控制代价 + 目标代价）。
  - `YOPO-Rally/package/diablo_python/src/diablo_python/optimizer/poly_traj_optimizer.py:213-236`
- **外部代价注入通道已存在**：`/vlm_penalty`（Float32MultiArray）在 yopo_node.py:436-440 加性融合进 argmin；`/vlm_veto` 硬否决（cost 置 +inf）在 :430-433。M3 实验正在使用。
- 轨迹本体 = 三次 Hermite 样条（起点+起速+终点+末速，te=8s），由下游 mpc_node 重建执行，MPC 20Hz 出 `/cmd_vel`。
- CSRA 骨架（`yopo-vlm-sys2/csra/`）已实现：VLM 两问制 → 8×8 风险格 → 射线×地面求交 → SRA 圆盘 → `trajectory_risk()` R(τ) 前方段时间加权求交。**尚未接入决策闭环**。

## 2. 关键判断

"把 VLM 加进 YOPO 内部"有三个深度等级，浅层已经被占用：

| 等级 | 做法 | 新意 |
|---|---|---|
| 浅：决策层注入 | VLM 风险折成代价加进 argmin | ❌ `/vlm_penalty` 通道 M3 已在做 |
| 中：内联零延迟 | 求交逻辑搬进 yopo_node 同步算 | ⚠️ 工程改进，即 CSRA 决策闭环本身 |
| 深：网络级内化 | 语义风险进训练标签 / 进网络输入 | ✅ 论文级贡献 |

结论：方向合理，但要做出价值必须走到"深"这一级（方案 2B）。

## 3. 方案 2A：决策层内联注入（1-2 天）

把 `risk_intersector.trajectory_risk()` 直接 import 进 `yopo_node._net_callback`（它是纯 Python 无 ROS 依赖），在 yopo_node.py:429 之前对 5 条样条同步求交：

```
cost_sel = cost_net + w · R(τ)      # R∈[0,1]，w 对齐 cost_max=50 量纲
cost_sel[vetoed] = +inf              # 保留硬否决作兜底（可选）
```

- SRA 圆盘列表仍由外部 VLM 节点经 topic 提供（带 t_expire），只有求交内联。
- 收益：消除 topic 往返延迟（≥1 拍），与 10Hz 推理同步；R(τ) 比 M3 的 5 分区像素占比精细（弧长截断 + 时间加权）。
- 注意：软代价不触发"全部否决→停车"分支（这是 M3 "永不停车"的设计意图，保留）；滞回按融合后 cost_sel 相对比较，天然兼容。
- 定位：**这是 CSRA 决策闭环主节点的实现，顺带完成，不算独立方案**。

## 4. 方案 2B：VLM→网络蒸馏（论文级主线，2-4 周）⭐

目标：让 VLM 的语义风险**内化进 System-1**，网络自己就会绕水/沙/泥乃至 OOD 危险；System-2（CSRA）只在低置信/未见物体时介入。

### 路线 1：语义 costmap 重训（改动小，推荐先做）

离线数据管线：

```
Unity 场景采集 RGB+深度+位姿
  → Qwen3-VL 离线标注 RGB → SRA 圆盘 → 投影成俯视语义风险层
  → 叠加进 GeoTIFF cost LUT（cost = 几何代价 + λ·语义风险）
  → poly_traj_optimizer 用新 costmap 重算每条候选的标签 cost
  → fine-tune YOPO 网络
```

- **网络结构一行不改**（输入仍是深度图），只是训练标签从"纯几何代价"变成"几何+语义代价"。
- 基础设施全部现成：cost LUT 管线（`geotiff_cost_lut.py`）、标签优化器、训练代码都在。
- 关键实验设计：训练集只放**已知危险**（水/沙/泥），测试时放**未见危险**——若蒸馏后的 System-1 对未见危险无反应而 CSRA 介入有效，正好支撑双层叙事（命题 2）。
- 风险：VLM 标注噪声会进标签 → 需要 W3 的 replay 校准先给出可靠阈值；语义层投影误差影响标签质量（W1 的 IoU ≥0.4 是前置）。

### 路线 2：输入加风险先验通道（改动大，备选）

深度图 1×32×160 → 2 通道（depth + VLM 风险先验图）。需要：

- 改 backbone 第一层并重训；
- 推理期解决"VLM 不在环/过期时通道填什么"（填 0 = 退化为原版，需训练时也随机 dropout 该通道）。

暂不建议，除非路线 1 效果不达预期且怀疑是"深度图里看不出的危险必须显式给先验"。

### 方案 2C：端到端替换（DualVLN 式）

VLM waypoint head 直接出轨迹。工作量与风险超出 IROS 2027 时间窗，**不做**。

## 5. 与 CSRA 的关系（论文叙事）

两者不是替代，是互补的两章：

| | CSRA（方案 1） | 方案 2B 蒸馏 |
|---|---|---|
| 时机 | 在线，零训练，即插即用 | 离线，固化进网络 |
| 角色 | System-2 审计 + 校准 + OOD 兜底 | System-1 内化已知语义风险 |
| 降低什么 | 语义盲区导致的碰撞 | 对在线 VLM 的依赖与延迟敏感 |
| 实验叙事 | 命题 1b（已知危险统计上界） | 蒸馏后 System-1 覆盖率提升，残余风险由 CSRA 兜住（命题 2） |

一句话：**先 CSRA 在线校准，再把校准后的信号蒸馏回 System-1**——"calibrated"的主线贯穿始终。

## 6. 建议执行顺序

1. 本周：方案 2A（= CSRA 决策闭环主节点），1-2 天，支撑 W1 之后的门禁实验。
2. W4 起：方案 2B 路线 1，作为主实验线。
3. 路线 2 / 2C 不进当前计划。
