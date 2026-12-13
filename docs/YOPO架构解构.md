# YOPO-Rally 网络架构与训练逻辑解构

> 日期：2026-12-13
> 用途：架构级修改的参考底稿。所有数字均逐行核实自源码（文件路径+行号），参数量经 .venv 实测。
> 代码根：`/home/admin0/YOPO-Rally-Whole/YOPO-Rally`

## 0. 一张图总览

```
深度图 (1,32,160) ──► CustomResNet18(conv1 改 1ch) ──► (512,1,5) ──► CBL 512→128 ──┐
                                                                                    ├─ cat(dim=1) ─► (160,1,5)
状态 (4,1,5) ─────────────────► CBL 4→32 (1×1 conv) ──────────────────────────────┘
                                                                                    │
                              YOPOHead: CBL 160→512 → CBL 512→256 → Conv 256→5      │
                              （末层逐通道激活：Sigmoid/Tanh/Tanh/Tanh/Sigmoid）      ◄─┘
                                                                                    │
                              输出 (5,1,5)：5 通道 × 1 行 × 5 候选                   ◄─┘
                              = 每候选 [p_n̂, p_θ̂, v̂x, v̂y, ĉost]
```

关键认知：**网络不输出轨迹本身**，只输出每条候选的端点状态（距离/角度/末速）和一个 cost；轨迹是推理端用三次 Hermite 样条重建的。

## 1. 网络架构（逐层）

### 1.1 图像分支
`network/blocks/yopo_blocks.py:7-17` + `blocks/universal_blocks.py:65-106`

- `CustomResNet(image_channels=1, resnet_type="resnet18", pre_trained=True)`：加载 torchvision ImageNet 权重，**只有 conv1 被重写为 1 通道并随机初始化**（7×7, s=2, p=3），`universal_blocks.py:80-87`
- 复用 bn1/relu/maxpool + layer1-4（64/128/256/512 ch，累计 stride 32）
- **avgpool 和 fc 完全不存在**——输出保留空间维：32×160 输入 → **512×1×5** feature map
- 后接 `CBL(512→128, k=3)` → 128×1×5（CBL = Conv(bias=False)+BN+ReLU）

**5 列空间维 = 5 个候选方向**。这是 YOPO 的核心设计：feature map 的每一列对应视野 [-45°,+45°] 五等分扇区（每列各管 18°），"检测器式"的多模态输出——每列只为自己扇区预测一条轨迹。

### 1.2 状态分支
`yopo_blocks.py:20-26`

- **不是 MLP**，是单层 1×1 卷积 `CBL(4→32, k=1)`，仅 192 参数
- 输入状态已"图像化"为 (4,1,5)：4 通道 = 归一化的 [ṽx, ṽy, ĝx, ĝy]，**5 列 = 同一状态在 5 个 primitive 坐标系下的表达**（vel 只旋转，goal 旋转+平移，`yopo_transforms.py:82-110`）
- 与图像特征按通道维拼接 → 160×1×5

### 1.3 Head
`yopo_blocks.py:42-59`

| 层 | 结构 | 参数量 |
|---|---|---|
| cbl1 | CBL(160→512, k=3) | 738,304 |
| cbl2 | CBL(512→256, k=3) | 1,180,160 |
| cbl3 | Conv(256→5, k=3) + BN + **逐通道激活** | 11,530 |

末层 `CBCustomActivation` 对 5 个输出通道分别施加：**Sigmoid**(p_n̂→[0,1])、**Tanh**(p_θ̂→[-1,1])、**Tanh**(v̂x)、**Tanh**(v̂y)、**Sigmoid**(ĉost→[0,1])。

### 1.4 参数量（实测）

**总计 13,690,506**：ResNet 躯干 11.17M + 图像 CBL 0.59M + 状态分支 192 + Head 1.93M。

### 1.5 归一化约定（改架构必看）
`network/yopo_transforms.py:113-183`

| 通道 | 物理量 | 归一化 | 反变换 |
|---|---|---|---|
| 0 | 末端距离 p_n | /15 (pn_max) | ×15 |
| 1 | 末端角度 p_θ | /(π/3) | ×π/3 |
| 2,3 | 末端速度 vx,vy | /3 (vel_max) | ×3 |
| 4 | 代价 cost | /50 (cost_max) | ×50 |

5 个 primitive 坐标系 yaw = [-π/4,π/4] 五等分扇区中心（`coord_transform.py:14-20`），hfov 硬编码 π/2。

## 2. 训练逻辑

### 2.1 数据流
```
Unity 采集：Scene_i/{data.toml(位姿), Textures/depth_*.exr, terrain.ply, tree.ply}
     │  ① CloudCompare：点云 → GeoTIFF（band2=dip 坡度, band3=roughness, 0.3m 栅格）
     │  ② TrajOpti 打标：每帧随机采 100 组 (vel_start, goal)
     │     → 每组 IPOPT 优化出 5 条候选 (posEnd, velEnd, cost) → data_opt.toml
     ▼
YOPODataset：每条样本 = (深度图(1,32,160), state(4,1,5), label(5,1,5))
     │  cache_dict.pth 缓存（⚠️ 不校验数据一致性）
     ▼
YOPOTrainer：MSELoss + AdamW(1e-3) + AMP，batch 64，20 epoch，90/10 随机划分(seed=0)
```

### 2.2 损失与优化
`network/yopo_trainer.py`

- **损失 = 对整个 (5,1,5) 输出的逐元素 MSE，无加权、无掩码**（:41, :95）。注意这隐含不公平：cost 通道标签范围 [0,1] 但数值通常远大于位置通道的误差量级——实际上是 cost 主导的回归
- 验证拆 5 分量记录（total/cost/velocity/p_n/p_θ）
- AdamW lr=1e-3（fused），**无 lr 调度器**；AMP 开启
- checkpoint：训练开始加载 `models/temp/yopo_net_state.pth`（没有则从头训）；退出时 atexit 双份保存（TorchScript + state_dict），**非按最优保存**

### 2.3 标签生成（打标优化器）
`optimizer/poly_traj_optimizer.py` + `data_process/traj_opti.py`

- 每条 rollout：vel_start 速率 U(0.5,1.5)、方向在 hfov 内随机；goal 距离 U(5,10)m 独立随机（`traj_opti.py:138-150`）
- 每个 rollout 解 5 个 IPOPT 优化（每候选一个）：优化变量 = 末端位置 p_end + 末端梯度 grad_end，轨迹 = 三次 Hermite（t_end=10s）
- 约束：‖v_end‖≤2 m/s（**只约束末端速度**，中间点无约束）；末端位置限制在本扇区 ±π/8 锥内、前向 ≤15m
- **代价函数（三权重全为 1）**：
  ```
  cost = Σ₃₁点 costmap(p(τ))·dT      # costmap 查 LUT，0.3m 分辨率
       + Σ₃₁点 ‖v(τ)‖²·dT           # 控制平滑
       + ‖p_end − goal‖²            # 目标（只末端一次）
  ```
- costmap（`geotiff/geotiff_cost_lut.py:15-70`）：
  ```
  障碍 = (dip>30°) | (roughness>0.1)，椭圆核膨胀 0.3m
  sdf_cost = exp(−(sdf−1))           # 障碍内部可到 ~15，无上限！
  total  = 0.5·(0.75·dip + 0.25·rough) + 0.5·sdf_cost
  ```

## 3. 推理链路
`src/ros_pkgs/diablo_ros_wrapper/diablo_ros_wrapper/yopo_node.py`

- 10 Hz 推理；深度预处理：/20 归一化 + inpaint 补洞 + 余弦斜距校正
- vel_start 和 vel_end 都乘 0.8（`vel_out_multiplier`，时间换速度技巧）
- 选轨迹：`argmin(cost)` + 20% 相对滞回防抖；VLM 通道：`/vlm_veto`（置+inf）、`/vlm_penalty`（加性）、`/vlm_goal`（改局部目标）
- 输出 `/end_state`（Odometry：选中候选的 pos_end + vel_end）→ MPC 20Hz 跟踪

## 4. ⚠️ 已知不一致与坑（改架构前必读）

1. **训练/推理的深度预处理不一致**：训练侧无 /20 归一化、无 inpaint，且"先校正后 resize"；推理侧"/20 + inpaint + 先 resize 后校正"。改输入侧时必须统一
2. **vel 量纲错配**：优化器 v_max=2 但 vel_max 归一化常数=3 → 速度标签实际只占 [-0.67,0.67]
3. **sdf_cost 无上限**（障碍内部 ~15），而网络 cost 通道被 Sigmoid 压在 [0,1]（×50 后 50 封顶）——标签里 >50 的 cost 被截断语义
4. `test_one_epoch` 分母 bug（除以 val 而非 test loader 长度）
5. 改候选数需同步三处：`coord_transform.py:7`、`yopo_node.py:34`、`generate_data.py:23`
6. `cache_dict.pth` 不校验一致性——改数据后**必须手动删缓存**
7. ResNet 加载 ImageNet 预训练权重，但 conv1（1 通道）是随机的——前几个 epoch 主要在学 conv1

## 5. 常见架构修改的落点（速查）

| 想改什么 | 动哪里 |
|---|---|
| **加 RGB/语义通道输入** | `universal_blocks.py:80-87` conv1 的 `image_channels` 1→N；数据集 `__getitem__` 图像加载；注意统一预处理（坑 1）。YOPOv2-Tracker 已验证此模式可行（RGB-D 4ch） |
| **加输出通道**（如逐候选语义风险分） | `yopo_blocks.py:49-53` 输出 5→N 通道 + 激活表；`yopo_transforms.py` 正/反变换；loss 若想加权改 `yopo_trainer.py:41` |
| **改候选数** | 三处同步（坑 5）；feature map 列数 = 160/32=5 由输入宽度÷stride 决定，**列数变了输入宽度要跟着变**（如 7 候选 → 宽 224） |
| **改 cost 定义**（加语义项） | `geotiff_cost_lut.py:66-68` 的 total_cost 公式（demo_2b 的 monkey-patch 就是在这里叠圆盘） |
| **改 backbone** | `yopo_blocks.py:7-17`；注意保持输出 (C,1,5) 的空间维 |
| **改状态维数**（如加航向角/历史帧） | StateTransform + 状态分支输入通道数 + 打标端字段 |
| **换损失**（WTA/加权/分通道） | `yopo_trainer.py:41,95`——当前是无加权 MSE，cost 通道天然主导 |

## 6. 文件索引

| 内容 | 文件 |
|---|---|
| 网络定义 | `package/diablo_python/src/diablo_python/network/yopo_net.py`、`network/blocks/yopo_blocks.py`、`network/blocks/universal_blocks.py` |
| 变换/归一化 | `network/yopo_transforms.py`、`network/coord_transform.py` |
| 训练 | `network/yopo_trainer.py`、`network/yopo_dataset.py`、`src/diablo_project/train_network.py`、`src/diablo_project/configs.py` |
| 打标 | `optimizer/poly_traj_optimizer.py`、`geotiff/geotiff_cost_lut.py`、`src/diablo_project/data_process/traj_opti.py`、`src/diablo_project/generate_data.py` |
| 推理 | `src/ros_pkgs/diablo_ros_wrapper/diablo_ros_wrapper/yopo_node.py` |
