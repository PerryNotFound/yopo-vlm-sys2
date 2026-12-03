# 方案 2B demo 报告:VLM 语义蒸馏进 YOPO 网络的最小可行验证

日期:2026-12-03
代码与产物:`yopo-vlm-sys2/demo_2b/`(脚本、图、模型、日志)

## 1. 实验目标

验证核心命题:**把语义危险代价加进训练标签后,fine-tune 后的 YOPO 网络在深度输入完全不变的情况下,能学会给穿越语义危险区的轨迹更高 cost、并改变轨迹选择。**

语义危险区用人工"水坑"圆盘代替 VLM 标注(深度图中不可见的平地),这是 demo 的卖点:网络从未在输入里见过它,只能通过标签蒸馏学到。

## 2. 实验设计

| 组别 | costmap | 随机种子 | 训练 |
|---|---|---|---|
| D0(Net-geo) | 纯几何代价(dip+roughness+sdf) | seed=0 | 从预训练模型 fine-tune 20 epoch |
| D1(Net-sem) | 几何代价 + 语义水盘(w_s=0.8,盘内 clip 到 [0,1]) | seed=0(**与 D0 完全配对**) | 同上 |
| D1s(Net-sem-strong,消融) | 同盘,w_s=3.0,不 clip | seed=0 | 同上 |

- 数据:Scene_0,65 帧深度图(160×32 输入),每帧随机 100 组 (vel_start, goal),每组 IPOPT 优化出 5 条候选轨迹 + cost,共 **6500 样本/组,32500 候选**。
- 水盘:圆心 (118, -78) m,半径 2 m。选址准则(脚本自动搜索):半径 3 m 内几何代价 < 0.2(平坦开阔、深度图不可见)+ "部分穿盘"样本数最多(5 条候选中 1~3 条穿盘,160 个)。2 帧相机(4.7 m / 5.7 m)直视该区域。
- 配对验证:D0/D1 的 velStart/goal 逐元素一致(numpy allclose 通过);唯一变量是 costmap。
- 语义注入:monkey-patch `GeoTiffCostLut._build_cost`,在 `self._cost` 上叠加 `w_s·disk_indicator` 后走原有 CasADi bspline 烘焙,接口不变;**不修改 YOPO-Rally 任何源文件**。

### 工程要点(坑)

1. **CloudCompare 2.11.3(Ubuntu 仓库版)无 GDAL**,且不支持原管线的 `-REMOVE_SF` / `-OUTPUT_RASTER_Z_AND_SF` / `-RENAME_ENTITIES`。改为:CC 计算法线/dip/roughness 并 `-OUTPUT_CLOUD` 栅格化导出 ASC,再用 rasterio 按管线标准布局(band1=Z, band2=dip, band3=roughness, 0.3 m)写 GeoTIFF(`step1_gen_tiff.py`)。
2. **clip 陷阱**:原管线代价没有 [0,1] 上界——障碍内部 `sdf_cost = exp(-(sdf-1))` 可到 15+。第一版 patch 把**全图** clip 到 [0,1],导致 D1 与 D0 在远离水盘处标签大面积不一致(67% 候选变化),对照实验被污染。修复为**只在盘内 clip**,修复后 D1 与 D0 标签差异只剩 557/32500(1.7%)候选,且集中于水盘附近帧。
3. IPOPT 局部最优噪声:两次打标间约 25/32500(0.08%)候选因数值微差落入不同局部最优,代价差最大 ~12。属管线固有噪声,量级远小于语义效应。

## 3. 规模与耗时(RTX 4080 + 16 核)

| 环节 | 耗时 |
|---|---|
| GeoTIFF 生成(CloudCompare ASC + rasterio) | < 1 min |
| 打标测速(单样本 5 候选) | 0.021 s/样本 |
| D0 打标(6500 样本,单进程) | ≈ 2.1 min |
| D1 / D1s 打标 | ≈ 2 min 每组 |
| fine-tune(20 epoch, batch 64, AMP) | ≈ 15 s/组 |
| 评估(含 6500 样本轨迹穿盘判定) | ≈ 8 s/对比 |

## 4. 结果

### 4.1 验证集分量 loss(MSE,90/10 划分,seed=0)

| 模型 | total | cost | velocity | p_n | p_θ |
|---|---|---|---|---|---|
| Net-geo (D0) | 0.00158 | 0.00127 | 0.00305 | 0.00009 | 0.00042 |
| Net-sem (D1) | 0.00156 | 0.00128 | 0.00299 | 0.00010 | 0.00045 |
| Net-sem-strong (D1s) | 0.00161 | 0.00130 | 0.00308 | 0.00011 | 0.00046 |

三组总体拟合水平一致,说明语义标签扰动没有损伤基础拟合能力。

### 4.2 行为指标(6500 个配对样本,两模型喂完全相同的深度图+state)

| 指标 | D0 vs D1(w_s=0.8) | D0 vs D1s(w_s=3.0) |
|---|---|---|
| 穿盘样本 / 穿盘候选 | 164 / 305 | 164 / 305 |
| **穿盘候选预测 cost 变化 Δ(sem−geo)** | **mean +1.205, median +0.852, p90 +3.46** | **mean +2.332, median +1.243, p90 +6.71** |
| 不穿盘候选 Δ(特异性对照) | mean −0.008 | mean −0.037 |
| Net-geo 选中轨迹穿盘的样本 | 68 | 68 |
| **argmin 翻转率(Net-sem 换选)** | **57.4% (39/68)** | **73.5% (50/68)** |
| 其中换选到"不穿盘候选" | 0 | 0 |
| 全部样本 argmin 一致率 | 71.1% | 68.4% |

**穿盘候选 cost 显著抬高、不穿盘候选基本不变**——网络确实只从标签学到了"这片平地危险",且效应集中在穿盘轨迹上(见 `figures/eval_cost_delta_hist_D0_vs_D1.png` 与 `_D0_vs_D1s.png`,穿盘分布整体右移)。

### 4.3 翻转分析:为什么没有"换选到不穿盘候选"?

对 oracle(D1s 的真实标签 argmin)做同样分析:68 个 Net-geo 选中穿盘的样本中,**oracle 也只重排序(40/68),从不翻转到安全候选**。原因:这些样本的 5 条候选扇形覆盖水盘,不穿盘候选指向偏离 goal 的方向,goal 平方项使其代价平均高出穿盘最优 **+4.9**(中位 +3.1),即使 w_s=3.0 的惩罚也压不过。因此"不翻转到安全候选"是任务构型(goal 主导)的性质,不是网络没学到;**网络的重排序行为(57%/74%)与 oracle(59%)一致甚至更强**,说明蒸馏是到位的。

### 4.4 可视化

- `figures/scene0_costmap_poses.png`:几何 costmap + 65 帧位姿
- `figures/puddle_location.png`:水盘选址(平地、避开树木)
- `figures/eval_traj_grid_D0_vs_D1.png`、`..._D0_vs_D1s.png`:9 个典型样本,几何 costmap 底图 + 红盘 + 候选轨迹(橙=穿盘,青=不穿盘),▼=Net-geo 选中,▲=Net-sem 选中,标题给出两组预测 cost 向量与 argmin
- `figures/eval_cost_delta_hist_D0_vs_D1.png`、`..._D0_vs_D1s.png`:Δcost 分布(穿盘 vs 不穿盘)

## 5. 结论

1. **命题成立**:仅改训练标签(深度输入不变),fine-tune 后的 YOPO 网络给穿越语义危险区的候选轨迹显著更高 cost(Δ mean +1.2 ~ +2.3,约为候选 cost 的 10%~30%),且效应特异(不穿盘候选 Δ≈0)。
2. **轨迹选择确实改变**:Net-geo 选中穿盘轨迹的样本中,57%(w_s=0.8)~ 74%(w_s=3.0)被 Net-sem 换选,与标签 oracle 的重排序行为一致;语义权重越强,翻转越多。
3. 行为改变的形态是"在穿盘候选间重排序";要看到"彻底绕开水盘",需要让候选扇形中存在与 goal 方向兼容的安全候选,或更强的语义代价(水盘 clip 到 1.0 后仍弱于树木障碍的 sdf 峰值 ~15)。

## 6. 局限

- 人工圆盘代替 VLM 语义标注:形状、位置、权重都是手设的,未验证 VLM 标注的几何/语义不确定性。
- 单场景 65 帧、6500 样本,结论外推到多场景/大规模需谨慎。
- 穿盘样本仅 164/6500(2.5%),语义信号在训练集中稀疏;argmin 一致率 ~70% 说明两网络在无关样本上也有训练噪声级的分歧。
- IPOPT 局部最优噪声(0.08% 候选)给标签配对带来轻微扰动。
- 语义代价与几何代价共用一条 total=costmap+control+goal 的通道,权重平衡未调。

## 7. 复现

```bash
cd yopo-vlm-sys2/demo_2b
PY=/home/admin0/YOPO-Rally-Whole/YOPO-Rally/.venv/bin/python
$PY step1_gen_tiff.py          # 点云→GeoTIFF(band2=dip, band3=roughness)
$PY step2_visualize_scene.py   # costmap+机位图
$PY step4_label.py D0 100      # D0 打标(先打标 D0,step2b 依赖其结果选址)
$PY step2b_pick_puddle.py      # 选水盘→puddle.txt
$PY step3_speedtest.py         # 测速(可选)
$PY step4_label.py D1 100      # D1: w_s=0.8, 盘内 clip
$PY step4_label.py D1s 100 3.0 noclip   # D1s 消融: w_s=3.0, 不 clip
OPENCV_IO_ENABLE_OPENEXR=1 $PY step5_train.py D0    # 各约 15 s
OPENCV_IO_ENABLE_OPENEXR=1 $PY step5_train.py D1
OPENCV_IO_ENABLE_OPENEXR=1 $PY step5_train.py D1s
OPENCV_IO_ENABLE_OPENEXR=1 $PY step6_eval.py D0 D1
OPENCV_IO_ENABLE_OPENEXR=1 $PY step6_eval.py D0 D1s
```
