# Idea：语义通道 Dropout —— 让双系统的"慢"与"不可靠"可训练

> 日期：2026-12-13
> 定位：独立机制创新点（candidate contribution），供方案 3 使用，但思想可独立成立
> 一句话：**把"VLM 语义信息可能迟到、缺席、不可信"这件事，从部署时的意外，变成训练时的常态。**

## 1. 它要解决的真问题

双系统架构（快 System-1 + 慢 System-2）有一个被普遍回避的结构性矛盾：

```
快系统 10Hz 需要输入 ──► 慢系统 0.2s 才能给一次
                              │
                    而且慢系统随时可能：迟到 / 掉线 / 报错 / 幻觉
```

现有工作的答案都不理想：

- **假设慢系统永远在线**（DualVLN、LightNav-0 等）：部署时慢系统一抖，快系统拿到过期/缺失信息，行为未定义
- **慢系统缺席就停车/降级到保守策略**：安全但功能残废
- **外挂式（CSRA 决策层）**：快系统根本不依赖慢系统输入，天然免疫——但代价是语义只能在线性加法层面影响决策，表达力受限

**语义通道 Dropout 给出第四种答案：让网络在训练时就反复经历"语义信息在/不在"两种世界，学会两种行为模式，并能按信息可用性无缝切换。**

## 2. 机制（不是普通 dropout）

普通 dropout 随机置零神经元，目的是正则化、防止共适应。**这里的 dropout 是条件信息的 dropout，目的完全不同**——它是一对**配对监督**：

```
同一帧深度图、同一状态、同一候选扇区
                    │
        ┌───────────┴───────────┐
        ▼                       ▼
  ON 样本                      OFF 样本
  通道 = 语义真值(含噪声)        通道 = 全零
  标签 = 几何+语义代价          标签 = 纯几何代价
        │                       │
        ▼                       ▼
  网络学到：                  网络学到：
  "有语义信息时，              "没语义信息时，
   按语义调整决策"              退回纯几何老司机"
```

关键区别：**dropout 不是把通道置零后还逼网络拟合语义标签**（那是噪声，会让网络学平均行为），而是**连标签一起切换**——每种输入条件对应它该有的人间正道。这在本质上是用监督学习实现**条件策略**（conditional policy）：

$$\pi(\tau \mid d, s, c) = \begin{cases} \pi_{\text{semantic}}(\tau \mid d, s, c) & c \neq \mathbf{0} \text{（语义在线）} \\ \pi_{\text{geo}}(\tau \mid d, s) & c = \mathbf{0} \text{（语义缺席）} \end{cases}$$

一个网络，两种模式，输入条件决定模式——不需要任何运行时开关。

## 3. 得到的三个性质

### 3.1 优雅降级（graceful degradation）
VLM 掉线/超时 → 通道置零（valid=0）→ 网络行为**自动**退化为 baseline YOPO。不是工程上的 if-else 切换，是网络学出来的内生行为——没有切换逻辑，就没有切换 bug。

### 3.2 在线增强（online enhancement）
VLM 在线 → 通道填入语义（连**训练时没见过的危险类型**都行，只要 VLM 能报）→ 同一网络立刻表现出语义感知行为。**升级慢系统不需要重训快系统**——换个更强的 VLM，快系统行为自动变好。这把"双系统"从静态耦合变成了热插拔。

### 3.3 与 CSRA 叙事无缝兼容
- 降级后的行为 = 纯深度 YOPO = 本来就有的安全下限 → "系统降级仍安全"从口号变成可测的验收指标（OFF 行为 ≡ D0 行为，统计检验）
- 语义在线时的增益 = 相对下限的**增量** → 校准的对象清晰：校准的是"通道噪声多大声誉损失"而不是"系统会不会死"

## 4. 学术血脉与差异定位（写 related work 用）

这个机制不是凭空来的，但有明确的差异点：

| 相关工作 | 相似处 | 差异 |
|---|---|---|
| Classifier-free guidance（扩散模型） | 条件 dropout 训练 | CFG 为推理时在条件/无条件间**插值调强度**；我们为**存在性切换**（在/不在），不做插值 |
| Goal-conditioned RL 的 goal dropout | 条件缺失训练 | 目标缺失是退化情形；我们的语义缺失是**常态运行模式**之一 |
| 多模态融合的 modality dropout | 防单模态过依赖 | 他们为正则化；我们为**获得两种定义良好的行为模式**，且 OFF 模式有独立标签监督（不是拟合同一标签） |

最后一条是真正的差异：**模态 dropout 通常是"置零但标签不变"（逼网络鲁棒）；我们是"置零且标签切换"（教网络另一种正确行为）**。一个为鲁棒，一个为双模式——这是方法上可以被引用的小创新点。

## 5. 可证伪的预测（怎么知道它真的work了）

1. **分离度假设**：验证集上，ON 样本的预测接近语义标签、OFF 样本接近几何标签，两者距离显著大于训练噪声 → 证明学到的是双模式而非平均行为
2. **插值盲区**：通道填全零 vs 通道缺失（不喂）行为应一致；通道填随机噪声时行为应退化但不崩溃（噪声注入训练保证）
3. **热插拔预测**：换用不同质量的风险源（GT 通道 / VLM 通道 / 人工噪声通道），安全指标应随通道质量单调变化、存活指标不变 → 证明网络确实在"读通道"而不是"背通道"

## 6. 一句话版本（可直接放论文）

> We train the planner with *semantic-channel dropout*: paired supervision in which the semantic risk channel is either populated (paired with risk-aware labels) or zeroed (paired with geometry-only labels), yielding a single network that natively switches between semantics-enhanced and gracefully-degraded behavior according to the availability of the slow system — no runtime switching logic required.
