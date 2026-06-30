# Related-Work Differentiation — 2026 Training-Free Editing Neighbors
_2026-06-30 · 三轮 survey 精读产出 · 供 related work / rebuttal / baseline 选型_

**背景**：三轮 survey 发现 2026 单图免训练编辑空间极度拥挤，且我们方法的若干**构件**（保真/编辑强度正交分解、软-mask 局部化、注意力调制）都已有**单图先到版**。本表逐点区分，结论：**我们唯一稳固护城河 = MULTI-VIEW**。三篇都是 single-image、无任何跨视角一致性。

## 逐篇对照

### FlowSlider (arXiv 2604.02088, 2026, training-free) — 最高重叠警报
- **设定/骨干**：单图 **连续编辑强度滑块**；Rectified Flow / **FlowEdit**（多步）。
- **核心**：把 FlowEdit 的 update 分解为 **fidelity 项**（源条件稳定器，保身份/结构）+ **steering 项**（驱动语义跃迁）；几何分析 + 经验测量证**两项近似正交**；只用标量 s 缩放 steering 项、固定 fidelity 项 → 稳定强度控制（s=1 即 FlowEdit）。
- **与我们的重叠**：fidelity/steering 正交分解 + 缩放编辑强度 = 我们"编辑强度旋钮（proximal t_end / detail-η）"的**单图先到版**。
- **我们的区分**：
  1. **多视角**（FlowSlider 完全单图）。我们的"正交"是**几何 Ph ⟂ 语义 ModeCons 两条一致性轴**，不是单图内 fidelity⟂steering。
  2. 骨干是**单步 SD-turbo**（FlowSlider 多步 Rectified Flow）。
  3. 我们的强度控制经 **cross-view attention 保持跨视角 mode 一致**——单纯缩放在多视角下会各视角发散（正是我们 detail-η 破锁的负结果）。
- **动作**：related work 必引并明确"单图强度分解先到，我们贡献是其多视角一致对应物"；**候选 baseline**（把 FlowSlider 逐视角独立跑 → 展示其跨视角不一致）。

### SAM-Flow (arXiv 2606.06228, 2026, training-free) — 术语撞车，须显式区分
- **设定/骨干**：单图 **localized 编辑 + 背景保持**；differential-flow（FlowEdit 类）。
- **核心**：批评"全局 latent 编辑→背景泄漏"；用 SAM 取可编辑语义区，**只在区内做 differential velocity 更新、区外 anchor 冻结**；time-varying **source-anchored projection** + **动态软 mask** + transition region + temporal mask accumulation。
- **与我们的重叠**：反对全局编辑、做**软-mask 局部化 + source-anchored projection** = 与我们 trust-gated **局部**耦合 + P_C 投影**同动机同术语**。
- **我们的区分**：
  1. SAM-Flow localize 的是**单图内"编辑哪里"（前景 vs 背景）**；我们 localize 的是**跨视角"哪里耦合"（cycle-consistent 共视 support）**。
  2. 其 "source-anchored projection" 是单图把背景锚回源；我们 P_C 投影到**跨视角 warp-一致子空间**。
  3. 无任何多视角一致性。
- **动作**：related work 显式澄清"soft mask / source-anchored projection"在我们语境是**跨视角**而非单图背景保持，避免 reviewer 误判重复。

### FusionEdit (arXiv 2602.08725, 2026, training-free) — 构件同构、单图
- **设定/骨干**：单图 mask-based 编辑改进；批硬 binary mask 边界伪影。
- **核心**：从 target/source velocity 场的 **discrepancy map** 生成**自适应软 mask**；distance-aware latent fusion；**Disparity-aware Attention Modulation (DAM)**：把 unmasked 流的全局外观统计注入 masked 编辑路径。
- **与我们的重叠**：velocity-discrepancy 软 mask ≈ 我们 trust gate（FB/conf 软门控）；attention modulation ≈ 我们 cross-view attention。
- **我们的区分**：
  1. 软 mask 分的是**单图 编辑区 vs 背景**；我们门控**跨视角耦合**。
  2. DAM 在**单图内** unmasked→masked 注入外观；我们 cross-view attention 跨**视角**共享 K/V 锁 mode。
  3. 无多视角。
- **动作**：引用为"soft-mask + attention-modulation 单图免训练编辑"近邻。

## 共同结论（护城河）
| 维度 | FlowSlider | SAM-Flow | FusionEdit | **Ours** |
|---|---|---|---|---|
| 多视角一致性 | ✗ | ✗ | ✗ | **✓ 核心** |
| cross-view attention 锁 mode | ✗ | ✗ | 单图 DAM | **✓ 跨视角 KV 共享** |
| 软-mask/trust 局部化 | ✗ | ✓ 单图 | ✓ 单图 | **✓ 跨视角耦合门控** |
| source-anchored projection | ✗ | ✓ 单图背景 | ✗ | **✓ warp-一致子空间 P_C** |
| 保真/强度正交分解 | ✓ 单图 | ✗ | ✗ | **✓ 多视角一致(prox/η)** |
| 语义 mode 一致性度量(ModeCons) | ✗ | ✗ | ✗ | **✓ 新指标** |
| 几何/语义双轴 + 多视角 ceiling | ✗ | ✗ | ✗ | **✓** |
| 骨干 | 多步 RF | 多步 flow | 多步 | **单步 SD-turbo** |

**一句话定位**：单图免训练编辑的"软 mask / 局部化 / 保真-强度分解 / 注意力调制"四件套 2026 均已被单独提出；我们的贡献不是这些构件本身，而是**把它们抬到多视角**——cross-view attention mode-lock + trust-gated 几何投影 + ModeCons 双轴 + "convincing 细节天然逐视角 ⇒ 全构图锁封顶保真"的多视角 ceiling + 适用边界=编辑语义跳跃。

**Baseline 选型建议**：FlowSlider / SAM-Flow / FusionEdit 三者**逐视角独立运行**作为"强单图免训练编辑"对照组，预测其 ModeCons 低于我们（mode 跨视角发散）——直接量化多视角贡献。
