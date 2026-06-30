# Project Truth
_最后同步：2026-06-30T(/omp:sync 全量重建；5 路负结果收口 + wls_blue 暂定最佳 + frontier 钉死)_

## 研究主题
**Multi-View Consistent Image Editing built on ChordEdit**（one-step low-energy transport）。
窄象限（全程坚持）：**单步去噪 × 无 MV 生成先验 × 几何接地(VGGT) × 免训练(training-free)**。对标 RL3DEdit（VGGT+快，但需 RL 微调 42h）。

## 当前阶段
**experiment**（机制空间已穷尽并形成可发表刻画）→ **publication near-ready (0/2)**。tasks.json 主线 5/5 done。

## 已确认决策（decision_log，倒序）
- 2026-06-30 **暂定 `wls_blue` 为最佳工作点/deliverable**（用户拍板）：在视觉可一致(Ph≲0.09)档里保真最高(0.088/0.157/0.958，CLIP 胜启发式 conf-gate 27%)。"暂时"——不排除后续 few-step/重定位。
- 2026-06-30 **IRLS（编辑后残差偏置门）= 第 5 个收敛负结果**：保真高(0.124/0.219)但**视觉非常不一致**(用户判)。钉死 frontier：视觉一致需 Ph≲0.09→只能石化；保真机制停在 Ph~0.12→不一致。
- 2026-06-30 **Attention-Laplacian 无偏耦合 = 负结果**：warp 拉普拉斯换注意力亲和图拉普拉斯（目标域对应，无源-warp 偏置），同一 WLS/CG。P2 成立(32×32 锁几何 Ph→0.126)但**解 attention-Laplacian 视觉完全不一致**(冻结 A 弥散，solve 放大错配)；one-shot xview 才锁 mode。
- 2026-06-30 **auto-γ★ 标度校准 = 负结果**：mode-selection 方差压倒几何分歧，γ 不可逆方差校准（2/4 场景爆）。第三次撞同一墙。
- 2026-06-30 **WLS §6 有原则权重 = 净负结果**：逆方差+重投影偏置门视觉不胜启发式 conf gate。
- 2026-06-30 核实 ChordEdit $t$=OT 进度时间(假设 A3)，Remark(iii) defer 的 effective-duration 校准 → 多视角令 $\gamma$ 标度首次 load-bearing。
- 2026-06-30 投影类 recipe(γ=50) 默认 **symmetric-CG@30**（取代 directed-Jacobi；4 场景一致更优）。
- 2026-06-30 代码统一到根目录 **`compare.py`**（命名 Recipe）；旧 h6_*.py 归档 `experiments/`。
- 2026-06-30 双轴一致性确立：几何 **Ph-Loss** vs 语义 **ModeCons**；TGC 改善前者伤后者、cross-view attention 改善后者 → 可叠加(COMBO)。
- 2026-06-30 用 ChordEdit 自带 proximal refinement(§4.3, target-only) 作一致的保真恢复杠杆。
- 2026-06-29 选定 I1 CorrChord（对应点耦合单步传输）+ I2（VGGT 推理时几何引导）。
- 2026-06-29 重建评估：弃 Farneback warp-L1，改 **Ph-Loss(VGGT深度+GT位姿) + CLIP-dir**；窗口 [1,2,3,4]。
- 2026-06-29 贡献重心移到**多视角耦合 OT 推导**（Prop1 无条件唯一 / Prop2 ℓ∞ 压缩）。

## 阶段进展摘要

### Survey
语料 62 篇（三轮；含 ChordEdit/FlowEdit/DNAEdit/RL3DEdit/IN2N/VGGT 全文 OCR）。**新颖性警报**：FlowSlider(2604.02088)/SAM-Flow(2606.06228)/FusionEdit(2602.08725) 已在**单图**做 fidelity/steering 分解·软mask·注意力调制 → 护城河收紧到 **MULTI-VIEW**（见 related_work_differentiation.md，须引用区分）。

### Ideation
idea_board 评估 5 候选，选 I1+I2。理论(theory_notes)：`u_hat≡V^Δ=v_tgt−v_src`；不一致根因=(a)逐视角独立噪声+(b)目标 mode 自由；机制 H1–H6。

### Experiment（机制空间已穷尽）
- tasks 1–5 done（code survey / baseline / CorrChord / VGGT 引导 / 评估重建，floor=0.0894≈RL3DEdit 0.076）。
- **正向机制**：(1) **shared noise (CRN)** 严格 Pareto 支配 indep（mode-lock 基座，零成本）；(2) **TGC trust-gated projection** 锁几何(Ph↓)；(3) **cross-view attention (xview)** 锁 mode(ModeCons↑)；(4) **proximal refinement** 一致地恢复保真。三者 training-free 可叠加，在 Ph/ModeCons 双轴做 Pareto 改进。4 场景复现。
- **统一框架（wls_derivation.md）**：时间维(ChordEdit $c$)与跨视角(warp 邻居)并入**同一 WLS**，$HU=ac$($H=aI+L$, SPD)，symmetric-CG 解。
- **Attention-Laplacian（attention_laplacian_derivation.md，新）**：warp 耦合算子 → 注意力亲和图拉普拉斯（无偏对应）。one-shot xview = 解的第一次 Jacobi 迭代。
- **5 路负结果地图（5 次撞同一墙）**：① 场级 5 机制(γ/η/FFT-band/H4/conf-target) 撞「源-warp 错配」；② WLS §6 有原则加权不胜启发式；③ auto-γ★ 因 mode 方差压几何方差而失败；④ Attention-Laplacian solve（冻结 A 弥散，solve 放大错配→视觉不一致）；⑤ IRLS 编辑后残差偏置门（保真高但视觉不一致）。共同结论：**"更聪明的耦合/加权/门控"彻底穷尽；改形前景上一致-保真权衡是基本的**。
- **frontier 钉死**：视觉跨视角一致需 **Ph ≲ 0.09**（重耦合）；而 Ph≲0.09 在改形前景上只能靠平均/涂抹得到（**石化**，杀编辑）。任何保真机制(IRLS/attnLap/弱 gate)停在 **Ph~0.12 且视觉不一致**。**wls_blue(0.088) 是"视觉可一致"档里保真最高的点。**
- **VGGT 原生 conf 全不可用**（gate ✗/verifier ✗；测几何难度非编辑不一致）。

### Publication
暂无草稿。可发表论点已成形（见下"风险"末）。

## 当前最佳实验结果（窗口[1,2,3,4]，floor Ph-Loss=0.0894；Ph↓/CLIP↑/ModeCons↑）
- **crn 基线（最保真）**：0.177 / 0.236 / 0.938
- **tgc_t1（最佳均衡）**：0.130 / 0.227 / —（Pareto 支配 shared-uniform）
- **combo_xview_p1（warp 锁构图，软/石化）**：0.085 / 0.124 / 0.954
- **wls_blue（warp+WLS 权重）← 当前暂定最佳 deliverable**：0.088 / 0.157 / 0.958（视觉可一致档里保真最高；CLIP 胜启发式 conf-gate 27%）
- **prox1@0.60（最高 ModeCons，强编辑重构构图）**：0.128 / 0.201 / **0.984**
- **oneshot_xview_r32（最高 ModeCons-attn）**：0.169 / 0.226 / 0.962
- **attnLap_r32_lam20（attention 锁几何，P2 正向）**：**0.126** / 0.182 / 0.924

## 方向调整记录
- 2026-06-29 旧"15.77% 改进"作废（坏指标）→ 评估对齐 RL3DEdit。
- 2026-06-29 贡献重心 系统/loop → 多视角耦合 OT 理论。
- 2026-06-30 从「场级耦合」单线 → 「双轴一致性 × 三机制 + ceiling A」完整刻画。
- 2026-06-30 理论腿扩展：WLS 统一框架 + **两类耦合算子**（warp / attention-Laplacian）皆经 5 路负结果证不可破 ceiling A；wls_blue 暂定最佳 deliverable。

## 风险 / 阻塞项
- **ceiling A（原理性上限，非 bug）**：convincing 编辑细节天然逐视角 → 任何强到能锁姿态的投影必杀掉它 → 全构图锁封顶 ~0.18 CLIP；强编辑必语义重构构图。
- **核心未决已结案（视觉判据）**：attention/IRLS 等保真机制 Ph~0.12 均被用户判"视觉不一致"；wls_blue(0.088,石化但一致) 是视觉可一致档保真最高点。frontier 钉死 = ceiling A 从 5 机制确认。
- **下一步真正的 fork（改约束，非加 gate）**：(a) wls_blue 多场景固化为 deliverable；(b) few-step（放松严格单步，唯一可能改 regime 的未试杠杆）；(c) 转写作。
- **新颖性单薄**：窄象限真实但 RL3DEdit 已占"VGGT+快+cross-view attn"。立点 = 理论腿(WLS 框架+Prop1/2+两耦合算子) + ModeCons 双轴 + **5 路负结果地图** + ceiling A frontier 精确刻画。
- 跨视角对应在遮挡/大视差/无纹理失效；prox@high-t_end 有 cub 幻觉（ChordEdit 既有多模态失效）。
- **可发表论点**：training-free 单步多视角编辑统一为一个 WLS（时间+跨视角同精度融合，symmetric-CG）；提供 warp 与 attention-Laplacian 两类耦合算子；cross-view attention(one-shot) 是锁 mode 的唯一有效机制；**5 路负结果地图 + frontier 钉死**精确刻画"为何更聪明的耦合都不够"（改形前景一致-保真权衡基本，ceiling A）；wls_blue 是该 frontier 上保真最优的可一致工作点。
