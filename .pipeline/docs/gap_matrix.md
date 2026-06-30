# Gap Matrix — Multi-View Consistent Editing on ChordEdit

主题:在 ChordEdit(单步低能量输送图像编辑)基础上实现多视角一致编辑。
语料:`.pipeline/literature/multiview-consistent-editing/`(28 篇,均已 OCR)。

## 关键维度对比

| 方法 / 工作 | 编辑步数 | 一致性机制 | 3D 表征 | 是否免训练 | 速度 |
|---|---|---|---|---|---|
| **ChordEdit (基线)** | **单步 (sd-turbo)** | 无(逐图独立) | 无 | 是 | **极快** |
| **RL3DEdit (2603.03143, 2026) ⚠️最强竞品** | **多步去噪 (6–12 步, FLUX-Kontext);"single-pass"指无迭代 3D 优化循环、M 视图联合一次编辑** | RL(GRPO)+ VGGT 几何奖励(置信图/位姿误差)把编辑器微调到 3D 一致流形 | 通用(可重建 3D) | **否(需 RL 微调)** | 较快(比迭代法快 ~2×,但每图仍 6–12 步) |
| Correspondence Guidance (2511.22228, 2025) | 多步 (guidance over denoising) | 对应点一致性损失,去噪过程引导 | NeRF/3DGS 通用 | 是 | 慢(需完整去噪轨迹) |
| GaussCtrl (2403.08733, 2024) | 多步 (ControlNet+inversion) | 深度条件 + 跨图 latent attention,批量同时编辑 | 3DGS | 是 | 中 |
| ViCA-NeRF (2402.00864, 2024) | 多步 (IN2N 风格) | 深度对应 + latent 对齐,关键视图传播 | NeRF | 是 | 中(比 IN2N 快 3×) |
| View-Consistent 3DGS (2403.11868, 2024) | 多步 | 跨视图正则 | 3DGS | 部分 | 中 |
| DATENeRF (2404.04526, 2024) | 多步 | 深度感知 + inpainting 传播 | NeRF | 是 | 中 |
| 视频一致编辑 (FLATTEN / Video-P2P / FreeMask / DFVEdit) | 多步 | 光流/跨帧注意力/mask | 无(时序) | 多为是 | 中-慢 |

## ⚠️ 竞品警示:RL3DEdit (2603.03143, 2026)

补充检索发现 RL3DEdit(AMap/Alibaba,2026-03):用 GRPO 强化学习,以 3D 基础模型 VGGT 的
置信图与位姿估计误差作为奖励,把 2D 编辑器(FLUX-Kontext)微调到 3D 一致流形,把 M 个视图
联合一次编辑出多视角一致结果。

**⚠️ 澄清 "single-pass" 语义(2026-06-29 核实 OCR 原文):**
RL3DEdit 的 "single-pass" **不等于单步去噪**。它指**省去了 IN2N 式的迭代 3D 优化循环**——
把 M 个视图同时喂给编辑器做一次"联合编辑"。但其 FLUX-Kontext 骨干**每张图仍跑 6–12 步去噪**
(原文 line 596–598/839:推理 12-step pass;探索 6/12-step)。因此 RL3DEdit **仍是多步去噪**,只是没有外层迭代。
→ **ChordEdit 的"真·单步去噪"(sd-turbo 一步)依然是与 RL3DEdit 的硬性速度差异。**

**与 ChordEdit 路线的关键差异(=仍存在的差异化空间):**
- **步数**:RL3DEdit 每图 6–12 步去噪;ChordEdit **1 步**。→ "真·单步去噪 + 多视角一致"仍空白。
- **训练**:RL3DEdit **需要 RL 微调**(GRPO);ChordEdit 是**免训练 transport**。→ "免训练单步多视角一致"仍空白。
- **骨干**:RL3DEdit 基座是大型 **FLUX-Kontext**;ChordEdit 是更轻的 **sd-turbo low-energy transport**。
- **一致性来源**:RL3DEdit 用 RL **隐式**学(VGGT 奖励塑形);没有显式利用对应关系/transport 几何。→ "把 VGGT 几何先验作为**推理时显式约束**注入 transport"是新角度,可免 RL 训练。

## 已识别研究空白 (Gaps,已按 RL3DEdit 更新)

**Gap 1 — 一致性机制(除 RL3DEdit 外)全部假设"多步去噪轨迹"。**
现有多视角一致方法(尤其最接近的 2511.22228 correspondence guidance)依赖在**去噪轨迹上施加梯度引导**或 inversion/attention 注入。ChordEdit 是**单步**transport,没有可供逐步引导的长轨迹 → 现有一致性手段无法直接迁移。**这是核心技术挑战,也是创新空间。**

**Gap 2 — "真·单步去噪 × 多视角一致 × 免训练"象限仍空。**
RL3DEdit 虽快(无迭代循环),但**每图仍 6–12 步去噪 + 需 RL 微调**。
真正空白是同时满足:**单步去噪(sd-turbo)+ 多视角一致 + 免训练/免微调**——
这正是 ChordEdit transport 路线相对 RL3DEdit 的差异化定位。

**Gap 3 — low-energy transport 的跨视角耦合未被研究。**
ChordEdit 的 low-energy transport 公式针对单图。如何在 transport 目标中显式编码跨视角对应约束(例如共享/耦合的 transport 方向、对应点的 latent 对齐)是开放问题。

**Gap 4 — 缺少单步多视角编辑的评测协议。**
现有评测多为 NeRF/3DGS 重建后的渲染一致性(CLIP 方向一致性、重投影误差);针对"单步 2D 多视角编辑"本身的一致性 benchmark 尚不明确。需要定义/复用合适的协议(可借 PIE-Bench + 多视角数据集如 IN2N scenes、Mip-NeRF360)。

## 候选切入角度(供 ideation 参考)

- **A. One-step correspondence-coupled transport**:把 2511.22228 的对应点一致性思想从"去噪轨迹引导"改造为"单步 transport 内的对应点 latent 对齐 / 耦合 transport 方向"。
- **B. Cross-view attention 注入到 ChordEdit 的 UNet**:借 GaussCtrl 的批量跨图注意力,但保持单步推理。
- **C. Anchor-view 传播**:编辑 1-2 个关键视图,用对应关系一步传播到其余视图(ViCA-NeRF 思路 + ChordEdit 速度)。
- **D. 免训练 VGGT 引导的 transport(对标 RL3DEdit)**:借 RL3DEdit 的"VGGT 可验证 3D 一致性"洞见,但**不做 RL 微调**,而是把 VGGT 置信/几何先验作为**推理时**对 ChordEdit transport 方向的显式约束/校正。卖点:无需训练、更轻骨干、单步。

## 备注
- Semantic Scholar 在本次检索中被限流 (429);语料以 arXiv + OpenAlex 为主,已覆盖三个方向。如需补充 instruct-pix2pix / Instruct-NeRF2NeRF 原文可后续追加。

## 二轮 Survey 增量 (2026-06-29)——围绕 H6/CoT 方向 (+18 篇,语料 50 篇)
覆盖三方向：① 迭代/共识式 3D 编辑(IN2N 2303.12789, EditSplat 2412.11520, Gaussian Grouping, 3DGS)；② 推理时 verifier/reward 引导 + self-refine/self-consistency(Self-Refine 2303.17651, 推理时缩放 2503.19385/2505.23614/2601.15808, 自精修采样 2601.18577, 潜空间 reward 搜索 2603.14526)；③ 前馈 3D 基础模型作验证器(VGGT 2503.11651, DUSt3R 2312.14132, MASt3R 2406.09756 + 两篇综述)。

### 新确认的研究空白（强化 theory_notes §3c/§3d）
- **G1 — 推理时验证器引导用于多视角一致编辑**:推理时缩放/verifier-guided sampling 大量用于"提升单图质量/对齐 reward"，但**几乎无人**把它用作**跨视角一致性**的 step-level 验证器。RL3DEdit 用 VGGT 作训练时结果奖励——把 VGGT 作**推理时步级验证器 + 单调接受/早停**驱动迭代编辑，是空白象限。
- **G2 — Self-Refine/Self-Consistency 的"视觉跨视角"版本**:Self-Refine/inference-scaling 多在 NLP/单图/视频时间维；**跨视角空间一致**的自精修(anchor-propagate + 共享噪声 + 局部 critique)未见。直接支撑 H6 v2 的差异化。
- **G3 — 免 3D 表征的共识聚合**:IN2N/EditSplat 用 NeRF/3DGS 作共识聚合器(慢、需 per-scene 优化);用前馈 VGGT 做**免重建**的推理时共识仲裁，无人做。
- **结论**:H6（visual-CoT 迭代一致 + VGGT 步级验证器 + 免训练免重建）落在 G1∩G2∩G3，差异化清晰；最大风险是 reviewer 对标 IN2N IDU——须强调 single-step editor + 推理仲裁 + 免训练。

## 三轮 Survey 增量 (2026-06-30)——围绕"演化后的双轴贡献"(+13 篇下载，6 篇高相关，语料 62 篇)
覆盖四方向：① 免训练跨视图/参照注意力；② 跨视图身份/语义一致性度量；③ 单步/少步编辑 + proximal/renoise 精修；④ 一致性-保真权衡 / OT 编辑理论。
（备注：Semantic Scholar 再次 429 限流，语料以 arXiv 为主；"cross-view" 关键词召回若干离题项——多视图聚类/场景补全/手语识别/前馈视图合成，已在 literature_bank 标 LOW。）

### ⚠ 新颖性警报与定位收紧（最重要）
- **FlowSlider (2604.02088, 2026, 免训练)**：把 **FlowEdit 的 update 分解为 fidelity 项(源条件稳定器,保身份/结构) + steering 项(驱动语义跃迁)**，并称**两项近似正交**，只缩放 steering 项即可稳定控制编辑强度。⇒ 这是我们"保真-编辑强度分解 / proximal 强度旋钮"的**单图先到版本**。**定位影响**：单图内的 fidelity/steering 正交分解**不能再当我们的新颖点**；我们的新颖必须牢牢落在**多视角**：cross-view attention 锁 mode + trust-gated 几何投影 + **ModeCons 语义轴** + 多视角 ceiling 刻画。proximal-refinement 强度控制要定位为 FlowSlider 思想的**多视角一致**对应物（引用并区分）。
- **SAM-Flow (2606.06228, 2026, 免训练)**：source-anchored masked flow，明确批评"全局 latent 编辑"，做**局部/掩码**编辑保背景。⇒ 与我们 trust-gated **局部**耦合同源动机（都反对全局），但仍是**单图背景保持**，无多视角。需引用为"localized training-free editing"近邻并区分（我们 localize 的是跨视角耦合而非单图编辑区）。
- **FusionEdit (2602.08725, 2026, 免训练)**：注意力调制 + **软 mask**（批硬 mask 边界伪影）。⇒ 与我们 trust-gate 软门控 + cross-view attention 同构件，但单图。
- **结论**：单图免训练编辑空间 2026 极度拥挤，且 fidelity/steering 分解、软 mask 局部化、注意力调制**都已有单图版**。**我们唯一稳固的护城河 = MULTI-VIEW**：(i) cross-view attention 作 mode-lock（4/4 场景 ModeCons↑）、(ii) trust-gated 几何投影 P_C、(iii) ModeCons 双轴 + 几何/语义正交、(iv) "convincing 细节天然逐视角→全构图锁封顶保真"的多视角 ceiling、(v) 适用边界=编辑语义跳跃。

### 新确认/强化的空白
- **G4 — 多视角的 fidelity/steering 强度控制**：FlowSlider 在单图做正交强度滑块；**跨视角一致**地缩放编辑强度（我们的 prox t_end / η，且经 cross-view attention 保持 mode 一致）无人做。
- **G5 — 语义 mode 一致性度量(ModeCons)**：现有多视角编辑评测几乎只测几何/重投影或 CLIP-dir；**跨视角身份/编辑-mode 一致性的特征级度量**（DINO/CLIP 余弦）作为一致性主轴未被确立（DINO-Tracker 2403.14548 仅提供特征/对应背景）。
- **G6 — proximal/renoise 作多视角一致放大器**：ReNoise(2403.14602)/FlowSteer(2511.18834) 在单图/少步做 renoise 精修；把 proximal refinement 经 cross-view attention 用作**多视角一致的语义放大器**（我们 prox06 4/4 场景最高 ModeCons）是新用法。
