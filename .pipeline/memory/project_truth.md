# Project Truth
_最后同步：2026-06-30（/omp:sync；+4场景泛化 + 三轮survey/differentiation + 求解器消融(CG默认)）_

> **工具链**：所有机制统一在根目录 `compare.py`（命名 Recipe，多场景，`--methods all` 全扫，`--solver-bench` 求解器评估）；旧 h6_*.py 归档 `experiments/`。
> **泛化已验证**：双轴规律(xview升ModeCons/prox06最高ModeCons/combo_p1最低Ph/TGC降ModeCons) 在 bear/face→Einstein/person→Superman/fangzhou→clown **4/4 复现**；适用边界=编辑语义跳跃(bear石像→野熊最严苛、人→人物几乎无保真代价)。
> **求解器**：(★) 投影类 recipe(γ=50) 默认 **symmetric CG @30**（Prop1 SPD，矩阵-free，warp伴随用autograd vjp）——4场景一致更优(directed Jacobi 常停滞且过平滑掉CLIP；CG保真更好、真收敛)；PCG对角=负结果；γ=1 recipe 保留Jacobi。directed-Jacobi 留作 ablation(tgc_p1_jac/prox06_jac)。
> **新颖性收紧**：三轮 survey 发现 FlowSlider(2604.02088)/SAM-Flow(2606.06228)/FusionEdit(2602.08725) 已在**单图**做 fidelity/steering分解·软mask局部化·注意力调制 → 护城河=**MULTI-VIEW**(见 related_work_differentiation.md)。

## 研究主题
Multi-View Consistent Image Editing built on ChordEdit (one-step low-energy transport)
窄象限：单步 × 无 MV 生成先验 × 几何接地(VGGT) × 免训练（training-free，全程坚持）。

## 当前阶段
experiment — 机制空间已基本穷尽并形成可发表的「特性刻画」；publication 待定位。
任务 5/5 完成 + TGC 成立 + H5 cross-view attention + COMBO + proximal-refinement 闭环。

## 已确认决策
- 2026-06-29 选定 I1 CorrChord（对应点耦合单步传输）+ I2（VGGT 推理时几何引导）联合路线。
- 2026-06-29 重建评估体系：弃 Farneback warp-L1，改 RL3DEdit 对齐的 **Ph-Loss(VGGT深度+GT位姿) + CLIP-directional**；窗口 [1,2,3,4]。
- 2026-06-29 新颖性核查后贡献重心移到**多视角耦合 OT 推导**（Prop 1 无条件唯一 / Prop 2 ℓ∞ 压缩）。
- 2026-06-30 频率分离/锚广播/置信门控/best-of-N 全部撞同一墙 → 转**去噪器层 mode 共享（H5 cross-view attention）**。
- 2026-06-30 引入 **ModeCons 指标**（跨视角 CLIP-image 特征余弦），补 Ph-Loss 对语义 mode 一致性盲区。
- 2026-06-30 确立**两条正交一致性轴**：几何重投影(Ph-Loss) vs 语义 mode(ModeCons)。TGC 改善前者、伤后者；cross-view attention 改善后者 → 可叠加。
- 2026-06-30 用 ChordEdit **自带 optional 组件 = proximal refinement（§4.3，target-only 单次去噪 = 本仓 cleanup/_pred_x0）** 作一致的保真恢复杠杆。

## 阶段进展摘要

### Survey
- 语料库 50 篇（两轮）。含 ChordEdit/FlowEdit/DNAEdit/RL3DEdit/IN2N/VGGT 全文 OCR。清单见 literature_bank.md，gap 见 gap_matrix.md。

### Ideation
- idea_board.json 评估 5 候选，选 I1+I2。理论见 theory_notes：`u_hat ≡ V^Δ=v_tgt−v_src`；不一致根因=(a)逐视角独立噪声+(b)目标 mode 自由；机制 H1–H6。

### Experiment
- tasks 1–5 完成（code survey / baseline / CorrChord / VGGT 引导 / 评估重建并验证，floor=0.089≈RL3DEdit 0.076）。
- **TGC（CRN + Trust-Gated Consensus）成立**：trust gate s=FB_mask×depth_conf^κ 只在 cycle-consistent 共视 support 上耦合 → 一致性几乎免费。T1 g1 = 0.130/0.227 Pareto 支配 shared-uniform；P1 投影到 1.09×floor 实证 P_C 命题。
- **场级机制全部撞墙（5 负结果）**：γ耦合 / η detail / FFT-band / H4 anchor-warp / conf-target gate / VGGT-conf gate / best-of-N —— 均受限于「源-warp 错配」：前景物体编辑后几何逐视角发散，warp W 来自源图无法跨 mode 对齐。VGGT 原生 conf 在所有角色不可用（gate ✗ / verifier ✗，测的是几何估计难度非编辑不一致）。
- **H5 cross-view attention（唯一逃逸口，training-free KV 共享）**：单步注入 self-attn 跨视角 K/V 共享。**Ph-Loss 仅 ~5%（0.177→0.168）但视觉明确锁 mode** → 暴露 Ph-Loss 对语义 mode 盲 → 催生 ModeCons 指标。
- **COMBO = xview(mode-lock) + TGC(geometry-lock)**：ModeCons 证实两机制正交且可叠加——TGC 耦合压 Ph 却降 ModeCons（糊≠对齐 mode）；xview 升 ModeCons；叠加两者皆得。
- **保真恢复（locked corner 去石化）**：detail-residual η 与 proximal-refinement 两条路线对比 → proximal refinement 胜（同保真下 ModeCons 远高）。但**强编辑必重构构图**（statue→wild grizzly 语义上把熊移出基座、cub 幻觉重现）⇒ "源构图锁" 与 "强目标编辑" 语义对立。

### Publication
- 暂缓，无草稿。可发表论点已成形：**training-free 单步场级多视角编辑对前景物体有原理性上限；cross-view attention 锁 mode + trust-gated projection 锁几何 + proximal refinement 一致地放大语义**，三者训练-free 叠加在两条一致性轴上做 Pareto 改进；ceiling A 被精确刻画（convincing 编辑细节天然逐视角，故全构图锁封顶保真）。

## 当前最佳实验结果（窗口 [1,2,3,4]，GT floor Ph-Loss=0.0894；指标 Ph-Loss↓ / CLIP-dir↑ / ModeCons↑）

**工作点矩阵（本 session，h6_combo）：**
- **B1 shared CRN（基线，最保真）**：0.1773 / 0.2362 / 0.9384
- **COMBO xview+T1 g2（均衡）**：0.1162 / 0.2080 / 0.9390 —— 比 TGC-T1 单独在 Ph 与 ModeCons 两轴同时更优
- **COMBO xview+P1 g50 eta0（最大一致+锁构图，但软/石化）**：0.0810 / 0.1257 / 0.9579 —— 熊回到原基座、各视角同姿
- **eta0.3（最佳"全锁"去软点）**：0.0952 / 0.1794 / 0.9469 —— 全锁封顶 ~0.18 CLIP
- **prox1@0.60（最佳"多视角一致强编辑"，构图被重构）**：0.1281 / 0.2007 / **0.9835**（史上最高 ModeCons，真实毛皮，Ph 优于基线）

**关键对照：**
- TGC 耦合升一致(Ph↓)但降 ModeCons（0.938→0.922→0.918）；xview 升 ModeCons（→0.953）；COMBO 兼得（证正交）。
- proximal-refinement vs detail-residual（同保真 ~0.20 CLIP）：prox1@0.6 ModeCons 0.9835 ≫ eta0.6 0.948。
- projected-detail（让注入细节也一致）：Ph 保持但 CLIP 仅恢复到 ≤0.16，劣于 plain → 实证 convincing 细节天然逐视角。
- 迭代 prox（2–3 次）过冲，Ph 爆（0.19/0.28）→ 单次更强 t_end 是正确形式。

**历史 Pareto（前轮）**：T1 g1(0.130/0.227 最佳均衡) — P1(0.098/0.134 保证一致但低保真)；shared 噪声严格 Pareto 支配 indep（CRN 是 TGC 基座，零成本）。

## 方向调整记录
- 2026-06-29 旧"15.77%改进"作废（坏指标）；评估体系重建对齐 RL3DEdit。
- 2026-06-29 贡献重心 系统/loop → 多视角耦合 OT 理论。
- 2026-06-30 再次扩展：从「场级耦合」单线 → 「**双轴一致性**（几何 Ph / 语义 ModeCons）× 双机制（projection + cross-view attention）+ proximal-refinement 保真恢复」的完整刻画。

## 风险 / 阻塞项
- **ceiling A 已精确刻画为原理性上限（非工程缺陷）**：convincing 编辑细节（毛皮/微纹理/逐视角光照）天然非多视角一致 → 任何强到能锁姿态的投影必杀掉它 → "全构图锁" 封顶 ~0.18 CLIP；强编辑必语义重构构图。这是论点不是 bug。
- **本轮全部 bear 单场景**：TGC / COMBO / proximal 结论均需 ≥1–2 个非 bear 场景验证泛化（防过拟合），尤其 ModeCons 与 prox@high-t_end 的构图重构边界。
- **H5 单步偏弱**：单步只给注意力一遍，SD-turbo self-attn 非为跨视角 KV 训练；ModeCons 增益真实但 Ph 增益弱。few-step 是否放大未验。
- **新颖性**：窄象限真实但单薄；RL3DEdit 已占"VGGT+快+cross-view attn"。立点 = 理论腿(Prop1/2 + P_C) + ModeCons 双轴刻画 + training-free 三机制叠加 + 负结果地图。
- 跨视角对应在遮挡/大视差/无纹理失效（双向光流校验部分缓解）；prox@high-t_end 有 cub 幻觉（ChordEdit 既有多模态失效）。
- 理论剩余真缺口（已收窄）：(i) latent vs pixel 域 warp 近似；(ii) 对称 Φ 精确最小化版块对角占优充分条件。见 theory_derivation §7。
