# Orchestrator State
_最后同步：2026-06-30（/omp:sync；+4场景泛化 + survey + 求解器消融，投影默认CG@30）_

> **工具链状态（2026-06-30 重组）**：新规范运行器 = 根目录 `compare.py`（机制=命名 Recipe，多场景，已验证复现历史数字）；旧 h6_*.py 归档 `experiments/`（含负结果机制实现 + README）。`results/`/`.hf_cache/`/literature PDF/`*.log` 已 gitignore。下轮泛化验证直接 `compare.py --scene <非bear> --methods crn,combo_xview_p1,prox06 --source-prompt ... --target-prompt ...`。

## 全局进度看板

| 阶段 | 状态 | 完成/总计 | 备注 |
|------|------|----------|------|
| Survey | done | 50/50 | 两轮，含 ChordEdit/FlowEdit/DNAEdit/RL3DEdit/IN2N/VGGT 全文 OCR |
| Ideation | done | 5/5 | I1+I2 选定；机制 H1–H6 见 theory_notes |
| Experiment | active | 5/5 + 机制空间穷尽 | TGC 成 → 场级 5 负结果 → H5 cross-view attention → COMBO(双轴) → proximal-refinement 保真恢复。可发表刻画成形 |
| Publication | near-ready | 0/2 | 解锁：理论腿 + ModeCons 双轴 + 三机制叠加 + 负结果地图；待场景泛化 + 写作定位 |

## 当前活跃任务
- 机制探索已收口。**下一步三选一**：
  1. **泛化验证**：在 1–2 个非 bear 场景跑 COMBO（xview+P1 eta0 / xview+T1 g2）与 prox1@0.6，确认双轴正交 + Pareto 改进 + 构图重构边界非 bear 过拟合。
  2. **强化 H5**：few-step（2–4 步）放大 cross-view attention 是否把 ModeCons 增益变成 Ph 增益（注意略偏离严格单步）。
  3. **转写作/消融定位**：以 ModeCons 双轴 + 三机制（cross-view attn / trust-gated projection / proximal refinement）+ ceiling A 精确刻画为主线。
- 理论收尾：把 trust-support consensus≈外观保持 + P_C 投影 + ModeCons 双轴张力写进 theory_derivation。

## 最近完成任务（最近5条）
- proximal-refinement 保真恢复扫描（h6_combo，2026-06-30）— prox1@0.6=0.128/0.201/**0.984** 最高 ModeCons；强编辑必重构构图
- COMBO xview+TGC + ModeCons 指标（h6_combo，2026-06-30）— 两轴正交、可叠加、Pareto 改进
- H5 cross-view attention（h6_h5_xview，2026-06-30）— 单步弱(Ph ~5%)但视觉锁 mode
- best-of-N（VGGT conf 作 verifier，h6_bestofN，2026-06-30）— 负结果，conf 不预测一致性
- VGGT-conf gate / conf-targeted / H4 anchor（2026-06-30）— 场级机制负结果，确认源-warp 错配墙

## 决策点
- **是否继续此方向**：理论腿（Prop1 无条件唯一 + Prop2 ℓ∞ 压缩，数值验证）已立；本 session 又加 ModeCons 双轴刻画 + 三机制叠加 + 负结果地图 → 论点厚度显著提升。倾向继续转写作，但**须先补 ≥1 非 bear 场景**。
- **工作点取舍**：用户本轮明确「只接受 P1 g50 这档一致性」；但全锁封顶 ~0.18 CLIP（石化）。prox1@0.6 是"多视角一致强编辑"但重构构图。需用户拍板 deliverable 定位（锁构图-软 vs 一致强编辑-重构）。

## 下一步建议
- 先跑泛化验证（选项 1，最低风险、直接支撑论文），再据结果决定写作还是强化 H5。
- 写作主线建议：双轴一致性（Ph 几何 / ModeCons 语义）+ 三 training-free 机制 + ceiling A 精确刻画（convincing 细节天然逐视角）。
