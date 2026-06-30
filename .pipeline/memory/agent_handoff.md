# Agent Handoff

## 当前阶段: experiment 重开（评估体系已重建并验证）；publication 暂缓

> ⚠️ **重要更正（2026-06-29）**：此前"15.77% 一致性提升 / 各项指标达到预期"的结论**作废**——它基于不可靠的 Farneback warp-L1 指标。用户指出定性结果仍很不一致。已重建评估并验证，真实结论见下。

## Survey & Ideation 产出 (2026-06-29)
- 语料: `.pipeline/literature/multiview-consistent-editing/` — 28 篇论文。
- 决策：**I1 CorrChord** + **I2 VGGT-Guided** 联合路线。

## 评估体系重建 (2026-06-29)——已对齐 RL3DEdit 并验证
- **弃用** Farneback warp-L1（不可靠：在大基线、独立生成图上数值无意义）。
- **新指标**（`metrics_mvc.py` + 重写的 `evaluate.py`），对齐 RL3DEdit(arXiv:2603.03143)：
  - **Ph-Loss**：光度重投影 L1 = VGGT 深度 + transforms.json GT 位姿（OpenCV 约定，全局尺度对齐）。越低越一致。
  - **CLIP-directional**：编辑保真度。越高越好。
- **指标验证**（`test_phloss_window.py`）：未编辑 GT 真图 Ph-Loss floor 随基线收窄而降——连续帧[1,2,3,4] floor=**0.0894**(valid_frac 0.93) ≈ RL3DEdit 报告的 0.076 → 实现正确。大基线[1,11,21,31] floor=0.17(valid_frac 0.57) 是视角间距伪影，已弃用。

## 当前真实结果（窗口 [1,2,3,4]）
| 配置 | Ph-Loss↓ | CLIP-dir↑ | Time(s) |
|---|---|---|---|
| Original (GT floor) | 0.0894 | — | — |
| Baseline（独立编辑）| 0.2240 | 0.1375 | 0.81 |
| CorrChord (Coupled) | 0.1842 | 0.1187 | 1.22 |
| CorrChord + VGGT | **0.1647** | **0.1414** | 34.84 |

**诚实结论**：① 独立编辑严重不一致(0.224 ≈ 2.5×floor)，印证肉眼观察；② 纯耦合提升一致性(−18%)但损害保真度(CLIP-dir −14%，过度平均)；③ VGGT 引导 Pareto 占优(一致性最佳 0.165 / 保真最高 0.141)但慢 35×；④ **best 仍 ≈1.85×floor，方法尚未"真正一致"**。

## 理论理解 (2026-06-29)
- 读了 **FlowEdit**(2412.08629) + **DNAEdit**(2506.01430) + **ChordEdit 本体**(2602.19083) 全文；摘要入 `.pipeline/docs/paper_digests.md`。
- 新建 **`.pipeline/docs/theory_notes.md`**（活文档）：统一框架 `u_hat ≡ V^Δ = V^tgt−V^src`；诊断不一致根因 = (a)逐视角独立噪声 +(b)目标 mode 自由；候选机制 H1–H6。
- ChordEdit 真实目标 = Benamou–Brenier 动态 OT + Chord Control 时间低能平滑（§1c）；逐项与 FlowEdit 对照：共享差速度+噪声平均，ChordEdit 独有时间平滑(3)+显式OT(4)。
- **H6 v1 实测发散**（§3d）：anchor-propagate latent blend + cleanup denoise，根因=cleanup 逐视角独立重生成。CoT 视角给出修法→**H6 v2**：共享 warp 噪声(self-consistency) + 局部 targeted refine(self-refine) + 单调接受/早停(process verifier)。

## 二轮 Survey (2026-06-29)：+18 篇 → 语料 50 篇
- 三方向：迭代/共识 3D 编辑 / 推理时 verifier+self-refine / 前馈 3D 基础模型。新入库含 IN2N, EditSplat, Self-Refine, VGGT, DUSt3R, MASt3R, 多篇推理时缩放。
- gap_matrix 新增 G1(推理时验证器用于多视角一致)/G2(跨视角 self-refine)/G3(免重建共识聚合)——H6 落在 G1∩G2∩G3。

## 下一步活跃任务
- **暂缓写作。** 优先 **H1：对应共享噪声** `N_j=warp_{i→j}(N_i)`——验证根因(a)、近零成本。在 evaluate.py 加 `shared-noise` 配置行对比。详见 theory_notes §3。
- 后续：H4 锚点 mode 广播 / H2 DNA 流形对齐 / H3 MVG η 旋钮。

## 环境备注
- 用 Docker `chordedit-vggt` 运行；命令模板：
  `docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=4 -w /app -v "$(pwd)":/app chordedit-vggt python3 evaluate.py`
- GPU 4/5/6 空闲（0–3,7 占用）。CLIP 需 `use_safetensors=True`。

## 2026-06-30 — 三轮 Survey 交接（Conductor → Ideation/Writer）
- 语料 50→**62 篇**（+13 下载，6 高相关；pdfminer OCR）。覆盖：免训练跨视图/参照注意力、跨视图一致性度量、proximal/renoise 精修、一致性-保真/OT 编辑。
- **新颖性警报（gap_matrix 三轮增量）**：FlowSlider(2604.02088) 已在**单图**做 fidelity/steering 正交分解 + 强度滑块；SAM-Flow(2606.06228)/FusionEdit(2602.08725) 已有单图 localized/软-mask/注意力调制免训练编辑。⇒ **护城河收紧到 MULTI-VIEW**：cross-view attention mode-lock + trust-gated 投影 + ModeCons 双轴 + 多视角 ceiling + 适用边界。写 related work 必须引用并区分这三篇。
- 新空白 G4(多视角强度控制)/G5(ModeCons 语义轴)/G6(proximal 作多视角放大器)。
- 待办：精读 FlowSlider/SAM-Flow/FusionEdit 全文做逐点 differentiation 表（related work 用）；可作为 baseline 候选（单图版对照多视角版）。
