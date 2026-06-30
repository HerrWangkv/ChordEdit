# Paper Digests — 基于真实 OCR 全文(2026-06-29)

格式:标题 → 核心方法 → 局限性 → 可突破点

## 基线:ChordEdit (本仓库, arXiv 2602.19083)
- **核心方法**:单步 low-energy transport 编辑。在 latent 空间估计一个"传输速度场" `u_hat`(对 noise 采样下 src-conditioned 与 target-conditioned UNet 预测求差),单步更新 `x = x_src + step_scale · u_hat`(见 `pipeline_chord.py:_run_edit / _u_estimate`)。基座 sd-turbo,n_steps 可为 1。
- **局限**:逐图独立,`u_hat` 只针对单图;跨视角之间没有任何耦合 → 同一编辑在不同视角下会漂移。
- **可突破点**:`u_hat` 是显式可操作的向量场 → 可在其上施加跨视角对应约束(这是单步方法独有的优势:不需要 unroll 去噪轨迹)。
- **真实优化目标(OCR 全文 2602.19083 已入库)**:① 全局 Benamou–Brenier 动态 OT(min ∫‖u‖²ρ，定义理想编辑场)；② 实际用 Chord Control 局部低能估计器 `Φ_t(u)=t‖u−û_{t-δ}‖²+∫‖u−R‖²` → 因果核平滑 `û_t=(t·R(t-δ)+δ·R(t))/(t+δ)`，`R=E[ΔQ]` 共享噪声 MC。`B_t` 线性映射使其 **backbone 无关**(ε/velocity/x0 通吃)。逐项与 FlowEdit 对照见 `theory_notes.md §1c`。

## RL3DEdit (arXiv 2603.03143, 2026) ⚠️最强竞品
- **核心方法**:GRPO 强化学习微调 FLUX-Kontext,以 VGGT 几何模型的置信图 rD/点置信 rP/位姿误差 rT 作为奖励,把编辑器拉到 3D 一致流形;M 视图联合一次编辑(无 IN2N 迭代循环)。
- **局限(已核实)**:
  1. **"single-pass" ≠ 单步去噪**:FLUX-Kontext 每图仍 6–12 步去噪(line 596–598/839)。
  2. **奖励黑客 / 细节坍塌**:3D 一致性在低频更易满足,RL 倾向优化成过平滑结果;SfM 奖励下模型会产出无纹理图来骗匹配(line 730–745)。需 anchor image 保住编辑质量。
  3. **需 RL 训练**(GRPO),数据/算力成本高(~2 天/组)。
- **可突破点**:把"VGGT 可验证 3D 一致性"的洞见从**训练时奖励**搬到**推理时显式约束**,避免奖励黑客与训练成本;用单步 transport 进一步拉开速度。

## Correspondence Guidance (arXiv 2511.22228, 2025)
- **核心方法**:免训练引导框架,在去噪过程中加"对应点应在编辑后相似"的一致性损失 Lc,引导去噪轨迹趋于跨视角一致;可搭配任意编辑器,支持稠密/稀疏多视角。
- **局限**:**慢** —— 需对去噪轨迹做梯度 unroll(line 349 "expensive unrolling related to computing gradients through the denoising"),且一次只编辑一张图(line 356)。
- **可突破点**:其对应点一致性思想若移植到 ChordEdit 单步 transport,可**免去轨迹 unroll**(单步只有一次更新)→ 一致性约束直接作用在 `u_hat` 上,极大降本。

## GaussCtrl (arXiv 2403.08733, 2024)
- **核心方法**:深度条件 ControlNet + 跨图 latent attention,批量同时编辑所有渲染图,再回灌 3DGS。
- **局限**:多步(ControlNet+inversion);依赖深度条件;面向 3DGS 重建管线。
- **可突破点**:其"跨图 attention 让所有视图互相看见"可作为单步 transport 的轻量一致性模块(角度 B)。

## ViCA-NeRF (arXiv 2402.00864, 2024)
- **核心方法**:深度对应做几何正则 + 2D diffusion latent 对齐;编辑关键视图后传播到全场景;两阶段。
- **局限**:面向 NeRF;多步;依赖 NeRF 深度。
- **可突破点**:anchor/关键视图传播范式 + ChordEdit 单步速度 = 角度 C。

## 理论基座:FlowEdit (arXiv 2412.08629, Technion) ⭐单步编辑的数学源头
- **核心方法**:免反演(inversion-free)、免优化、模型无关的文本编辑。Rectified flow 下 `dZ_t = V(Z_t,t)dt`,线性边际 `Z_t=(1-t)X_0+tX_1`。反演式编辑 image→noise(src)→image(tgt) 绕经高斯,传输代价高、模式混淆。FlowEdit 直接构造源→目标路径 `Z_t^FE = Z_0^src + (Z_t^tgt - Z_t^src)`,其导数即**差速度** `V_t^Δ = V^tgt(Z_t^tgt,t) - V^src(Z_t^src,t)`(差分抵消共享噪声 → "noise-free"、低代价、保结构)。实现上每步用**新独立噪声** `Ẑ_t^src=(1-t)X_0^src+t·N_t` 并对 `n_avg` 次预测求均值。
- **局限**:启发式、非严格最优传输;强结构保留在"大区域重改"时反成限制。
- **可突破点**:`V^Δ` 即 ChordEdit 的 `u_hat`(见 theory_notes)。FlowEdit 的 `N_t` 是**逐步独立噪声**——多视角下若令 `N_j = warp_{i→j}(N_i)`(对应共享噪声),可直接消除一致性问题的来源(a)。

## 理论基座:DNAEdit (arXiv 2506.01430, 2025) ⭐噪声域对齐 + 可调引导
- **核心方法**:RF 编辑。① **Direct Noise Alignment (DNA)**:反演时 Euler 用 `v_θ(Z_{t+1})` 近似 `v_θ(Z_t)` 导致**漂移/累积误差**(latent 偏离模型流形)。DNA 在**噪声域**直接精修高斯噪声,用速度差 `Δv_t = v_t^linear - v_θ(Z_t^*,ψ^src)` 更新 `S_t = S_{t+1}+Δv_t·σ_{t+1}`,使每步 latent 留在流形上、可近精确重建。② **Mobile Velocity Guidance (MVG)**:用**演化**参考轨迹 `Z^mvg`,混合 `v_t^edit = η·v_t^tgt + (1-η)·v_t^mvg`,`η∈[0,1]` 调节背景保留↔可编辑性。
- **局限**:为多步 RF 设计;DNA/MVG 都假设可访问完整轨迹。
- **可突破点**:DNA 的"让噪声留在流形"可用于稳定多视角**共享噪声**(避免 warp 后离流形);MVG 的 `η` 给我们一个显式的"保真↔编辑强度"旋钮,可移植为单步 transport 的逐视角调节。

## 其他背景
- 视频一致编辑(FLATTEN 2310.05922 光流注意力 / Video-P2P / DFVEdit 2506.20967 delta flow):跨帧一致思路可借鉴到跨视角,但都为多步。
- BiFM (2603.24942, 2026):few-step flow-matching 图像编辑,与 transport 数学相关,可作 few-step 对照。
