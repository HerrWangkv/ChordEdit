# Theory Notes — 多视角一致单步编辑

> 活文档（living doc）。记录理论推导、洞见、头脑风暴与待验证假设。
> 与 `paper_digests.md`（逐论文摘要）、`idea_board.json`（候选点子）、`decision_log.md`（已定决策）互补。
> **干净、可入论文的完整推导链（含命题与证明）见 `theory_derivation.md`**；本文件保留 working-notes（含实验/负结果/头脑风暴）。
> 最后更新：2026-06-29

---

## 0. TL;DR（当前理解）

FlowEdit / DNAEdit / ChordEdit 本质是**同一个对象**在不同位置的化身：**差速度** `V^Δ = V^tgt − V^src`。
- 它保留**源结构**（low transport / 抵消共享噪声），但**不约束目标落在哪个 mode**。
- 多视角不一致的根源有二：**(a)** 每视角独立噪声 `N_i`；**(b)** 目标去噪器 `x0_tgt` 多模态、各视角自由选不同 mode。
- 现方法在 latent 上**平均 warp 后的 `u_hat`** → 低能耗但**糊化**（实测 CLIP-dir 掉），且**无法强制同一 target mode**。
- 修正方向：把一致性注入**噪声 / mode 选择**处，而非事后 latent 平均。

---

## 1. 统一框架：差速度 V^Δ

Rectified flow：`dZ_t = V(Z_t,t)dt`，线性边际 `Z_t=(1-t)X_0+tX_1`，`X_1~N(0,I)`。

**FlowEdit**（2412.08629）：直接源→目标路径
```
Z_t^FE = Z_0^src + (Z_t^tgt − Z_t^src)
dZ_t^FE = V_t^Δ dt,   V_t^Δ = V^tgt(Z_t^tgt,t) − V^src(Z_t^src,t)
```
实践：每步独立噪声 `Ẑ_t^src=(1-t)X_0^src+t·N_t`，对 n_avg 次取期望，`Z_1^FE=X_0^src`。差分**抵消共享噪声分量** → noise-free、低代价、保结构。

**ChordEdit**（本仓库，2602.19083）：上式的**单步、x0 参数化**塌缩。`_u_estimate`（pipeline_chord.py:516-527）：
```
z_s = α_s·x0 + σ_s·N
dv_s = E_N[ x̂0_tgt(z_s) − x̂0_src(z_s) ]          # = V^Δ in x0 space
û    = (δ·dv_s + t_s·dv_{s−δ}) / (t_s+δ)           # 两噪声级时间加权
x ← x + scale·û                                    # 单步（low-energy transport）
```
⇒ **ChordEdit 的 `u_hat` ≡ FlowEdit 的 `V^Δ`**。整个项目耦合的就是这个差速度。

**DNAEdit**（2506.01430）：补两块正交能力——
- **DNA**：用速度差 `Δv=v_linear−v_θ` 在**噪声域**精修噪声，使 latent 留在模型流形（抗漂移、可重建）。
- **MVG**：演化参考轨迹，`v_edit=η·v_tgt+(1−η)·v_mvg`，`η` = 保真↔可编辑旋钮。

---

## 1c. ChordEdit 真实优化目标（OCR 全文 2602.19083）与 FlowEdit 逐项对照

ChordEdit 的目标分两层：

**全局（理想场）—— Benamou–Brenier 动态 OT（Eq 4.1）**：
```
min_{ρ,u}  ½ ∫₀¹∫ ‖u_t(x)‖² ρ_t(x) dx dt   s.t. ∂_t ρ_t + ∇·(ρ_t u_t)=0,  ρ₁=p₁(·|c_src), ρ₀=p₀(·|c_tar)
```
即最小化**动能/传输代价**定义理想编辑场 u_t。理想 u_t 不可得，只能经含噪测量 `R(x_τ,t)=u_t+ε_t`（Eq 4.2）观测。

**实际（局部低能估计器）—— Chord Control（Eq 4.3）**：
```
Φ_t(u) = t·‖u − û_{t-δ}‖²  +  ∫_{t-δ}^t ‖u − R(x_τ,ξ)‖² dξ
⇒ û_t = ( t·R(x_τ,t-δ) + δ·R(x_τ,t) ) / (t+δ)          (Eq 4.5, 因果单边核平滑)
```
其中 `R = E_{z∼K_t}[ B_t·ΔQ ]`，`ΔQ=Q(z,t,c_tar)−Q(z,t,c_src)`（噪声期望/共享噪声 MC）。`B_t` 把各种参数化(ε/v/x0/consistency)线性映到速度域 → **故 ChordEdit 本就是 backbone 无关**（ε 模型 B_t=A_t^(ε)；velocity 模型 B_t≡I 即 ΔQ=E[Δv]）。

**目标分解成 4 项 → FlowEdit 是否也优化？**

| # | ChordEdit 目标项 | FlowEdit 是否优化 |
|---|---|---|
| 1 | **差速度数据项** `Δv = v(·,c_tar)−v(·,c_src)` | ✅ 是——FlowEdit 的 `V^Δ` 即此 |
| 2 | **噪声期望/方差缩减** `R=E[ΔQ]`（n_avg 平均） | ✅ 是——FlowEdit 每步对 n_avg 次预测取均值 |
| 3 | **时间递归能量先验/低能平滑** `t‖u−û_{t-δ}‖²` → 跨 {t,t-δ} 单边核平滑（L2 收缩，压制高能尖峰）| ❌ 否——这是 ChordEdit 独有；FlowEdit 靠**多步小步**保稳定，无需平滑场 |
| 4 | **显式动能 OT 目标**（Benamou–Brenier Eq 4.1，∫‖u‖²ρ 最小化）| ❌ 否——FlowEdit 只**启发式**追求低传输代价（论文自承"heuristic, not guaranteed OT"），不显式优化动能泛函 |

**结论（回答"每一项 FlowEdit 都优化了吗"）：否。** 共享项 = 差速度(1)+噪声平均(2)；ChordEdit 独有 = 时间低能平滑(3)+显式动态 OT 目标(4)。
- 两者"低能"含义不同：FlowEdit 低代价 = **端到端位移短**（避开高斯往返，全局 transport 距离小）；ChordEdit 低能 = **控制场沿时间平滑/低方差**（temporal 正则，让单大步稳定可行）。
- 正是第(3)项让 ChordEdit 能在 distilled 单步模型上把"高能、erratic 的 R"压成可一步跨越的稳定 û——这是它相对 FlowEdit"多做的一步"。

## 2. 核心诊断：多视角不一致从哪来

`û_i = E_N[ x̂0_tgt(z_s^i) − x̂0_src(z_s^i) ]`
- `x0_src^i` = 真实采集图 → **跨视角本就一致**（结构被保住）。
- 不一致来自：
  - **(a) 独立噪声**：`_prepare_noise_list` 对整批 `randn_like(latents)` → 每视角不同 `N_i`（已核实）。
  - **(b) 目标 mode 自由**："grizzly bear" 高度多模态，`x̂0_tgt` 在不同噪声/视角下选不同外观；`V^Δ` 不约束选哪个。
- **现耦合的缺陷**：平均 warp 后的 `û`（feasibility_study / `_apply_coupling`）只把**编辑方向**拉近，**不能锁定同一 target mode**，且大基线 warp 平均会**糊化**（实测：Coupled 的 CLIP-dir 0.1375→0.1187）。

---

## 3. 候选机制（待验证假设）

> 记为 H1…，每条注明预期效果与如何用现有指标（Ph-Loss↓ / CLIP-dir↑，floor=0.089）验证。

- **H1 — 对应共享噪声**：`N_j = warp_{i→j}(N_i)`（FlowEdit 的 N_t 跨视角相关化）。
  - 直击来源 (a)，近零成本。预期：Ph-Loss 明显下降，CLIP-dir 不掉（不靠平均糊化）。
  - 验证：在 evaluate.py 加 `shared-noise` 配置行；与 Baseline / Coupled 对比。**最先做的实验。**
- **H2 — DNA 式流形对齐**：warp 后的共享噪声可能离流形 → 用 DNA 的 `Δv` 把它拉回，稳住 mode 选择。预期：在 H1 上进一步降 Ph-Loss 且保 CLIP-dir。
- **H3 — MVG 式 η 旋钮**：给单步 transport 加逐视角 `η` 调节保真↔编辑强度，缓解纯耦合的保真损失。
- **H4 — 锚点 mode 广播**：选 1 个锚视角先定 target mode，其余视角以锚的 `x̂0_tgt`（warp 对齐）为条件/正则，强制同 mode（对应 idea_board I3 Anchor-Propagate）。
- **H5 — 跨视图 attention**：单步内让各视图 UNet 互相看见（idea_board I4 / GaussCtrl），从注意力层面共享 mode，而非 latent 平均。

**优先级**：H1（验证根因+近免费）→ H4 或 H2（锁 mode）→ H3（保真旋钮）。

---

## 3b. 编辑范式分歧：instruction-based vs P2P-description（含 source-prompt 依赖）

两类编辑范式，输入模态本质不同：

| | 输入 | 需要 source prompt? | 代价 |
|---|---|---|---|
| **RL3DEdit**（FLUX-Kontext）| image + **指令**（"turn the bear into a grizzly"）| **否** | 指令型编辑器大、多步（FLUX 仍 6–12 步）、需 GRPO RL 微调(~42h) |
| **ChordEdit / FlowEdit / DNAEdit**（P2P）| image + **源描述** + **目标描述** | **是** | 依赖源描述准确性 |

- **关键洞见**：source-prompt 依赖是**我们所选范式（P2P 差速度 `u_hat=x̂0_tgt−x̂0_src`）的内在属性**，不是 bug——正是它换来了**单步、免训练**（SD-turbo）。RL3DEdit 用指令型编辑器绕开了源描述，但代价是大模型+多步+RL 训练。
- **已踩坑（confound）**：bear 场景原图是**灰色花岗岩熊雕像**，但脚本里 source_prompt 硬编码为 `"a photography of a toy bear"`（evaluate.py:72 等，IN2N 数据本身无 caption，纯手写）。源描述与真实内容不符 → `x̂0_src` 锚到错误流形 → `u_hat` 方向从一开始就病态，可能同时拉低保真度与放大跨视角发散。这是 H1–H5 机制下方潜伏的混淆变量，须先排除。
- **缓解（非消除）**：① 修正源描述为真实内容（如 "a photo of a stone bear statue"）；② 用已加载的 CLIP/BLIP 自动 caption 源图，跨场景可复现。
- **消融结论（2026-06-29，`ablation_source_prompt.py`，floor=0.089）**：
  | setting | Ph-Loss↓ | CLIP-dir↑ |
  |---|---|---|
  | toy Baseline | 0.2240 | 0.1375 |
  | statue Baseline | 0.2136 | **0.2309** |
  | toy Coupled+VGGT | 0.1647 | 0.1414 |
  | statue Coupled+VGGT | 0.1672 | **0.2070** |
  - 修正源描述 → **CLIP-dir 暴涨**（Baseline +68%，VGGT +46%）：错误 prompt 严重拖累**保真度**。
  - **Ph-Loss 几乎不变**（Baseline 0.224→0.214）：**多视角不一致是真实方法局限，非 prompt 伪影**，仍 ~2.4×floor。
  - 副发现：正确 prompt 下耦合的一致性收益缩小(−3.5%)、保真损失加大(−31%)，latent 平均更不划算；VGGT 引导仍是唯一两轴都过得去的配置。
  - **行动项**：后续所有实验改用正确源描述（消除保真度混淆），再专注攻一致性（H1/H4）。

## 3c. H6 — 推理时迭代一致性循环（anchor-propagate + VGGT 仲裁）

**思路**：各视角先独立单步编辑 → 测跨视角不一致 → 对不一致区域重生成 → 迭代至收敛。本质 = Instruct-NeRF2NeRF 的 Iterative Dataset Update (IDU)，但**免 NeRF/免训练**，用 VGGT 做推理时仲裁。

**与现有方法的差异化（写作卖点）**：RL3DEdit 把 VGGT 一致性验证用作**训练时 RL 奖励**；H6 把同一验证器用作**推理时迭代仲裁**——单步编辑器 + VGGT-as-inference-arbiter + 免 per-scene 训练。注意：reviewer 会对标 IDU，须强调"新在 single-step + 推理仲裁 + 免训练"，而非迭代本身。

**仲裁器（谁对？）**——naive 2D 迭代会震荡（A→对齐B，B→对齐新A…），必须有共识聚合器：
- **anchor view（最便宜）**：固定一个视角为基准，warp 到其余视角作软目标，重编辑其余视角。即 H4 的迭代版，固定锚→不震荡。
- **VGGT 共识**：当前编辑喂 VGGT → 置信/重投影给出共识目标。
- 阻尼更新 `x^{(k+1)}=(1-λ)x^{(k)}+λ·consensus` = ChordEdit 递归能量先验在**迭代轴**的类比（同样低能技巧）。

**关键信号：confidence-gated residual（不要用绝对置信度当优化目标）**
- RL3DEdit 已验证（§3.3/Fig.5）：一致性退化与 VGGT 置信度近线性相关，且**空间局部化**（不一致区域置信度掉，一致前景不变）→ 可作"focus 热图"。
- 但低置信度 ≠ 不一致：**无纹理/天空/反射、遮挡边界/图像边缘、大基线低共视**都会低置信度（即我们的 valid_frac=0.57 问题）。
- **blur 陷阱**：置信度可被 reward-hack——无纹理图 VGGT 反而"自信"。若优化目标是抬置信度→会收敛到糊（= 我们实测的 coupling CLIP-dir 掉）。
- **稳健做法**：focus = **高重投影残差 ∧ 足够高置信度**。置信度做 trust gate（几何可信），残差做 localize（编辑确实冲突）。低置信 → 降权（别信别追）。

**收敛/停止信号 + 反 blur 护栏**：每轮记 Ph-Loss（应单调降）与 CLIP-dir（不得塌）。Ph-Loss 降而 CLIP-dir 稳 = 真收敛；CLIP-dir 塌 = 落入 blur。

**最小实现（先做）**：anchor-propagate，2–3 轮，VGGT 仲裁——
1. iter0：修正源描述下各视角独立编辑；
2. 选 anchor = VGGT depth-conf 最高的视角；
3. warp anchor→其余视角（光流对应），以 warped anchor 作阻尼目标重编辑非锚视角；
4. 每轮记 Ph-Loss + CLIP-dir，看收敛曲线。

## 3d. H6 v1 实测（负结果）+ CoT 视角诊断与修正

**H6 v1（anchor-propagate latent blend + cleanup denoise，λ=0.5，anchor=view0）实测——发散**：
| stage | Ph-Loss↓ | CLIP-dir↑ |
|---|---|---|
| iter0 | 0.2136 | 0.2309 |
| iter1 | 0.2087 | 0.2200 |
| iter2 | 0.2296 | 0.1979 |
| iter3 | 0.2438 | 0.1952 |
- 只有 iter1 微降 Ph-Loss，之后两轴齐跌。**根因（已肉眼确认）**：cleanup `_pred_x0` 用**逐视角独立噪声**重新去噪 → 每轮把各视角**独立重生成**一张新 grizzly（iter3 是清晰但全然不同的场景/姿态），抵消了 propagate 的共识、反复重注入正是要消除的来源(a)。**不是 blur，是 re-randomization 发散。**

**CoT 思想借鉴（不仅是包装，更直接给出修法）——把迭代一致性视为"视觉思维链"**：
1. **Self-Consistency（多链多数投票）**：不要各视角独立 re-sample；应锁定一个**共识 mode** 并让所有视角条件其上。v1 病因 = 每次 cleanup 是独立采样、无共识。→ 修：cleanup 用**跨视角共享/ warp 噪声**（H1），或不 re-noise、直接在 latent 收敛。
2. **Self-Refine（critique→revise）**：VGGT 的 confidence-gated residual 作 critique，只**局部重编辑被标记区域**，保留其余。v1 做了**全局** cleanup → 把已对的部分也丢了。→ 修：用 mask 把 cleanup/重生成限制在 focus 区。
3. **Process Verifier（验证器引导解码 / 步级奖励）**：VGGT 作**步级验证器**，仅当 Ph-Loss↓ 且 CLIP-dir 不跌才接受该步，否则拒绝/早停。v1 无接受判据 → 盲目应用发散步；iter1 本是最优、应早停。RL3DEdit 把 VGGT 用作**结果级 RL 奖励**；我们用作**推理时步级验证器**=CoT 的过程奖励类比（差异化卖点）。

**H6 v2 设计（CoT 三件套）**：① 共享 warp 噪声（停止 re-randomization）；② 仅对 confidence-gated residual 区域做 targeted refine（保住已对部分）；③ 单调接受 + 早停（Ph-Loss↓ ∧ CLIP-dir 不跌，保最优）。

**写作框架**：可把方法叙述为 "visual chain-of-thought for multi-view consistency"——单步编辑器产生 draft，VGGT 验证器做 step-level critique，迭代 refine 至一致；与 CoT/self-consistency/self-refine 的类比是一条清晰的 storytelling 主线。

## 3e. 新颖性核查（2026-06-29）——该方向已相当拥挤，但有一个窄象限未被占

**核查结论：广义"training-free 推理时多视角一致编辑（免3D优化）"已被大量占据**，"迭代+验证器"=IN2N IDU 的 2023 基线，不构成贡献。最近直接竞品：
- **Coupled Diffusion (2510.14981, 2025-10)**：耦合 2D-edit 轨迹 + **多视角生成扩散先验**(Stable-Virtual-Camera)，软耦合 `∇U=-λ(x-x')`。**多步 50–100、~130s**。免训练免位姿，但一致性=MV 生成先验隐式相信的；自承"非完美3D一致"。⚠️其 `∇U=-λ(x-x')` 与我们的 latent 耦合概念相邻，须严格区分（他们耦合 edit↔MV-prior 两轨迹；我们跨视角 via 对应/几何）。
- **Tinker (2508.14811)**：把 2D 编辑器(teacher)**蒸馏**进 MV 模型(student=SEVA)——**需训练**、依赖 MV 模型。非训练免。
- **EditP23 (2506.20652)**：image-prompt 传播到 multi-view（=anchor-propagate 已被做）。

**仍未被占的窄象限**：**单步 transport（ChordEdit）× 无 MV 生成先验 × 几何接地一致性（VGGT/位姿重投影）× 免训练**。Coupled Diffusion 需 MV 生成先验且多步；Tinker 需训练。差异点：(a) 不依赖 MV 生成先验（重、域受限、可能不可得）；(b) 单步 ~1s vs 130s；(c) 显式几何接地一致性 vs 隐式先验。
**风险（诚实）**：易被读成"Coupled Diffusion 的几何接地单步变体"；且 RL3DEdit 已占"VGGT几何+快"。单凭工程差异恐不够 → **要立得住，多半需补上理论腿（§4 / 多视角耦合 OT 推导）把贡献抬过"又一个 training-free MV 采样器"。**

## 3f. 多视角耦合 OT 推导（核心理论贡献候选，2026-06-29）

**目标**：把 ChordEdit 单视图动态 OT + Chord Control（§1c）推广为 M 视角耦合，给出闭式 û 与收敛性。

**设定**：M 个视角，源图 x_τ^(m)（清洁源，几何天然一致）。已知对应：warp 算子 `W_{m←n}`（把视角 n 的内容搬到 m 的坐标，来自光流/VGGT 几何）+ 可见性掩码 `M_{m←n}∈[0,1]`（遮挡=0）。每视角编辑场 u^(m)。

**全局耦合 OT 目标**（Benamou–Brenier + 跨视角项）：
```
J = Σ_m ½∫₀¹∫‖u_t^(m)‖² ρ_t^(m) dx dt                                  [每视角动能 = ChordEdit]
  + (β/2) Σ_{m,n} ∫₀¹∫ M_{m←n} ‖u_t^(m) − W_{m←n} u_t^(n)‖² ρ_t^(m) dx dt  [跨视角对应一致能量]
  s.t. 每视角连续性方程。
```
跨视角项 = 对应图上的 **Dirichlet/图-Laplacian 能量**：编辑场在共视区应等于邻视角 warp 过来的场。β=耦合强度。

**局部估计器（实际可算，仿 Chord Control）**：固定 t、anchor，对堆叠 U=(u^(1..M)) 的严格凸二次：
```
Φ_t(U) = Σ_m [ t‖u^(m)−û_{t-δ}^(m)‖² + ∫_{t-δ}^t‖u^(m)−R^(m)(ξ)‖²dξ ]   [每视角时间项]
       + β Σ_{m,n} M_{m←n} ‖u^(m) − W_{m←n} u^(n)‖²                      [跨视角空间项]
```
记单视图 ChordEdit 场 `c^(m) = (t·R^(m)(t-δ)+δ·R^(m)(t))/(t+δ)`，共视度 `D_m=Σ_n M_{m←n}`。∇Φ=0 给**线性系统**：

```
[ (t+δ) + β D_m ] u^(m) = (t+δ) c^(m) + β Σ_n M_{m←n} W_{m←n} u^(n)        (★)
⇒ u^(m) = [ (t+δ) c^(m) + β Σ_n M_{m←n} W_{m←n} u^(n) ] / [ (t+δ) + β D_m ]
```

**(★) 的意义（核心结果）**：
- 每像素 = 单视图 ChordEdit 场 `c^(m)`（数据项）与**邻视角 warp 场加权共识**的混合；权重 (t+δ) : βM。
- **β→0** 退化为独立 ChordEdit（当前 baseline）；**β→∞** 趋纯共识，但被可见性 M 门控——**遮挡/disocclusion 区保留自身场，不被平均糊化**（原 feasibility_study 的无脑平均是此式的无门控特例，(★) 是其有原则的修正）。
- 跨视角项 = **空间低能（Dirichlet）**；ChordEdit 时间项 = 时间低能。合起来 = **时空(多视角)域上的统一 low-energy transport**。

**定理（收敛性 / 唯一性）**：
- Φ 是严格凸二次（Hessian = blockdiag[(t+δ)+βD_m] − β·(对称化 MW)，对称化后 PD）→ **唯一全局最小**。
- (★) 的不动点迭代（damped Jacobi）：迭代矩阵每行算子范数 ≤ βD_m/((t+δ)+βD_m) < 1（warp+mask 使 ‖W‖≤1）→ **谱半径<1，保证收敛**。
- ⇒ **H6 的迭代循环 = 求解 (★) 的 Jacobi 解法**（非启发式！），阻尼 = (t+δ) 项，anchor = 边界条件。

**三条推论（把零散结果缝成一条线）**：
1. **退化一致**：β=0 → ChordEdit；无门控 → 旧 naive coupling。(★) 是两者的有原则推广。
2. **解释 H6 v1 发散**：cleanup denoise **不属于** (★) 的算子（它逐视角重随机），破坏了收缩映射 → 发散。修法 = 把"再生成"限制为 (★) 的不动点迭代（共享噪声使 R^(m)/c^(m) 一致）。
3. **与 H1 统一**：共享 warp 噪声让数据项 c^(m) 本身跨视角一致，(★) 再强化 → 同时治根因 (a) 噪声 与 (b) mode（c^(m) 一致 ⇒ 共识 mode）。

**待证/存疑**：(i) W 的对称化与非方块遮挡下 PD 的严格条件；(ii) 在 latent vs pixel 域解 (★) 的差异；(iii) (★) 只耦合"编辑场方向"，是否足以锁 target mode，还是必须叠加共享噪声（H1）——理论上 c^(m) 一致是充分条件，需实验确认。

### ① 数值验证（2026-06-29，`h6_star.py`，floor=0.0894）——理论成立
在 editing field 上跑 (★) 的 damped-Jacobi（非重去噪），结果：
| γ (=β/(t+δ)) | Ph-Loss↓ | CLIP-dir↑ | Jacobi 残差(逐轮) |
|---|---|---|---|
| 0.0 (=独立 ChordEdit) | 0.2136 | 0.2309 | — |
| 0.5 | 0.2031 | 0.2051 | .207→.053→.016→.005→.002→.0007 |
| 1.0 | 0.1779 | 0.1712 | .279→.097→.039→.018→.009→.004 |
| 2.0 | **0.1219** | 0.1534 | .340→.147→.074→.042→.025→.016 |

**验证通过的三点**：
1. **收敛性定理成立**：Jacobi 残差对所有 γ **几何衰减→0**，证实谱半径<1 的收缩映射。**H6 v1 发散正是因为 cleanup 不在该收缩算子内**（已被本实验反证）。
2. **退化关系成立**：γ=0 精确复现独立 ChordEdit（0.2136/0.2309）。
3. **跨视角耦合按推导生效**：γ↑ → Ph-Loss 单调降（0.214→0.122，γ=2 仅 1.36×floor，**超过旧 coupling 0.184 / VGGT 0.165 的最佳一致性**）。

**确认了 §3f 待证点(iii)**：CLIP-dir 随 γ 单调降（0.231→0.153）——**只耦合 field 方向不足以保真**，高 γ 过平滑。理论预言成立：需叠加**共享噪声(H1)** 让 c^(m) 本身一致，高 γ 才不会与发散的数据项对抗。→ 下一实验：(★)+H1。
（注：image-space 指标随 cleanup 随机性在 ±0.01 抖动；field 残差是干净的收敛证据。）

## 3g. 严格化：命题与证明（(★) 的唯一性与收敛性，2026-06-29）

**记号**：M 视角，每视角编辑场 u^(m)∈ℝ^d（d=像素×通道）。warp `W_{m←n}:ℝ^d→ℝ^d` 线性（bilinear grid_sample，行次随机：每输出像素=≤4 输入像素的非负权凸组合，行和≤1）。可见性 `M_{m←n}=diag(s_{m←n})`，s∈[0,1]。数据项权重 `a=t+δ>0`，单视图 ChordEdit 场 c^(m)（ChordEdit 时间项 t‖u−û_{t-δ}‖²+∫‖u−R‖² 配方后恰为 a‖u−c‖²+const）。耦合强度 β≥0，γ=β/a。

**目标（局部估计器，sum-of-squares 形式）**：
```
Φ(U) = Σ_m a‖u^(m) − c^(m)‖²  +  β Σ_{m≠n} ‖ M_{m←n}^{1/2}( u^(m) − W_{m←n} u^(n) ) ‖²,   U=(u^(1..M))
```

**命题 1（严格凸 + 唯一最小，无条件）**。Φ 二次，Hessian ∇²Φ=2H，H=aI+βL，其中 L 来自耦合能量 U^TLU=Σ‖M^{1/2}(u^(m)−Wu^(n))‖²≥0 ⇒ **L⪰0 自动成立（平方和）**，与 W 结构/遮挡无关。故 H⪰aI≻0（a>0），Φ 严格凸，唯一全局最小 U* 解正规方程 HU*=a·c。**∴ 无需任何对称化条件**（修正 §3f 旧 caveat(i)）。

**命题 2（(★) 是 ℓ∞ 压缩，几何收敛）**。(★) 的迭代算子
```
T: u^(m) ↦ ( a c^(m) + β Σ_{n≠m} M_{m←n} W_{m←n} u^(n) ) / ( a + β D_m ),   D_m=Σ_{n≠m} M_{m←n}（逐像素共视度）
```
是仿射 U'=GU+b，G 非负，第 m 块行在每个输出像素 p 的 ℓ1 行和
```
Σ_n (G)_{row p} = (β/(a+βD_m(p)))·Σ_n s_{m←n}(p)·(W 行和≤1) ≤ βD_m(p)/(a+βD_m(p)) =: q_m(p) < 1   (∵ a>0)
```
（用 W 行次随机 ⇒ ℓ∞ 非扩张 ‖Wv‖_∞≤‖v‖_∞，M 逐元 ≤1）。故 **T 是 ℓ∞ 压缩**，模 `q=max_{m,p} βD_m(p)/(a+βD_m(p))<1`；由 Banach 不动点，(★) **几何收敛**到唯一不动点，速率 q。**q 随 γ=β/a 单调增**（耦合越强收敛越慢）——与实测残差吻合（γ=0.5 比率~0.29，γ=2.0~0.5–0.6）。

**注（不动点 vs 变分最小）**：(★) 的不动点解**有向/行归一化**正规方程 (a+βD_m)u^(m)=a c^(m)+βΣ_n M_{m←n}W_{m←n}u^(n)（=归一化图扩散共识，自身是合法目标）。若要严格最小化**对称** Φ（含 W^T 回耦项），用全 Hessian H；此时 Jacobi 收敛需块对角占优（充分条件）。**我们采用有向形式 (★)：更省，且压缩性无条件成立**，正是实验所验证的。

**结论**：唯一性（Prop 1，无条件）+ 几何收敛（Prop 2，仅需 warp 行次随机，已满足）——(★) 的理论腿严格成立，可直接写成论文 proposition。

## 4. 与竞品的理论差异化（写作卖点）

- **RL3DEdit**（2603.03143）：把 VGGT 3D 一致性当**训练时 RL 奖励**；有奖励黑客（低频/过平滑）、需训练、FLUX 仍 6–12 步。
- **Correspondence-Guidance**（2511.22228）：去噪轨迹上做一致性损失，但需 **gradient unroll**、慢、一次一图。
- **本路线**：把一致性约束直接作用在**单步差速度 `u_hat` / 噪声**上 → 免轨迹 unroll、免训练、真单步。**理论上更省**——但当前实证（best ≈1.85× floor）显示"平均 latent"不足以锁 mode，需 H1/H4 类机制补强。

---

## 5. 开放问题 / 存疑

- `u_hat` 平均是否等价于某种 mode 插值？两个不同 grizzly mode 的 `x0_tgt` 线性平均 → 可能落在低概率"中间"区域（即糊化）。需在 latent 几何上想清楚。
- 共享噪声 + 单步：单步是否足够让"同噪声"传导为"同外观"？还是需要 few-step 才能放大噪声的决定性作用？（与 BiFM few-step 对照）
- Ph-Loss 依赖 VGGT 深度——若编辑后画质下降，VGGT 深度本身变差，指标会不会被污染？需用 GT-floor 与 depth_conf 做 sanity。
