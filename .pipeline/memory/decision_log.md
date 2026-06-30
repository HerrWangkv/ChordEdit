# Decision Log

## 2026-06-30 — 暂定 wls_blue 为最佳工作点（用户拍板）

**决策**：穷尽"更聪明的耦合/加权/门控"（5 路负结果）后，用户**暂定 `wls_blue` 为当前最佳方法/deliverable**。
**理由**：在所有**视觉可一致**(Ph≲0.09)的操作点里，wls_blue 保真度最高——
- wls_blue = xview(锁mode) + WLS 逆方差+源重投影偏置门 加权的 warp 投影(γ=50, CG@30)。bear 0.088/**0.157**/0.958。
- 同档对比启发式 conf-gate `combo_xview_p1`(0.085/**0.124**/0.954)：**同等一致性下 CLIP +27%**（§6 权重在一致性可行角落真赚到）。
- IRLS(0.124/0.219)、attnLap(0.126/0.182) 等更高 CLIP 的点全部掉进 Ph~0.12 的**视觉不一致区**(用户判"非常不一致")，不计入。
**性质**："暂时"——是当前 checkpoint 的最佳，不排除后续 few-step / 重定位 deliverable。**后续候选**：(a) wls_blue 多场景(face/fangzhou/person)验证作 deliverable 固化；(b) few-step 放松单步；(c) 转写作(wls_blue 为方法、5 路负结果地图+ceiling A 为骨架)。

## 2026-06-30 — Attention-Laplacian（无偏耦合）推导 + 实现 + bear λ×分辨率扫描（P2 成立、P1 不成立、不胜 warp）

**动机**：今日两负结果（WLS 加权、auto-γ★）共同指向「杠杆不在 warp/加权，在注意力锁 mode」。提出把 [[wls_derivation]] 里有偏的 **warp 拉普拉斯**换成**注意力亲和图拉普拉斯**：约束 = "每视角自注意力编辑 ≈ 全 KV 池 cross-attention 编辑"，亲和度 $A$ 在**目标域**对应（grizzly↔grizzly）→ 对改形前景**无源-warp 偏置**。

**新文档 `attention_laplacian_derivation.md`**：$\Phi=\sum_m a\|u^{(m)}-c^{(m)}\|^2+\lambda U^\top L_A U$，$L_A=D-\tfrac12(A+A^\top)$（二次型**自动对称**，无需 warp 的显式伴随）；SPD ⇒ 同一 symmetric-CG。命脉：注意力对 $u$ 非线性 → **冻结 $A$**（从噪声态抽一次）再线性作用；矩阵-free matvec=把 $u$ 当 value 重聚合一次。**关键认知 (§7)：one-shot xview = 解 $H U=ac$ 的第一次 Jacobi 迭代**。

**实现（compare.py）**：`_capture_affinity`（显式 softmax$(QK^T)$，多头/多层/cond-group 平均，低分辨率层）、`_Lattn`（Down$^\top L_{lr}$Down，avgpool 到 attn 分辨率）、`_cg_attn`、`--attn-lap` + `--cap-tokens`/`--lams` 扫描。修两 bug：capture guard `B==n_views`→`B%n_views==0`（CFG/window 使 B=G·Mv）、`cap_tokens` 未传入 xstate。

**bear λ×分辨率扫描结果**（floor 0.0894；Ph↓/CLIP↑/ModeCons↑）：
- baseline 0.167/0.236/0.938；oneshot_xview_r16 0.172/0.223/0.943；oneshot_xview_**r32 0.169/0.226/0.962（最高 ModeCons）**。
- attnLap_r16_*：Ph 不降反升（0.17→0.19）——**16×16 锁不了几何**。
- attnLap_**r32_lam20 = 0.1256/0.182/0.924（Ph 最佳，~25% 逼 floor）**；lam50 0.142/0.126/0.929。
- **(P2 ✅ 成立但分辨率门控)**：32×32 注意力**能锁几何**（Ph 0.167→0.126），16×16 不能 → **finer attention 层带几何对应**，**证伪"attention 只锁 mode"**。
- **(P1 ❌ 不成立)**：解不胜 one-shot——oneshot_r32 ModeCons 最高(0.962)；**解是把 mode 换成几何**（ModeCons 掉到 ~0.92 换 Ph 降）。
- **vs warp（不 dominate）**：attnLap_r32_lam20(0.126/0.182/0.924) 对 wls_blue(0.088/0.157/0.958)——warp 赢 Ph+ModeCons，attention 赢 **CLIP(0.182 vs 0.157/0.124)**。

**开放的决定性问题（待用户视觉判读）**：warp 靠**石化**(CLIP 0.124)换低 Ph；attention 锁几何**保住更高 CLIP(0.18)** → attention 是否**几何一致而不石化**（=推导核心承诺）。**这是肉眼判据，指标判不了**（用户选先 sync，再做 attention-vs-warp 直接对照图）。

**收口认知（初稿，已被下方 Exp A/C 推翻一半）**：曾以为有**两个可用耦合算子** = warp + attention。

### 后续：Experiment A（加大 λ）+ Experiment C（等保真视觉判读）→ Attention-Laplacian = 净负结果
- **Exp A（bear，32×32，lam50/100）**：lam20→50→100 Ph=0.126→0.142→**0.132（卡 ~0.13 不降）**，CLIP 0.182→0.126→**0.114（和 warp 一样石化）**。⇒ 加大 λ **不能**逼近 warp Ph 0.085，只是同样石化 → **差距是结构性的**：attention 耦语义对应、Ph 是 warp 重投影指标(不同算子)；avgpool 32×32 压不到全分辨率几何。
- **Exp C（等保真视觉对照，用户判读）**：**attnLap_r32_lam20 最后一行"完全不一致，真实度只一点提升"**。⇒ Ph0.126/ModeCons0.924 **误导**——**解 attention-Laplacian 视觉上根本不一致**。
- **关键解释（可发表）**：**one-shot xview 锁 mode（ModeCons 0.962、视觉锁住）；解 attention-Laplacian 反而破坏一致性**——冻结亲和度 $A$ 弥散/语义错配，**硬解到"对错误对应的一致"=放大错配→伪影**。attention 是好的 one-shot nudge、坏的 Laplacian-solve 算子（对偶 §6：$A$ 有自身偏置，solve 放大它）。
- **结论：Attention-Laplacian = 第 4 个收敛负结果**。四路独立撞同一墙(ceiling A)：①场级5(源-warp错配)②WLS加权(out-weight不掉偏置)③auto-γ★(mode方差主导)④attention-Laplacian-solve(弥散A,solve放大错配)。**任何有原则耦合要么石化(warp)、要么锁不住几何一致(attention)**。
- **决策：转写作**。理论腿已厚（WLS 统一框架+Prop1/2 + 两耦合算子皆负 + 四路负结果地图 + ModeCons 双轴 + ceiling A）。可选 Exp B（量化 A vs 几何 W 不吻合）作负结果一图佐证。**唯一有效一致性机制仍是 one-shot cross-view attention(锁 mode)；改形前景几何一致无 training-free 解(ceiling A)**。

### 后续：IRLS（用编辑后残差重建偏置门，从 wls_blue 吸取经验）= 第 5 个收敛负结果，但精确钉死了 frontier
- 实现 `_wls_weights_from_field` + `run_irls`（compare.py `--irls`）：把 wls_blue 偏置门从**源 latent 残差**换成**当前编辑场的跨视角残差**，Welsch 鲁棒核迭代重加权(IRLS)。
- bear（floor 0.0894）：baseline_chord 0.169/0.223/0.951；wls_blue_srcgate 0.088/0.156/0.958；**irls_x3_tau2 0.124/0.219/0.953**。指标上 IRLS=目前最好"保真-保持"点（Pareto 支配 baseline：Ph 0.169→0.124 而 CLIP 几乎不掉；全面 dominate attnLap）。
- **用户视觉判读："还是非常不一致"**。⇒ Ph~0.12 视觉就是不一致，无论机制。偏置门只是靠少耦合换保真→各视角可见发散。
- **关键定量结论（frontier 钉死）**：**视觉一致需 Ph ≲ 0.09(重耦合)；而改形前景上 Ph≲0.09 只能靠平均/涂抹(石化,杀编辑)。任何保真机制停在 Ph~0.12 且视觉不一致。一致-保真权衡基本(ceiling A)，5 个独立机制(场级5/WLS加权/auto-γ★/attention-Laplacian/IRLS)全确认。**
- **"更聪明的耦合/加权/门控"分支彻底穷尽**。真正的 fork：(1) **few-step**(放松严格单步,给 cross-view attention 多遍把 mode 传播到一致几何——RL3DEdit 一致性正来自多步 DiT cross-attn,我们从未试)；(2) **重定位 deliverable**(方法在低偏置/外观编辑 face→Einstein 几乎无代价上真 work,bear 极端改形是被精确刻画的失效边界)→转写作。

## 2026-06-30 — auto-γ★ 标度校准实验（负结果：mode 方差压倒几何方差，γ 不可逆方差校准）

**做了什么**：实现 `estimate_gamma_star`（[[wls_derivation]] §9）——$\gamma^\star=\sigma_c^2/(\sigma_{\text{dis}}^2-\sigma_c^2)$，$\sigma_c^2$=两种子场估计差(数据观测噪声)、$\sigma_{\text{dis}}^2$=共享噪声下跨视角 warp 残差。预期 $\sigma_{\text{dis}}^2\approx2\sigma_c^2\Rightarrow\gamma^\star\approx1$（命中手调均衡点）。

**4 场景结果（负）**：bear σ_c²=0.218/σ_dis²=0.306→γ★=2.47；face 0.234/0.243→26;fangzhou 0.194/**0.071**→爆;person 0.239/**0.079**→爆。$\sigma_{\text{dis}}^2/\sigma_c^2\in[0.33,1.40]$，**从不接近 2**，低偏置场景甚至 <1 → 减法变负 → γ★ 失稳。

**诊断（=项目核心墙的新化身）**：两探针测的是**不同 regime**——$\sigma_c^2$(两不同种子)被 **mode-selection 方差**主导(~0.2，不同种子选不同 grizzly)；$\sigma_{\text{dis}}^2$(共享种子)只剩几何分歧(小)。**苹果减橘子**。⇒ **场的主方差是 mode(~0.2)，远压几何分歧(0.07–0.31)**；加权/耦合校准在斗小方差，**大方差是 mode、只有 attention 动得了**——与 WLS 负、场级 5 负同一结论的第三次到达。$\sigma_{\text{dis}}^2$ 单独干净(rank-order 合理：bear 最大/人最小)，可作 training-free 一致性难度标量。**γ★ 作可用值=死路，作叙事(mode 主导)=有价值。**

## 2026-06-30 — WLS/BLUE §6 权重实现 + 验证（净负结果：有原则加权不胜启发式 conf gate）

**做了什么**：把 `wls_derivation.md` §6 的「有原则权重」实现进 `compare.py`——用 `_build_wls_weights` 把启发式 trust gate `S=FB_mask×depth_conf^κ` 换成 BLUE 逆方差 + 偏置门：`S_{m←n}=v·gate·(1/σ²)`，其中 σ²=1+λ_cyc·(FB cycle 残差)+λ_jac·(warp Jacobian |∇flow|²)（皆零均值噪声项，按可视像素中位数归一），gate=exp(−½(z/τ)²) 来自**源 latent 的跨视角重投影残差**（§6 偏置探测器，τ=2）。新增 recipe：`wls_t1/wls_p1/combo_xview_wls/wls_blue`，仅 `weights` 旋钮区别于对应 conf recipe，求解器/xview/γ 全同。

**实验**（仅用户接受的投影档 γ=50/CG@30；`wls_blue` vs `combo_xview_p1`，唯一差别=权重 conf↔wls）：
- **bear（高几何偏置，statue→grizzly，最坏情形，floor 0.0894）**：combo 0.0852/0.1236/0.9536；wls_blue 0.0877/**0.1568**/0.9583。指标 wls CLIP +27%、ModeCons 略升、Ph≈ → 似 Pareto；**但用户视觉判读=两者差不多**（CLIP 增益=偏置门少耦合前景，未转成可见改善）。
- **face（低偏置，man→Einstein）**：combo 0.0583/0.2326/**0.9685**；wls_blue 0.0675/**0.2543**/0.9467。**用户视觉判读=combo 更好**（WLS 在低偏置区只是削弱一致性锁换保真，ModeCons 0.969→0.947 掉得可见；两者 Ph 均 sub-floor 过平滑区，差异低意义）。

**结论（净负结果，但强化主论点）**：**有原则的 BLUE 逆方差+重投影偏置门权重，视觉上不胜启发式 VGGT-conf gate**（高偏置场景平手、低偏置场景更差）。CLIP 一致升只是偏置门把前景耦合调弱（少糊≠更对）。⇒ 实证 §6 深层断言「无法靠更聪明的加权消掉几何偏置」：连统计最优权重都赢不了 → **杠杆仍是 cross-view attention，不是更聪明的 S**。负结果地图再加一格（trust gate 的"更聪明加权"分支关闭）。

**测试强度的诚实保留**：偏置门用的是**源 latent** 重投影残差，看不到**编辑导致**的几何偏置（bear statue→grizzly 的真实失效模式恰在此）。更强的检验应改用**编辑估计 c 的**重投影残差作 gate（→ IRLS）。故有两读：(1) 加权根本赢不了墙（支撑主论点，可直接收）；(2) 偏置信号(源latent)太弱，需 c-based 残差再下定论。

**衍生理论核实（同日，核实 ChordEdit 原文 §1 系数 $t$）**：核 OCR 确认 $t$ 是 OT **进度时间**（附录 B.2「t as progress」），先验权重 $=t$ 出自假设 **(A3)**「累积动能 ⇒ 先验精度 $\propto$ 已流逝时间」，比例常数取 1；**非随便估**。关键：**Remark (iii) 原文明言** $(t,\delta)$ 可换 density-weighted **effective durations**「without changing closed form」——ChordEdit 自己 defer 掉了标度校准。**洞见（已写入 wls_derivation §9）**：单视图里 $t:\delta$ 同尺度、比值稳健故无害；**但多视角要让时间精度 $a$ 与跨视角 $S$ 跨尺度平权，$a$ 绝对标度首次 load-bearing → 手调常数 $\gamma=\beta/a$ 正是这个被 defer 的标度模糊的症状**。⇒ **$\gamma$ 可导出非超参**（$\gamma^\star=$ 跨视角精度尺度$/a_{\text{eff}}$），是 training-free **且** hyperparameter-free 的可发表论断。诚实边界：xview 开后求解器/权重视觉差别消失 ⇒ $\gamma^\star$ 是几何轴/鲁棒性/无超参贡献，非画质提升。

**wls_derivation.md 同步更新**：§1 加有效精度 $a_{\text{eff}}$ + ChordEdit (A3)/Remark(iii) provenance；§4 BLUE→GLS 术语诚实 + (★) 不动点≠BLUE（解 $L_{\text{dir}}\ne L_{\text{sym}}$）；新增 §9（$\gamma$ 可导出标度校准）+ §10（WLS 实证负结果 + attention 作第三类无偏观测的收口方向）。

**决策点交用户**：(a) 实现并 4 场景跑 auto-$\gamma^\star$ 校准（EV 最高的单个新实验）；(b) 先落盘状态再开工。倾向先落盘。加权分支冻结为说明性负结果，杠杆转 cross-view attention 作第三类观测 + $\gamma$ 导出。

## 2026-06-30 — 4场景泛化 + 三轮survey + 求解器消融（CG 取代 Jacobi 作投影默认）

**(1) 泛化验证（compare.py 跨场景）**：双轴规律在 bear/face→Einstein/fangzhou→clown/person→Superman **4/4 复现**：
- xview 升 ModeCons（4/4）、prox06=最高 ModeCons（4/4）、combo_p1=最低 Ph（4/4）、TGC 降 ModeCons（3/4，person 例外）。
- **新发现：保真代价是场景相关的，bear 是最坏情形**——locked corner CLIP 掉幅 bear 0.236→0.126(严重) > fangzhou(中) > person 0.262→0.249 / face 0.204→0.210(几乎不掉)。**适用边界 = 编辑语义跳跃幅度**（石像→野熊最狠，人→人物几乎无代价）。修了两个多场景 bug（.jpg/.png 自适应；load_gt_cameras 支持全局 intrinsics）。

**(2) 三轮 survey（50→62 篇）+ differentiation**：见 gap_matrix 三轮增量 / related_work_differentiation.md。
- **新颖性警报**：FlowSlider(2604.02088) 已在**单图**做 fidelity/steering 正交分解+强度滑块；SAM-Flow(2606.06228)/FusionEdit(2602.08725) 已有单图 localized/软-mask/注意力调制免训练编辑。⇒ **护城河收紧到 MULTI-VIEW**（cross-view attention mode-lock + trust-gated 投影 + ModeCons 双轴 + 多视角 ceiling + 适用边界）。这三篇逐视角独立跑可作 baseline。

**(3) 求解器消融（4 场景，theory gap ii）**：(★) 正规方程 `K U=a·c`。
- **directed Jacobi（现状）vs symmetric CG（H=aI+βL，Prop1 SPD，矩阵-free，warp 伴随用 autograd vjp）**：
  - **收敛**：CG 到 1% 残差迭代数全场景 < Jacobi；γ=50 时 **Jacobi 在 bear/face 停滞**（40 步不到 1%），CG 15–27 步收敛（Prop2 预测 q→1）。
  - **质量（多场景才看清）**：稳健效应是 **保真 CLIP，不是 Ph**——4 场景 **CG 的 CLIP 全部更高**（directed Jacobi 过度平滑，迭代越多 CLIP 越掉）；Ph 已逼近/低于 floor 处于过平滑区，差异意义小。
  - **加迭代无益**：Jacobi 平台+CLIP 退化；CG ~30 步收敛后稳定。**CG@30 全场景甜点**。
  - **PCG（对角预条件）= 负结果**：不稳定（病态在 warp 子空间非对角），不优于 plain CG。更复杂求解器 overkill（0.085 已 sub-floor 过平滑 + xview 开启后求解器不可见）。
  - **with-xview 时求解器视觉/指标差别基本消失**（一致性来自 cross-view attention，非几何求解器精度）——干净的消融论点。
- **决策**：投影类 recipe（γ=50）默认切 **symmetric CG @ 30 iters**；γ=1 recipe 保留 Jacobi（已快速收敛）。directed-Jacobi 留作 ablation 参照。

## 2026-06-30 — 代码重组（工具链，非研究结论）

把散落的 h6_*.py 原型统一成根目录 **`compare.py`**：每个机制 = 命名 Recipe（noise/xview/gamma/trust/eta/proj_detail/t_end/n_prox），16 个预设 + 多场景 + 自动指标表/对照网格。已验证复现历史数字（crn/tgc_t1/combo_xview_p1/prox06 完全一致，机制无漂移）。旧 19 个原型 git mv 到 `experiments/`（保留=负结果机制唯一实现 + README 映射机制→结论，作论文 provenance）。清理：`results/`/`.hf_cache/`(10G)/literature PDF(861M)/`*.log` 改为 gitignore（保留磁盘、解除 git 跟踪），修正 .gitignore 畸形行；tracked 285→274。docker 输出 root-owned 已 chown 回用户。**新规范：所有新想法对比走 compare.py，不再新建脚本。**

## 2026-06-30 — 频率分离实验 + 根本障碍诊断 → 转生成时锁 mode（H4）

**做了什么**：用户提议用 FFT/DTCWT 在 latent 域分高低频做"分带耦合"（只耦合低频锁结构、留高频保纹理）。先跑 FFT 版（h6_tgc_vggt_band.py）。

**结果（净负结果，但有价值）**：只耦合低频幅度带 → **保住锐度(sharp 533)+CLIP(0.238)，但完全没锁姿态**（Ph 0.195 ≥ 不耦合 0.177，熊各视角乱走）。**姿态发散不在低频幅度带。**

**诊断（三个收敛实验 γ/η/band 一致指向）**：
1. 结构/姿态是 **phase 属性、横跨所有频率**（印证用户 phase 直觉）——低/高幅度切不到它。
2. 更深：发散在 **target-mode 层**——各视角独立选不同 grizzly 姿态；warp W 只来自**源图**几何，**无法跨 mode 对齐**（走的熊↔卧的熊无定义）。
3. ⇒ **任何场级后处理（共识/投影/幅度带/相位）都有根本上限**：要么不锁姿态，要么平均不兼容 mode → 糊。DTCWT 相位共识大概率撞同一墙。

**决策**：转 **H4 anchor-mode broadcast**——生成时锁 mode（选锚视角定姿态，其余视角条件在锚的 warp-对齐 target 上），第一个在"逐视角发散之前"动手的机制。这是三负结果后 EV 最高路径。VGGT 几何 warp 此时才合法。

**附带确认**：grizzly 高度多模态是发散主因 → 方法适用边界 = 编辑多模态程度（低多模态编辑 TGC 单独可能就够）。

### 后续（同日）：H4 锚广播 + GT-calib 置信定向耦合 → 场级方法穷尽，确认根本上限

- **H4 anchor-mode broadcast**（h6_h4_anchor.py，0.134/0.213）：把锚视角 target x0 warp 广播到其余视角。mode 部分共享，但**熊区严重涂抹**——把"行走的熊"(target)用"石熊"(source)几何 warp 过去，几何错配就糊。**统一根因：所有场级方法都用 source-warp，对编辑后几何错配。**
- **VGGT 无法吃 GT calibration**（API 核实：images-in, geometry-out, forward(images,query_points)）。training-free 等价：VGGT深度(编辑图)+GT位姿→**逐像素跨视角重投影残差**=GT-calib 置信。
- **置信定向耦合**（h6_conf_targeted.py）：残差 gate(mean 0.266)正确点亮熊区；只在不一致区耦合 → **CLIP 保到 0.238(所有耦合法最高)、背景锐度保住**，但 Ph 仅 0.177→0.150，**熊仍跨视角发散**。gate 有前景假阳(foliage/depth误差)。
- **结论（5 个场级机制 γ/η/FFT-band/H4/conf-target 全部撞同一墙 + 天花板A/B 理论）**：**training-free 单步「场级」多视角编辑对前景物体一致性有根本上限**。CLIP/锐度可由"不耦合前景"保住，但那就不一致；耦合前景则要么糊(平均)要么对不齐(source-warp 错配)。
- **唯一逃逸口 = 去噪器层共享 mode（H5 cross-view attention，仍 training-free=推理时 KV 共享）**：让各视角**原生生成**同一头熊于各自正确几何，不经像素 warp。VGGT 投影(0.083/0.117)仍是视觉最一致工作点(但软)。

### 后续：VGGT-native conf 作 gate = 负结果（h6_vggtconf_gate.py）
用户要求"用 VGGT 原生 confidence 作耦合 gate"（之前只用过失败的 source depth_conf trust-gate，和我手搭的重投影残差）。在**编辑结果**上跑 VGGT，用 depth_conf/world_points_conf 作 gate（低 conf=耦合）。
- **结果**：depthconf gate(cov 0.56) 0.143/0.205；worldconf gate(cov 0.79) 0.126/0.158 —— 均**劣于**我的重投影残差 gate(cov 0.27, 0.150/**0.238**)。
- **根因（热图确认）**：VGGT conf 由**几何估计难度**驱动（foliage/无纹理=低 conf），**不是编辑不一致**。world_conf 甚至**在不一致的熊上 HIGH、在一致的背景上 LOW** → gate 点错区域(背景)→ 退化成全局耦合 → CLIP 掉。**实证 RL3DEdit/theory_notes §3c 警告：低置信≠不一致。**
- **结论**：用户更早的 **GT-calib 重投影残差**（比较视角）才是更好的不一致定位信号，胜过 VGGT 原生 conf。但**任何 gate 都改变不了前景 warp 错配的核心墙**——gate 只决定在哪付软化代价，决定不了耦合本身在前景能否生效。VGGT-conf-gate 分支至此关闭。

### 后续：RL3DEdit reward 精读 + best-of-N（conf 作 verifier）= 负结果（h6_bestofN.py）
- **RL3DEdit 怎么用 conf**：R=w_D·r_D+w_P·r_P+w_T·r_T+w_a·r_a（各0.25）。r_D/r_P=VGGT depth/point conf 对像素&视角**取均值→标量**；r_T=VGGT位姿 vs GT相对位姿误差；r_a=anchor LPIPS(反 blur-hack)。conf 是**全局标量 verifier**喂 GRPO 微调 FLUX-Kontext（42h）。**原文亲口：一致性 foundation 是 DiT 的 cross-view attention（=H5），conf 只是 verifier。**
- **验证 Fig5 断言（conf↑⟺一致↑）在我们单步**：12 候选(不同seed)，corr(conf, −Ph)=**+0.09**（≈0；depthconf 单独 +0.30，worldconf +0.00）。**conf 不预测一致性。** best-of-N pick-by-conf → seed2 Ph=0.231(几乎最差)；oracle(min Ph)=seed7 0.154；mean 0.190。**conf 选择比平均还差。**
- **为何与 RL3DEdit 不同**：他们 Fig5 用**粗暴换视角**(9视角替换1→8个)制造**全局大不一致**，conf 能抓；我们是全编辑、细微姿态差，conf 抓不到。且他们 conf 只占 reward 50%，pose+anchor 撑另一半。
- **结论**：**VGGT 原生 conf 对我们在所有角色都不可用**（gate ✗ / verifier ✗）。能预测一致性的只有 **GT-pose 重投影/Ph-Loss**（oracle 存在 0.154 种子）→ best-of-N 若用重投影残差作 verifier 可行但仅边际(挑最幸运种子，仍 1.7×floor)。**真正的杠杆仍是 H5 cross-view attention（SOTA 亲证的一致性机制）。**

### 后续：H5 cross-view attention + COMBO 双轴 + ModeCons + proximal-refinement（h6_h5_xview / h6_combo）

- **H5 cross-view attention（training-free KV 共享，唯一逃逸口）**：装在 SD-turbo self-attn(attn1)，跨视角共享 K/V，attn2 文本注意力不动。midres(≤32×32) 最佳。结果 baseline 0.177/0.236 → xview all 0.168/0.228：**Ph-Loss 仅 ~5%，但视觉明确锁 mode**（各视角变同一头熊同姿态）。诊断：Ph-Loss(几何重投影) 对**语义 mode 一致性盲**；单步只给注意力一遍 + SD-turbo self-attn 非为跨视角 KV 训练（不如 FLUX-Kontext 原生多图注意力）。
- **新指标 ModeCons**：跨视角 **CLIP-image 特征两两余弦均值**，度量"各视角是否同一身份/同一编辑 mode"。补 Ph-Loss 盲区。
- **两条正交一致性轴确立**：几何重投影(Ph-Loss) vs 语义 mode(ModeCons)。**TGC 耦合压 Ph 却降 ModeCons**（0.938→0.922→0.918，糊≠对齐 mode）；**xview 升 ModeCons**（→0.953）；**COMBO 兼得**（xview+T1 g2=0.116/0.208/0.939 在 Ph 与 ModeCons 两轴同时优于 TGC-T1 单独）。证两机制正交、可 training-free 叠加。
- **保真恢复（locked corner 去石化）**：COMBO xview+P1 g50 eta0=0.081/0.126/0.958 锁构图（熊回原基座、同姿）但石化。
  - detail-residual η：η↑ 注入逐视角高频 → eta0.6 起破锁（姿态/基座发散，0.132/0.209/0.948）；**projected-detail（让注入细节也走投影）**保锁但 CLIP 仅恢复 ≤0.16 → 劣于 plain。**实证 convincing 编辑细节天然逐视角**，强到能锁姿态的投影必杀掉它 → 全锁封顶 ~0.18 CLIP(eta0.3=0.095/0.179/0.947)。
  - **proximal refinement = ChordEdit 自带 optional 组件（§4.3，"single forward pass using only c_tar，no re-inversion，amplify target semantics for challenging edits" = 本仓 cleanup/_pred_x0(tgt_embed)）**，强度旋钮 = t_end，xview ON 使放大保持一致：prox1@0.6=**0.128/0.201/0.984（史上最高 ModeCons + 真实毛皮 + Ph 优于基线）**，同保真下 ModeCons 远高于 detail-residual。迭代 prox(2–3 次)过冲(Ph 0.19/0.28)。
- **本 session 总结论**：(1) cross-view attention 是锁 mode 的唯一有效 training-free 机制（前述 5 场级机制都不行）；(2) proximal refinement 是一致地恢复保真的最佳杠杆；(3) **但强编辑必语义重构构图**（statue→wild grizzly 把熊移出基座、cub 幻觉重现）⇒ "锁构图"与"强编辑"语义对立，ceiling A 被精确刻画为原理性上限。可发表论点成形。**下一步决策点**：扩 ≥1 非 bear 场景泛化 / 强化 H5 few-step / 转写作。待用户定。

## 2026-06-29 — TGC（CRN + Trust-Gated Consensus）：达成"高一致+不掉保真"

**结果**（h6_tgc，floor=0.0894）：
- **T1 trust-gate γ=1 = 新工作点**：0.1301/0.2266 —— Pareto 支配 shared-uniform（同 γ 下 Ph 更低、CLIP +18.5%），一致性近历史最佳而保真≈基线。
- **P1 hard projection P_C**：0.0977(=1.09×floor)/0.1343 —— 实证"投影到 warp-一致子空间可保证一致"的理论极限点，代价=掉保真（三天花板 A）。

**核心洞见（理论→方法→实证闭环）**：一致–保真张力是**空间局部**的——只在 cycle-consistent 共视 support 上耦合（trust gate s=FB_mask×depth_conf^κ），一致性几乎免费（CLIP 不塌）；糊只来自 support 外耦合。Prop 2 对 soft s∈[0,1] 成立，收敛保证不变。

**结论**：方法成立，"single-step×无MV先验×几何接地×免训练"象限有了**理论腿(★/Prop1-2 + P_C 投影) + 机制(TGC) + 实证(Pareto 支配)**三件套。**下一步决策点**：(1) 扩场景验证鲁棒；(2) 转写作定位；(3) 微调 trust gate。待用户定。

## 2026-06-29 — (★)+H1 决定性实验：H1(共享噪声)确认 + warped 负结果

**结果**（h6_star_h1，floor=0.0894）：shared 噪声**严格 Pareto 支配** indep——shared γ=0(无耦合) 0.1773/0.2362 在两轴同时超 indep 基线 0.2123/0.2278；shared γ=2 在同等一致性下 CLIP-dir +23%。**warped 噪声劣于 shared 且非单调**（warp+renorm 破坏高斯统计）。

**结论**：
- 多视角不一致的**主因 = 独立噪声(a)+target mode自由(b)**，shared 噪声直接命中、近免费。**(★) 耦合是次级杠杆**（在 shared 上继续压一致性，但有 CLIP 代价）。
- C2「收敛≠一致」**收窄非消除**：前沿整体上移，但 CLIP-dir 仍随 γ 缓降，未彻底解耦。
- **mode-locking 要 identical 噪声，不要 warped**——洞见：noise-as-mode-selector ≠ noise-as-aligned-texture，单步不受益于几何噪声对齐。

**写作定位候选**：核心卖点从"(★) 耦合"调整为"**shared-noise mode-locking + (★) 几何接地耦合**的组合"，配 warped 负结果与 ablation。**下一步决策点**：(1) 接受 shared 前沿、转写作；或 (2) 追 H4 anchor-mode-broadcast 进一步锁 mode 把 CLIP 拉回 0.23。待用户定。

## 2026-06-29 — 新颖性核查：方向拥挤，需理论腿支撑

**触发**：用户质疑"迭代+VGGT验证器"idea 不难想。核查证实：广义 training-free 推理时多视角一致编辑（免3D优化）已被大量占据。
- Coupled Diffusion(2510.14981)：免训练、耦合 2D-edit + MV 生成先验，多步~130s。
- Tinker(2508.14811)：蒸馏(需训练)+MV 模型。EditP23(2506.20652)：传播=anchor-propagate 已做。
- "迭代+验证器"=IN2N IDU(2023) 基线，非贡献。

**未占窄象限**：单步 transport × 无 MV 生成先验 × 几何接地(VGGT/位姿) × 免训练。但单凭工程差异恐不够，RL3DEdit 已占"VGGT+快"。

**决策倾向**：若继续此方向，贡献须从"loop/系统"转到**多视角耦合 OT / Chord 目标的理论推导**（detail in theory_notes §3e/§4）；否则考虑换更冷门问题。待用户定。

## 2026-06-29 — Experiment:评估体系重建（作废旧指标）

**决策**：弃用 Farneback warp-L1 指标，改用 RL3DEdit 对齐的 **Ph-Loss(VGGT深度+GT位姿) + CLIP-directional**；切换到小基线窗口 [1,2,3,4]。

**起因**：用户指出定性结果仍很不一致，与旧指标"15.77% 提升"矛盾。核查发现旧指标在大基线独立生成图上数值无意义。

**验证**：GT 真图 floor 跨基线扫描——连续帧 floor=0.089 ≈ RL3DEdit 0.076，证明新 Ph-Loss 实现正确；旧结论作废。

**真实结果**：VGGT 引导 Pareto 占优(Ph-Loss 0.165 / CLIP-dir 0.141)，但 best 仍 ≈1.85×floor → 方法未达"真正一致"，**publication 暂缓**。

**下一步**：H1 对应共享噪声（见 theory_notes.md §3）。

## 2026-06-29 — Ideation:主方向选定

**选定**:I1 CorrChord(对应点耦合的单步传输)为主 + 融入 I2(VGGT 推理时几何引导)。

**评估的候选**(详见 .pipeline/docs/idea_board.json):
- **I1 CorrChord** — 新颖4/可行5/影响4。✅ 选为主方向(可行性最高,改动集中,免训练)。
- **I2 VGGT-Guided Transport(免 RL)** — 新颖5/可行3/影响5。✅ 作为引导项/指标融入主方向(单独工程量大、有过平滑风险)。

**未选(留档,可作为后续扩展/消融对照)**:
- **I3 Anchor-Propagate Transport** — 关键视图单步传播(ViCA-NeRF 范式 + 单步)。可作为 I1 的一种变体/baseline。
- **I4 CrossView-Attn Chord** — 单步内跨视图注意力注入(GaussCtrl 思路)。可作为 I1 的替代一致性机制做消融。
- **I5 MVChord-Bench** — 单步多视角编辑基准与一致性度量。将作为评测协议在实验阶段复用,而非独立主线。

**理由**:I1+I2 组合同时满足"真·单步去噪 × 多视角一致 × 免训练"的空白象限,并对 2026 最强竞品 RL3DEdit(需训练、6–12 步)和 2511.22228(慢、需轨迹 unroll)都有清晰差异化卖点。
