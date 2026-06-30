# Decision Log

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
