# Execution Context
_最后同步：2026-06-30T(/omp:sync 全量重建；5 路负结果 + wls_blue 暂定最佳)_

> **求解器默认**：投影类 recipe(γ=50) `solver="cg"`（symmetric-CG ~30步，warp 伴随 autograd-vjp）；γ=1 类保留 jacobi。`--solver-bench` 出残差/时间/质量。PCG 对角无效。

## 当前任务

**ID:** 待分配（机制空间彻底收口；用户暂定 `wls_blue` 为最佳，等下一步指令）
**标题:** 由用户拍板 fork —— (a) wls_blue 多场景固化 / (b) few-step / (c) 转写作
**状态:** 待分配（"更聪明的耦合"5 路负结果穷尽，frontier 钉死）
**详细说明:**
- **wls_blue = 当前 deliverable**：xview(锁mode) + WLS 逆方差+源重投影偏置门 加权 warp 投影(γ=50,CG@30)。bear 0.088/0.157/0.958，视觉可一致档保真最高(CLIP 胜启发式 conf 27%)。
- **(a) 多场景固化**：`compare.py --scene face/fangzhou-small/person-small --methods wls_blue --source-prompt.. --target-prompt..`，确认 wls_blue 稳健，存图。最低风险、直接支撑写作。
- **(b) few-step**：唯一未试、可能改 regime 的杠杆——放松严格单步(n_steps 2–4)，给 cross-view attention 多遍把 mode 传播到一致几何。需改 pipeline/cfg n_steps；偏离窄象限"单步"。
- **(c) 转写作**：wls_blue 为方法 + 5 路负结果地图 + frontier/ceiling A 为骨架。

## 决策树（本 session 全程，已收口）
- 三负结果(场级5 / WLS §6 加权 / auto-γ★)：加权/标度斗小方差，主方差是 mode(~0.2) → 杠杆不在 warp/S/γ。
- 试无偏耦合 = 注意力亲和图拉普拉斯（attention_laplacian_derivation.md）：P2✅(32×32 Ph→0.126) 但**解 attention-Laplacian 视觉完全不一致**（冻结 A 弥散，solve 放大错配）；加大 λ 只石化不降 Ph(卡0.13)。第 4 负。
- 试 IRLS（编辑后残差偏置门，从 wls_blue 吸取）：irls_x3 0.124/0.219/0.953(Pareto 支配 baseline) 但**用户判"非常不一致"**。第 5 负。
- **frontier 钉死**：视觉一致需 **Ph≲0.09**(重耦合)→改形前景只能**石化**；保真机制停 **Ph~0.12 视觉不一致**。一致-保真权衡基本(ceiling A)。
- **wls_blue(Ph0.088) = 该 frontier 上"视觉可一致"档保真最高点** → 暂定最佳。

## 最终评估配置（compare.py 统一引擎，可复现）
- backbone SD-turbo bf16；数据 `data/in2n/<scene>/images`（6 场景皆有 transforms.json），帧 [1,2,3,4]，512×512。
- 常量：T_START=0.90, T_DELTA=0.15, T_END=0.30, STEP=1.0；seed 42；KAPPA=2.0。
- 指标：Ph-Loss(VGGT 深度+GT 位姿重投影，floor=0.0894) / CLIP-dir / ModeCons(跨视角 CLIP-image 余弦)。
- 关键 Recipe：`crn`/`tgc_t1`(均衡)/`tgc_p1`,`combo_xview_p1`(投影锁构图)/`wls_p1`,`wls_blue`(WLS权重)/`xview`(mode-lock)/`prox05`,`prox06`(去石化)。
- 新模式：
  - `--gamma-star`：估 σ_c²/σ_dis²/γ★（已证负，mode 方差主导）。
  - `--attn-lap --cap-tokens 256,1024 --lams 5,20,50`：attention-Laplacian 扫描，输出 baseline/oneshot_xview_r{R}/attnLap_r{R}_lam{λ}；存 grid + 逐帧。
- 非 bear 场景需 `--source-prompt/--target-prompt`（仅 bear 内置；face/fangzhou-small/person-small 已配在 SCENE_PROMPTS）。
- Docker 见 orchestrator_state；GPU 3 空闲；加 `--user "$(id -u):$(id -g)"` 避免输出 root-owned。

## 上下文积累诊断（避免重复踩坑）
- **VGGT 原生 conf 不可用**（gate ✗/verifier ✗，测几何难度非编辑不一致）。
- **场级机制全部撞「源-warp 错配」墙**；别再加场级后处理指望锁前景 mode。
- **frontier 钉死（最重要）**：改形前景上视觉一致需 **Ph≲0.09**(重耦合→石化)；任何保真机制(IRLS/attnLap/弱gate)停 **Ph~0.12 视觉不一致**。**别再试"更聪明的耦合/加权/门控"**——5 路全负。改 regime 才有戏(few-step)。
- **加权/标度校准斗不过 mode 方差**（WLS §6、auto-γ★ 双负）；场主方差是 mode(~0.2)。
- **attention 锁几何须 ≥32×32**（16×16 失败）；attention 对 u 非线性 → 必须冻结 A 再线性作用；matvec 经 64→r avgpool（Down^T 用 autograd vjp 保 SPD）。**但解 attention-Laplacian 视觉不一致(冻结 A 弥散，solve 放大错配)**。
- one-shot xview = 解的第一次迭代且**是最好的 attention 用法**；solving 反而破坏一致性。指标(Ph/ModeCons)在 Ph~0.12 区**会误导**(看着像 Pareto，视觉不一致)——必须存图给用户判。
- CLI 模式：`--gamma-star`(负)、`--attn-lap`+`--cap-tokens`/`--lams`(负)、`--irls`+`--irls-iters`/`--irls-tau`(负)。`wls_blue` recipe = 当前最佳。
- warped/renorm 噪声劣于 identical；mode-lock 要 shared noise。Ph-Loss 对 mode 盲 → 必配 ModeCons。迭代 prox(n_prox>1) 过冲。
- **总是存编辑图(grid+逐帧)并主动 SendUserFile**（用户反复要看图，视觉常推翻指标）。见 ~/.claude auto-memory `always-save-edited-images`。
- 本机 GPU 0–3；HF_HOME=/app/.hf_cache（NFS root_squash）；VGGT 需联网拉小文件(勿设 HF_HUB_OFFLINE)。docker 输出默认 root-owned。
- capture 易踩：B=G·Mv（CFG/window，非 Mv）→ 用 `B%n_views==0`；xstate 旗标(cap_tokens)须显式传入。

## 待处理的 Agent 反馈
- 无未处理交接。理论严格化轨道（Prop1/2 收尾 + latent vs pixel warp / 对称 Φ 对角占优 缺口）保留为平行写作任务，见 theory_derivation §7。
- 平行写作待办：精读 FlowSlider/SAM-Flow/FusionEdit 全文做逐点 differentiation 表（related work 用）。
