# Execution Context
_最后同步：2026-06-30（/omp:sync；+4场景泛化 + survey + 求解器消融，投影默认 CG@30）_

> **求解器默认（2026-06-30）**：投影类 recipe(γ=50) `solver="cg"`（symmetric CG，~30步收敛，warp 伴随用 autograd vjp）；γ=1 类保留 jacobi。`--solver-bench` 出残差/时间/质量扫描。PCG 对角无效。ablation 参照 = tgc_p1_jac/prox06_jac。

## 当前任务

**ID:** 待分配（机制探索收口 → 泛化验证 / 写作定位）
**标题:** 在非 bear 场景验证 COMBO 双轴一致性 + proximal-refinement，固化可发表刻画
**状态:** 待分配（本 session 机制实验已收口）
**详细说明:**
本 session 已穷尽 training-free 单步机制空间并形成可发表刻画：
- 两条正交一致性轴：几何重投影 **Ph-Loss** vs 语义 mode **ModeCons**（跨视角 CLIP-image 特征余弦）。
- 三 training-free 机制：cross-view attention（锁 mode/ModeCons↑）、trust-gated projection P_C（锁几何/Ph↓）、proximal refinement（一致地放大语义、恢复保真）。
- ceiling A 精确刻画：convincing 编辑细节天然逐视角 → 全构图锁封顶 ~0.18 CLIP；强编辑必语义重构构图。
下一步 = 选项 1（非 bear 场景泛化）或 选项 3（转写作）。须先补 ≥1 非 bear 场景防过拟合。

## 决策树（本轮实验，h6_combo）
- mode 发散是根因（场级 warp 无法跨 mode 对齐）→ 去噪器层锁 mode = cross-view attention（xview）。
- xview 锁 mode（ModeCons↑）但 Ph 弱 → 叠加 TGC trust-gated jacobi 锁几何（Ph↓）→ COMBO 双轴皆得。
- COMBO P1 g50 eta0 锁构图但石化（CLIP 0.126）→ 去石化两条路：
  - detail-residual η：注入逐视角高频 → η↑ 破锁（eta0.6 起姿态/基座发散）；projected-detail 保锁但 CLIP 仅 ≤0.16。
  - **proximal refinement（ChordEdit optional §4.3 = cleanup/_pred_x0 target-only，xview ON）**：t_end↑ 放大语义、经 cross-view attention 保持一致 → prox1@0.6 = 0.128/0.201/**0.984**（最佳）。迭代 prox 过冲。
- 结论：强编辑必重构构图（statue→wild grizzly），"锁构图"与"强编辑"语义对立 → deliverable 须二选一定位。

## 最终评估配置（compare.py 统一引擎，可复现）
- **新规范运行器 = `compare.py`（根目录）**：所有机制=命名 Recipe（noise/xview/gamma/trust/eta/proj_detail/t_end/n_prox）；`--list` 看全部，`--methods all` 全扫，`--scene` 切场景。已验证复现历史数字（crn/tgc_t1/combo_xview_p1/prox06 完全一致）。旧 h6_*.py 归档 experiments/（仅留负结果机制实现作 provenance）。
- backbone SD-turbo bf16；数据 data/in2n/<scene>/images（6 场景皆有 transforms.json），帧 [1,2,3,4]，512×512。
- 常量（compare.py 顶部）：T_START=0.90, T_DELTA=0.15, T_END=0.30(默认 prox 强度), STEP=1.0；seed 42；KAPPA=2.0。
- 关键 Recipe：`crn`(CRN 基线) / `tgc_t1`(γ=1 均衡) / `tgc_p1`(γ=50 投影) / `xview`(midres mode-lock) / `combo_xview_p1`(锁构图,软) / `locked_eta03`(全锁去软) / `prox05`,`prox06`(proximal refinement 去石化,prox06 最高 ModeCons)。
- 指标：Ph-Loss(VGGT 深度+GT 位姿重投影，floor=0.0894) / CLIP-dir / ModeCons(跨视角 CLIP-image 余弦)。输出 results/compare_<scene>/{summary.json, compare.png}。
- Docker：`docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/app/.hf_cache -w /app -v "$(pwd)":/app chordedit-vggt python3 compare.py --scene bear --methods all`。建议加 `--user "$(id -u):$(id -g)"` 避免输出 root-owned。
- 非 bear 场景需 `--source-prompt/--target-prompt`（仅 bear 在 SCENE_PROMPTS 内置）。

## 上下文积累诊断（避免重复踩坑）
- VGGT 原生 conf 在所有角色不可用（gate ✗ / verifier ✗）——测的是几何估计难度，非编辑不一致。别再用作 gate/verifier。
- 场级机制（γ/η/FFT-band/H4/conf-target）全部撞「源-warp 错配」墙——别再加场级后处理指望锁前景 mode。
- warped/renorm 噪声劣于 identical 噪声（破坏高斯统计）；mode-locking 要 shared noise。
- Ph-Loss 对语义 mode 盲 → 必须配 ModeCons 看 cross-view attention 的真实收益。
- 迭代 proximal（n_prox>1）过冲、Ph 爆；用单次更强 t_end。
- 本机 GPU 0–3（非 4/5/6）；HF_HOME=/app/.hf_cache（NFS root_squash 不能挂 $HOME）；VGGT 配置需联网拉小文件（勿设 HF_HUB_OFFLINE）。
- **代码布局（2026-06-30 重组）**：根 = 核心(pipeline_chord/metrics_mvc/utils/app/evaluate/run_pie_bench) + `compare.py`；`experiments/` = 19 个归档原型 + README(机制→结论映射)；`results/`、`.hf_cache/`、literature PDF、`*.log` 已 gitignore（保留磁盘）。docker 输出默认 root-owned，加 `--user` 或事后 docker chown。

## 待处理的 Agent 反馈
- 无未处理交接。理论严格化轨道（Prop1/2 收尾 + (i)(ii) 缺口）仍保留为平行写作任务，见 theory_derivation §7。
