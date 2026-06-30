# Orchestrator State
_最后同步：2026-06-30T(/omp:sync 全量重建；5 路负结果 + wls_blue 暂定最佳 + frontier 钉死)_

> **工具链**：规范运行器 = 根目录 `compare.py`（机制=命名 Recipe，多场景，已验证复现历史数字）。模式：`--methods <list|all>`、`--solver-bench`、`--gamma-star`、`--attn-lap`(+`--cap-tokens`/`--lams`)。旧 h6_*.py 归档 `experiments/`。`results/`/`.hf_cache/`/PDF/`*.log` 已 gitignore。Docker：`docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=3 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/app/.hf_cache -w /app -v "$(pwd)":/app chordedit-vggt python3 compare.py ...`（GPU 3 空闲）。

## 全局进度看板

| 阶段 | 状态 | 完成/总计 | 备注 |
|------|------|----------|------|
| Survey | done | 62/62 | 三轮 OCR；新颖性收紧到 MULTI-VIEW |
| Ideation | done | 5/5 | I1+I2 选定；机制 H1–H6 |
| Experiment | active | 机制穷尽 + 5路负结果 → wls_blue 暂定最佳 | 双轴×三机制刻画；WLS 框架 + 两类耦合算子；5 路负结果撞同一墙；frontier 钉死(视觉一致需 Ph≲0.09=石化) |
| Publication | near-ready | 0/2 | 解锁：WLS 统一框架 + 两耦合算子 + ModeCons 双轴 + 5路负结果地图 + ceiling A frontier + wls_blue 方法；待 deliverable 多场景固化 / 写作定位 |

## 当前活跃任务
- **机制空间彻底收口；用户暂定 `wls_blue` 为最佳工作点/deliverable**（5 路负结果后）。
- frontier 钉死：改形前景上 视觉一致(Ph≲0.09)⟺石化、保真⟺不一致；wls_blue 是"视觉可一致"档里保真最高的点(0.088/0.157/0.958，CLIP 胜启发式 conf 27%)。IRLS/attnLap 更高 CLIP 但 Ph~0.12 视觉不一致(用户判"非常不一致")，不计入。
- **下一步候选**：(a) **wls_blue 多场景验证**(face/fangzhou/person)固化为 deliverable；(b) few-step 放松严格单步(唯一可能改 regime 的未试杠杆)；(c) **转写作**(wls_blue 为方法、5 路负结果地图+ceiling A 为骨架)。
- 唯一有效一致性机制仍是 one-shot cross-view attention(锁 mode)；改形前景几何一致无 training-free 解(ceiling A)。

## 最近完成任务（最近5条）
- **IRLS 编辑后残差偏置门（2026-06-30）— 第5负结果**：`compare.py --irls`(`_wls_weights_from_field`/`run_irls`)。irls_x3 0.124/0.219/0.953(Pareto 支配 baseline，dominate attnLap) 但**用户判"非常不一致"**→ frontier 钉死。
- **Attention-Laplacian 推导+实现+扫描+视觉判读（2026-06-30）— 负结果**：P2✅(32×32 Ph→0.126) 但解 attention-Laplacian **视觉完全不一致**(冻结 A 弥散 solve 放大错配)；加大 λ 只石化不降 Ph。
- **auto-γ★ 校准实验（2026-06-30）— 负结果**：mode 方差(~0.2)压几何分歧，γ★ 失稳(2/4 爆)。
- **WLS §6 权重实现+验证（2026-06-30）— 净负结果**：`wls_blue` 视觉不胜启发式 conf gate（但同档保真最高，故暂定最佳）。
- **ChordEdit $t$ 核实 + $\gamma$ 洞见（2026-06-30）**：写入 wls_derivation §1/§9。

## 决策点
- **已结案**：5 路负结果 + 用户视觉判读 → "更聪明的耦合"穷尽；frontier 钉死(视觉一致需 Ph≲0.09=石化)；**wls_blue 暂定最佳 deliverable**。
- **待用户拍板的 fork（改约束，非加 gate）**：(a) wls_blue 多场景固化 / (b) few-step 放松单步 / (c) 转写作。用户倾向"暂时停在 wls_blue"。
- **deliverable 定位**：wls_blue = 投影档(γ=50)+WLS权重+xview，视觉可一致档保真最高(略软)。强编辑必重构构图仍是固有边界。

## 下一步建议
- **若继续做效果**：唯一未试且可能改 regime 的杠杆 = **few-step**(2–4 步 cross-view attention 传播 mode，RL3DEdit 一致性正源于此)；其余"更聪明耦合"已证穷尽。
- **若收**：wls_blue 多场景(face/fangzhou/person)固化为 deliverable + 存图，再转写作。
- 写作主线：**WLS 统一框架**(symmetric-CG) + 两类耦合算子(warp/attention-Laplacian) + **5 路负结果地图** + **frontier/ceiling A 精确刻画**(Ph≲0.09⟺石化) + ModeCons 双轴；wls_blue 为 frontier 上保真最优可一致点。
