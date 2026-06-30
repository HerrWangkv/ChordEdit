# Multi-View Editing as One Weighted Least Squares (WLS / BLUE / GMRF)
_从 ChordEdit 的优化目标出发，把"warp 邻居=对本视角场的带噪观测"直接并入目标，得到统一的加权最小二乘。2026-06-30。_

## 0. 记号
- $M$ 视角；视角 $m$ 的清洁源锚 $x^{(m)}$；待估编辑场 $u^{(m)}$（latent 域差速度 / $x_0$ 位移）。
- 对应 $W_{m\leftarrow n}$（视角 $n\to m$，线性，行随机 $\lVert W\rVert_\infty\le1$）；可视性 $v_{m\leftarrow n}(p)\in\{0,1\}$。

---

## 1. 起点：ChordEdit 单视图目标 = 时间维 WLS
预训练模型在窗口 $\xi\in[t-\delta,t]$ 的噪声态 $z\sim K_\xi(\cdot|x^{(m)})$ 上被查询，给出编辑场的**带噪观测**
$$
R^{(m)}(\xi)=\mathbb E_{z}\big[B_\xi\,\Delta Q(z,\xi)\big]=u^{(m)}+\varepsilon(\xi),\qquad \mathbb E[\varepsilon]=0 .
$$
ChordEdit 用因果先验 $\hat u^{(m)}_{t-\delta}$ 和窗口观测做低能（WLS）融合：
$$
\Phi^{(m)}_{\text{single}}(u)=t\,\lVert u-\hat u^{(m)}_{t-\delta}\rVert^2+\int_{t-\delta}^{t}\lVert u-R^{(m)}(\xi)\rVert^2 d\xi .
$$
配方后，所有时间项合成**一个等效观测** $c^{(m)}$（Chord 估计，eq. (5)）与一个**精度** $a:=t+\delta$：
$$
\boxed{\;\Phi^{(m)}_{\text{single}}(u)=a\,\lVert u-c^{(m)}\rVert^2+\text{const}\;}\qquad(\text{精度}=a)
$$
即"$c^{(m)}$ 是 $u^{(m)}$ 的一次精度为 $a$ 的观测"。这是我们要扩的母体。

> **精度的诚实标注（核实自 ChordEdit 原文，关联 §9）**：$a=t+\delta$ 是把窗口当**独立单位精度**观测积分而来；但 $R^{(m)}(\xi)$ 是对同一 $x^{(m)}$ 的相邻噪声态查询，**时间相关**，故 $\delta$（乃至先验权重 $t$）系统性高估真实精度，应记**有效精度** $a_{\text{eff}}\le t+\delta$。这不是新 bug：ChordEdit 附录 B.2「$t$ as progress」中 $t$ 是 OT 进度时间，先验权重 $=t$ 出自假设 **(A3)**「$[0,t-\delta]$ 累积动能 ⇒ 先验精度 $\propto$ 已流逝时间」（比例常数取 1）；**Remark (iii) 明言** $(t,\delta)$ 可换成 density-weighted effective durations「without changing the closed form」。单视图里 $t:\delta$ 同尺度、比值稳健 ⇒ 确实无害；**但本框架要让 $a$ 与跨视角 $S$ 平权（§3），二者不同尺度，$a$ 的绝对标度首次变得 load-bearing**——见 §9。

---

## 2. 关键一步：warp 邻居 = 对 $u^{(m)}$ 的又一次带噪观测
视角 $n$（与 $m$ 共视）把它的场搬到视角 $m$，得 $y_{m\leftarrow n}:=W_{m\leftarrow n}u^{(n)}$。建模为
$$
y_{m\leftarrow n}=u^{(m)}+\eta_{m\leftarrow n},\qquad \mathbb E[\eta_{m\leftarrow n}]=b_{m\leftarrow n},\quad \mathrm{Var}=\sigma^2_{m\leftarrow n}(p).
$$
- **可视性**决定观测**在不在**（$v=0$ 处无观测）。
- **逆方差** $1/\sigma^2_{m\leftarrow n}$ 决定**信多少**。
- $b_{m\leftarrow n}$ 是**偏置**（见 §6，决定该框架成立与否）。

定义统一权重（"有原则的 trust gate"）
$$
S_{m\leftarrow n}(p)=\operatorname{diag}\!\Big(\frac{v_{m\leftarrow n}(p)}{\sigma^2_{m\leftarrow n}(p)}\Big).
$$

---

## 3. 统一目标：一段式多视角 WLS
把每个 warp 邻居当观测，并入 §1 的母体，对所有视角联合：
$$
\boxed{\;\Phi(U)=\sum_{m} a\,\lVert u^{(m)}-c^{(m)}\rVert^2
+\sum_{m\ne n}\big\lVert S_{m\leftarrow n}^{1/2}\big(u^{(m)}-W_{m\leftarrow n}u^{(n)}\big)\big\rVert^2\;}
$$
第一项 = 时间维（ChordEdit）观测；第二项 = 跨视角观测。**两类观测在同一个 WLS 里融合**，$\beta$/启发式 trust 被**逆方差**取代。$S\equiv0$ 退回独立 ChordEdit。

---

## 4. 正规方程：精确解(BLUE) vs 块-Jacobi 扫描((★))
对 $u^{(k)}$ 求梯度。$u^{(k)}$ 出现在三处：数据项、以 $k$ 为**目标**的对 $(k,n)$、以 $k$ 为**源**的对 $(m,k)$（在 $W_{m\leftarrow k}u^{(k)}$ 内）。令 $\nabla_{u^{(k)}}\Phi=0$：
$$
a\big(u^{(k)}-c^{(k)}\big)
+\underbrace{\sum_{n} S_{k\leftarrow n}\big(u^{(k)}-W_{k\leftarrow n}u^{(n)}\big)}_{\text{目标项}}
-\underbrace{\sum_{m} W_{m\leftarrow k}^{\!\top} S_{m\leftarrow k}\big(u^{(m)}-W_{m\leftarrow k}u^{(k)}\big)}_{\text{源项（伴随 }W^\top\text{）}}=0 .
$$

**(A) 精确最小化（BLUE）** —— 保留伴随项，得**对称** SPD 系统
$$
\boxed{\,H\,U=a\,c,\qquad H=aI+L\,},\qquad
(LU)^{(k)}=\sum_n S_{k\leftarrow n}(u^{(k)}-W_{k\leftarrow n}u^{(n)})-\sum_m W_{m\leftarrow k}^{\!\top}S_{m\leftarrow k}(u^{(m)}-W_{m\leftarrow k}u^{(k)}).
$$
$L\succeq0$（平方和）$\Rightarrow H\succeq aI\succ0$ ⇒ **唯一极小元**。用 **CG** 解（$W^\top$ 由 warp 的 autograd-vjp 免费给出）。
> **术语诚实（BLUE vs GLS）**：它是**最小方差无偏 (BLUE)** 仅当权重 $S=\Sigma^{-1}$（真·逆协方差）**且**观测无偏（§6）。但 §8 的 $\sigma^2$ 是启发式估的、§6 无偏未必成立 ⇒ 一般情形它只是**无偏 GLS**（consistent，非 efficient）。下文"BLUE"均应读作「在所给 $S$ 度量下的 GLS，协方差正确且无偏时退化为 BLUE」。这也解释了 §10 的负结果：错配的 $S$ 本就不是 BLUE，只是又一个权重选择。

**(B) 块-Jacobi 扫描（近似）** —— 把邻居 $u^{(n)}$ 当**固定**、丢掉伴随项，得**有向**更新
$$
\boxed{\,u^{(k)}=\frac{a\,c^{(k)}+\sum_n S_{k\leftarrow n}W_{k\leftarrow n}u^{(n)}}{a+D_k}\,}\quad (D_k=\textstyle\sum_n S_{k\leftarrow n})\tag{$\star$}
$$
即原 (★)（$\gamma=\beta/a$ 折进 $S$）。

> **本框架下的新认知（已收紧）**：精确解是**对称系统 (A)** 的极小元。有向 (★) **丢掉伴随项 $W^\top$**，其不动点解的是 $(aI+L_{\text{dir}})U=ac$，而 $L_{\text{dir}}\ne L_{\text{sym}}$ ⇒ (★) 是**另一个估计量**（单向 consensus），**并非** (A) 的迭代逼近——两者**不动点不同**，仅当 $W$ 对称或 $S\to0$ 时重合（求解器消融里那个非零 `field_l2_diff` 即此缝）。所以用 **symmetric-CG** 的正当性是「**CG 解的才是变分目标 (A)**」，而不是「(★) 也收敛到同一解」。

---

## 5. 贝叶斯/GMRF 读法
$\Phi=-\log$ 高斯后验：似然=ChordEdit 观测（精度 $a$），先验=视角图上的 warp-平滑（精度 $S$，节点=视角、边=对应）。MAP=GLS=BLUE，即 $HU=ac$。整套 = **视角图上的高斯马尔可夫随机场推断**。

---

## 6. 何时成立：无偏条件（全框架的命门）
BLUE 要求每个观测**无偏**：$\mathbb E[W_{m\leftarrow n}u^{(n)}\,|\,u]=u^{(m)}$，即 $b_{m\leftarrow n}=0$。分解
$$
W_{m\leftarrow n}u^{(n)}-u^{(m)}
=\underbrace{(W^{\text{src}}-W^{\text{tgt}})u^{(n)}}_{\text{几何改变 → 偏置 }b}
+\underbrace{(\text{latent 非等变})+(\text{有损重采样})}_{\approx\text{ 零均值噪声}}.
$$
| 来源 | 性质 | WLS 处理 |
|---|---|---|
| 重采样 / latent 非等变 | 近似零均值 | ✅ 并入 $\sigma^2$，融合=**真·方差缩减** |
| 几何**改变**编辑（源 warp≠目标对应） | **系统偏置** $b\ne0$ | ⚠️ 违反 Gauss–Markov，融合**注入偏置**（=涂抹/mode 拉偏） |

⇒ 正确做法两条：**(1)** 权重用**逆方差**（由 cycle-consistency 残差 / warp Jacobian / 重投影残差估 $\sigma^2$）；**(2)** 在**有偏区**把 $S\to0$——而检测偏置 training-free 要用**重投影残差**（比较视角），**不是** VGGT conf（测难度非偏置）。无法靠"更聪明的加权"消掉几何偏置 ⇒ 改形前景仍需 **cross-view attention**（不经 warp，在各自目标几何里生成同一 mode）。

---

## 7. 性质小结
- **凸/唯一**：$a>0\Rightarrow H\succ0$，唯一 BLUE（与 $W$/遮挡无关）。
- **求解**：SPD ⇒ CG（精确、$\sqrt\kappa$）；(★) 是 Jacobi 扫描（$\gamma$ 大时 $q\to1$ 慢）。
- **退化**：$S\equiv0$ ⇒ 独立 ChordEdit；$W=I,S=$const ⇒ naive averaging。
- **统一**：时间维(Chord)与多视角融合并入**同一** WLS，$c^{(m)}$ 与 $W u^{(n)}$ 平权为两类观测。
- **可移植**：与编辑器解耦——任何产 $c^{(m)}$ 的方法都能套这套 BLUE 融合。

---

## 8. 落地（recipe 变体）
1. **逆方差权重**：$S_{m\leftarrow n}=v\cdot(\sigma^2)^{-1}$，$\sigma^2$ 由 FB cycle 残差 + warp Jacobian + 重投影残差估。
2. **偏置门控**：重投影残差大处 $S\to0$。
3. **解**：symmetric CG（已实现）。4 场景验证：预测在**无偏区**比启发式 trust 更稳/保真更好，改形前景仍需 attention。

---

## 9. 标度校准：耦合强度 $\gamma$ 是可导出量，不是超参
§3 把时间观测（精度 $a$）与跨视角观测（精度 $S$）并入同一 WLS；实现里二者相对强度 = $\gamma=\beta/a$，历来**手调**。但由 §1 与 §6：$a$ 来自**时间标度**（应为有效精度 $a_{\text{eff}}$，修正窗口时间相关），$S$ 来自**像素残差标度**（FB cycle / warp Jacobian / 重投影，§8）。二者**本是同一 $u$-空间的逆方差**——只要都校准到**共同方差尺度**，$\gamma$ 即**自动落出**：
$$\gamma^\star=\frac{\text{(跨视角观测精度尺度)}}{a_{\text{eff}}}.$$
这正是 ChordEdit **Remark (iii)** deferred 的 "effective duration" 那一步：**单视图无害**（$t:\delta$ 同尺度、比值抵消），**多视角首次 load-bearing**（$a$ 要与 $S$ 跨尺度平权）。
- **可发表论断**：在"人人手调 consistency weight"的领域里给出 training-free **且** hyperparameter-free 的耦合权重——且其必要性可由"多视角让 ChordEdit 的标量时间权重失去尺度自由"严格论证。
- **验证（待跑，EV 高）**：4 场景比较 auto-$\gamma^\star$ 与手扫 Pareto 甜点；命中=坐实，不命中=尺度外仍有结构（亦有信息）。
- **诚实边界**：求解器消融已知「xview 开启后求解器/权重的视觉差别基本消失」（一致性主要来自 cross-view attention）⇒ $\gamma^\star$ 是**几何轴 (Ph) / 鲁棒性 / 无超参**的理论贡献，**非肉眼画质提升**。

---

## 10. 实证与边界（本仓 2026-06-30）
- **§6 权重已实现并验证**：`compare.py::_build_wls_weights`——逆方差 $1/\sigma^2$ = FB cycle 残差 + warp Jacobian $|\nabla\text{flow}|^2$；偏置门 $=\exp(-\tfrac12(z/\tau)^2)$ 来自**源 latent** 跨视角重投影残差。recipe `wls_blue` 仅 `weights` 旋钮异于启发式 `combo_xview_p1`（求解器/xview/$\gamma$ 全同）。
- **结果（仅投影档 γ=50/CG@30）**：bear（高偏置）指标似 Pareto（CLIP 0.124→0.157 **+27%**、ModeCons 略升、Ph≈）但**视觉平手**；face（低偏置）**视觉更差**（ModeCons 0.969→0.947 可见掉）。
- **净负结果**：**有原则的逆方差+重投影偏置门，视觉上不胜启发式 conf gate**（高偏置平手、低偏置更差）。CLIP 升只是偏置门把前景耦合调弱（少糊 ≠ 更对）。⇒ 实证 §6 命门：**连统计最优权重都消不掉几何偏置墙**；杠杆不在 $S$。
- **测试强度保留**：偏置门用**源 latent** 残差，看不到**编辑导致**的几何偏置（$b_{m\leftarrow n}=(W^{\text{src}}-W^{\text{tgt}})u^{(n)}$ 依赖 $u$）。更强检验 = 用**编辑估计 $c$ 的**重投影残差作 gate → **IRLS**（鲁棒核 + 按当前 $u$ 迭代重加权，gate 随之内生）。
- **方向收口**：加权分支**冻结为说明性负结果**；真正杠杆 = 把 **cross-view attention 作第三类无偏观测**并入 §3（attention 在各自目标几何里原生生成同一 mode → **构造性无偏**，绕过 warp 偏置）：
$$\Phi(U)\;{+}{=}\;\sum_m \big\lVert (S^{\text{attn}}_m)^{1/2}\,(u^{(m)}-a^{(m)})\big\rVert^2,$$
配合 §9 的 $\gamma^\star$ 导出 → 框架**内含**唯一有效的一致性机制，而非将其作外挂逃逸口。
