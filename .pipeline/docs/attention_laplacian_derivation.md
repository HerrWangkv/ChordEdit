# Multi-View Editing with an Attention-Laplacian Constraint (无偏对应的图正则)
_在 ChordEdit 单视图目标上，用**注意力亲和度图的拉普拉斯算子**加一个跨视角一致性约束——取代 `wls_derivation.md` 里被证伪的 **warp 拉普拉斯**（§6 几何偏置）。核心：注意力在**目标/编辑域**做对应（grizzly↔grizzly），而非源图几何（statue-pixel↔statue-pixel），故**无源-warp 偏置**。2026-06-30。_

> 与 [[wls_derivation]] 同构：那里耦合算子来自像素 warp $W$（有偏）；这里来自注意力亲和度 $A$（无偏对应）。数据项、求解器（symmetric-CG）、凸性/唯一性全部沿用，只换耦合算子。

---

## 0. 记号
- $M$ 视角；视角 $m$ 的源锚 latent $x^{(m)}$，待估编辑场 $u^{(m)}\in\mathbb R^{T\times d}$（$T$ token、$d$ 通道；latent 域差速度 / $x_0$ 位移）。
- ChordEdit 单视图估计 $c^{(m)}$，精度 $a=t+\delta$（应为有效精度 $a_{\text{eff}}$，见 [[wls_derivation]] §1）。
- 在某自注意力层 $\ell$、分辨率 $T$ token 处，去噪 UNet 前向给出 query/key $Q^{(m)},K^{(m)}$（由噪声态 $z\sim K_\xi(\cdot|x^{(m)})$ 在**目标条件** $c_{\text{tar}}$ 下算出）。

---

## 1. 起点：ChordEdit 单视图目标 = 数据项（精度 $a$）
同 [[wls_derivation]] §1。窗口时间维 WLS 配方后合成一个等效观测 $c^{(m)}$ 与精度 $a$：
$$
\Phi^{(m)}_{\text{single}}(u)=a\,\lVert u-c^{(m)}\rVert^2+\text{const}.
$$
这是要加约束的母体。$c^{(m)}$ 是**普通自注意力**（各视角独立）的单步编辑场——它不含任何跨视角信息。

---

## 2. 关键一步：注意力亲和度 = 无偏的跨视角对应
把所有视角的 key 拼成一个 **KV 池**，视角 $m$ 的 query 在全池上做 cross-attention。定义跨视角**亲和度块**
$$
A_{m\leftarrow n}(p,q)=\big[\operatorname{softmax}_{(n',q')}\big(Q^{(m)}_p\!\cdot\! K^{(n')}_{q'}/\sqrt d\big)\big]_{(n,q)},\qquad
\sum_{n,q}A_{m\leftarrow n}(p,q)=1 .
$$
即 token $(m,p)$ 对 token $(n,q)$ 的注意力权重；行随机（在全池上归一）。

**为何"无偏"**：$A$ 由**目标条件下的特征相似度**决定——它把"走的熊"的 token 对到另一视角"走的熊"的 token，是**编辑后/目标域**的语义对应，**不**经由源图像素几何。对比 warp $W$（来自源图光流，编辑改形后 $W^{\text{src}}\ne W^{\text{tgt}}$ → 系统偏置 $b$，[[wls_derivation]] §6 命门）。

> **无偏假设 (B1)**（与 ChordEdit (A1) 对偶）：在 $A$ 点亮的对应上，跨视角约束无系统偏置：$\mathbb E[u^{(m)}_p-u^{(n)}_q\mid A_{m\leftarrow n}(p,q)>0]=0$。**这是本框架的命门**（见 §6 失效模式）。

---

## 3. 注意力-拉普拉斯正则项
把"同一对应的编辑应一致"写成图二次型（节点=视角×token，边权=亲和度 $A$）：
$$
\boxed{\;R(U)=\tfrac12\sum_{m,n}\sum_{p,q}A_{m\leftarrow n}(p,q)\,\big\lVert u^{(m)}_p-u^{(n)}_q\big\rVert^2\;}
$$
**自动对称（关键便利）**：尽管 $A$ 不对称（$A_{m\leftarrow n}\ne A_{n\leftarrow m}^\top$），二次型 $\sum A_{ij}\lVert U_i-U_j\rVert^2$ 恒等于 $U^\top L_A U$，其中
$$
L_A=D-\tfrac12(A+A^\top),\qquad D=\operatorname{diag}\Big(\tfrac12\textstyle\sum_j(A_{ij}+A_{ji})\Big).
$$
即**对称化在二次型里免费完成**——无需像 warp 情形那样显式补伴随 $W^\top$（[[wls_derivation]] §4 的 (★) 漏掉的正是它）。$L_A\succeq0$（图拉普拉斯）。

跨视角 mode-lock 只需 $m\ne n$ 块；$m=n$ 自块是视角内平滑（可保留或置零，记 $L_A^{\text{xview}}$）。

---

## 4. 统一目标与正规方程（SPD ⇒ CG）
$$
\boxed{\;\Phi(U)=\sum_m a\,\lVert u^{(m)}-c^{(m)}\rVert^2+\lambda\,U^\top L_A U\;}
$$
令 $\nabla_U\Phi=0$：
$$
\boxed{\,H\,U=a\,c,\qquad H=aI+\lambda L_A\,}.
$$
$L_A\succeq0,\ a>0\Rightarrow H\succeq aI\succ0$ ⇒ **唯一极小元**，用 **symmetric-CG** 解（与 [[wls_derivation]] §4(A) 完全同构）。

> **术语诚实**（同 [[wls_derivation]] §4）：仅当 $\lambda L_A$ 是真·先验精度、且 (B1) 成立时它才是 BLUE；一般情形是**无偏 GLS / MAP**。

---

## 5. 冻结亲和度：把"自注意力 vs 全池注意力"变成线性算子（命脉细节）
注意力对 $u$ **非线性**，故"全池 cross-attn 输出 − self-attn 输出 $=L_A u$"**不是**精确线性恒等式。**正确做法**：
1. 前向跑一次，从噪声态 $z$ 抽出亲和度 $A$（**只依赖 $z$，不依赖 $u$**）；
2. **冻结 $A$**，正则项 $U^\top L_A U$ 即对 $u$ 严格二次/凸。

"self-attn 结果 ≈ 全池 cross-attn 结果应一样"是**启发动机**；严格对象是**冻结-$A$ 的拉普拉斯二次型**。

**矩阵-free 矩阵向量积（实现关键）**：把场 $u$ 当作注意力的 **value** 重新聚合一次，即得 $A u$：
$$
(L_A U)^{(m)}_p=d^{(m)}_p\,u^{(m)}_p-\sum_{n,q}\tfrac12(A_{m\leftarrow n}+A_{n\leftarrow m}^\top)(p,q)\,u^{(n)}_q
=\big(Du-\operatorname{Attn}_{A_{\text{sym}}}(U)\big)^{(m)}_p .
$$
结构与 [[wls_derivation]] 的 `_Lsym` 一致——只是聚合由 **warp** 换成 **(对称化)注意力**。CG 原样插入，$A$ 不必显式存（低分辨率层可存）。

---

## 6. 何时成立：无偏条件 (B1) 与失效模式
把跨视角残差分解（对偶 [[wls_derivation]] §6）：
$$
u^{(m)}_p-u^{(n)}_q=\underbrace{(\text{真对应处的编辑差异})}_{\approx0\text{（mode 已锁）}}+\underbrace{(\text{注意力错配})}_{=\text{偏置 }b_A}.
$$
| $A$ 的来源 | 性质 | 处理 |
|---|---|---|
| 目标域语义对应（grizzly↔grizzly） | ✅ 无源-warp 偏置 | 正是 warp 做不到的、改形前景的对应 |
| 注意力**弥散**（attend 到背景/多处） | 软偏置/方差 | 锐化：温度 $\tau$、稀疏化、阈值；多头平均 |
| 注意力**错配**（对到错误内容） | 系统偏置 $b_A\ne0$ | (B1) 失效 → 与 warp 同病，但触发条件不同 |

**核心论断**：$A$ 把 warp 的**几何偏置**换成注意力的**语义对应**——对**改形前景**这是从"原理上不可用"变成"原理上可用"（warp 在此无定义）。但 $A$ 引入**自己的**偏置（弥散/错配），故 (B1) 非自动成立，需 §10 的实证检验。**这不是消灭偏置，是换一个更适配改形前景的偏置源。**

---

## 7. 与"单步注意力"的关系：一次注意力 = 一步 Jacobi/Richardson
对 $H U=ac$ 做阻尼 Jacobi/Richardson 扫描：
$$
U^{(k+1)}=U^{(k)}+\omega\big(ac-(aI+\lambda L_A)U^{(k)}\big).
$$
取 $U^{(0)}=c$、一步：$U^{(1)}=c+\omega(\,\lambda\operatorname{Attn}_{A_{\text{sym}}}(c)-\lambda Dc\,)$——**正是现有 `xview`（把注意力对场施加一次）**。故：
$$
\textbf{one-shot xview}=\textbf{解 }(aI+\lambda L_A)U=ac\textbf{ 的第一次迭代}.
$$
**可证伪预测 (P1)**：解到不动点（CG 收敛）给出的跨视角一致性**严格强于** one-shot xview——这解释并修复"单步注意力偏弱"（[[wls_derivation]] §10 / project_truth 的 H5 弱点），把一次性注意力升级为**解到一致**。

---

## 8. 贝叶斯 / GMRF 读法
$\Phi=-\log$ 高斯后验：似然 = ChordEdit 观测（精度 $a$）；先验 = **注意力图上的 GMRF**（精度 $\lambda L_A$，节点=视角×token、边=注意力亲和度）。MAP $=(aI+\lambda L_A)^{-1}a\,c$。$L_A$ 秩亏（零空间=常场）⇒ **intrinsic（improper）GMRF**，数据项使后验 proper。与 [[wls_derivation]] §5 唯一不同：图的**边来自注意力**而非 warp。

---

## 9. 性质小结
- **凸/唯一**：$a>0\Rightarrow H\succ0$，唯一解（与 $A$/层选择无关）。
- **对称免费**：二次型构造使 $L_A$ 对称 PSD，**无需显式伴随**（胜过 warp-(★)）。
- **求解**：SPD ⇒ symmetric-CG；矩阵-free matvec = 注意力对场聚合一次。
- **退化**：$\lambda=0$ ⇒ 独立 ChordEdit；one-shot ⇒ 现有 `xview`（§7）。
- **可移植**：与 [[wls_derivation]] 同一 WLS/CG 骨架，**warp 算子 ↔ 注意力算子**可热插拔；二者可叠加（warp 管低偏置区几何、attention 管 mode/改形前景）。

---

## 10. 落地与开放问题
1. **亲和度抽取**：把 `CrossViewAttnProcessor` 的 `scaled_dot_product_attention` 换成显式 $\operatorname{softmax}(QK^\top/\sqrt d)$ 以拿到 $A$；多头平均；限**中低分辨率层**（$\le32\times32$，全池 $(M_vT)^2$ 内存可控）。
2. **`_Lattn(u)=Du-Attn_{A_sym}(u)`**：镜像 `_Lsym`，插入现有 `_cg`。
3. **`coupling="attn"` recipe 旋钮**：解 $H=aI+\lambda L_A$。
4. **分辨率对齐**：$A$ 在 attn 分辨率、$u$ 在 $64\times64$ → 在 attn 分辨率耦合后上/下采样，或场降到 attn 分辨率求解。
5. **$\lambda$ 选择**：与 [[wls_derivation]] §9 的 $\gamma$ 同尺度问题；但 attention 与数据项都在 latent 域，原则上更易共尺度（开放）。

---

## 11. 可证伪预测（实验设计）
- **(P1) 解 > one-shot**：CG 解 $L_A$ 的 ModeCons 严格高于 `xview`（§7）。
- **(P2) Ph 是关键未知**：attention 是**语义对应**，未必给几何重投影一致性。若 $A$ 在刚性区与真几何对应相关 → Ph 改善；若纯语义 → 只升 ModeCons 不动 Ph。**这是本方向成败的判据**（对照今天 `xview` 单步 Ph 仅 ~5%）。
- **(P3) 改形前景 attention > warp**：bear（statue→grizzly，高偏置）attention-Laplacian 应胜 warp-Laplacian（[[wls_derivation]] `wls_blue`）；face（低偏置刚性）warp 仍可能在 Ph 上更优 ⇒ 支持**二算子按无偏区分工叠加**（§9）。

> **一句话定位**：把 [[wls_derivation]] 里被证伪的 warp 耦合，换成**目标域注意力对应的图拉普拉斯**——同一个凸 WLS、同一个 CG，但耦合算子从"源图几何（对改形前景有偏）"变成"编辑域语义对应（对改形前景可用）"，并把一次性 cross-view attention 升级为**解到一致**。
