6
2
0
2

r
a

M
5
2

]

V
C
.
s
c
[

2
v
3
8
0
9
1
.
2
0
6
2
:
v
i
X
r
a

ChordEdit: One-Step Low-Energy Transport for Image Editing

Liangsi Lu1, Xuhang Chen2, Minzhe Guo1, Shichu Li3, Jingchao Wang4, Yang Shi1†
1Guangdong University of Technology 2Huizhou University
3Shenzhen University 4Peking University
† Corresponding author: sudo.shiyang@gmail.com
Project page: https://chordedit.github.io

Figure 1. ChordEdit. These examples demonstrate our model agnostic, training-free and inversion-free method operating on fast gener-
ative models. ChordEdit mitigates the failures of naive single-step editing by deriving a stable, low-energy control field based on optimal
transport theory. This field’s stability permits a single, large integration step, facilitating precise edits that preserve non-edited regions.
Results shown use SD-Turbo (top two rows) and SwiftBrush-v2 (bottom row). Labels indicate the desired semantic change.

Abstract

The advent of one-step text-to-image (T2I) models offers
unprecedented synthesis speed. However, their application
to text-guided image editing remains severely hampered, as
forcing existing training-free editors into a single inference
step fails. This failure manifests as severe object distortion
and a critical loss of consistency in non-edited regions, re-
sulting from the high-energy, erratic trajectories produced
by naive vector arithmetic on the models’ structured fields.
To address this problem, we introduce ChordEdit, a model
agnostic, training-free, and inversion-free method that fa-

cilitates high-fidelity one-step editing. We recast editing as
a transport problem between the source and target distribu-
tions defined by the source and target text prompts. Lever-
aging dynamic optimal transport theory, we derive a prin-
cipled, low-energy control strategy. This strategy yields a
smoothed, variance-reduced editing field that is inherently
stable, facilitating the field to be traversed in a single, large
integration step. A theoretically grounded and experimen-
tally validated approach allows ChordEdit to deliver fast,
lightweight and precise edits, finally achieving true real-
time editing on these challenging models.

1

snowgroundhorseunicornfallspringsweaterdown jacketrealityanimationcrownfestive hatsalmonbreadfoxdogw/ catw/o catEdited imageReal imageEdited imageReal imageEdited imageReal image 
 
 
 
 
 
1. Introduction

The advent of one-step text-to-image (T2I) models, such
as SD-Turbo [28], SwiftBrush-v2 [5] and InstaFlow [19],
has introduced a new paradigm of real-time image synthe-
sis. By distilling large-scale diffusion models [16, 31] into a
compact, single-step inference pathway [17, 18, 20, 31, 36],
these models offer unprecedented speed, promising truly in-
teractive applications. This progress naturally raises the ex-
pectation that this real-time capability can be directly lever-
aged for the nuanced task of text-guided image editing.

However, this promise for flexible real-time text-guided
image editing remains unmet. Existing one-step text-guided
method [24] achieves fast performance by training dedi-
cated networks, sacrificing model-agnostic flexibility and
relying on precise inversion. A more flexible alternative, the
training-free and inversion-free approach, typically com-
putes an editing field by differencing the drifts conditioned
on source and target prompts [14, 36]. Despite its efficacy
in traditional multi-step generators, this simple drifts ap-
proach fails when forced into the one-step models. The fail-
ure manifests as severe object distortion, where the edited
entity is warped beyond recognition, and a critical loss of
consistency in non-edited regions, causing the background
and surrounding structures to disintegrate. These failure
modes are visualized in Figure 3. The root cause lies in
the editing field computed via naive differencing. While
one-step models are distilled to create stable, direct paths
from noise to image, this distillation process yields a highly
non-linear and sensitive mapping from the text condition
to the vector field. Consequently, the naive editing field is
inherently unstable, representing the arithmetic difference
of two large-magnitude, divergent trajectories, resulting in
an erratic, high-energy control field. Applying this volatile
field in a single, large integration step tends to accumulate
significant error, causing the observed distortions.

To overcome these challenges, we introduce ChordEdit,
a training-free, inversion-free and lightweight method that
facilitates high-fidelity on fast T2I models. We adopt a
different perspective from simple vector arithmetic and re-
cast the editing problem from the principled perspective
of dynamic optimal transport (OT) [2], seeking a low-
energy chord to transport the source image distribution
to the target. Our key contribution is the Chord Control
Field, a theoretically-grounded, time-weighted average of
the source and target drifts that replaces the instantaneous,
erratic drift difference. This formulation acts as a potent
temporal smoothing operator, yielding an inherently sta-
ble, low-energy field that can be traversed in a single, large
integration step. Following this transport, a lightweight
proximal refinement can be optionally applied to enhance
target semantics. Our framework operates as a black-box
by querying the model’s velocity or equivalent field to
compute our distinct control field, ensuring model agnos-

Figure 2. Comparing ChordEdit (SD-Turbo) against one-step,
few-step, and multi-step editing methods on PIE-bench [11], eval-
uating performance on background consistency (PSNR), seman-
tic alignment (CLIP, referring to CLIP-Edited) [27], and Runtime.
Our method facilitates real-time text-guided editing while yielding
highly competitive results.

Figure 3. One-Step Simple drift editing fails. ChordEdit pre-
serves structure. Simple drifts, a direct drift-difference from a
one-step model, induce a high-energy, non-smooth vector field,
yielding two disqualifying failures: (i) severe object distortion
and (ii) background breakup and spurious structures. Zoomed
crops (bottom) highlight the distortions in Simple drifts versus the
faithful, photorealistic result of ChordEdit.

ticism. Our experimental results on the PIE-bench [11]
benchmark demonstrate that our principled low-energy field
addresses the core instability of one-step editing, achiev-
ing state-of-the-art efficiency while maintaining high back-
ground preservation and semantic fidelity.

2. Related Work

We provide a full discussion of related work in the Ap-
pendix. Prior work includes GAN-based editing [9, 33] and
various diffusion/flow-based editors built on fast T2I mod-

2

202122232425PSNR Score →MasaCtrlPlug-and-PlayFlowEditTurboEditInfEditInstantEditSwiftEditChordEditVRAM Usage7000 MiB12000 MiB15000 MiB100101102Runtime(s)2021222324CLIP Score →MasaCtrlPlug-and-PlayFlowEditTurboEditInfEditInstantEditSwiftEditChordEditcolorful-> redReal image ChordEditSimple driftsels [5, 13, 16, 19, 28, 31]. These editors often require iter-
ative, multi-step inversion [8–11, 15, 22, 23, 25, 33, 34] or
few-step acceleration [1, 6, 7, 26, 29, 35], making real-time
interaction infeasible.

A central challenge lies in one-step editing. Training-
free differential methods [4, 21], such as InfEdit [36],
FlowEdit [14], are stable when averaged over multiple
steps but collapse in the single-step limit due to high en-
ergy and variance. These failure modes are visualized
in Figure 3. Conversely, methods such as SwiftEdit [24]
achieve one-step performance by training a dedicated in-
version network, sacrificing model-agnostic flexibility [12,
32, 38]. ChordEdit operates in this challenging training-
free, inversion-free, single-step regime. Instead of relying
on multi-step averaging or trained inverters, we introduce
a Chord control field to stabilize the transport, achieving a
low-energy, low-variance edit.

3. Preliminaries

3.1. Conditional Probability Flow and the Editing

Problem

Let t ∈ [0, 1] be the time, xt be the image state, and c be the
text condition. A pre-trained text-to-image model induces a
conditional probability flow with drift v(xt, t, c), defined as

dxt
dt

= v(xt, t, c).

(3.1)

We denote the distribution of xt as pt(x | c), where
p1 is the data distribution and p0 is the prior distribution.
Given prompts csrc and ctar, we denote an initial image
xsrc := x1 ∼ p1(x | csrc) and a edited image xtar := x0 ∼
p0(x | ctar). Editing amounts to transporting x1 to x0 by
modifying the source flow with the instantaneous residual

∆v(xt, t) = v(xt, t, ctar) − v(xt, t, csrc),

(3.2)

which is the ideal continuous-time control aligning the two
conditional dynamics.

3.2. Observable Model at Noisy States

Section 3.1 defines the ideal flow state xt. We fix the editing
anchor to the clean source state xτ := x1. In practice we
cannot access xt at arbitrary t, we therefore query the model
at a synthetic noisy proxy z ∼ Kt(· | xτ ) drawn from a for-
ward noising kernel Kt(· | xτ ) that mimics the noise level at
time t. Let Q(z, t, c) denote the model’s observable output.
For source/target prompts csrc, ctar define the conditional
residual ∆Q(z, t) = Q(z, t, ctar) − Q(z, t, csrc). Let Bt
be a time-only linear map from the codomain of Q(·, t, ·) to
a fixed comparison space U (e.g. drift/velocity units). The
observable proxy field is

R(xτ , t) = E z∼Kt(·|xτ )

(cid:2) Bt ∆Q(z, t) (cid:3).

(3.3)

The expectation E[·] is over the kernel randomness. In
practice we use shared-noise Monte Carlo. If the model ex-
poses the drift directly, we take Bt ≡ I and Eq.(3.3) reduces
to E[∆v(·, t)]. Although the theory is continuous in t, we
evaluate Q on a discrete grid {t, t − δ}. This discretization
does not alter the definitions above.

3.3. Model Parameterizations and the Observable

Output Q

We instantiate Q and Bt for common one-step models. In
all cases Bt is linear and time-dependent only. For noise-
prediction models, such as SD-Turbo [28],

Q(z, t, c) = ˆϵθ(z, t, c),

Bt(ˆϵ) = A(ϵ)

t ˆϵ,

(3.4)

t

where A(ϵ)
, a function of the schedule αt, σt, maps to
the drift/velocity comparison domain U and ˆϵ is predicted
noise. Closed-form coefficients for A(ϵ)
are listed in the
Appendix. For velocity models, such as InstaFlow [19],

t

Q(z, t, c) = vθ(z, t, c),

Bt ≡ I,

(3.5)

where vθ is velocity prediction. Other parameterizations,
such as score-to-drift, x0 heads, or consistency models, fit
the same template via a time-only linear Bt. Details are
deferred to the Appendix.

4. ChordEdit

Our goal is a training-free, inversion-free editing scheme
that remains stable under one-step inference. A Key chal-
lenge is that the ideal editing field is unknown, and its
naive proxy is high-energy and irregular. As shown in Fig-
ure 4, we derive a low-energy estimator by integrating the
dynamic optimal transport (OT) view with the observable
model of Sec. 3.

4.1. OT View: Editing as an Estimation Problem

We define the transport density ρt(x) as the density evolv-
ing from the source boundary ρ1 = p1(· | csrc) to the target
boundary ρ0 = p0(· | ctar). We define ut(x) as the editing
vector field that drives this transport. The ideal ut is the one
that solves the Benamou–Brenier dynamic OT problem:

min
ρ, u

(cid:90) 1

(cid:90) 1
2

0

∥ut(x)∥2 ρt(x) dx dt

(4.1)

s.t. ∂tρt(x) + ∇x ·(cid:0)ρt(x) ut(x)(cid:1) = 0.

This ideal field ut is unknown. We can only access it
via the R(xτ , t), which was defined in Eq. (3.3). We posit
a measurement model where the observable R is the true
field ut corrupted by a zero-mean noise term εt:
R(xτ , t) = ut(xτ ) + εt, E[εt] = 0.

(4.2)

A naive approach would use unai = R as the control,
but this noisy measurement’s high-energy nature renders it
unstable for single-step integration.

3

Figure 4. Comparison of editing field stability. (a) Multi-step Simple Drift: In conventional multi-step diffusion, the iterative application
of the simple drift ∆v ensures a stable trajectory. (b) One-step Simple Drift: In distilled models, the naive field ∆v(xt, t) is high-energy
and volatile. A single, large integration step (solid arrow) accumulates significant error and deviates significantly, as the erratic underlying
path (dashed) confirms. (c) Editing by ChordEdit (Ours): We derive a stable, low-energy Chord Control Field by time-averaging the
observable fields R(xτ , t) and R(xτ , t − δ). This smoothed field facilitates an accurate, single-step transport (red arrow) that faithfully
reaches the target xtar.

4.2. Chord Control: A Low-Energy Local Estima-

tor

To resolve the instability of the naive field, we seek a locally
smoothed, low-energy estimator ˆut for the true field ut. Fix
a short window [t − δ, t] and an anchor xτ . We determine
a locally constant estimate u ∈ Rd by minimizing a strictly
convex quadratic surrogate Φt(u; xτ ):

Φt(u; xτ ) = t ∥u−ˆut−δ(xτ )∥2+

(cid:90) t

∥u−R(xτ , ξ)∥2 dξ.

t−δ

(4.3)
This objective which derived in the Appendix balances
a recursive energy prior ˆut−δ against agreement with the
new measurements R. Setting ∇uΦt = 0 yields the unique
minimizer:

u⋆
t (xτ ) =

t
t + δ

ˆut−δ(xτ ) +

1
t + δ

(cid:90) t

R(xτ , ξ) dξ.

t−δ

(4.4)
Leveraging first-order causal approximations, namely
t−δ R(xτ , ξ)dξ ≈ δR(xτ , t),

ˆut−δ ≈ R(xτ , t − δ) and (cid:82) t
we obtain the practical Chord Control Field:

ˆut(xτ ) =

t R(xτ , t − δ) + δ R(xτ , t)
t + δ

.

(4.5)

Eq. (4.5) is a causal one–sided kernel smoothing (ˆu =
Kδ ∗ R) of the naive field R, where the kernel satisfies
Kδ ≥ 0, (cid:82) Kδ = 1, and supp Kδ ⊂ [0, δ]. As proven in
Appendix, this averaging provides critical numerical sta-
it is an L2–contraction,
bility. By Jensen’s inequality,
(cid:82) ∥ˆu∥2 ≤ (cid:82) ∥R∥2, suppressing high-energy spikes. Since
differentiation commutes with the temporal convolution, the

4

L∞-norms (supremum norms) of the field, its time deriva-
tive, and its spatial gradient are all contracted, i.e., ∥ˆu∥∞ ≤
∥R∥∞, ∥∂t ˆu∥∞ ≤ ∥∂tR∥∞, and ∥∇x ˆu∥∞ ≤ ∥∇xR∥∞.
This directly tightens the standard consistency proxy for ex-
plicit Euler

C(u) := ∥∂tu∥∞ + ∥∇xu∥∞ ∥u∥∞,

(4.6)

which, when applied to our chord field ˆu and the naive field
R, yields Ccho ≤ Cnai. This reduces the local truncation er-
ror Mf , which is bounded by C(u), and thus tightens the
global O(h) error bound for our h = 1 step (Appendix
Thm. C.6). Furthermore, the step-size stability margin,
governed by ∥∇xu∥∞, is preserved or improved (Appendix
Prop. D.7). Eq. (4.5) thus enforces a smoother, lower-
energy path, mitigating the numerical fragility of the naive
approach, as shown in Figure 5.

4.3. Proximal Refinement
Given the prediction xpred from one-step transport, we in-
troduce an optional proximal refinement. This step, imple-
mented as a single forward pass using only ctar, serves to
amplify target semantics for challenging edits:

prox(cid:0)xpred, tc, ctar

(cid:1) = Btc Q(cid:0)xpred, tc, ctar

(cid:1) ,

(4.7)

implemented as one native “predict-x0” call with a fixed
This plug-and-play step requires no re-
noise draw.
inversion, and is not part of the transport. All energy metrics
are computed before it. This approach separates structure-
preserving transport from semantic enhancement, similar to
strategies in multi-step methods [14]. We visualize the ef-
fect of this step in Figure 6, and provide a detailed ablation
study in the Appendix.

(a) Editing by Multi-stepsSimple Drift(c) Editing by ChordEdit(b) Editing by One-stepSimple Drift......dog -> liondog -> liondog -> lionages. This benchmark comprises 700 samples distributed
across 10 distinct editing categories, where each instance
provides a source image, textual prompts, and a precise
ground-truth mask delineating the edit region. We assess
performance along two critical axes: background fidelity
and semantic alignment. Background fidelity is quanti-
fied using Peak Signal-to-Noise Ratio (PSNR) and Mean
Squared Error (MSE), computed exclusively on the non-
edited regions. Semantic alignment with the target in-
struction is measured via CLIP-Whole and CLIP-Edited
scores [27], which evaluate the textual-visual consistency
of the entire image and the modified region, respectively.

Implementation details. Code is available in supplemen-
tary material. All experiments are conducted on a single
NVIDIA Titan 24GB GPU. Our framework consists of the
1-NFE Chord transport step and an optional 1-NFE prox-
imal refinement. To present the best overall performance,
our default ChordEdit (NFE=2) includes this refinement
(parameters: n = 1, t = 0.90, δ = 0.15, λ = 1.00,
tc = 0.30). These defaults reflect a clear trade-off, as
δ balances stability against semantic strength, while t and
λ jointly control the transport’s semantic intensity, and tc
amplifies the final edit. We also report the transport-only
ChordEdit (w/o prox) in Table 1. For a fair comparison of
background fidelity, all methods were similarly evaluated
without the use of any internal or external protective masks.
We compare against representative multi-/few-/one-step ed-
itors. We note that many state-of-the-art editors, especially
few-step methods, are architecturally coupled with specific
models, such as TurboEdit with SDXL-Turbo, InstantEdit
with PeRFlow. Therefore, to fairly evaluate each method’s
optimal performance, we follow standard practice and re-
port results using their officially specified models. To iso-
late the gains from our method, a direct comparison on a
unified model SwiftBrush-v2 is provided in the One-step
category of Table 1.

5.2. Comparison with Prior Methods

Quantitative Results.
In Table 1, we compare ChordEdit
with multi-step, few-step, and one-step editors on PIE-
bench. Overall, ChordEdit’s training-free, inversion-free
design achieves state-of-the-art efficiency, requiring less
than half the VRAM of SwiftEdit on the same model
while maintaining competitive editing quality. Compared to
multi-step methods, ChordEdit shows superior background
preservation and highly competitive semantics, yet is sig-
nificantly faster, such as 19× faster than FlowEdit and over
208× faster than Direct Inversion. Against few-step edi-
tors, ChordEdit leads in semantic fidelity while being at
least 3.4× faster than the fastest alternative. In the One-step
category, our transport-only ChordEdit (w/o prox) validates
it achieves a high PSNR at NFE=1,
our core innovation:

Figure 5. 2D Toy Example of Distribution transport. Naive
residual fields are high-energy and unstable under coarse dis-
cretization. ChordEdit computes a low-energy field (Eq. (4.5)) that
drives particles straight to the target with minimal deviation, facil-
itating reliable one-step transport.

Figure 6. Effect of the Proximal Refinement. The refinement
step enhances the target editing semantics.

Algorithm 1 Simplified algorithm for ChordEdit

1: Inputs: source image xsrc; prompts csrc, ctar; step time
t; window δ; step scale λ; Proximal Refinement time tc.

2: Output: edited image xtar.
3: Init: xin ← xsrc
4: ˆu ← t R(xin, t−δ)+δ R(xin, t)
t+δ
5: xpred ← xin + λ ˆu
6: xtar ← prox (cid:0)xpred, tc, ctar
7: Return xtar

(cid:1)

▷ Optional

4.4. ChordEdit Algorithm

Algorithm 1 presents a single-noise (n = 1) implementa-
tion of ChordEdit in VAE latent space. This highly efficient
n = 1 configuration is the default setting used for all quanti-
tative benchmarks and qualitative comparisons in our exper-
iments. We provide a detailed analysis and ablation study
on the effect of using multiple noise samples in Section 6.2.
The full implementation details for the multi-noise variant
are deferred to the Appendix. All intermediate variables for
ˆu are parallel-computable within one batch, rendering the
transport 1-NFE (Number of Function Evaluations).

5. Experiments

5.1. Experimental Setup

Dataset and evaluation metrics. We conduct our empiri-
cal evaluation on the PIE-bench [11] benchmark, a standard
dataset for instruction-based image editing on 512×512 im-

5

Multi-steps Simple Drift EditOne-step Simple Drift EditOne-step ChordEditSource distributionTarget distributionStartEndReal image w/o proxw/ proxorange-> greenTable 1. Quantitative comparison on PIE-bench [11]. T-free: Training-free. I-free: Inversion-free. The best/second/third results in each
numeric column are highlighted with yellow / orange / blue backgrounds, respectively. A comprehensive table with extended metrics
(e.g., SSIM, Structure Distance) is available in Appendix.

Type

Method

Multi-step
(≥ 30 steps)

Few-step
(4 steps)

One-step

DDIM + MasaCtrl [3, 30]
Direct Inversion + MasaCtrl [3, 11]
DDIM + PnP [30, 33]
Direct Inversion + PnP [11, 33]
FlowEdit (SD3) [14]

TurboEdit (SDXL-Turbo) [6]
InfEdit (SD1.4) [36]
InstantEdit (PeRFlow-SD1.5) [7]

SwiftEdit (SwiftBrush-v2) [24]
ChordEdit (SwiftBrush-v2)
ChordEdit (w/o prox, SD-Turbo)
ChordEdit (SD-Turbo)

Consistency

CLIP Semantics

Properties

Efficiency

PSNR↑ MSE103 ↓ LPIPS103 ↓ Whole↑ Edited↑ T-free
21.25
21.78
21.26
21.43
22.17

106.59
87.38
113.58
106.26
104.81

21.13
21.38
22.54
22.63
23.69

24.13
24.42
25.45
25.48
26.64

8.58
7.99
8.42
8.10
7.69

✓
✓
✓
✓
✓

21.44
24.14
23.80

21.71
22.04
23.89
22.20

9.49
6.82
4.21

8.22
7.13
5.05
6.84

108.60
55.69
60.92

91.22
111.22
88.36
128.25

24.66
24.89
24.97

24.93
25.12
24.97
25.58

21.79
21.88
21.82

21.85
22.58
21.87
22.96

✓
✓
✓

✗
✓
✓
✓

I-free
✗
✗
✗
✗
✓

✓
✓
✗

✗
✓
✓
✓

Step↓ NFE↓ Runtime(s)↓ VRAM(MiB)↓

50
50
50
50
33

4
4
4

1
1
1
1

100
100
100
100
33

4
4
8

2
2
1
2

55.20
79.10
28.01
28.03
7.22

2.69
1.41
1.30

0.54
0.38
0.20
0.38

12272
12272
9262
9262
17140

13826
6502
16270

15060
6988
6988
6988

Figure 7. Comparison of edited results. Real images are in the first column. Prompts are noted under each row.

demonstrating our Chord Control Field’s stability. Build-
ing on this, our full ChordEdit adds an optional refinement
to further enhance semantic alignment, achieving the best
overall balance without model-specific training, inversion,
or protective masking.

Qualitative Results.
In Figure 7, visual comparisons con-
firm our quantitative findings. ChordEdit consistently ad-

heres to the prompt with exceptional background preser-
vation, avoiding the artifacts or identity failures seen in
multi-step methods such as Direct Inversion+PnP. It also
demonstrates a strong balance of semantics and consistency
compared to other few-step methods. A user study (details
in Appendix) further supports this, with participants over-
whelmingly preferring our method for both editing seman-
tics (42.5%) and background preservation (48.3%).

6

a dog looking at the camera -> a dog with a red dog collarlooking at the cameraa white cardriving …-> a stripe cardriving …a brown dog … on the grass-> a brown dog … in the watera roundcake … -> a squarecake …Real image TurboEditChordEdit（SD-Turbo）FlowEditSwiftEditInstantEditInfEditDDIM + MasaCtrlDirect Inversion + MasaCtrlDDIM+PnPDirect Inversion+PnPa cup of coffee with drawing of tulip…-> a cup of coffee with drawing of lion…Multi-steps Few-steps One-step Figure 8. Qualitative Comparison and Energy Visualization. We compare ChordEdit (Ours) against the naive baseline (δ = 0, Naive).
The naive method’s high-energy field leads to artifacts and background corruption. Our ChordEdit derives a stable, low-energy field,
resulting in high-fidelity edits that preserve object identity and non-edited regions. Results shown used SwiftBrush-v2 (first column) and
SD-Turbo (second and third columns). Energy plots are computed as E = 1
S C

channel(ˆuts )2.

(cid:80)S

(cid:80)

s=1

6. Ablation Study

We conduct ablation studies to validate ChordEdit’s core
components. This section analyzes: our Chord Control
Field against the naive δ = 0 baseline, the impact of noise
samples, the decoupled contributions of our transport and
refinement steps, and model-agnostic performance. A de-
tailed hyperparameter analysis for t, δ, λ, and tc is deferred
to the Appendix.

6.1. Analysis of the Chord Control Field

(cid:80)

We validate our Chord Control Field (CCF) by ablating its
temporal smoothing interval δ. Setting δ = 0 degener-
ates our CCF into the naive baseline. We report its un-
weighted, discrete Benamou–Brenier kinetic energy ¯E =
(cid:80)S
1
dims(ˆuts )2, where S is the total step count
s=1
S C H W
and the inner sum (cid:80)
dims is over the channel C, height
H, and width W dimensions. The quantitative results in
Figure 9 (top) confirm our hypothesis: as the step count
S → 1, the naive field’s energy spikes and its PSNR col-
lapses, while our CCF (δ = 0.15) remains stable. This
stability provides a superior perceptual-semantic trade-off,
as our method strictly Pareto-dominates the naive baseline
(Figure 9, bottom). Figure 8 qualitatively confirms this low-
energy path prevents artifacts and keeps non-edited regions.

6.2. Analysis of Noise

We analyze the effect of Monte-Carlo noise samples n.
Classical practice requires n > 1 to reduce estimator vari-

7

Figure 9. (top) ChordEdit Stability as a function of Integration
Steps. We compare ChordEdit (δ = 0.15, red) against the naive
baseline (δ = 0, blue). The naive field’s energy spikes as step S →
1, confirming its unsuitability for large steps. ChordEdit’s en-
ergy remains low. Consequently, the naive method’s background
consistency (PSNR) collapses, while ChordEdit maintains high
PSNR. (bottom) Analysis of the Perceptual-Semantic Trade-
off. Our method (δ ̸= 0, red) strictly Pareto-dominates the naive
baseline (δ = 0, blue), consistently achieving superior semantic
alignment for any given level of perceptual distortion.

mouthopen-> mouthcloseNaiveOursReal image EnergyEdited imagepumpkin-> Halloween pumpkinNaiveOursReal image EnergyEdited imagew/o beard->w/ beardNaiveOursReal image EnergyEdited imagesummer-> winterNaiveOursReal image EnergyEdited imagedog-> wolfNaiveOursReal image EnergyEdited imageNaiveOursReal image EnergyEdited imageclownfish -> goldfishHighEnergyLowEnergy12468step0.050.100.150.200.250.30ENERGYEnergy vs. Step (lower is better)=0 (naive)=0.1512468step1819202122232425PSNRPSNR vs. Step (higher is better)=0 (naive)=0.150.10.2 LPIPS2122232425CLIP-Edited Perceptual-Semantic Search Spacenaiveours0.050.100.150.20 LPIPS2122232425CLIP-Edited Pareto Frontier DominancenaiveoursTable 2. Ablation of Chord transport field and refinement. Our
Chord field drives consistency (PSNR), while the prox step boosts
semantics (CLIP-Edited). Full metrics are in the Appendix.

Method

Naive (δ = 0)

Ours (δ = 0.15)

PSNR ↑ CLIP-Edited ↑

PSNR ↑ CLIP-Edited ↑

w/o prox
w/ prox

21.89
21.38

20.83
21.96

23.89
22.20

21.87
22.96

NFE

1
2

Table 3. Quantitative comparison on different T2I models. Our
method (Ours) consistently outperforms the naive baseline across
all tested models. Full details are provided in the Appendix.

T2I Method

PSNR ↑

CLIP-Edited ↑

Naive

Ours

Naive

Ours

InstaFlow [19]
SwiftBrush-v2 [5]
SD-Turbo [28]

22.05
20.52
21.38

23.05
22.04
22.20

20.19
21.06
21.96

21.39
22.58
22.96

6.3. Analysis of Transport and Refinement

We ablate our framework in Table 2 to show its modularity.
The Chord field (w/o prox) prioritizes consistency, achiev-
ing a high 23.89 PSNR. This conservative transport, with a
21.87 CLIP-Edited score, is then semantically amplified by
the optional prox step, which boosts the score to 22.96. This
design effectively separates high-fidelity transport from se-
mantic amplification.

6.4. Analysis of T2I Models

We validate ChordEdit’s model-agnostic claim. Table 3
confirms our method’s robust applicability, consistently out-
performing the naive baseline. On SD-Turbo, for instance,
it boosts PSNR from 21.38 to 22.20 and the CLIP-Edited
score from 21.96 to 22.96.

7. Conclusion

We introduced ChordEdit, a training-free, inversion-free
framework that solves the instability of one-step image edit-
ing. Our method replaces the naive, high-energy drift dif-
ference with a principled Chord Control Field. This field’s
temporal smoothing creates a stable, low-energy transport
path, facilitating a single, large integration step while pre-
serving non-edited regions. ChordEdit achieves state-of-
the-art efficiency with a runtime of 0.38s and a low VRAM
footprint. This speed is achieved not by sacrificing quality,
but by maintaining high fidelity and strong semantic align-
ment, outperforming the naive baseline and other one-step
methods. This high-fidelity performance is robustly model-
agnostic and seed-insensitive, even with a single noise sam-
ple. ChordEdit achieves true real-time, high-fidelity, and
consistent generative image editing. We acknowledge the
potential for misuse and we intend our work for creative and
assistive applications. A full discussion on societal impacts
is in the Appendix.

Figure 10. Effect of the number of noise samples. This figure
qualitatively confirms that increasing the number of noise samples
yields negligible marginal returns.

Figure 11. Pareto dominance and Seed robustness. Left:
LPIPS–CLIP Pareto fronts [37] comparing ChordEdit (solid) to
the naive baseline (dashed). Shaded regions denote the enve-
lope across seeds. Fronts for ChordEdit with n = 1 . . . 4 are
nearly overlapping and dominate the naive counterparts, indicat-
ing negligible marginal returns from multi-noise. Right: his-
tograms of CLIP-Edited and PSNR across 20 seeds for single-
noise (n=1). Both distributions are tight (CLIP CoV 0.20%,
PSNR CoV 0.07%), confirming that ChordEdit one noise is ef-
fectively insensitive to the random seed.

ance, which scales inversely with the number of samples.
We hypothesize that Chord Control Field’s smoothed, dif-
ferential construction possesses an intrinsically low vari-
ance, rendering additional samples unnecessary.

Our empirical results validate this hypothesis:

(i) In-
creasing n yields negligible marginal returns for ChordEdit.
As shown in Figure 11 (left), the Pareto fronts for n =
1, 2, 3, 4 are nearly indistinguishable, a finding qualitatively
(ii) ChordEdit’s n = 1 per-
confirmed by Figure 10.
formance is stable, whereas the naive exhibits high vari-
ance, relying on n > 1 samples to stabilize. Nonetheless,
ChordEdit’s n = 1 front strictly Pareto-dominates the naive
even at naive’s n = 4 samples. (iii) ChordEdit is robust to
seed variation at n = 1. The histograms in Figure 11 (right)
show tight performance distributions, confirming our n = 1
performance is stable and reliable.

These results establish that ChordEdit achieves state-of-
the-art, seed-robust performance using only a single noise
sample. Our method’s geometric control and intrinsic vari-
ance reduction achieve the same precision as traditional
methods that rely on costly MC averaging.

8

brown -> blueReal image noise=4 noise=3 noise=2 noise=1 young woman -> old woman0.1000.1250.1500.175 LPIPS2021222324CLIP-Edited Pareto Frontier Dominanceours, n=1naive, n=1ours, n=2ours, n=3ours, n=4naive, n=2naive, n=3naive, n=422.823.023.2CLIP02468seed count22.122.222.3PSNRReferences

[1] Amir Alimohammadi, Aryan Mikaeili, Sauradip Nag, Negar
Hassanpour, Andrea Tagliasacchi, and Ali Mahdavi Amiri.
Cora: Correspondence-aware image editing using few-step
diffusion. In SIGGRAPH, 2025. 3, 12

[2] Jean-David Benamou and Yann Brenier. A computational
fluid mechanics solution to the monge-kantorovich mass
transfer problem. Numerische Mathematik, 84(3):375–393,
2000. 2

[3] Mingdeng Cao, Xintao Wang, Zhongang Qi, Ying Shan, Xi-
aohu Qie, and Yinqiang Zheng. Masactrl: Tuning-free mu-
tual self-attention control for consistent image synthesis and
editing. In Proceedings of the IEEE/CVF international con-
ference on computer vision, pages 22560–22570, 2023. 6
[4] Guillaume Couairon, Jakob Verbeek, Holger Schwenk, and
Matthieu Cord. Diffedit: Diffusion-based semantic image
editing with mask guidance. arXiv:2210.11427, 2022. 3, 12
[5] Trung Dao, Thuan Hoang Nguyen, Thanh Le, Duc Vu, Khoi
Nguyen, Cuong Pham, and Anh Tran. Swiftbrush v2: Make
your one-step diffusion model better than its teacher.
In
Computer Vision – ECCV 2024, pages 176–192. Springer,
2025. 2, 3, 8, 11

[6] Gilad Deutch, Rinon Gal, Daniel Garibi, Or Patashnik, and
Daniel Cohen-Or. Turboedit: Text-based image editing using
few-step diffusion models. In SIGGRAPH Asia 2024 Con-
ference Papers, pages 1–12, 2024. 3, 6, 12
[7] Yiming Gong, Zhen Zhu, and Minjia Zhang.

Instantedit:
Text-guided few-step image editing with piecewise rectified
flow. In Proceedings of the IEEE/CVF International Confer-
ence on Computer Vision, pages 16808–16817, 2025. 3, 6,
12

[8] Bo Han, Yujun Shen, Yingqing He, Lei Zhang, and Jingren
Zhou. Proxedit: Improving tuning-free real image editing
with proximal guidance. In WACV, 2024. 3, 12

[9] Amir Hertz, Ron Mokady, Jay Tenenbaum, Kfir Aberman,
Yael Pritch, and Daniel Cohen-Or. Prompt-to-prompt im-
arXiv preprint
age editing with cross attention control.
arXiv:2208.01626, 2022. 2, 11, 12

[10] Inbar Huberman-Spiegelglas, Vladimir Kulikov, and Tomer
Michaeli. An edit friendly ddpm noise space: Inversion and
manipulations. In Proceedings of the IEEE/CVF Conference
on Computer Vision and Pattern Recognition, pages 12469–
12478, 2024.

[11] Xuan Ju, Ailing Zeng, Yuxuan Bian, Shaoteng Liu, and
Qiang Xu. Pnp inversion: Boosting diffusion-based editing
with 3 lines of code. International Conference on Learning
Representations (ICLR), 2024. 2, 3, 5, 6, 12

[12] Bahjat Kawar, Shiran Zada, Oran Lang, Omer Tov, Huiwen
Chang, Tali Dekel, Inbar Mosseri, and Michal Irani. Imagic:
Text-based real image editing with diffusion models. In Pro-
ceedings of the IEEE/CVF Conference on Computer Vision
and Pattern Recognition (CVPR), 2023. 3, 12

[13] Dongjun Kim, Chieh-Hsin Lai, Wei-Hsiang Liao, Naoki Mu-
rata, Yuhta Takida, Toshimitsu Uesaka, Yutong He, Yuki
Mitsufuji, and Stefano Ermon. Consistency trajectory mod-
els: Learning probability flow ode trajectory of diffusion. In

The Twelfth International Conference on Learning Represen-
tations. 3

Inbar Huberman-
[14] Vladimir Kulikov, Matan Kleiner,
Inversion-
Spiegelglas, and Tomer Michaeli.
free text-based editing using pre-trained flow models.
In
Proceedings of the IEEE/CVF International Conference on
Computer Vision, pages 19721–19730, 2025. 2, 3, 4, 6, 12

Flowedit:

[15] Ruibin Li, Yujun Shen, et al. Source prompt disentangled in-
version for boosting image editability with diffusion models.
In ECCV, 2024. 3, 12

[16] Shanchuan Lin, Anran Wang, and Xiao Yang.

Sdxl-
Progressive adversarial diffusion distillation.

lightning:
arXiv preprint arXiv:2402.13929, 2024. 2, 3, 11

[17] Yaron Lipman, Ricky TQ Chen, Heli Ben-Hamu, Maximil-
ian Nickel, and Matt Le. Flow matching for generative mod-
eling. arXiv preprint arXiv:2210.02747, 2022. 2
[18] Xingchao Liu, Chengyue Gong, and Qiang Liu.

Flow
straight and fast: Learning to generate and transfer data with
rectified flow. arXiv preprint arXiv:2209.03003, 2022. 2
[19] Xingchao Liu, Xiwen Zhang, Jianzhu Ma, Jian Peng, and
Qiang Liu. Instaflow: One step is enough for high-quality
In International
diffusion-based text-to-image generation.
Conference on Learning Representations, 2024. 2, 3, 8, 11

[20] Simian Luo, Yiqin Tan, Longbo Huang, Jian Li, and Hang
Latent consistency models: Synthesizing high-

Zhao.
resolution images with few-step inference, 2023. 2

[21] Chenlin Meng, Yutong He, Yang Song, Jiaming Song, Jia-
jun Wu, Jun-Yan Zhu, and Stefano Ermon. Sdedit: Guided
image synthesis and editing with stochastic differential equa-
tions. arXiv preprint arXiv:2108.01073, 2021. 3, 12
[22] Daiki Miyake, Akihiro Iohara, Yu Saito, and Toshiyuki
Tanaka. Negative-prompt inversion: Fast image inversion for
editing with text-guided diffusion models. In WACV, 2025.
3, 12

[23] Ron Mokady, Amir Hertz, Kfir Aberman, Yael Pritch, and
Daniel Cohen-Or. Null-text inversion for editing real im-
In Proceedings of
ages using guided diffusion models.
the IEEE/CVF conference on computer vision and pattern
recognition, pages 6038–6047, 2023. 3, 12

[24] Trong-Tung Nguyen, Quang Nguyen, Khoi Nguyen, Anh
Tran, and Cuong Pham. Swiftedit: Lightning fast text-guided
image editing via one-step diffusion. In Proceedings of the
Computer Vision and Pattern Recognition Conference, pages
21492–21501, 2025. 2, 3, 6, 12

[25] Zhizhong Pan, Yijun Li, Xue Bai, Zhuowen Tu, and Ming-
Hsuan Yang. Effective real image editing with accelerated
iterative diffusion inversion. In ICCV, 2023. 3, 12

[26] Gaurav Parmar, Krishna Kumar Singh, Richard Zhang, Yijun
Li, Jingwan Lu, and Jun-Yan Zhu. Zero-shot image-to-image
translation. In ACM SIGGRAPH 2023 conference proceed-
ings, pages 1–11, 2023. 3

[27] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya
Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry,
Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning
transferable visual models from natural language supervi-
sion. In International conference on machine learning, pages
8748–8763. PmLR, 2021. 2, 5

9

[28] Axel Sauer, Dominik Lorenz, Andreas Blattmann, and Robin
In Computer
Rombach. Adversarial diffusion distillation.
Vision – ECCV 2024, pages 87–103. Springer, 2024. 2, 3, 8,
11, 12

[29] Qi Si, Bo Wang, and Zhao Zhang. Contrastive learning
guided latent diffusion model for image-to-image transla-
tion. arXiv preprint arXiv:2503.20484, 2025. 3, 12

[30] Jiaming Song, Chenlin Meng, and Stefano Ermon. Denois-
ing diffusion implicit models. In International Conference
on Learning Representations. 6

[31] Yang Song, Prafulla Dhariwal, Mark Chen, and Ilya
Sutskever. Consistency models. In International Conference
on Machine Learning, pages 32211–32252. PMLR, 2023. 2,
3, 11, 15

[32] Nikita Starodubcev, Mikhail Khoroshikh, Artem Babenko,
Invertible consistency distilla-
text-guided image editing in around 7 steps.

and Dmitry Baranchuk.
tion for
arXiv:2406.14539, 2024. 3, 12

[33] Narek Tumanyan, Michal Geyer, Shai Bagon, and Tali
Dekel.
Plug-and-play diffusion features for text-driven
image-to-image translation. In Proceedings of the IEEE/CVF
conference on computer vision and pattern recognition,
pages 1921–1930, 2023. 2, 3, 6, 11, 12

[34] Bram Wallace, Akash Gokul, and Nikhil Naik. Edict: Exact
diffusion inversion via coupled transformations. In CVPR,
2023. 3, 12

[35] Pengcheng Xu, Qingnan Fan, Fei Kou, Shuai Qin, Hong Gu,
Ruoyu Zhao, Charles Ling, and Boyu Wang. Textualize vi-
sual prompt for image editing via diffusion bridge. In Pro-
ceedings of the AAAI Conference on Artificial Intelligence,
2025. 3, 12

[36] Sihan Xu, Yidong Huang, Jiayi Pan, Ziqiao Ma, and Joyce
Inversion-free image editing with natural language.

Chai.
CoRR, 2023. 2, 3, 6, 12

[37] Richard Zhang, Phillip Isola, Alexei A Efros, Eli Shecht-
man, and Oliver Wang. The unreasonable effectiveness of
deep features as a perceptual metric. In Proceedings of the
IEEE conference on computer vision and pattern recogni-
tion, pages 586–595, 2018. 8

[38] Xinrui Zu and Qian Tao. Cot flow: Learning optimal-
transport image sampling and editing by contrastive pairs.
arXiv preprint arXiv:2406.12140, 2024. 3, 12

10

ChordEdit: One-Step Low-Energy Transport for Image Editing

Supplementary Material

Contents

1. Introduction

2. Related Work

3. Preliminaries

.

Problem .

3.1. Conditional Probability Flow and the Editing
.
.
. . . .
.
.
. . . .
3.2. Observable Model at Noisy States .
3.3. Model Parameterizations and the Observable
. .
.
.

Output Q .

.
.

.

.

.

.

.

.

.

.

.

.

.

.

.

.

.

.

.

.

.

.

.

4. ChordEdit

4.1. OT View: Editing as an Estimation Problem .
4.2. Chord Control: A Low-Energy Local Estimator
4.3. Proximal Refinement .
4.4. ChordEdit Algorithm .

. . . .
. . . .

.
.

.
.

.
.

.
.

.
.

.
.

.
.

.
.

5. Experiments

5.1. Experimental Setup .
.
5.2. Comparison with Prior Methods .

.

.

.

.

.

.

.
.

.
.

. . . .
. . . .

6. Ablation Study

. . . .
6.1. Analysis of the Chord Control Field .
6.2. Analysis of Noise .
. . . .
.
.
6.3. Analysis of Transport and Refinement . . . .
. . . .
6.4. Analysis of T2I Models

.

.

.

.

.

.

.

.

.

.

.

.

.

.

.

7. Conclusion

A. Full Related Work

B. From Dynamic Optimal Transport to the Chord

.

Control Field
B.1. Definitions used in the derivation .
. . . .
B.2. Dynamic OT objective with t as progress . .
B.3. Local, myopic surrogate of (B.5) and MAP
. . . .
.
.
B.4. Closed-form minimizer on the window . . .
B.5. Causal first-order approximation (Chord es-
. . . .
.
.

objective .

timator)

.

.

.

.

.

.

.

.

.

.

.

.

.

.

.

.

.

.

.

.

.

.

.

.

.

C. Unified Comparison-Domain Map and Closed-

Form Coefficients
. . . .
.
C.1. General Formulation .
.
. . . .
C.2. Noise-Prediction models .
.
. . . .
C.3. Velocity and Flow-Matching models .
C.4. Other Common Parameterizations .
. . . .
.
C.5. Implementation and Numerical Stability . . .

.
.

.
.

.
.

.
.

.
.

.

D. Energy Contraction Property of the Chord Con-

trol Field

E. Gap to the Optimal Control Field

15

18

F. Additional Ablation Studies

22
F.1. Additional Analysis of the Chord Control Field 22
F.2. Additional Analysis of Noise . . . . . . .
22
.
F.3. Analysis of Temporal Parameters and Step
.
.

F.4. Analysis of δ and λ . . .

. . . . . . .
.

. . . . . . . .

Scale . . .

. . . . . .

22
24

. . .

.
.

.

G. More Quantitative Results

H. More Qualitative Results

I . Societal Impacts

J. User Study

K. ChordEdit algorithm with multi-noise

L. Symbols Table

A. Full Related Work

25

28

28

28

29

30

GAN-based image editing. Prior to the dominance of
diffusion models, generative adversarial networks (GANs)
provided strong latent-space controllability. This included
latent-space traversal methods [9, 33], encoder-based inver-
sion for real image editing, text-driven manipulation, and
CLIP-guided zero-shot domain adaptation. While offering
intuitive control, these methods often face challenges in do-
main generalization and high-resolution reconstruction for
real-world images.

Fast One-Step T2I Backbones. The primary enabler for
real-time editing is the advent of high-speed generators.
These models, often distilled from large-scale diffusion
models [16, 31], can synthesize high-fidelity images in
a single step. Key examples include adversity-matching
or rectified-flow-based generators like SD-Turbo [28], In-
staFlow [19], and SwiftBrush-v2 [5]. These backbones pro-
vide the foundation for our work, but their fast, non-linear
dynamics pose unique challenges for control.

Text-guided editing with diffusion/flow models. Prior
work on editing with these backbones falls into several cat-
egories with distinct trade-offs:

2

2

3

3
3

3

3
3
4
4
5

5
5
5

7
7
7
8
8

8

11

12
12
13

13
13

13

13
13
13
14
14
15

11

• Training-free, Inversion-Required. This is a common
multi-step paradigm. Methods first reconstruct a latent
representation of the source image via inversion, then
steer the generation process using attention control or
guidance, such as in PnP [9, 33], NPI [22, 23], or Prox-
Edit [8, 11, 15, 25, 34]. While effective, their reliance on
iterative inversion and multi-step sampling (e.g., 30-50
steps) makes real-time application infeasible.

• Training-free, Inversion-Free. These methods avoid
costly per-image inversion, often relying on short tra-
jectories [4, 21]. Differential update strategies, such as
FlowEdit [14] and InfEdit [36], are stabilized by sample
averaging over multiple steps. However, when forced into
the one-step limit, this approach collapses, concentrating
high energy and variance into a single, unstable transport
step, leading to the failures.

• Accelerated and Few-Step Editing. Leveraging fast
backbones like SDXL-Turbo [28], methods such as Tur-
boEdit [6] and InstantEdit [1, 7] significantly reduce la-
tency. However, they still require 4-8 steps and often rely
on inversion, falling short of true one-step, instant inter-
action [29, 35].

• Training-based One-Step Editing. To achieve true one-
step editing, methods like SwiftEdit [12, 24, 32] are pro-
posed. SwiftEdit highlights that one-step editing depends
on accurate one-step inversion. It achieves this by train-
ing a dedicated inversion network to predict the noise, en-
abling a one-step reconstruction and edit. This reliance
on extra training, however, sacrifices the model-agnostic,
training-free nature that is critical for broad applicability.
COT Flow [38] uses post-training for one-step transport
but is limited to low-resolution 64×64 editing.

Our Method. Different from GAN-based editing and
multi-step diffusion editors, ChordEdit operates
in
the challenging training-free,
inversion-free, single-step
regime.
Instead of relying on multi-step differential up-
dates (i.e. InfEdit/ FlowEdit) or trained inversion networks
(i.e. SwiftEdit), we introduce a Chord control field. This
field is constructed directly in the observable residual do-
main to average and stabilize the high-energy control signal.
Paired with a proximal refinement, our method achieves a
low-energy, low-variance transport, finally facilitating con-
sistent editing on fast backbones without training or inver-
sion.

B. From Dynamic Optimal Transport to the

Chord Control Field

Standing primitives (from the preliminaries). Given
prompts csrc and ctar, we draw the source and target end-
point images as

xsrc := x1 ∼ p1(x | csrc),

xtar := x0 ∼ p0(x | ctar).

Throughout, x ∈ Rd denotes the spatial variable and t ∈
[0, 1] is the (diffusion/editing) time, with the convention that
t = 1 corresponds to the source endpoint and t = 0 to the
target endpoint.

B.1. Definitions used in the derivation

(D1) Editing density path. We denote by {ρt}t∈[0,1] a
time-indexed family of densities with boundary conditions

ρ1(·) = p1(· | csrc),

ρ0(·) = p0(· | ctar).

(B.1)

(D2) Editing vector field. The editing vector field ut :
Rd → Rd is the (complete) probability flow that transports
ρ1 to ρ0 via the continuity equation

∂tρt(x) + ∇·(cid:0)ρt(x) ut(x)(cid:1) = 0

for t ∈ (0, 1).

(B.2)

We emphasize that ut is not an additive residual on top of
another reference field; it is the unique driver of the editing
transport in our formulation.

(D3) Observable surrogate of ut at an anchor. Fix an
anchor xτ (in practice we take xτ := xsrc). Let Q(z, t, c)
be the model’s observable at noisy state z and time t (e.g.,
noise/velocity prediction). Let Bt be a time-dependent lin-
ear map that converts the model’s units to velocity units, and
let Kt(· | xτ ) denote the corruption/noising kernel that pro-
duces z conditioned on xτ at time t. Define the observable
surrogate

R(xτ , t) := Ez∼Kt(·|xτ )

(cid:2) Bt

(cid:0)Q(z, t, ctar)−Q(z, t, csrc)(cid:1)(cid:3).
(B.3)

(A1) Local observability (measurement model). At the
anchor and within a short temporal window, the surrogate is
an unbiased noisy measurement of the editing field:

R(xτ , t) = ut(xτ ) + εt,

E[εt] = 0.

(B.4)

(A2) Short-window local homogeneity. Fix a small win-
dow [t − δ, t] with δ > 0. Within the anchor’s neighbor-
hood, uξ(x) ≈ u is (approximately) constant w.r.t. both x
and ξ ∈ [t − δ, t]; the local mass factor ρξ(x) can be ab-
sorbed as a (positive) scalar weight.

(A3) Recursive energy prior. The kinetic energy accu-
mulated on [0, t − δ] induces a quadratic prior around the
previous estimate ˆut−δ(xτ ) with weight proportional to the
elapsed time t.

12

B.2. Dynamic OT objective with t as progress

The (unregularized) Benamou–Brenier dynamic OT prob-
lem directly in the time variable t reads
(cid:90) 1
2

∥ut(x)∥2 ρt(x) dx dt

min
ρ, u

(cid:90) 1

0

(B.5)

s.t. ∂tρt(x) + ∇·(cid:0)ρt(x) ut(x)(cid:1) = 0,

ρ1 = p1(· | csrc), ρ0 = p0(· | ctar).

This formulation treats ut as the complete field that trans-
ports ρ1 to ρ0; no reference flow is introduced.

B.3. Local, myopic surrogate of (B.5) and MAP ob-

jective

To obtain a causal, single-step estimator of ut at the anchor,
we combine (A1)–(A3) over the short window [t − δ, t] into
the following convex quadratic objective:

(cid:90) t

t−δ

Φt(u; xτ ) = t (cid:13)

(cid:13)u−ˆut−δ(xτ )(cid:13)
2
(cid:13)

+

(cid:13)u−R(xτ , ξ)(cid:13)
(cid:13)
2
(cid:13)

dξ.

(B.6)
The first term encodes the recursive energy prior (A3); the
second term enforces local agreement with the measure-
ments (A1) under local homogeneity (A2). All global den-
sity factors can be absorbed into the (time) weights without
changing the closed form below.

Remarks on interpretation and accuracy.
(i) By con-
struction, ut (and its estimator ˆut) is the full editing flow
that drives (B.2) from the source boundary ρ1 = p1(· | csrc)
to the target boundary ρ0 = p0(· | ctar) in (B.1). (ii) The
approximation error of (B.10) relative to (B.8) is O(δ) un-
der standard smoothness, while measurement noise enters
via (B.4). (iii) If desired, one may replace the scalar time-
weights (t, δ) in (B.6) by density-weighted effective dura-
tions without changing the closed-form structure in (B.8)–
(B.10).

C. Unified Comparison-Domain Map and

Closed-Form Coefficients

Our framework’s model-agnosticism hinges on a linear,
time-dependent map Bt, which projects the output Q of any
given model into a unified comparison domain U (specif-
ically, the domain of the velocity field ut). This section
provides the closed-form derivations for Bt under various
common model parameterizations.

C.1. General Formulation

We begin with the general forward noising path, which
maps a clean image x0 to a noisy state xt using a noise
sample ϵ ∼ N (0, I):

B.4. Closed-form minimizer on the window

xt = α(t) x0 + σ(t) ϵ.

(C.1)

Differentiating (B.6) w.r.t. u and setting the gradient to zero
gives

The corresponding continuous-time velocity (or drift) ut is
the time-derivative of this path:

2t (u − ˆut−δ) + 2

(cid:90) t

(u − R(xτ , ξ)) dξ = 0,

(B.7)

whence the unique minimizer is

t−δ

u⋆
t (xτ ) =

t
t + δ

ˆut−δ(xτ ) +

1
t + δ

(cid:90) t

t−δ

Equation (B.8) is exact under (A1)–(A3).

R(xτ , ξ) dξ.

(B.8)

B.5. Causal first-order approximation (Chord esti-

mator)

For an online single-step implementation, we apply two
standard first-order causal approximations on the window
[t − δ, t]:

(cid:90) t

t−δ

R(xτ , ξ) dξ ≈ δ R(xτ , t),

ˆut−δ(xτ ) ≈ R(xτ , t − δ).

Substituting (B.9) into (B.8) yields the Chord estimate used
in our implementation:

ˆut(xτ ) =

t R(xτ , t − δ) + δ R(xτ , t)
t + δ

.

(B.10)

13

ut := ˙xt = ˙α(t) x0 + ˙σ(t) ϵ.

(C.2)

Our goal is to find the map Bt such that for any model output
∆Q = Q(zt, t, ctar) − Q(zt, t, csrc), we have Bt(∆Q) ≈
∆ut. We compute this difference using a shared-noise sam-
ple zt, which implies a fixed xt. This ”fixed xt” constraint
is key, as it implies ∆xt = 0:

∆(α(t) x0 + σ(t) ϵ) = 0 =⇒ α(t) ∆x0 + σ(t) ∆ϵ = 0.
(C.3)
Assuming α(t) ̸= 0, this provides a direct linear relation-
ship between the change in the predicted data ∆x0 and the
change in the predicted noise ∆ϵ:

∆x0 = −(σ(t)/α(t))∆ϵ.

(C.4)

(B.9)

C.2. Noise-Prediction models

This is the most common parameterization, used by models
like SD-Turbo. The model directly predicts the noise sam-
ple: Q(zt, t, c) = ˆϵθ(zt, t, c). We therefore have ∆Q = ∆ˆϵ,
and we assume ∆ˆϵ ≈ ∆ϵ.

To find the map Bt, we express the velocity difference
∆ut purely in terms of ∆ϵ by substituting the constraint for

∆x0:

∆ut = ˙α(t) ∆x0 + ˙σ(t) ∆ϵ
(cid:16)

(cid:17)

= ˙α(t)

−

∆ϵ

+ ˙σ(t) ∆ϵ

(cid:16)

˙σ(t) −

=

(cid:17)

σ(t)

∆ϵ.

σ(t)
α(t)
˙α(t)
α(t)

(C.5)

(C.6)

(C.7)

This gives us a scalar coefficient A(ϵ)
Bt(∆Q) = A(ϵ)

t ∆Q:

t

that defines the map

x0-Prediction Here, Q = ˆx0, so ∆Q = ∆ˆx0 ≈
∆x0. We map ∆x0 to ∆ut using the constraint ∆ϵ =
−(α(t)/σ(t))∆x0:

∆ut = ˙α(t) ∆x0 + ˙σ(t) ∆ϵ

= ˙α(t) ∆x0 + ˙σ(t)

(cid:16)

−

α(t)
σ(t)

(cid:17)

∆x0

(cid:16)

=

˙α(t) −

(cid:17)

˙σ(t)α(t)
σ(t)

∆x0.

(C.15)

(C.16)

(C.17)

Using the VP relations ˙σ = −(α/σ) ˙α and α2 + σ2 = 1:

A(ϵ)

t = ˙σ(t) −

˙α(t)
α(t)

σ(t) .

(C.8)

∆ut =

For the common Variance-Preserving (VP) schedule,
where α(t)2 + σ(t)2 ≡ 1, we have 2α ˙α + 2σ ˙σ = 0, which
implies ˙σ(t) = −(α(t)/σ(t)) ˙α(t). Substituting this into
Eq. (C.8) yields a simplified form:

(cid:16)

A(ϵ)

t =

= −

= −

˙α(t)

(cid:17)

−

σ(t)

˙α(t)
α(t)
(cid:0)α(t)2 + σ(t)2(cid:1)

−

α(t)
σ(t)
˙α(t)
α(t)σ(t)
˙α(t)
α(t)σ(t)

.

A(ϵ)

t = −

˙α(t)
α(t) σ(t)

.

(C.9)

(C.10)

(C.11)

(C.12)

If the schedule is further parameterized by a continuous-
time β(t) such that α(t) = exp(cid:0) − 1
0 β(s) ds(cid:1), then
(cid:82) t
˙α(t) = − 1

2 β(t)α(t). This gives the final form:

2

A(ϵ)

t =

β(t)
2 σ(t)

.

(C.13)

C.3. Velocity and Flow-Matching models

This is the most direct case, used by models like InstaFlow.
The model output is designed to directly predict the veloc-
ity: Q(zt, t, c) = uθ(zt, t, c) ≈ ut.

Therefore, the output difference ∆Q is already in the tar-
get comparison domain, and the map Bt is simply the iden-
tity:

R(xτ , t) = Ez∼Kt(·|xτ )[∆uθ(z, t)],

Bt ≡ I .

(C.14)

C.4. Other Common Parameterizations

We can derive coefficients for x0-prediction and v-
prediction models using the same principles, assuming a VP
schedule for simplicity.

14

(cid:16)

(cid:16)

˙α(t) −

˙α(t) +

(−α(t)/σ(t)) ˙α(t) α(t)
σ(t)
(cid:17)

α(t)2 ˙α(t)
σ(t)2

∆x0

=

= ˙α(t)

(cid:16) σ(t)2 + α(t)2
σ(t)2

(cid:17)

∆x0.

This yields the map Bt(∆Q) = A(x0)

t ∆Q:

A(x0)

t =

˙α(t)
σ(t)2 .

(cid:17)

∆x0

(C.18)

(C.19)

(C.20)

(C.21)

v-Prediction Here, Q = ˆv, where v := αϵ − σx0. Under
a VP schedule, the difference ∆v relates to ∆ϵ as:

∆v = α∆ϵ − σ∆x0

= α∆ϵ − σ

(cid:16)

−

(cid:17)

∆ϵ

σ
α

=

(cid:16) α2 + σ2
α

(cid:17)

∆ϵ =

1
α

∆ϵ.

(C.22)

(C.23)

(C.24)

Thus, ∆ϵ = α∆v. We map ∆v to ∆ut using the coefficient
from Eq. (C.12):

∆ut = A(ϵ)

t ∆ϵ =

(cid:16)

−

(cid:17)

˙α(t)
α(t)σ(t)

(α(t)∆v).

(C.25)

This gives the map Bt(∆Q) = A(v)

t ∆Q:

A(v)

t = −

˙α(t)
σ(t)

.

(C.26)

If we interpret ut as the drift of the reverse-
Score-to-drift
time SDE associated with the VP schedule, then score-
based generative models parameterize this drift by predict-
ing a score field sθ(xt, t) ≈ ∇x log pt(xt) and converting
it to a drift via a scalar time-dependent factor. For a VP
forward SDE with noise-rate schedule β(t), the reverse dy-
namics can be written as

(cid:16)

dxt =

ft(xt) + β(t) sθ(xt, t)

(cid:17)

dt + (cid:112)β(t) dWt, (C.27)

where ft collects the parts of the drift that do not depend on
the learned score and β(t) is the same schedule as in the VP
path. For a fixed noisy state xt the change in drift between
two conditioning signals is therefore

∆ut = β(t) ∆sθ(xt, t).

(C.28)

Thus these models fit our template with Q = ˆs and ∆Q ≈
∆sθ, and the map Bt is again time-only:

Bt(∆Q) = A(score)

t

∆Q,

A(score)

t

= β(t) . (C.29)

In particular, no dependence on xt appears in A(score)
yond the scalar schedule β(t).

t

be-

Consistency models Consistency models operate on the
probability-flow ODE of an underlying diffusion process
and learn a “consistency function” fθ(zt, t) that maps any
point zt on an ODE trajectory back to its origin x0 [31].
Under the parameterization in Eq. (C.1), this means we can
simply interpret the model output as an x0-prediction,

Q = ˆx0 = fθ(zt, t),

∆Q ≈ ∆x0.

(C.30)

Therefore the same derivation as in the x0-prediction
case applies, and we can reuse the coefficient A(x0)
=
˙α(t)/σ(t)2:

t

∆ut = A(x0)

t ∆x0 =

(cid:17)

(cid:16) ˙α(t)
σ(t)2

∆x0.

(C.31)

Again, the dependence on the particular model enters only
through ∆Q; the map Bt itself remains a linear, time-only
scaling.

C.5. Implementation and Numerical Stability

In a practical implementation, the continuous-time deriva-
tives ˙α(t) and ˙σ(t) are approximated using first-order finite
differences, e.g., ˙α(t) ≈ (α(t) − α(t − δ))/δ.

A critical consideration is that the maps involving α(t) in
the denominator (e.g., A(ϵ)
) become numerically unstable
as α(t) → 0, i.e., at t ≈ 1. Our ChordEdit method queries
the field at times t and t − δ (e.g., t = 0.90, δ = 0.15),
which are bounded away from t = 1, ensuring α(t) is non-
negligible and the map Bt is well-conditioned.

t

D. Energy Contraction Property of the Chord

Control Field

In this section, we provide the formal justification for the
low-energy property of the Chord Control Field. We first
demonstrate that the chord estimator, as a form of temporal
smoothing, acts as an L2-energy contraction on the under-
lying observable proxy field. We then show how this leads
to the pointwise energy bound presented in the main text.

15

We begin by formalizing the chord field ˆu as a general-
ized temporal smoothing operation on the observable proxy
field R. The specific estimator derived in Eq. (D.7) is one
such example. Let the time-dependent proxy field for a
fixed anchor xτ be denoted R(t) := R(xτ , t). We define
the corresponding chord field ˆu(t) := ˆut(xτ ) via a causal
convolution with a smoothing kernel Kδ(s):

ˆu(t) = (Kδ ∗ R)(t) :=

(cid:90) ∞

−∞

Kδ(s)R(t − s) ds.

(D.1)

To match the derivation in Sec. B, this kernel Kδ is as-
sumed to be non-negative (Kδ(s) ≥ 0), have unit mass
((cid:82) Kδ(s) ds = 1), and be causal (e.g., supp(Kδ) ⊂ [0, δ]
for the integral form in Eq. (D.7), or a discrete recursive
form). This frames ˆu(t) as a weighted average, or expecta-
tion, of the recent history of R.

Proposition D.1 (L2-Energy Contraction). Let the observ-
able proxy field R(t) be in L2([0, 1]; Rd), and let the
chord field ˆu(t) be generated by convolution with any non-
negative, unit-mass kernel Kδ as defined above. The total
temporal kinetic energy of the chord field is strictly less than
or equal to that of the proxy field:

(cid:90) 1

0

∥ˆu(t)∥2 dt ≤

(cid:90) 1

0

∥R(t)∥2 dt.

(D.2)

Furthermore, the inequality is strict if Kδ is not a Dirac
delta function (i.e., it performs non-trivial averaging) and
R(t) is not almost-everywhere constant on [0, 1].

Proof. The proof relies on the strict convexity of the
squared ℓ2-norm and Jensen’s inequality.
1. Pointwise Jensen’s Inequality. For any fixed time t, we
recognize ˆu(t) as the expectation of a vector-valued random
variable Zs := R(t − s), where the probability measure is
dP(s) = Kδ(s) ds.

ˆu(t) =

(cid:90)

R

R(t − s)Kδ(s) ds = Es∼Kδ [R(t − s)]. (D.3)

Let φ(z) = ∥z∥2. This function is strictly convex on Rd.
By Jensen’s inequality:

(cid:90)

R

∥ˆu(t)∥2 = φ(E[Zs]) ≤ E[φ(Zs)] =

∥R(t−s)∥2Kδ(s) ds.

(D.4)
Equality holds if and only if the random variable Zs is
almost-everywhere constant, i.e., R(t − s) is constant for
s in the support of Kδ.
2. Integration and Fubini’s Theorem. We integrate this
pointwise inequality over the time interval t ∈ [0, 1]. For
simplicity, we can consider all functions to be zero-padded

outside [0, 1] and integrate over R.

(cid:90) 1

0

∥ˆu(t)∥2 dt ≤

(cid:90)

(cid:18)(cid:90)

∥R(t − s)∥2Kδ(s) ds

(cid:19)

R

R

(cid:90)

R

=

Kδ(s)

(cid:18)(cid:90)

R

∥R(t − s)∥2 dt

(cid:19)

dt

ds

where we have exchanged the order of integration by
Tonelli’s theorem (as the integrand is non-negative). By
substituting τ = t − s (a simple shift), the inner integral
becomes (cid:82)

R ∥R(τ )∥2 dτ = (cid:82) 1

0 ∥R(t)∥2 dt.
(cid:18)(cid:90) 1

(cid:19)

∥ˆu(t)∥2 dt ≤

(cid:90)

(cid:90) 1

0

Kδ(s)

∥R(t)∥2 dt

ds

R
(cid:18)(cid:90)

=

0

(cid:19) (cid:18)(cid:90) 1

Kδ(s) ds

(cid:19)

∥R(t)∥2 dt

.

0

R

Since the kernel Kδ has unit mass ((cid:82) Kδ(s) ds = 1), we
arrive at the desired result:

(cid:90) 1

0

∥ˆu(t)∥2 dt ≤

(cid:90) 1

0

∥R(t)∥2 dt.

(D.5)

3. Strict Inequality. The inequality is strict if the pointwise
Jensen inequality in Eq. (D.4) is strict on a set of t with pos-
itive measure. This occurs if R(t − s) is not constant w.r.t.
s on the support of Kδ.
If Kδ is not a Dirac delta (i.e.,
its support has positive measure) and R(t) is not almost-
everywhere constant, this condition will be met, guarantee-
ing a strict reduction in total energy.

Remark D.2 (Contraction of Benamou–Brenier En-
ergy). This proposition extends directly to the full Ben-
amou–Brenier energy functional. The proof above applies
pointwise for every x ∈ Rd.

(cid:90) 1

0

1
2

∥ˆu(x, t)∥2 dt ≤

(cid:90) 1

0

1
2

∥R(x, t)∥2 dt.

(D.6)

We can then multiply by the non-negative density ρt(x) and
integrate over x:

E[ˆu; ρ] =

≤

(cid:90) 1

0
(cid:90) 1

0

(cid:90) 1
2
(cid:90) 1
2

∥ˆu(x, t)∥2ρt(x) dx dt

∥R(x, t)∥2ρt(x) dx dt = E[R; ρ].

Thus, the Chord Control Field ˆu generates a dynamic flow
with strictly lower (or equal) kinetic energy than the naive
proxy field R.

This general L2-contraction property is instantiated
in our specific estimator. The general minimizer from
Eq. (D.7) is a convex combination of the prior ˆut−δ and
the observations R(ξ) over the window.

Corollary D.3 (Pointwise Energy Bound). The Chord Con-
trol Field estimator ˆut(xτ ) from the general solution

ˆut(xτ ) =

Wt ˆut−δ(xτ ) + (cid:82) t

t−δ R(xτ , ξ) dξ

Wt + δI

(D.7)

(assuming Wt is a scalar multiple of identity, Wt = wtI)
satisfies the pointwise energy bound:

∥ˆut(xτ )∥2 ≤

wt ∥ˆut−δ(xτ )∥2 + (cid:82) t
wt + δ

t−δ ∥R(xτ , ξ)∥2 dξ

.

(D.8)
Furthermore, applying the first-order approximations from
the main text (namely wt = t, ˆut−δ(xτ ) ≈ R(xτ , t − δ),
and (cid:82) t
t−δ R(·, ξ)dξ ≈ δR(·, t)) yields the final bound:

∥ˆut(xτ )∥2 ≤

t ∥R(xτ , t − δ)∥2 + δ ∥R(xτ , t)∥2
t + δ

.

(D.9)

Proof. The estimator ˆut(xτ ) is a convex combination
the vectors {ˆut−δ(xτ )} ∪
(a weighted average) of
{R(xτ , ξ)}ξ∈[t−δ,t]. The first inequality follows directly
from applying Jensen’s inequality to the strictly convex
function φ(z) = ∥z∥2. The second inequality is a direct ap-
plication of the same principle to the final approximated es-
timator ˆut(xτ ) = t
t+δ R(xτ , t − δ) + δ
t+δ R(xτ , t), which is
a convex combination of the two endpoint proxy fields.

Lemma D.4 (Local truncation error of explicit Euler un-
der a edit control field). Consider the ODE over one step
[tn, tn+1] with tn+1 = tn + h,

˙x(t) = u(x(t), t),

x(t) ∈ Rd.

(D.10)

Assume there exists a set U ⊂ Rd × [tn, tn+1] that contains
the exact trajectory and on which

∥∂tu∥L∞(U ), ∥∂xu∥L∞(U ), ∥u∥L∞(U ) < ∞.

(D.11)

Let the one–step local truncation error be

τn+1 := x(tn+1) − (cid:0)x(tn) + h f (x(tn), tn)(cid:1).

(D.12)

Then

where

∥τn+1∥ ≤

h2
2

Mf ,

(D.13)

Mf := sup
(x,t)∈U

(cid:13)
(cid:13) ∂tf (x, t) + ∂xf (x, t) f (x, t) (cid:13)
(cid:13).

(D.14)

In particular, since f = u,

Mf ≤ ∥∂tu∥L∞(U ) + ∥∂xu∥L∞(U ) ∥u∥L∞(U ).

(D.15)

16

Proof. By the variation-of-constants formula,

Define the computable consistency proxy for f = u by

x(tn+1) = x(tn) +

(cid:90) tn+1

tn

f (cid:0)x(s), s(cid:1) ds.

(D.16)

C(u; U) := ∥∂tu∥L∞(U ) + ∥∂xu∥L∞(U ) ∥u∥L∞(U ).

(D.25)
Then the chord control field does not increase the con-

Using the chain rule and ˙x(s) = f (x(s), s),

sistency bound:

d
ds

f (cid:0)x(s), s(cid:1) = ∂tf (cid:0)x(s), s(cid:1) + ∂xf (cid:0)x(s), s(cid:1) ˙x(s)

C(Kδ ∗ R; U) ≤ C(R; U).

(D.26)

= ∂tf (cid:0)x(s), s(cid:1) + ∂xf (cid:0)x(s), s(cid:1) f (cid:0)x(s), s(cid:1).
(D.17)

Consequently, the local truncation error constant Mf

from Lemma D.4 satisfies

Integrating (D.17) from tn to s ∈ [tn, tn+1] gives

(cid:90) s

(cid:1) +

f (cid:0)x(s), s(cid:1) = f (cid:0)x(tn), tn

(cid:0)∂tf + ∂xf f (cid:1)(cid:0)x(r), r(cid:1) dr.
(D.18)
Insert (D.18) into (D.16) and subtract the explicit Euler up-
date:

tn

τn+1 =

(cid:90) tn+1
(cid:16)

f (cid:0)x(s), s(cid:1) − f (cid:0)x(tn), tn

(cid:1)(cid:17)

ds

tn
(cid:90) tn+1

(cid:90) s

tn

tn

=

(cid:0)∂tf + ∂xf f (cid:1)(cid:0)x(r), r(cid:1) dr ds.

(D.19)

Mfcho ≤ C(Kδ ∗ R; U) ≤ C(R; U).

(D.27)

and hence the explicit Euler local truncation error admits
the bound

∥τ cho

n+1∥ ≤

h2
2

C(Kδ ∗ R; U) ≤

h2
2

C(R; U) .

(D.28)

Proof. Since the convolution acts only in time and Kδ does
not depend on x, the spatial and temporal derivatives com-
mute with convolution:

∂t(Kδ∗R) = Kδ∗(∂tR),

∂x(Kδ∗R) = Kδ∗(∂xR).
(D.29)

Taking norms and using the definition of Mf ,

By Young’s L1–L∞ inequality with ∥Kδ∥L1 = 1,

∥τn+1∥ ≤

≤

(cid:90) tn+1

(cid:90) s

tn
(cid:90) tn+1

tn
(cid:90) s

tn

tn

(cid:0)∂tf + ∂xf f (cid:1)(cid:0)x(r), r(cid:1)(cid:13)
(cid:13)
(cid:13)

(cid:13) dr ds

Mf dr ds =

h2
2

Mf ,

(D.20)

which proves (D.13). Since f = u, we directly have

(cid:13)∂tf + ∂xf f (cid:13)
(cid:13)

(cid:13) ≤ ∥∂tu∥ + ∥∂xu∥ ∥u∥,

(D.21)

from which (D.15) follows by taking the supremum over
U.

∥Kδ∗Z∥L∞(U ) ≤ ∥Z∥L∞(U ),

Z ∈ {R, ∂tR, ∂xR}.
(D.30)
Apply (D.29)–(D.30) termwise in (D.25) with u = Kδ ∗ R
to obtain

∥∂t(Kδ ∗ R)∥L∞(U ) ≤ ∥∂tR∥L∞(U ),
∥∂x(Kδ ∗ R)∥L∞(U ) ≤ ∥∂xR∥L∞(U ),
∥Kδ ∗ R∥L∞(U ) ≤ ∥R∥L∞(U ).

(D.31)

Substituting (D.31) into (D.25) yields (D.26). For the con-
nection to the local truncation error, recall from Lemma D.4
that

Proposition D.5 (Consistency bound for the chord control
field). Let

Mf = sup
(x,t)∈U

(cid:13) ∂tf (x, t)+∂xf (x, t) f (x, t) (cid:13)
(cid:13)

(cid:13) ≤ C(u; U),

fnai(x, t) = R(x, t),
fcho(x, t) = (Kδ ∗ R)(x, t),

(D.22)

where the convolution acts only in time,

(Kδ ∗ R)(x, t) =

(cid:90)

R

Kδ(t − s) R(x, s) ds,

(D.23)

with a nonnegative kernel Kδ ∈ L1(R) satisfying
(cid:82)
R Kδ(s) ds = 1. Assume there exists a set U ⊂ Rd ×
[tn, tn+1] that contains the exact trajectory over one step
and on which

∥∂tu∥L∞(U ), ∥∂xu∥L∞(U ) < ∞,
∥∂tR∥L∞(U ), ∥∂xR∥L∞(U ), ∥R∥L∞(U ) < ∞.

(D.24)

(D.32)
with f = u. Taking u = R and u = Kδ ∗ R gives (D.27),
which in turn implies (D.28) via Lemma D.4.

Theorem D.6 (Global O(h) convergence; chord has smaller
constants). Let tn = t0 + nh and consider explicit Euler

xn+1 = xn + h u(xn, tn).

(D.33)

where u ∈ {R, Kδ ∗ R} and Kδ is the time–only kernel
from Proposition D.5. Assume there is UT containing the
exact and numerical trajectories on [t0, T ] such that

∥∂xu∥L∞(UT ), ∥∂tu∥L∞(UT ),
∥∂xR∥L∞(UT ), ∥∂tR∥L∞(UT ), ∥R∥L∞(UT ) < ∞.

(D.34)

17

Define

Lu := ∥∂xu∥L∞(UT ),
Mu := sup

(cid:13) ∂tu + ∂xu u (cid:13)
(cid:13)
(cid:13).

Then for eu

(x,t)∈UT
n := ∥xu(tn) − xu

n∥ and all 0 ≤ n ≤ N ,

(D.35)

Corollary D.8 (BIBO boundedness under f = u). As-
sume the editing field u has at most linear growth, e.g.,
∥u(x, t)∥ ≤ β∥x∥ + b for all (x, t) in the domain of in-
terest. Then the one–step explicit Euler update xn+1 =
xn + h u(xn, tn) satisfies

eu
n ≤

(cid:16)

h Mu
2Lu

exp(Lu tn) − 1

(cid:17)

,

(D.36)

with the convention eu

n ≤ h tn

2 Mu when Lu = 0. Moreover,

∥xn+1∥ ≤ (1 + hβ)∥xn∥ + h b.

(D.42)

Moreover, if only the trivial bound is desired (without

growth assumptions),

Lfcho ≤ Lfnai ,

Mfcho ≤ Mfnai ,

(D.37)

∥xn+1∥ ≤ ∥xn∥ + h ∥u(xn, tn)∥.

(D.43)

hence at tN = T there exist Ccho ≤ Cnai independent of h
such that

echo
N ≤ Ccho h,

enai
N ≤ Cnai h.

(D.38)

Proof. Fix u and write L = ∥∂xf ∥L∞, M = Mu. By
Lemma D.4,

n+1 ≤ (1 + hL) eu
eu

n +

h2
2

M.

(D.39)

Discrete Gr¨onwall gives

eu
n ≤

hM
2

(1 + hL)n − 1
hL

≤

hM
2L

(cid:0)exp(Ltn) − 1(cid:1),

(D.40)
which is (D.36). For the comparison, time–only convolu-
tion commutes with ∂t, ∂x and is L1–L∞ nonexpansive, so

∥∂x(Kδ ∗ R)∥∞ ≤ ∥∂xR∥∞,
∥∂t(Kδ ∗ R)∥∞ ≤ ∥∂tR∥∞.

∥Kδ ∗ R∥∞ ≤ ∥R∥∞,

(D.41)
Hence Lfcho ≤ Lfnai and, by Proposition D.5, Mfcho ≤
Mfnai , proving (D.37) and (D.38).

Remark D.7 (Conclusion of Theorem D.6). The proof es-
tablishes the standard O(h) global convergence of the ex-
plicit Euler method via the error recurrence (Eq. (D.39)),
the local error bound (Lemma D.4), and the discrete
Gr¨onwall inequality. The key insight is that the global error
constant C(f ) is smaller for the chord control. This is be-
cause the chord field’s time derivative ∂tfcho exhibits L∞
contraction (smoothing) via convolution (Proposition D.5),
and its field magnitude fcho does not increase. This directly
reduces the consistency constant, guaranteeing a smaller
global error bound for the same step size h.

E. Gap to the Optimal Control Field

We now analyze the gap between our estimators and the
”true” optimal control u⋆. We interpret u⋆ as the solution
that minimizes the Benamou–Brenier energy under the con-
trolled continuity equation:

∂tρt + ∇ · (cid:0)ρt u(cid:1) = 0.

(E.1)

The following theorem frames R(t) as a noisy observation
of u⋆(t) and shows that the Chord estimator ˆu(t) acts as a
risk-reducing smoother.

Theorem E.1 (Risk Reduction via Kernel Smoothing). Let
the true optimal control u⋆ : R → Rd be C 2 (twice contin-
uously differentiable). We observe the proxy field

R(t) = u⋆(t) + η(t),

(E.2)

where the noise process η(t) satisfies:

(N1) Zero-mean: E[η(t)] = 0 for all t.
(N2) Uncorrelated: E[η(s)η(r)⊤] = 0 for almost every s ̸= r.
(N3) Bounded variance: E[∥η(t)∥2] = σ2(t) ≤ ¯σ2 < ∞.

Let K be a non-negative, unit-mass, second-order kernel,
i.e., (cid:82) K(s)ds = 1, (cid:82) sK(s)ds = 0. Define the kernel
family Kδ(s) = 1
δ ) for a bandwidth δ > 0, and the
chord estimator

δ K( s

ˆu(t) = (Kδ ∗ R)(t) =

(cid:90)

Kδ(s)R(t − s) ds.

(E.3)

Then, the Mean Squared Error (Risk) of the chord estimator
at time t is bounded by:

E[∥ˆu(t) − u⋆(t)∥2] ≤ c1δ4∥u⋆′′∥2
∞
(cid:125)

(cid:124)

(cid:123)(cid:122)
Bias2

L2 σ2(t)
+ ∥Kδ∥2
(cid:125)
(cid:123)(cid:122)
Variance

(cid:124)

,

Theorem D.6 established that the global O(h) conver-
gence error is governed by the consistency constant C(f ),
and that C(fcho) ≤ C(fnai). This implies that for the same
step size h, the global error of the chord-controlled path
is bounded by that of the naive path, Global Errorcho ≤
Global Errornai.

4 m2(K)2 and m2(K) = (cid:82) s2K(s)ds.

(E.4)
where c1 = 1
In
contrast, the risk of the naive estimator R(t) is E[∥R(t) −
u⋆(t)∥2] = σ2(t). For a non-degenerate kernel, choosing
an appropriate δ (see Remark E.3) ensures the chord esti-
mator achieves a strictly lower risk.

18

Remark E.2 (Causal (One-Sided) Kernels). The assump-
tion (cid:82) sK(s)ds = 0 (a second-order kernel) requires K
to be symmetric, which is non-causal.
If we enforce a
causal, non-negative kernel (e.g., supp(K) ⊂ [0, 1] as in
our derivation), then m1(K) = (cid:82) sK(s)ds > 0. The Tay-
lor expansion (Step 2 in the proof) will be dominated by the
first-order term, yielding a bias of O(δ) and a squared bias
of O(δ2). The risk bound becomes O(δ2) + O(δ−1)σ2(t),
but the conclusion of risk reduction still holds.

Proof. We decompose the Mean Squared Error (Risk) into
its squared bias and variance components.

E[∥ˆu(t) − u⋆(t)∥2] = ∥E[ˆu(t)] − u⋆(t)∥2
(cid:125)

(cid:124)

(cid:123)(cid:122)
Bias2
+ E[∥ˆu(t) − E[ˆu(t)]∥2]
(cid:123)(cid:122)
(cid:125)
Variance

(cid:124)

(A)

.

1. Bound on the Bias Term. By the linearity of expectation
and convolution, and using (N1) (E[η(t)] = 0), the expected
value of the estimator is:

E[ˆu(t)] = E[(Kδ ∗ (u⋆ + η))(t)]

= (Kδ ∗ u⋆)(t) + (Kδ ∗ E[η])(t)
= (Kδ ∗ u⋆)(t).

(E.5)

The bias is the difference between this expectation and the
true value:

Bias(t) = (Kδ∗u⋆)(t)−u⋆(t) =

(cid:90)

Kδ(s)(cid:0)u⋆(t−s)−u⋆(t)(cid:1) ds.

(E.6)
We apply a second-order Taylor expansion to u⋆(t − s)
around s = 0:

u⋆(t−s) = u⋆(t)−su⋆′(t)+

s2
2

u⋆′′(t−θss),

θs ∈ (0, 1).
(E.7)

Substituting this into the bias integral:

Bias(t) =

(cid:90)

Kδ(s)

(cid:18)

−su⋆′(t) +

(cid:90)

= −u⋆′(t)

sKδ(s) ds

(cid:124)

(cid:123)(cid:122)
=0 (2nd-order)

(cid:125)

+

(cid:19)

u⋆′′(. . . )

ds

(cid:90)

s2Kδ(s)u⋆′′(. . . ) ds.

s2
2
1
2

The first term vanishes due to the second-order kernel as-
sumption. We bound the remainder:

∥Bias(t)∥ ≤

≤

1
2
1
2

(cid:90)

s2Kδ(s)∥u⋆′′(t − θss)∥ ds

(cid:90)

∥u⋆′′∥∞

s2Kδ(s) ds.

Since (cid:82) s2Kδ(s)ds = (cid:82) s2 1
δ2m2(K),

δ K( s

δ )ds = δ2 (cid:82) u2K(u)du =

∥Bias(t)∥ ≤

1
2

m2(K)δ2∥u⋆′′∥∞.

19

Squaring this gives the bound on the first term of (A):

∥Bias(t)∥2 ≤

1
4

m2(K)2δ4∥u⋆′′∥2

∞.

(B)

2. Bound on the Variance Term. The variance term is the
expected norm of the centered estimator ζ(t):

ζ(t) = ˆu(t)−E[ˆu(t)] = (Kδ ∗η)(t) =

(cid:90)

Kδ(s)η(t−s) ds.

(E.8)
We write the squared norm as an inner product and apply
Fubini’s theorem:

Var(t) = E[⟨ζ(t), ζ(t)⟩]

(cid:20)(cid:28)(cid:90)

= E

Kδ(s)η(t − s)ds,

(cid:90)

Kδ(r)η(t − r)dr

(cid:29)(cid:21)

(cid:90) (cid:90)

=

Kδ(s)Kδ(r)E[⟨η(t − s), η(t − r)⟩] ds dr.

By assumption (N2), the noise is uncorrelated, so the cross-
terms where s ̸= r (or t − s ̸= t − r) have zero expectation
(a.e.). The integral collapses to the diagonal s = r:

(cid:90)

(cid:90)

Var(t) =

=

Kδ(s)2E[∥η(t − s)∥2] ds

Kδ(s)2σ2(t − s) ds.

Bounding the local variance by the value at t (or by sup σ2):

Var(t) ≤ σ2(t)

(cid:90)

Kδ(s)2 ds = σ2(t)∥Kδ∥2

L2.

(C)

3. Combining the Bounds. Substituting (B) and (C) into
(A) yields the theorem’s risk bound. In contrast, the risk of
the naive estimator (which corresponds to K = δ0, a Dirac
delta) is E[∥R(t) − u⋆(t)∥2] = E[∥η(t)∥2] = σ2(t). Since
for any non-degenerate kernel ∥Kδ∥2
L2 < ∞ (and specifi-
L2 ∝ δ−1 < ∞ for δ > 0), the chord estimator
cally ∥Kδ∥2
achieves variance reduction. By choosing δ appropriately
to balance the O(δ4) bias and the O(δ−1)σ2 variance, the
total risk is strictly reduced.

Remark E.3 (Optimal Bandwidth). The scaling of the L2
δ2 K( s
norm is ∥Kδ∥2
. The risk
bound scales as:

L2 = (cid:82) 1

δ )2ds =

∥K∥2
δ

L2

Risk(δ) ≲ c1δ4∥u⋆′′∥2

∞ +

∥K∥2
L2
δ

σ2(t).

(E.9)

Minimizing this with respect to δ gives the classic opti-
mal bandwidth for second-order kernel smoothing, δ⋆ ≍
(cid:16) ∥K∥2

(cid:17)1/5

L2 σ2(t)

∥u⋆′′∥2
∞

.

Theorem E.4 (Gap to Benamou–Brenier Optimal Energy).
Let u⋆ be the true, energy-minimizing optimal control in the
space of feasible controls U. Let Uδ ⊂ U be the subspace
of controls that are piecewise linear in time (i.e., chords)
on a grid of size δ. Let Pδ : U → Uδ be the L2
ρ-orthogonal
projection onto this subspace, where the L2
ρ norm is induced
by the Benamou–Brenier energy functional E[u; ρ]. If we
identify the idealized chord estimator ˆu with this projection,
ˆu = Pδu⋆, the energy gap is bounded by:

E[ˆu; ρ] − E[u⋆; ρ] ≤ ∥(I − Pδ)u⋆∥ρ · ∥u⋆∥ρ.

(E.10)

Furthermore, if u⋆ ∈ H 1 (i.e., ∂tu⋆ is in L2
ρ), the approx-
imation error of the projection is O(δ), leading to a final
bound:

E[ˆu; ρ] − E[u⋆; ρ] ≤ Cδ∥∂tu⋆∥ρ∥u⋆∥ρ = O(δ).

(E.11)

Proof. The proof proceeds in three steps: defining the
weighted Hilbert space, applying a projection identity, and
bounding the projection error using approximation theory.
1. Weighted Hilbert Space and Energy. We define
ρ([0, 1]×Ω; Rd) as the Hilbert space of vector fields
H := L2
weighted by the density ρt(x). The inner product is:

⟨a, b⟩ρ :=

(cid:90) 1

(cid:90)

0

Ω

a(x, t) · b(x, t)ρt(x) dx dt,

(E.12)

2 ∥u∥2

with the induced norm ∥a∥2
ρ = ⟨a, a⟩ρ.
The Ben-
amou–Brenier kinetic energy is E[u; ρ] = 1
ρ. We de-
fine Pδ : H → Uδ as the orthogonal projection onto the sub-
space of piecewise linear functions (chords) with respect to
this inner product. We analyze the idealized, noiseless esti-
mator ˆu = Pδu⋆.
2. Projection Identity and Upper Bound. For any u ∈ H,
we use the algebraic identity ⟨(Pδ − I)u, (Pδ + I)u⟩ρ =
⟨Pδu, Pδu⟩ρ − ⟨u, u⟩ρ, which gives:

3. Approximation Error of Chord Space (O(δ)). The
term ∥(I − Pδ)u⋆∥ρ is the minimal L2
ρ-error when approx-
imating u⋆ from the subspace Uδ. This is a standard result
in approximation theory (a Jackson-type inequality). For
a function u⋆ in the Sobolev space H 1 (meaning its first
derivative ∂tu⋆ is in L2
ρ), the error of the best piecewise lin-
ear approximation on a grid of size δ is bounded by the first
derivative:

∥(I − Pδ)u⋆∥ρ ≤ Cappδ∥∂tu⋆∥ρ.

(E.18)

This arises from applying the Poincar´e–Wirtinger inequality
on each sub-interval [tk, tk+1] and summing the errors. The
constant Capp depends on the regularity of the grid but not
on δ.

Substituting Eq. (E.18) into Eq. (E.17) gives the final

O(δ) bound:

E[ˆu; ρ] − E[u⋆; ρ] ≤ (cid:0)Cappδ∥∂tu⋆∥ρ

(cid:1) · ∥u⋆∥ρ = O(δ).

(E.19)

Remark E.5 (Tighter Bound for True Orthogonal Projec-
ρ-orthogonal projection Pδu⋆,
tions). If ˆu is exactly the L2
the Pythagorean theorem provides a much tighter (and intu-
itive) result. Since u⋆ = Pδu⋆+(I −Pδ)u⋆ is an orthogonal
decomposition:

∥u⋆∥2

ρ = ∥Pδu⋆∥2

ρ + ∥(I − Pδ)u⋆∥2
ρ.

Therefore, the energy gap is:

E[ˆu; ρ] − E[u⋆; ρ] =

1
2

ρ − ∥u⋆∥2
ρ

(cid:0)∥Pδu⋆∥2
1
2

= −

∥(I − Pδ)u⋆∥2
ρ

(E.20)

(cid:1)

(E.21)

∥Pδu∥2

ρ − ∥u∥2

ρ = ⟨(Pδ − I)u, (Pδ + I)u⟩ρ.

(E.13)

≤ 0.

Applying this to u = u⋆ and dividing by 2:

E[ˆu; ρ] − E[u⋆; ρ] =

≤

1
2
1
2

⟨(Pδ − I)u⋆, (Pδ + I)u⋆⟩ρ (E.14)

∥(I − Pδ)u⋆∥ρ · ∥(I + Pδ)u⋆∥ρ

(E.15)

by the Cauchy–Schwarz inequality. Since Pδ is an orthogo-
nal projection, its operator norm is ∥Pδ∥ ≤ 1. Thus, by the
triangle inequality:

∥(I+Pδ)u⋆∥ρ ≤ ∥Iu⋆∥ρ+∥Pδu⋆∥ρ ≤ ∥u⋆∥ρ+∥u⋆∥ρ = 2∥u⋆∥ρ.

Substituting this back, we absorb the constant 1
the inequality:

(E.16)
2 · 2 = 1 into

E[ˆu; ρ] − E[u⋆; ρ] ≤ ∥(I − Pδ)u⋆∥ρ · ∥u⋆∥ρ.

(E.17)

20

This confirms that the projection onto the chord subspace
never increases the energy. The O(δ) bound derived in the
main proof is a looser upper bound, but has the advan-
tage of also holding for quasi-projections or causal smooth-
ing operators (like our implemented kernel) whose operator
norms are bounded by 1.

Theorem E.6 (One-Step Error and Stability Condition (Eu-
ler)). Assume (A2) (u ∈ W 1,∞), and that R, Kδ ∗ R have
bounded first derivatives in (x, t) on the relevant domain,
with Kδ ≥ 0 and (cid:82) Kδ = 1. The one-step local truncation
errors (from Lemma D.4) for the naive and chord controls
are bounded by:

∥τ nai
∥τ cho

n+1∥ ≤ 1
n+1∥ ≤ 1

2 h2 Cnai
2 h2 Ccho

(E.22)

(E.23)

where Cnai and Ccho are the global consistency constants:

with u ∈ {R, Kδ ∗ R} and the time–only convolution

(cid:16)

(cid:16)

Cnai := sup
t∈[0,T ]

Ccho := sup
t∈[0,T ]

∥∂tu∥ + ∥∂xu∥ ∥R∥

(cid:17)

,

∥∂tu∥ + ∥∂xu∥ ∥ˆu∥

(cid:17)

.

(E.24)

Due to the L∞ contraction properties of the kernel Kδ,
Ccho ≤ Cnai. Furthermore, the stability condition for
the explicit Euler method (e.g., hL < 1) depends only on
L = sup ∥∂xu∥ and is identical for both control fields.

Proof. The proof combines the results from Lemma D.4,
Proposition D.5, and Theorem D.6.
1. Specialization of Local Error (from Lemma D.4).
Lemma D.4 provides a general one-step error bound:

∥τn+1∥ ≤ 1

2 h2

(cid:16)

sup
s∈[tn,tn+1]

∥∂tf (x(s), s)∥ +

∥∂xf (x(s), s)∥ · ∥f (x(s), s)∥

(cid:17)

.

For f = u, we have ∂xf = ∂xu and ∂tf = ∂tu. Substitut-
ing these for unai = R and ucho = ˆu = Kδ ∗R respectively
gives:

(cid:90)

(cid:90)

(Kδ∗R)(x, t) =

Kδ(t−s) R(x, s) ds,

Kδ ≥ 0,

Kδ = 1.

R

R
(E.27)
Let U ⊂ Rd × [tn, tn+1] contain the exact one–step trajec-
tory and assume

∥∂xu∥L∞(U ), ∥∂xR∥L∞(U ) < ∞.

(E.28)

Define the step–n Jacobian bound

Lnai := ∥∂xu∥L∞(U ) + ∥∂xR∥L∞(U ),
Lcho := ∥∂xu∥L∞(U ) + ∥∂x(Kδ ∗ R)∥L∞(U ).

(E.29)

Then, by time–only convolution and Young’s L1–L∞ in-
equality,

Lcho ≤ Lnai.

(E.30)

Consequently, any step–size prescription of the form

h ≤ ϕ(cid:0)∥∂xu∥L∞(U )
with ϕ : R+ → R+ nonincreasing (e.g. ϕ(L) = η/L for
a chosen η > 0), admits a weakest–case bound that is not
tightened by using the chord control:

(E.31)

(cid:1) ,

∥τ nai

n+1∥ ≤ 1

2 h2

∥τ cho

n+1∥ ≤ 1

2 h2

(cid:16)

(cid:16)

sup
s∈[tn,tn+1]

sup
s∈[tn,tn+1]

∥∂tu + ˙R∥ + ∥∂xu∥ · ∥R∥

(cid:17)

max ≥ hnai
hcho

max.

(E.32)

In particular, the linearized one–step growth factors satisfy

∥∂tu + Kδ ∗ ˙R∥ + ∥∂xu∥ · ∥ˆu∥

(cid:17)

.

sup
(x,t)∈U

(cid:13)I + h ∂xf cho(x, t)(cid:13)
(cid:13)

(cid:13) ≤ 1 + h Lcho ≤ 1 + h Lnai

(E.25)
Taking the supremum over the full interval t ∈ [0, T ]
(instead of just [tn, tn+1]) defines the global constants Cnai
and Ccho as stated in the theorem.
2. Proof of Ccho ≤ Cnai (from Prop. D.5). The con-
stant C(f ) is the sum of a time-derivative term and a field-
(i) Time-derivative term: As shown in
magnitude term.
Prop. D.5, L∞ contraction by the non-negative, unit-mass
kernel Kδ ensures:

sup
t

∥∂tu + Kδ ∗ ˙R∥ ≤ sup
t

∥∂tu∥ + sup

t

∥Kδ ∗ ˙R∥

≤ sup

t

∥∂tu∥ + sup

t

∥ ˙R∥.

This is bounded by supt ∥∂tu + ˙R∥.

(ii) Field-magnitude term: Since ∥ˆu∥∞ ≤ ∥R∥∞ (Prop.
D.5), this term is also bounded by supt ∥R∥, which pro-
vides a conservative bound for the naive term supt ∥R∥.

Since both components of Ccho are less than or equal to

their counterparts in Cnai, we have Ccho ≤ Cnai.

≥ sup

(x,t)∈U

(cid:13)I + h ∂xf nai(x, t)(cid:13)
(cid:13)
(cid:13),

(E.33)
so any stability target expressed as 1 + h L ≤ 1 + η (or
equivalently h ≤ η/L) is never harder to meet under the
chord control field.

Proof. Since Kδ acts only in time and is independent of x,
differentiation commutes with convolution:

∂x(Kδ ∗ R) = Kδ ∗ (∂xR).

(E.34)

With ∥Kδ∥L1 = 1, Young’s inequality gives

∥∂x(Kδ ∗ R)∥L∞(U ) ≤ ∥∂xR∥L∞(U ).

(E.35)

Adding ∥∂xu∥L∞(U ) to both sides yields (E.30).

For any u, the Jacobian of the explicit Euler one–step

map x (cid:55)→ x + hu(x, tn) is I + h ∂xu(x, tn), hence

(cid:13)
(cid:13)I + h ∂xu(x, t)(cid:13)

(cid:13) ≤ 1 + h ∥∂xu∥L∞(U ).

(E.36)

sup
(x,t)∈U

Proposition E.7 (Explicit Euler stability is unaffected by
the control design). Consider one explicit Euler step at time
tn for

˙x(t) = u(x(t), t),

(E.26)

Therefore any nonincreasing step–size rule (E.31) that en-
forces a desired upper bound on (E.36) becomes no stricter
when ∥∂xu∥L∞ is replaced by the smaller value Lcho. This
proves (E.32) and (E.33).

21

3. Stability and Global Error (from Prop. E.7 and Thm.
D.6). As shown in Prop. E.7, the stability of the Euler
method depends on the Jacobian ∂xf = ∂xu, which is iden-
tical for both fields. The stability condition hL < 1 (where
L = sup ∥∂xu∥) is therefore unchanged. As proven in Thm.
D.6, the global error is bounded by

max
n

∥en∥ ≤

eLT − 1
L

·

h
2

· C(f ).

Since Ccho ≤ Cnai, it follows directly that for the same step
size h, the global error bound for the chord control is also
smaller or equal.

Remark E.8 (Condition for Strict Inequality). The inequal-
ity Ccho ≤ Cnai becomes strict, Ccho < Cnai, if the kernel
Kδ is non-degenerate (not a Dirac delta, δ > 0) and the
proxy field’s derivative ˙R is not almost-everywhere con-
stant. In this (typical) case, the L∞ smoothing of the time-
derivative term is strict (∥Kδ ∗ ˙R∥∞ < ∥ ˙R∥∞), leading to
a strictly smaller error constant and a tighter global error
bound.

Corollary E.9 (Explicit Error Ratio). Under the assump-
tions of Theorem E.6, the ratio of the global error bounds
is

Global Errorcho
Global Errornai
supt
supt

≤

(cid:0)∥∂tu∥ + ∥∂xu∥ ∥ˆu∥(cid:1)
(cid:0)∥∂tu∥ + ∥∂xu∥ ∥R∥(cid:1) ≤ 1.
Equality holds only in the degenerate case where the
smoothing has no effect (e.g., δ = 0 or ˙R ≡ 0).

(E.37)

F. Additional Ablation Studies

F.1. Additional Analysis of the Chord Control Field

As established in the main paper, the fundamental hypothe-
sis of our work is that the naive editing field (equivalent to
ChordEdit with δ = 0) is inherently unstable for one-step
integration. Our Chord Control Field (CCF) resolves this
by introducing a temporal smoothing interval δ > 0, which
yields a stable, low-energy transport path.

To provide a comprehensive validation of this claim, we
expand upon the LPIPS-CLIP Pareto analysis of the main
text. We conduct an extensive hyperparameter sweep for
both the naive baseline (δ = 0) and ChordEdit (δ ̸= 0) and
evaluate the trade-off between semantic alignment (CLIP-
Edited) and a wider array of background preservation met-
rics.

Figure 12 visualizes the raw data distributions from this
sweep, plotting performance against (left) Mean Squared
Error (MSE), (center) Peak Signal-to-Noise Ratio (PSNR),
and (right) Structural Similarity Index (SSIM). In all three

22

scatter plots, the ChordEdit samples (red) are visibly con-
centrated in a superior performance region (e.g.,
lower
MSE, higher PSNR/SSIM for a given CLIP score) com-
pared to the naive baseline (blue), which exhibits a much
wider, less stable, and fundamentally inferior distribution.

Figure 13 plots the resulting Pareto frontiers from
this data. These results unequivocally demonstrate that
ChordEdit strictly Pareto-dominates the naive baseline
across all three trade-off spaces. This confirms that the in-
stability of the naive field is not limited to a single percep-
tual metric (like LPIPS) but is a fundamental flaw. By lever-
aging the temporally-smoothed, low-energy Chord Control
Field, our method consistently achieves a superior and more
robust performance envelope, enabling high semantic align-
ment and high structural preservation simultaneously.

F.2. Additional Analysis of Noise

We validated the robustness of ChordEdit to random noise
seeds and established that increasing the number of Monte
Carlo (MC) samples (n) yields negligible marginal returns.
This finding is attributed to the intrinsically low variance of
the Chord Control Field, which achieves stability through
temporal smoothing rather than costly MC averaging.

We expand this analysis here. Figure 14 extends the
Pareto-frontier analysis from the main text (which used
LPIPS-CLIP) to cover a broader range of background
preservation metrics:
(left) Mean Squared Error (MSE),
(center) Peak Signal-to-Noise Ratio (PSNR), and (right)
Structural Similarity Index (SSIM).

Consistent with our primary findings, these plots demon-
strate that the trade-off between semantic alignment (CLIP-
Edited) and structural preservation (MSE/PSNR/SSIM) is
virtually independent of the number of noise samples (n).
The performance distributions (visualized by the scatter
points) and their stability (implied by the confidence bands)
are nearly indistinguishable whether using n = 1 or multi-
ple samples with our method. This stability is unique to our
method; the naive baseline, in contrast, suffers from high in-
trinsic variance, causing its n = 1 performance to be signif-
icantly less stable and worse than its multi-sample (n > 1)
configurations. This strongly confirms our hypothesis: the
ChordEdit n = 1 configuration is not a compromise but
operates robustly at the optimal performance frontier. This
result empirically justifies our default use of n = 1 for all
main experiments, achieving maximum efficiency without
sacrificing quality or stability.

F.3. Analysis of Temporal Parameters and Step

Scale

In addition to the core analysis of δ in the main paper, the
performance of ChordEdit is jointly influenced by several
the primary chord time t, the step
key hyperparameters:
scale λ, and the proximal refinement time tc. Figure 15

Figure 12. Raw hyperparameter sweep distribution for CCF analysis. We compare the naive baseline (δ = 0, blue) against ChordEdit
(δ ̸= 0, red). The plots visualize the trade-off between semantic alignment (CLIP-Edited score) and three standard background preservation
metrics: (left) Mean Squared Error (MSE), (center) Peak Signal-to-Noise Ratio (PSNR), and (right) Structural Similarity Index (SSIM). In
all three trade-off spaces, the ChordEdit samples (red) occupy a visibly superior region (e.g., lower MSE, higher PSNR/SSIM for a given
CLIP score) than the naive baseline, which exhibits a wider, less stable, and inferior performance distribution.

Figure 13. Pareto dominance of the Chord Control Field. These frontiers, derived from the data in Figure 12, confirm the strict Pareto
dominance of ChordEdit (δ ̸= 0, red) over the naive baseline (δ = 0, blue) across all three preservation metrics: (left) MSE vs. CLIP,
(center) PSNR vs. CLIP, and (right) SSIM vs. CLIP. In every case, the ChordEdit frontier achieves superior semantic alignment (higher
CLIP) for any given level of perceptual fidelity, and vice-versa. This empirically validates that the temporal smoothing induced by δ > 0
is key to resolving the inferior trade-off inherent in the unstable naive approach.

presents a comprehensive ablation study to investigate the
sensitivity and trade-offs associated with these parameters.

Analysis of Chord Time t. The left two panels of Fig-
ure 15 illustrate the impact of the main chord time t on se-
mantic alignment (CLIP-Edited ↑) and background preser-
vation (LPIPS-Unedit ↓). We observe a distinct trade-
off: increasing t (e.g., from 0.80 to 1.00) generally yields
stronger semantic alignment, as the model queries the field
at a point closer to the final, fully-formed image manifold.
However, this comes at the cost of slightly reduced back-
ground fidelity (higher LPIPS). The plots also reaffirm our
central thesis: the naive baseline (δ = 0.0, black and blue
lines) consistently occupies an inferior performance region

(lower CLIP for a given LPIPS) compared to our smoothed
ChordEdit configurations (δ > 0). This quantitative trade-
off is qualitatively visualized in Figure 16, which confirms
that t = 0.90 provides a robust balance between semantic
strength and preservation.

Analysis of Refinement Time tc. The right two panels
of Figure 15 analyze the effect of the proximal refinement
time tc. The results show a strong, monotonic relation-
ship: increasing tc from 0.1 to 0.5 robustly enhances seman-
tic alignment (CLIP). This confirms the role of the proxi-
mal step in ”sharpening” the edit to better match the target
prior. However, this semantic gain is directly coupled with
a degradation in background preservation (rising LPIPS), as

23

0.010.02 MSE2122232425CLIP-Edited Perceptual-Semantic Search Spacenaiveours2025PSNR 2122232425CLIP-Edited Perceptual-Semantic Search Spacenaiveours0.700.750.80SSIM 2122232425CLIP-Edited Perceptual-Semantic Search Spacenaiveours0.0050.0100.0150.020 MSE2122232425CLIP-Edited Pareto Frontier Dominancenaiveours20.022.525.0PSNR 2122232425CLIP-Edited Pareto Frontier Dominancenaiveours0.700.750.80SSIM 2122232425CLIP-Edited Pareto Frontier DominancenaiveoursFigure 14. Noise sample analysis across multiple metrics. This figure expands the analysis in the main paper by plotting the semantic-
preservation trade-off (CLIP-Edited vs. MSE/PSNR/SSIM) as a function of the number of noise samples (n). The overlapping distributions
and tight confidence bands confirm that increasing n > 1 provides negligible marginal returns. ChordEdit’s performance with n = 1 is
already highly stable and robust, validating our default setting.

Figure 15. Ablation study on temporal hyperparameters and step scale. We analyze the sensitivity of ChordEdit to key parameters.
(Left two panels): Impact of the main chord time t. Increasing t generally improves semantic alignment (CLIP-Edited ↑) at the cost
of background preservation (LPIPS-Unedit ↓). (Right two panels): Impact of the proximal refinement time tc. Increasing tc robustly
improves CLIP score, but also monotonically increases LPIPS distortion. This analysis confirms a clear trade-off space, allowing for the
principled selection of our default parameters which balance these competing objectives.

a ”stronger” refinement (higher tc) is more prone to over-
editing and affecting non-target regions. Figure 17 provides
a clear visual example, showing how increasing tc strength-
ens the target semantic at a modest cost to fidelity, justifying
our default choice of tc = 0.30.

F.4. Analysis of δ and λ

We conduct a detailed ablation study on the two most criti-
cal hyperparameters of the Chord Control Field: the tempo-
ral window size δ and the step scale λ. Figure 18 presents
a comprehensive quantitative analysis, visualizing the joint
impact of δ and λ on semantic alignment (CLIP) and a suite
of background preservation metrics (LPIPS, MSE, SSIM,
and PSNR).

The 3D surface plots reveal a clear and complex trade-off
that validates our core hypothesis. Across all metrics, the
naive baseline (δ = 0, the front edge of each plot) represents
the worst-performing configuration, exhibiting the poorest

semantic alignment (lowest CLIP) and the highest distortion
(highest LPIPS/MSE, lowest SSIM/PSNR).

The impact of δ (temporal smoothing) is twofold:

1. On Preservation (Monotonic): As δ increases, we
observe a robust and monotonic improvement
in
all background preservation metrics (LPIPS/MSE ↓,
SSIM/PSNR ↑). This confirms that temporal smoothing
is fundamentally key to stabilizing the field and reducing
distortion.

2. On Semantics (Non-Monotonic): The effect of δ on
semantic alignment (CLIP) is non-monotonic. Moving
from δ = 0 (naive) to a small δ (e.g., ≈ 0.15 − 0.3) im-
proves the CLIP score, as smoothing prevents the catas-
trophic semantic collapse of the naive baseline. How-
ever, as δ becomes too large (e.g., δ > 0.3), the smooth-
ing becomes ”too conservative,” overly suppressing the
intended edit and reducing the CLIP score.

This explains the existence of an optimal δ ”sweet spot” that

24

0.0050.0100.015 MSE2021222324CLIP-Edited Pareto Frontier Dominanceours, n=1naive, n=1ours, n=2ours, n=3ours, n=4naive, n=2naive, n=3naive, n=4202224PSNR 2021222324CLIP-Edited Pareto Frontier Dominanceours, n=1naive, n=1ours, n=2ours, n=3ours, n=4naive, n=2naive, n=3naive, n=40.7250.7500.775SSIM 2021222324CLIP-Edited Pareto Frontier Dominanceours, n=1naive, n=1ours, n=2ours, n=3ours, n=4naive, n=2naive, n=3naive, n=40.800.850.900.951.00t21.621.822.022.222.422.6CLIP=0.0, =0.8=0.0, =1.0=0.05, =0.8=0.05, =1.0=0.05, =1.2=0.1, =0.8=0.1, =1.0=0.1, =1.20.800.850.900.951.00t0.100.120.140.160.180.20LPIPS=0.0, =0.8=0.0, =1.0=0.05, =0.8=0.05, =1.0=0.05, =1.2=0.1, =0.8=0.1, =1.0=0.1, =1.20.10.20.30.40.5tc21.021.522.022.523.023.5CLIP=0.0, =0.8=0.0, =1.0=0.05, =0.8=0.05, =1.0=0.05, =1.2=0.1, =0.8=0.1, =1.0=0.1, =1.20.10.20.30.40.5tc0.100.120.140.160.180.200.22LPIPS=0.0, =0.8=0.0, =1.0=0.05, =0.8=0.05, =1.0=0.05, =1.2=0.1, =0.8=0.1, =1.0=0.1, =1.2Figure 16. Qualitative analysis of the main chord time t.

Figure 17. Qualitative analysis of the proximal refinement time tc.

balances stabilizing the edit (improving CLIP) against be-
coming overly conservative (harming CLIP). Concurrently,
increasing λ (the step scale) serves as a more direct control
for edit strength, robustly increasing semantic alignment at
the expected cost of decreased background fidelity. The
smoothness of these surfaces demonstrates that these pa-
rameters offer a predictable and stable trade-off.

G. More Quantitative Results

Table 4 provides the full, unabridged quantitative results
that underpin the claims made in the main paper. This de-
tailed table expands upon the main paper’s Table 1 by in-
cluding additional, fine-grained metrics for background and
structural preservation: Structural Distance (Struct. Dist.),
Structural Similarity Index (SSIM), and Perceptual Similar-

ity (LPIPS). This data provides a comprehensive view of
our method’s performance and allows for a deeper analysis.

Validating the Chord Control Field. The primary claim
of our work is that the naive single-step editing field (δ = 0)
is unstable, and our Chord Control Field (δ > 0) fundamen-
tally resolves this. The detailed metrics in Table 4 provide
overwhelming evidence for this claim. When comparing
our method (Ours) against the baseline (Naive) across all
three models, our method consistently demonstrates supe-
rior structural and perceptual fidelity. The Naive rows show
significantly higher structural distortion and perceptual er-
ror compared to our Ours rows, especially in the LPIPS and
Struct. Dist. columns. This trend holds true across all
preservation metrics, proving that our temporal smoothing

25

Real image t	=1.0t	=0.95t	=0.90t	=0.80crown-> festivalhatfox-> dogrolled wraps-> steakt	=0.85Real image 𝑡!=0.1𝑡!=0.2𝑡!=0.3𝑡!=0.4𝑡!=0.5w/o proxrough ground-> water surfacemountain-> volcanoreality-> animationFigure 18. Quantitative joint-analysis of δ and λ. These 3D surface plots show the trade-off between semantic alignment (CLIP) and
background preservation (LPIPS, MSE, SSIM, PSNR). The naive baseline (δ = 0, the front edge of each plot) is Pareto-inferior, suffering
from low CLIP scores and high distortion (high LPIPS/MSE). Increasing δ (our temporal smoothing) robustly and monotonically improves
all preservation metrics. Increasing λ (step scale) robustly increases semantic strength (CLIP) at the cost of preservation. Our default
parameters are chosen from this smooth, well-behaved trade-off space.

Figure 19. Qualitative analysis of the temporal window δ. We fix other parameters and vary δ. The naive baseline (δ = 0.00) consistently
fails, producing severe artifacts, distortions, and structural collapse, especially on complex semantic changes (e.g., ’tiger → cat’ or ’apple
→ cat’). Our Chord Control Field (δ > 0) immediately stabilizes the edit, resolving these failures. A value of δ = 0.15 demonstrates a
robust balance between edit stability and semantic strength, validating its choice as our default.

(when δ > 0) is critical for preserving background consis-
tency, not just in pixel space (PSNR), but also in structural
(SSIM) and deep-feature (LPIPS) space.

26

Decoupling Transport
(NFE=2). The full
framework’s core design:

and Refinement
table explicitly demonstrates our
the decoupling of consistency-

(NFE=1)

0.00.10.20.30.40.751.001.251.501.752.00CLIP22.022.523.022.0022.2522.5022.7523.000.00.10.20.30.40.751.001.251.501.752.00MSE0.010.020.030.0100.0150.0200.0250.00.10.20.30.40.751.001.251.501.752.00LPIPS0.100.150.200.250.150.200.00.10.20.30.40.751.001.251.501.752.00SSIM0.650.700.750.6750.7000.7250.7500.7750.00.10.20.30.40.751.001.251.501.752.00PSNR161820222418202224Real image 𝛿=0.00𝛿=0.05𝛿=0.10𝛿=0.15𝛿=0.20𝛿=0.30sad-> happytiger-> catapple-> catFigure 20. Qualitative analysis of the step scale λ. We vary λ while keeping other parameters fixed. λ functions as an intuitive ’edit
strength’ controller. Small values (e.g., λ = 0.8) result in subtle, under-edited images (’mountain’). As λ increases, the intensity of the
target semantic (’volcano’) becomes progressively stronger. This provides a simple and predictable knob for users to modulate the edit’s
impact.

Table 4. Quantitative comparison of our method against other editing methods on PIE Bench.

Type

Method

Multi-step
(≥ 20 steps)

Few-step
(4 steps)

DDIM + MasaCtrl
Direct Inversion + MasaCtrl
DDIM + PnP
Direct Inversion + PnP
FlowEdit (SD3)

TurboEdit (SDXL-Turbo)
InfEdit (SD1.4)
InstantEdit (PeRFlow-SD1.5)

SwiftEdit (SwiftBrush-v2)

ChordEdit (Naive, InstaFlow)
ChordEdit (Our, InstaFlow)

One-step

ChordEdit (Naive, SwiftBrush-v2)
ChordEdit (Our, SwiftBrush-v2)

ChordEdit (Naive, SD-Turbo)
ChordEdit (Naive w/o prox, SD-Turbo)
ChordEdit (Ours, SD-Turbo)
ChordEdit (Ours w/o prox, SD-Turbo)

Struct.

Dist.103 ↓
28.79
24.46
28.20
24.27
12.34

13.80
17.06
7.14

12.96

13.32
6.33

16.33
12.96

25.44
19.18
16.58
10.37

Background Preservation

CLIP Semantics

Efficiency

PSNR↑ MSE103 ↓
21.25
21.78
21.26
21.43
22.17

8.58
7.99
8.42
8.10
7.69

21.44
24.14
23.80

21.71

22.05
23.05

20.52
22.04

21.38
21.89
22.20
23.89

9.49
6.82
4.21

8.22

10.45
5.45

17.17
7.13

9.73
10.84
6.84
5.05

SSIM102 ↑ LPIPS103 ↓ Whole↑ Edited↑ Runtime(s)↓
24.13
24.42
25.45
25.48
26.64

106.59
87.38
113.58
106.26
104.81

55.19
79.10
28.01
28.03
7.22

80.11
81.74
78.90
79.52
83.54

21.13
21.38
22.54
22.63
23.69

80.08
85.02
84.84

74.84

73.49
82.49

73.42
75.84

74.39
77.24
75.91
81.24

108.60
55.69
60.92

91.22

103.33
53.33

127.43
111.22

131.30
105.27
128.25
88.36

24.66
24.89
24.97

24.93

22.97
24.17

23.78
25.12

25.11
23.68
25.58
24.97

21.79
21.88
21.82

21.85

20.19
21.39

21.06
22.58

21.96
20.83
22.96
21.87

2.69
1.41
1.30

0.54

0.38
0.38

0.38
0.38

0.38
0.20
0.38
0.20

Step↓ NFE↓ VRAM(MiB)↓

50
50
50
50
33

4
4
4

1

1
1

1
1

1
1
1
1

100
100
100
100
33

4
4
8

2

2
2

2
2

2
1
2
1

12272
12272
9262
9262
17140

13826
6502
16270

15060

6198
6198

6988
6988

6988
6988
6988
6988

(NFE=1)

preserving transport
from semantic-boosting
refinement (+1 NFE). This addresses any concerns regard-
ing the NFE=2 configuration. Let us compare the Ours
(w/o prox, SD-Turbo) (NFE=1) variant against the full
Ours (SD-Turbo) (NFE=2) variant. The data shows a clear
and intentional trade-off. The Ours (w/o prox) variant
consistently achieves the best scores across the full suite of
background and structural preservation metrics, including
Struct. Dist., PSNR, SSIM, and LPIPS. This is the pure,
low-energy transport. By adding the optional refinement
step, the full Ours (NFE=2) variant trades a predictable
amount of this preservation to achieve a significant boost in
semantic alignment, as measured by the CLIP-Edited score.
This data strongly supports our claim that ChordEdit is a

modular framework. Users can choose the NFE=1 variant
for maximum fidelity and true one-step performance, or
the NFE=2 variant for the best overall semantic alignment,
fully vindicating the design presented in the main paper.

Efficiency and Model Agnosticism. Finally, the table
confirms our claims of efficiency and broad applicability.
The performance gains of Ours over Naive are consistent
across InstaFlow, SwiftBrush-v2, and SD-Turbo, con-
firming the model-agnostic nature of our Chord Control
Field. Furthermore, our VRAM footprint is shown to be
exceptionally low, representing a significant practical ad-
vantage over memory-intensive methods like SwiftEdit or

27

mountain-> volcanomilk-> beerwoman-> sculptureReal image 𝜆=0.8𝜆=1.0𝜆=1.2𝜆=1.4𝜆=1.6𝜆=1.8𝜆=2.0FlowEdit, making our method far more accessible for real-
time applications.

H. More Qualitative Results

We provide additional qualitative comparisons in Figure 23
and Figure 24. These examples further support the quanti-
tative findings in the main paper.

Across a diverse set of editing prompts, our method con-
sistently produces high-fidelity results that adhere to the
target prompt while maintaining exceptional background
preservation. This contrasts sharply with multi-step meth-
ods, which often introduce undesirable artifacts or fail to
preserve the subject’s identity (e.g., Direct Inversion+PnP),
and other few-step methods that struggle to balance seman-
tic accuracy with structural consistency. As demonstrated,
our method successfully avoids the catastrophic distortions
and background collapse seen in naive one-step approaches,
validating the stability of our Chord Control Field.

I. Societal Impacts

The development of high-fidelity, real-time generative mod-
els like ChordEdit presents significant opportunities while
also necessitating a discussion of societal and ethical con-
siderations.

Positive Applications and Broader Impacts. Our pri-
mary motivation for developing ChordEdit
is to de-
mocratize high-end creative tools. The method’s core
advantages—its speed, resource efficiency (low VRAM),
and model-agnostic, training-free nature—make powerful,
real-time generative editing accessible to a broader audi-
ence, including those without specialized high-end hard-
ware. We envision our work empowering artists, designers,
content creators, and hobbyists by providing an intuitive
and responsive tool for rapid prototyping, creative explo-
ration, and concept visualization. For example, a designer
could instantly visualize different seasonal aesthetics for a
landscape (e.g., ”fall” to ”spring”), or a casual user could
easily modify personal photos in real-time. This reduces the
barrier to entry for complex image manipulation, fostering
greater creative expression.

Ethical Considerations and Potential for Misuse. Like
all high-fidelity generative models, ChordEdit carries the
risk of misuse. As acknowledged in the main paper, the
ability to create realistic and consistent edits in real-time
could be exploited to generate deceptive content, spread
misinformation, or create malicious media. The high qual-
ity and structural preservation of our method might make
such forgeries more convincing.

Furthermore, ChordEdit is a training-free method that
operates on pre-trained text-to-image models. It does not,

Figure 21. User Study Results. Aggregated human preference
rates from a four-way blind comparison, matching the data cited
in the main paper. ChordEdit was the clear winner in both Seman-
tic Alignment (42.5%) and Preservation Quality (48.3%), demon-
strating its superior overall performance.

by itself, correct any inherent societal biases (e.g., related to
race, gender, or culture) that may be present in these founda-
tional models. As such, edits performed by ChordEdit may
reflect or even amplify these underlying biases, depending
on the prompts and the backbone model used.

Mitigation and Author Statement. We strongly con-
demn the use of our technology for any deceptive or harm-
ful purpose. Our work is intended for creative and assistive
applications, aimed at augmenting human creativity, not re-
placing it or enabling deception. We believe the best miti-
gation strategy lies in the concurrent development of robust
detection tools for synthetic media, as well as in fostering
public awareness and critical media literacy. We encourage
the research community to continue to prioritize the devel-
opment of ethical guidelines and safeguards alongside the
advancement of generative capabilities.

J. User Study

To complement our quantitative analyses, we conducted
a formal user study to assess human perceptual prefer-
ence. An example of the evaluation form shown to par-
ticipants is provided in Figure 22. Automated metrics of-
ten fail to capture the holistic ”quality” or ”naturalness”
of an edit, so this study was designed to validate our core
claim: ChordEdit produces edits that are semantically accu-
rate, and also more structurally consistent and artifact-free
than competing methods.

For the study setup, we recruited 150 participants with
diverse backgrounds. We presented them with a four-
way blind comparison, showing the original image, a text
prompt, and four edited results from ChordEdit, InfEdit,
FlowEdit, and SwiftEdit. The order of all results was ran-
domized to prevent bias.

We asked participants to vote for the single best image

28

ChordEditInfEditFlowEditSwiftEdit42.5%19.6%25.3%12.6%Semantic Alignment (Preference)0%10%20%30%40%50%60%ChordEditInfEditFlowEditSwiftEdit48.3%35.4%7.1%9.2%Preservation Quality (Preference)MethodPreference (%)Algorithm 2 ChordEdit (Multi-noise n > 1 version)

K. ChordEdit algorithm with multi-noise

For maximum efficiency, our core ChordEdit algorithm pre-
sented in the main paper uses a single noise sample (n = 1).
However, our framework can be directly extended to sup-
port multiple Monte Carlo (MC) noise samples (n > 1) to
theoretically further reduce the estimation variance.

Algorithm 2 provides the pseudocode for this multi-
noise version. The key difference is that we first compute
the Chord Control Field ˆui independently for n different
noise samples, then average these fields, and finally use this
averaged field ˆuavg to perform the single-step transport and
subsequent proximal refinement.

1: Inputs: source image xsrc; prompts csrc, ctar; step time
t; window δ; step scale λ; Proximal Refinement time tc;
number of noise samples n.

2: Output: edited image xtar.
3: Init: xin ← xsrc
4: ˆusum ← 0
5: for i = 1 to n do
6:
7:

Rt−δ ← R(xin, t − δ)
Rt ← R(xin, t)
ˆui ← t Rt−δ+δ Rt
ˆusum ← ˆusum + ˆui

8:
9:
10: end for
11: ˆuavg ← ˆusum/n
12: xpred ← xin + λ ˆuavg
13: xtar ← prox (cid:0)xpred, tc, ctar
14: Return xtar

t+δ

(cid:1)

based on two independent criteria. The first was Seman-
tic Alignment, judging which image best matched the text
prompt’s meaning. The second was Preservation Quality,
judging which image looked most natural and best pre-
served the background and non-edited regions, with the
fewest artifacts.

The study yielded 4,500 total votes (150 participants ×
30 prompts) for each criterion. The results, shown in Fig-
ure 21, confirm the data cited in the main paper and show a
clear preference for ChordEdit.

For Semantic Alignment, ChordEdit was the clear win-
ner, preferred in 42.5% of comparisons. This significantly
outperformed FlowEdit (25.3%), while InfEdit (19.6%) and
SwiftEdit (12.6%) lagged considerably.Proposition 4

For Preservation Quality, ChordEdit also achieved the
top position, securing 48.3% of the vote. This result is par-
ticularly compelling, as it shows our method was perceived
as more stable and artifact-free than even InfEdit (35.4%),
a baseline renowned for its high preservation. FlowEdit
(7.1%) and SwiftEdit (9.2%) were frequently penalized by
users for artifacts and distortion.

In conclusion,

the user study strongly validates our
claims. ChordEdit was the only method to rank first in both
categories. Other methods force a compromise—excelling
at either semantics (FlowEdit) or preservation (InfEdit) but
failing at the other. ChordEdit was the most preferred
for both, confirming it provides the best overall perceptual
quality and proving our low-energy, stable transport field
translates directly to the most desirable result for human ob-
servers.

29

L. Symbols Table

, A(v)
t

, A(score)
t

Symbol

t ∈ [0, 1]

xt
c
csrc, ctar
xsrc, xtar
pt(x | c)
p1, p0
z
xτ
v(xt, t, c)
∆v(xt, t)
Q(z, t, c)
∆Q(z, t)
ˆϵθ, vθ
Kt(· | xτ )
Bt

A(ϵ)
, A(x0)
t
t
α(t), σ(t)
β(t)
ut(x)
R(xτ , t)

εt, η(t)
unai
ˆut(xτ )
δ
Φt(u; xτ )

u⋆
t (xτ )
Kδ(s)
λ
xpred
prox(·)
tc
n
ρt(x)
E[u; ρ]
¯E
u⋆
h
τn+1
f (x, t)
Mf
C(u; U)

Table 5. Symbols Table

Description

Time variable for the probability flow. t = 1 corresponds to the source data distribution,
and t = 0 to the target noise distribution.
The image state at time t.
The text condition (prompt).
The source and target text prompts, respectively.
The source image (x1) and the desired target image (x0), respectively.
The probability distribution of xt at time t conditioned on c.
The source data distribution (t = 1) and the target noise distribution (t = 0).
A synthetic noisy proxy state used to query the model.
The editing anchor, fixed to the clean source image x1 (i.e., xτ := xsrc).
The drift of the conditional probability flow induced by the pre-trained T2I model.
The instantaneous residual field, defined as v(·, ctar) − v(·, csrc).
The model’s observable output (e.g., noise prediction, velocity) at noisy state z.
The conditional residual of the observable, Q(·, ctar) − Q(·, csrc).
The predicted noise and predicted velocity, respectively, from a model.
The forward noising kernel that maps the anchor xτ to a noisy state z at time t.
A time-only linear map that projects the model’s output Q into a unified comparison
domain (velocity units).
Specific coefficients defining Bt for noise, x0, v-, and score-to-drift parameterizations.
Coefficients of the noise schedule for the forward path xt = α(t)x0 + σ(t)ϵ.
Continuous-time noise schedule parameter (related to α(t)).
The ideal, low-energy editing vector field that drives the transport from ρ1 to ρ0.
The observable proxy field; the expected value of the mapped observable residual
(E[Bt∆Q]).
Zero-mean noise terms in the measurement model R = ut + εt.
The naive control field, which simply uses the proxy field: unai = R.
The Chord Control Field: a locally smoothed, low-energy estimator for ut.
The temporal window size for smoothing, [t − δ, t].
The strictly convex quadratic surrogate objective minimized to find the Chord Control
Field.
The exact, integral-form minimizer of Φt.
The causal smoothing kernel that defines ˆu as a convolution: ˆu ≈ Kδ ∗ R.
The step scale, controlling the magnitude of the applied edit transport.
The predicted image after the single transport step.
The optional proximal refinement step.
The time parameter used for the proximal refinement step.
The number of Monte Carlo noise samples used in the estimation.
The transport density, evolving from ρ1 = p1(· | csrc) to ρ0 = p0(· | ctar).
The Benamou–Brenier kinetic energy functional, (cid:82) (cid:82) 1
The discrete, unweighted Benamou–Brenier kinetic energy.
The true, energy-minimizing optimal control field.
The step size for numerical integration (in one-step editing, h = 1).
The one-step local truncation error of the numerical integrator.
The editing vector field of the ODE, f (x, t) = u(x, t).
Bound on the derivatives of f , related to local error.
A computable proxy for the consistency constant.

2 ∥ut(x)∥2ρt(x)dxdt.

Continued on next page

30

Symbol

Ccho, Cnai
Lu, Mu
eu
n
Pδ
S
s

Table 5 – continued from previous page

Description

The consistency constants of the underlying ODE for the Chord and Naive fields.
Bounds on the spatial and temporal derivatives of u, used for global error analysis.
The global error of the numerical solution at step n.
The L2
The total number of discrete integration steps (step count).
The step index, s ∈ {1, . . . , S}.

ρ-orthogonal projection onto the subspace of ”chord” functions.

Figure 22. User Study Form Example.

31

User Study Evaluation FormPurpose:This study aims to assess the effectiveness and perceptual quality of various image editing methods. Your feedback will help improve the quality of diffusion-model-based editing techniques.Instructions:1)You will see an original image followed by several edited versions generated by different methods.2)Please rate each processed image based on the criteria provided below.3)Use the scale from 1 (Poor) to 5 (Excellent) for your rating.Evaluation Criteria:1)Target Semantics Alignment: Assessing how accurately and convincingly the edited image reflects the intended semantic change (e.g., "turn a dog into a cat," "add sunglasses").2)Background Preservation: Evaluating how well the non-edited regions of the image remain consistent with the original (e.g., no unwanted distortions, color shifts, or texture changes in the background).3)Overall Coherence: Assessing the visual plausibility and naturalness of the entire edited image, considering both the edit and the background.Image Evaluation Example: (Below is a demonstration of one group of images to serve as an example for the evaluation process.)Real image Method AMethod BMethod CMethod DCriteriaMethod AMethod BMethod CMethod DSemantics AlignmentBackground PreservationOverall CoherenceGroups 2 to 30 have been omitted in this section for brevity. a dog … -> a dog with a red dog collar…Figure 23. Comparison of Methods.

32

a housein the woods -> a monsterin the woodsa mother duck and her babies …-> a sketch painting ofa mother duck and her babies …seaand house -> forestand housea cat...sitting on the ground -> a dog...sitting on the groundgoldbuddha statue in the temple -> stonebuddha statue in the templea catis shown in a low polygonal style -> a foxis shown in a low polygonal stylea golden pagoda in the snow-> a golden pagoda in the rainrockssitting on top of each other -> cakessitting on top of each othera vase with sunflowers and pearson a table -> a vase with sunflowers and bananason a tableReal image TurboEditChordEdit（ours）FlowEditSwiftEditInstantEditInfEditDDIM + MasaCtrlDirect Inversion + MasaCtrlDDIM+PnPDirect Inversion+PnPFigure 24. Comparison of Methods.

33

Real image TurboEditChordEdit（ours）FlowEditSwiftEditInstantEditInfEditDDIM + MasaCtrlDirect Inversion + MasaCtrlDDIM+PnPDirect Inversion+PnPa small whitelamb standing in the grass -> a small bluelamb standing in the grassa cat sitting in the grass-> a cat sitting in the rocksa dog lying on the grass -> a dog lying on the grass with flowersa long haired catlooking up at something -> a short haired catlooking up at somethingmoose in the forest -> moose in rainin the foresta whitekitten sitting on a leopard print blanket -> a yellowkitten sitting on a leopard print blanketa fox is sitting in the snow-> a fox is sitting in the beda little girl with greeneyes and flowers ...-> a little girl with blueeyes and flowers ...woman with brownhair -> woman with bluehair