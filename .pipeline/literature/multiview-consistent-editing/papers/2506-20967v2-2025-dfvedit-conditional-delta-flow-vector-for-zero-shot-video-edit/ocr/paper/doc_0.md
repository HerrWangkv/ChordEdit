5
2
0
2

n
u
J

7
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
7
6
9
0
2
.
6
0
5
2
:
v
i
X
r
a

DFVEdit: Conditional Delta Flow Vector
for Zero-shot Video Editing

Lingling Cai1 Kang Zhao2 Hangjie Yuan3,1 Xiang Wang2,4
Yingya Zhang2 Kejie Huang1

1Zhejiang University

2Tongyi Lab

3DAMO Academy 4Huazhong University of Science and Technology
cailingling22@zju.edu.cn, zhaokang.zk@alibaba-inc.com, hj.yuan@zju.edu.cn,
xiaolao.wx@alibaba-inc.com, yingya.zyy@alibaba-inc.com, huangkejie@zju.edu.cn

https://dfvedit.github.io

Abstract

The advent of Video Diffusion Transformers (Video DiTs) marks a milestone
in video generation. However, directly applying existing video editing methods
to Video DiTs often incurs substantial computational overhead, due to resource-
intensive attention modification or finetuning. To alleviate this problem, we present
DFVEdit, an efficient zero-shot video editing method tailored for Video DiTs.
DFVEdit eliminates the need for both attention modification and fine-tuning by
directly operating on clean latents via flow transformation. To be more specific, we
observe that editing and sampling can be unified under the continuous flow perspec-
tive. Building upon this foundation, we propose the Conditional Delta Flow Vector
(CDFV) – a theoretically unbiased estimation of DFV – and integrate Implicit Cross
Attention (ICA) guidance as well as Embedding Reinforcement (ER) to further
enhance editing quality. DFVEdit excels in practical efficiency, offering at least
20x inference speed-up and 85% memory reduction on Video DiTs compared to
attention-engineering-based editing methods. Extensive quantitative and qualitative
experiments demonstrate that DFVEdit can be seamlessly applied to popular Video
DiTs (e.g., CogVideoX and Wan2.1), attaining state-of-the-art performance on
structural fidelity, spatial-temporal consistency, and editing quality.

1

Introduction

In the wave of digitization, video creation has become
a dominant form of entertainment. In response, re-
search on controllable video generation holds consid-
erable practical importance. While Video Diffusion
Transformer (DiT) models [1–4] have revolutionized
video synthesis quality, and DiT-based image editing
methods [5–10] have achieved remarkable success,
video editing remains challenging in preserving spa-
tiotemporal fidelity. Critically, existing video editing
methods do not fully exploit the capabilities of Video
DiTs, limiting the potential for high-quality control-
lable video generation.

Existing video editing techniques mainly follow two
paradigms: training-based methods [11–14] and zero-

Figure 1: Key insight and motivation.

6.610.124.5612.2794.11871.2CogvideoX-5BWan2.1-14BHunyuanVideoZeroscopeHunyuanDiTStableDiffusion120.9 12250.0 2501.0 100.8 100.8 100.8 1.2 121.6 24.8 1.010.0100.01000.010000.0100000.0(c) DFV Visualization. Normalized DFV shows coarse-to-fine refinement, which aligns with the sampling process.(a)Attention Memory (GB) Explosion in Video DiTs(b) Editing Latency (s) Explosion in Methods with Attention OperationsNormalized DFV DFV Distributiont=0.9Tt=0.5Tt=0.2TOn Cogvideox-5BDFVEdit (ours)FateZeroKVEditEditing LatencyInference LatencyLatency Ratiodenoising0T 
 
 
 
 
 
shot methods [15–20]. Given that the former requires resource-intensive finetuning, our work focuses
on training-free video editing. For training-free video editing, a high-quality pre-trained base model
is crucial. Early video editing methods primarily utilized image diffusion models [21, 22], which
suffered from temporal inconsistencies due to the lack of capable video diffusion models. These
early methods [23, 15, 17, 24] not only had to ensure structural integrity and editing accuracy
but also required significant effort to enhance temporal coherence. In contrast, methods [16, 25]
based on video diffusion models naturally excel in temporal consistency, leading us to leverage
the latest Video DiTs [4, 1, 2] for video editing. Regardless of the type of base models, achieving
high fidelity and temporal consistency hinges on attention engineering in most existing methods,
including various attention caching and modification techniques. The key to effective attention
engineering is that attentions (including keys, queries, and values) contain the spatial-temporal
information of the source video, allowing for smooth editing of target regions while preserving the
original content’s integrity. However, attention mechanisms now consume hundreds of gigabytes of
memory (Fig. 1(a)) in Video DiTs [1, 4, 2], a significant increase from previous usage in Unet-based
diffusion models [26, 21, 22] and image DiT models [27, 28] at the gigabyte scale. This suggests that
traditional attention engineering techniques are incompatible with Video DiTs, creating an urgent
need for methods that preserve editing quality while improving computational efficiency.

Motivated by this inefficiency, we shift the focus from attention to input latents and introduce a
continuous flow transformation framework for direct video latent refinement. We observe that the
standard sampling process in video diffusion models—whether based on Score Matching [29] or
Flow Matching [30]—can be unified under a continuous flow perspective. Based on this insight, we
demonstrate that editing from the source to the target video naturally forms a time-dependent flow
vector field (Fig. 1(c)), which we term the Delta Flow Vector (DFV).

Building upon this foundation, we introduce the Conditional Delta Flow Vector (CDFV) to esti-
mate the flow from source to target latent, incorporating Implicit Cross Attention Guidance (ICA)
and Embedding Reinforcement (ER) to further improve editing accuracy. The CDFV in Video
DiTs inherently enforces spatial-temporal dependencies while its divergence directly determines
update weights. This physically grounded formulation provides two fundamental advantages over
approximation-based latent-refinement approaches like DDS [31] and SDS [32]: (1) theoretical
unification by modeling both sampling and editing from the continuous flow perspective and (2)
computational efficiency through divergence-determined and hyperparameter-free weights that elimi-
nate heuristic scheduling and overcome low convergence issues inherent to shallow approximations.
Moreover, for the seamless application to video editing, we enhanced spatiotemporal coherence
by intrinsically avoiding randomness bias while incorporating ICA guidance and ER mechanisms
(Fig. 5). Experiments show DFVEdit achieves at least 20× speed-up and 85% memory reduction over
attention-engineering-based methods on Video DiTs (e.g., CogVideoX, Wan2.1), while maintaining
SOTA performance in fidelity, temporal consistency, and editing quality. Consequently, our approach
offers an efficient and versatile solution for zero-shot video editing on Video DiTs.

2 Related work

Video Diffusion Transformer. Video Diffusion Transformers have evolved from early 3D-UNet-
based designs [33, 26, 34, 35] to modern 3D-Transformer-based designs [3]. Advanced models
such as Open-Sora [36, 37], CogVideoX [1], HunyuanVideo [2] and Wan [4] have all or part of
the following key innovations: replacement of 3D-UNets with scalable 3D-Transformer blocks;
integration of cross-attention and self-attention into a unified 3D-full-attention [1, 2]; and adoption
of 3D-VAE [1] for spatiotemporal latent compression. Some Video DiTs [27, 4] are combined with
Flow Matching [30] while others [1] adopt SDE [29] samplers like DPM-solver [38].

Image editing on Diffusion Transformer. With the rise of Diffusion Transformer [3], DiT-based
image editing methods [28, 27] have emerged. However, directly applying image editing methods to
videos often fails to address temporal consistency and motion fidelity. Additionally, adapting them
to Video DiTs introduces extra challenges. Firstly, generalization limitations occur when applying
methods [8, 6, 9, 10, 39, 40] that rely on rectified flow [41] or distilled few-step models [42] to
Video DiTs that are not combined with rectified flow or distillation techniques. Secondly, efficiency
limitations are present for image editing methods [43] that require finetuning. Furthermore, even
generalized and efficient methods like DiT4Edit [5] and KVEdit [7], which use attention or key-value

2

caching and modification, still face prohibitive computational costs due to the more massive attention
overhead in Video DiTs compared to image DiTs.

Figure 2: DFVEdit overview. Follow these steps for DFVEdit: (1) Encode X0 into the latent space
Z0, and initialize the target latent variable as ˆZT = Z0. (2) Transform [ ˆZT ; Z0] via the flow map
ΦT (·). (3) Feed the result with prompt embeddings [C1, C0] into the Video Diffusion Transformer,
compute the delta difference to obtain the CDFV at timestep T , then refine it using ER and ICA. (4)
Update ˆZT → ˆZT −1 using the enhanced CDFV, and iterate (1)-(4) until reaching ˆZ0. (5) Decode ˆZ0
to generate the target video X1.

Video editing. Video editing via diffusion models is dominated by two paradigms: training-based and
training-free methods. Training-based approaches [44–49, 12, 14] enhance pre-trained image diffu-
sion models [21] with spatiotemporal modules, optimizing for complex edits but at high computational
costs, limiting real-time applications. Conversely, training-free methods emphasize computational
efficiency and real-time capability. Training-free video editing commonly involves two stages: latent
space initialization and editing condition injection. Latent space initialization typically follows three
paradigms: (1) forward diffusion with some steps for preserving low-frequency features [50, 51], (2)
DDIM [22] inversion for enabling deterministic reconstruction [15, 17], or (3) direct source latent
usage [31, 32]. For editing condition injection, most existing zero-shot methods heavily rely on
attention engineering to maintain spatial-temporal fidelity. For instance, FateZero [15] enhances
temporal consistency by caching attention maps from DDIM [22] inversion and integrating them into
the denoising process; TokenFlow [17] improves spatiotemporal coherence by leveraging cached
attention outputs from DDIM inversion for inter-frame correspondences and incorporating extended
attention blocks during denoising; VideoDirector [20] achieves fine-grained editing via SAM [52]
masks by fusing self-attention with reconstruction attention and mask guidance; and VideoGrain [19]
realizes complex semantic structure modifications through SAM masks while operating on complex
attention map modifications. These attention-engineered methods face scalability challenges in
Transformer blocks [53], particularly for Video DiTs [2, 4] where attention memory demands grow
dramatically (Fig. 1). Moreover, approaches [54–56, 24] free of attention engineering suffer from
structural degradation: FRAG [54] mitigates blurring and flickering through frequency processing
but compromises fidelity due to basic DDIM inversion [57] for source content retention; DMT [24]
employs SSM [24] loss for motion transfer yet underperforms in detail preservation; and first-frame
propagation methods (e.g., StableV2V [55], AnyV2V [56]) introduce accumulating artifacts without
full-frame coordination. In conclusion, designing efficient and high-quality editing methods tailored
for Video DiTs remains a critical challenge.

3

❄Implicit Cross-Attention GuidanceFull Attention𝐿!𝐿"Implicit CASAM Mask (optional)To doCDFV ⊙To doTo do❄Video Diffusion TransformerTransformer BlockTransformer BlockTransformer Block𝒟(∗)[%𝐙𝐭;𝐙𝟎][C#;C$]⊝Flow Update × Tℰ(∗)𝐗𝟎𝐗𝟏Denoising × T❄Embedding ReinforcementQuery⊗APolarBearwalkingAbrowbearwalkingKey⊙	1+𝛾Embedding Warping⋯⋯⋯⋯⋯⋯APolarbearwalkingwalkingAbrownbearTo doTo dobeforeafterTo doTo doTo doΦ&(.)Implicit Cross-attention GuidanceEmbedding ReinforcementΦ!( Flow Map at timestep t𝐿"  Text Embedding Length⊝ Delta Calculation❄ Frozen Parametersℰ∗ Encoder𝒟∗ Decoder𝐿#  Token Length⊙ Pixel-wise Multiplication3 Method
Fig. 2 provides an overview of DFVEdit. Given a source video X0 ∈ RF ×3×H×W comprising F
RGB frames at resolution H × W , together with source and target text prompts (P0, P1), our method
supports both global stylization and local modifications (shape and attribute editing). The edited
video X1 preserves spatiotemporal integrity in unedited regions while ensuring motion fidelity and
precise alignment with P1. Our approach leverages two key insights: manipulating latent space is
more computationally efficient than manipulating attention (Fig. 1), and editing can be modeled as
the continuous flow transformation between the source and target videos (Sec 3.1). We introduce the
Conditional Delta Flow Vector (CDFV) (Sec 3.2) for this transformation. To enhance video editing
performance, we utilize Implicit Cross-Attention Guidance and Embedding Enforcement (Sec 3.3) to
improve spatiotemporal fidelity.

3.1 Unified continuous flow perspective on sampling and editing

Diffusion models include inverse and forward processes. The inverse process is typically parame-
terized as a Markov chain with learned Gaussian transitions, mapping noisy inputs to clean outputs.
Conversely, the forward process gradually adds Gaussian noise to the clean input according to a
variance schedule. As mentioned in [58, 59, 29], given a data input x, both inverse and forward
processes can be regarded as overdamped Langevin Dynamics [60] (named Stochastic Differential
Equation (SDE) in Score Matching [29]):

dxt = f (xt, t)dt + g(xt, t)dW
(1)
where f (xt, t) is the drift coefficient corresponds to deterministic direction and g(xt, t) is the diffusion
coefficient corresponds to disturbing intensity and dW is a Wiener process and the probability density
P (xt, t) can be described by introducing the Fokker-Planck equation [61] combined with the Ito’s
lemma [62] and the concept of probability flow:

∂P (xt, t)
∂t

(cid:20)(cid:18)

= −∇

f (xt, t) −

g2(xt, t)
2

(cid:19)

∇logP (xt, t)

(cid:21)
P (xt, t)

(2)

Eq. 2 generalizes traditional sampling methods like DDPM [63] and DDIM [22]. This formulation re-
veals that methods based on SDE [29] obey the continuity equation principle of Flow Matching [30]
and can be unified under a continuous flow perspective. The continuous flow is characterized by
a vector field vt(xt) = f (xt, t) − g2(xt,t)
2 ∇logP (xt, t), enabling state transitions from xt to xt+∆t
either through flow map Φt in Eq. 3 or through its Euler discretized approximation in Eq. 4:






Φt(x) = vt(Φt(x))

d
dt
Φ0(x) = x

(3)

xt+∆t = xt + ∆t ∗ vt(Φt(x))
(4)
As discussed in Section 2, zero-shot video editing includes two stages: latent space initialization and
editing condition injection. The first stage involves a standard sampling process. In the second stage,
we derive an isomorphism with sampling process by formulating video editing as:
X edit
t

, ϵθ1(X edit

t−1 = gθ2,t

X edit

(5)

(cid:16)

(cid:17)

, t)
t
(cid:125)
(cid:123)(cid:122)
(cid:124)
Canonical Denoiser

+λ C(X edit
t
(cid:123)(cid:122)
(cid:124)
Control Term

, t, ∗)
(cid:125)

t }T

where {X edit
t=0 defines the state trajectory of the edited video in the sampling process; gθ2,t is
differentiable transition function parameterized by learnable θ2; ϵθ1 is pretrained diffusion model
with frozen θ1; C(x, t, ∗) is the control term with intensity λ ≥ 0 and optional extra input ∗ . Under
the Euler discretization scheme with step size ∆t → 0 and θ2 = I, the discrete process in Eq. 17
converges to the controlled SDE:
β(t)
2

∇ log pt(X edit

σ(t)C(X edit

β(t)
2

β(t)
2

dW (6)

dX edit

t =

t +

X edit

) + λ

, t, ∗)

−

(cid:20)

(cid:21)

t

t

dt + (cid:112)β(t)
(cid:124) (cid:123)(cid:122) (cid:125)
g(t)

(cid:124)

(cid:123)(cid:122)
fθ1 (X edit

t

,t)

(cid:125)

t

) is the score function, and σ(t) = (cid:112)(1 − α(t))/α(t) is the signal-to-noise
where ∇ log pt(X edit
ratio coefficient with α(t) = e− (cid:82) t
0 β(s)ds. The structural isomorphism between Eq. 31 and the
stochastic differential equation in Eq. 1 indicates that video editing processes can be represented
within a continuous flow sampling framework, as shown in Eq. 3 (see Appendix for more details).

4

3.2 Conditional Delta Flow Vector

Building upon the isomorphic correspondence between editing and sampling, we introduce the
Conditional Delta Flow Vector (CDFV) to establish a direct continuous flow bridge from the source
video to the target video.

Delta Flow Vector. Given the initial distribution p(ZT ) = N (ZT ; 0, I) for the reverse process and a
clean video latent Z, Eq. 3 implies the existence of a time-dependent flow map Φ that:

T
(cid:88)

Z = ZT −

∆tvt(Φt(Z))

(7)

t=0
Assuming the source and target latents ( ˆZ0, Z0) and their corresponding prompts (P1, P0) are given,
we replace Z in Eq. 7 with Z0 and ˆZ0 respectively and define the Delta Flow Vector (DFV) as
∆vt( ˆZ0, Z0) = vt(Φt( ˆZ0)) − vt(Φt(Z0)), and the target latent ˆZ0 can be expressed in terms of the
source latent Z0 as:

ˆZ0 = Z0 −

∆t ∆vt( ˆZ0, Z0).

(8)

T
(cid:88)

t=0

Eq. 8 establishes a continuous flow directly from the source latent Z0 to the target latent ˆZ0, with
the vector field defined as vt = ∆vt( ˆZ0, Z0). While prior works [64, 65, 31] heuristically observed
that latent differences indicate editing regions, we rigorously prove this as a special case of DFV
when the transformation state and vector field satisfy the continuity equation (Eq. 3).
Conditional Delta Flow Vector. The direct computation of ∆vt( ˆZ0, Z0) is intractable since ˆZ0
is the editing target. To resolve this problem, we leverage the terminal condition of diffusion
processes to derive an unbiased estimation of DFV. From Eq. 2 we obtain vt(xt) = f (xt, t) −
g2(xt,t)
2 ∇logP (xt, t). As t approaches T , and given that P (xt, t) is the probability density of xt, if
we set winner process of Z0 and ˆZ0 is equal, then g(Z0, t) = g( ˆZ0, t). Consequently, as t → T , both
P (Z0, t) and P ( ˆZ0, t) follow a normal distribution N (ZT ; 0, I) with zero mean and unit variance.
Moreover, ˆZt is equivalent to Zt as t → T , and we have:

∆vt( ˆZ0, Z0) =
t→T

fθ1,c1 (Zt, t) − fθ1,c0(Zt, t)

(9)

The latent ˆZT −∆t can be updated using Eq. 10, which corresponds to applying the continuous flow
map from ˆZ0 as defined in Eq. 11:

ˆZT −∆t = ZT −∆t − ∆t [fθ,c1(ZT , t) − fθ,c0(ZT , t)] ,
ˆZT −∆t = ΦT −∆t( ˆZ0).
(11)
We sequentially obtain all vt(Φ( ˆZ0)) and define the Conditional Delta Flow Vector (CDFV) in Eq. 12.
∆vt(Z0, c0, c1) = vt,c1( ˆZt) − vt,c0(Φt(Z0))
ˆZT = ΦT (Z0)

(12)

(10)

(cid:40)

Theoretically, the CDFV provides an unbiased estimate of DFV. By using the CDFV as a control term,
defined in Eq. 13, and integrating it into Eq. 31, we maintain a computational complexity similar to
that of the basic sampling process. See the Appendix for more details.

C( ˆZt, t, ∗) =

∇ log P ( ˆZt, t) − ∇ log P (Φt(Z0), t)
σ(t)

(13)

3.3 Spatiotemporal enhancement for CDFV

Implicit Cross-Attention Guidance. Although CDFV extracted from Video DiTs theoretically
captures semantic differences between P0 and P1 with temporal coherence (Sec 3.2), empirical
studies reveal persistent background leakage (Fig. 2). We attribute this phenomenon to the score
function ∇X log pt(X; θ), which is learned by the model and may not perfectly align with theoretical

5

expectations. This discrepancy can introduce local distributional drift in unedited regions, and such
shifts have the potential to cause noticeable alterations in the background of edited videos (see
Fig. 5 for examples). Segmentation masks play a crucial role in effective structure guidance, and
cross-attention, as highlighted in [16, 15, 66], exhibit significant potential for shape editing tasks.
This is attributed to their time-aware adaptability and target-following characteristics, which enhance
the capability to maintain structural integrity and motion consistency over time. Although most
recent Video DiTs have moved from discrete cross-attention to Full Attention [1] for more accurate
spatial-temporal learning, we introduce Implicit Cross-Attention derived from Full Attention. ICA
still retains the essence of traditional cross-attention and guides shape editing effectively. Given
text embeddings E ∈ RN ×d and latent video tokens B ∈ RM ×d, Full Attention mechanism first
concatenates them to form a larger matrix C = [E; B] ∈ R(N +M )×d, each row of C can be considered
as both Query (Q), Key (K), and Value (V ). The full attention map is computed as follows:

A = Softmax

(cid:33)

(cid:32)

CC⊤
√
d

(cid:20)AEE AEB
ABE ABB

(cid:21)

=

∈ R(N +M )×(N +M )

(14)

We identify that the off-diagonal block AEB or ABE inherently encodes cross-modal interactions.
Our Implicit Cross-Attention extracts this block of different timesteps and binarizes it into Mt. We
mask ∆vt(Z0, c0, c1) with Mt to restrain the changes in the unedited region as Eq. 15. Mt can also
be optionally combined with the popular SAM [52] masks using Boolean operations.

∆vt,Mt(Z0, c0, c1) = Mt ⊙

(cid:104)

(cid:105)
vt,c1( ˆZt) − vt,c0 (Φt(Z0))

(15)

Target Embedding Reinforcement. We observe that in 3D Full-Attention, the effect of text
embeddings diminishes as frame length increases. This phenomenon is particularly evident in global
editing tasks such as stylization. We attribute this issue to the competition between fixed-length text
tokens E ∈ RN ×d and an increasing number of spatiotemporal tokens Z ∈ RF ×H×W ×d. As the
video duration grows, vectors associated with stylization embeddings become increasingly sparse
across frames. This sparsity may further reduce the guidance fidelity of the text embeddings. To
address these challenges, we propose Embedding Reinforcement (ER) for prompt alignment:

˜E(k) = E + γ(k) ⊙ E

(16)

where k is used to locate the target embedding for editing, and its value is amplified by γ + 1.
Specifically, we set γ = 0.2 for shape editing and γ = 5 for stylization. By reinforcing the
embeddings, the cross-attention map is reweighted to focus on regions more relevant to the editing
target, enhancing editing precision.

4 Experimental results

Experimental setup. We adopt the pretrained CovideoX-5B [1] as the base model and also extend our
method to Wan2.1-14B [4] to demonstrate the robustness and flexibility of DEVEdit. All experiments
are conducted on one A100-80G GPU. We evaluate our methods on public DAVIS2017 [68] videos
and Internet open-source videos from Pexels [69]. In comparison experiments, we test 40-frame
videos with a resolution of 512 × 512. Our focus is on training-free appearance editing, including
local editing (shape and attribute editing), and global editing (stylization).

Baselines. For baselines, we compare against image diffusion-based training-free editing methods,
including FateZero [15], TokenFlow [17], VideoDirector [20], and VideoGain [19], which rely on
attention engineering; ControlVideo [18], FLATTEN [67], and DMT [24], which are free of attention
engineering; FreeMask [16], which is based on a U-net-based video diffusion model with attention
engineering; and SDEdit [50] (directly applied to CogVideoX-5B [1] base model for video editing).

4.1 Evaluation

Qualitative evaluation. Fig. 3 provides qualitative comparison results, showcasing our method’s
superiority in structure fidelity, motion integrity, and temporal consistency over other prominent
baselines. For single object editing (first column), FateZero [15], TokenFlow [17], and VideoDi-
rector [20] exhibit noticeable flickering, while ControlVideo [18], FLATTEN [67], and DMT [24]

6

Figure 3: Comparison. Most methods based on attention-engineering and image diffusion models
(FateZero [15], TokenFlow [17], VideoDirector [20]) suffer from flickering and fail in multi-object
editing. While VideoGrain [19] enhances multi-object editing, it is inferior in structure consistency
and motion detail fidelity (the second column). Attention-engineering-free approaches (FLAT-
TEN [67], DMT [24], ControlVideo [18]) exhibit structural infidelity. FreeMask [16] improves
temporal consistency but remains constrained by its 3D-Unet base model. Applying the image editing
method SDEdit [50] directly to VideoDiTS compromises spatial-temporal fidelity. In comparison,
our method achieves SOTA performance in fidelity, alignment, and temporal consistency. Refer to
the supplementary material for more results.

7

Fatezeroman -> shiny robot OursOriginalSDEditFreeMaskTokenFlowControlVideoVideoGrainVideoDirectorFLATTENDMT+ Watercolor Stylethe right dog -> the right red foxTable 1: Quantitative evaluation and user study results.

Method

Consistency

Fidelity

Alignment

User Study

Computation Efficiency

SDEdit [50]
FateZero [15]
FreeMask [16]
Tokenflow [17]
VideoDirector [20]
VideoGrain [19]
FLATTEN [67]
ControlVideo [18]
DMT [24]
DFVEdit
w/o ICA
w/o EmbedRF

CLIP-F↑ Ewarp↓ M.PSNR↑ LPIPS↓ CLIP-T↑ Edit↑ Quality↑ Consistency↑ VRAM ↓ RAM↓ Latency↓
0.9811
0.9289
0.9699
0.9583
0.9555
0.9695
0.9510
0.9533
0.9668
0.9924
0.9922
0.9913

0.4090
0.2634
0.2314
0.2247
0.3205
0.2948
0.3559
0.4015
0.5096
0.1886
0.1920
0.1889

0.87
3.40
5.65
13.03
27.97
13.44
4.61
9.45
24.40
1.20
1.19
1.20

66.57
58.87
75.88
70.12
74.13
76.41
63.45
56.08
62.66
87.65
86.45
86.04

85.66
56.89
77.13
57.41
71.45
70.61
68.32
59.41
69.88
86.98
86.56
86.13

80.45
50.63
74.67
53.45
73.25
79.87
69.45
55.33
68.36
84.56
84.33
83.15

20.52
23.39
29.92
29.97
28.97
30.70
15.91
10.08
15.95
31.18
29.33
31.15

27.46
26.08
27.06
29.78
27.50
27.79
27.57
27.06
25.34
30.84
31.02
29.25

1.13
21.44
25.58
3.69
2.26
2.61
7.31
1.62
3.32
0.86
0.78
0.85

1.01
2.32
1.64
1.43
6.00
2.35
1.54
8.74
5.64
0.95
0.94
0.95

1.67
3.09
2.00
1.48
2.44
2.68
4.89
3.10
3.50
1.12
1.25
1.13

Figure 4: Extensive qualitative results. The extensive experiments take Wan2.1-14B [4] as the base
model, demonstrating the generalization of DFVEdit for Video DiTs. See the supplementary material
for more results.

fail to preserve the details of unedited regions. For multi-object editing (second column), most
methods struggle with editing accuracy; although VideoGrain [19] achieves success in multi-object
editing using fine-grained SAM [52] masks, it falls short in maintaining motion detail fidelity (e.g.,
a mismatch between the fox and dog expressions). For stylization (third column), Freemask [16],
which is based on a UNet-based video diffusion model, performs notably well, while other methods
still show inconsistencies in color tone and structural details (refer to the supplementary material for
video displays). Additionally, we extended FateZero [15] and KVEdit [7] directly to Cogvideo-5B [1]
to compare editing quality and efficiency. Due to space limitations, please refer to the appendix for
more detailed comparison results. Fig. 4 provides the extensive experiment results on Wan2.1-14B [4],
which also demonstrates high editing quality with respect to structure fidelity, motion integrity, and
prompt alignment. Wan [4] is combined with Flow Matching [30], while Cogvideox [1] is based on
Score Matching [29]. As illustrated in both Fig. 4 and Fig. 3, DFVEdit achieves consistent editing
quality across popular Video DiTs, whether based on Score Matching [29] or Flow Matching [30].

Quantitative evaluation. In Tab. 1, we compare with baselines using both automatic metrics and
human evaluations, following [15, 70, 16, 17, 12]. Specifically, CLIP-F calculates inter-frame cosine
similarity to assess structural consistency, while Ewarp measures warping error [17] to evaluate
motion fidelity. Additionally, M.PSNR computes the Masked Peak Signal-to-Noise Ratio between

8

A lion walking in the zoo.Abrown bear ->An American black bearA blue jeep driving in the countryside.Abrown bear ->A wolfOriginal VideoOriginal VideoA Polar bear walking in the zoo.Watercolor style of a jeep driving in the countryside.A Porche car driving in the countryside.source and target videos to gauge the fidelity of unedited regions, and LPIPS evaluates the Learned
Perceptual Image Patch Similarity for overall structural fidelity. Moreover, CLIP-T quantifies
the alignment between the target prompt and video through the CLIP Score [71]. Regarding user
studies, we focus on Target Prompt Alignment (Edit), Overall Editing Quality including fidelity of
unedited areas, minimal filtering and blurring (Quality), and Motion and Structural Consistency
(Consistency). The results demonstrate that DFVEdit achieves superior spatial-temporal consistency,
fidelity, and prompt alignment compared to other methods. Furthermore, to evaluate memory and
computational efficiency, we measure Relative GPU Memory Consumption (VRAM), defined as the
ratio of editing consumption on GPU relative to original inference consumption; Relative Inference
Latency (Latency), which assesses the ratio of editing latency to inference latency; and Relative CPU
Memory Consumption (RAM), measuring the ratio of editing consumption on CPU over original
inference consumption. These metrics highlight the practical efficiency of DFVEdit. We also extend
FateZero [15] and KVEdit [7] to CogVideoX-5B [1] to evaluate their efficiencies. Some findings are
illustrated in Fig. 1(b), demonstrating that these methods, originally designed for image diffusion
with attention engineering, incur significant computational overhead when applied to Video DiTs.

4.2 Ablation results

We evaluate the efficacy of CDFV, ICA, and ER in our ablation study. In Fig. 5(a), we vary the
Embedding Reinforcement factor γ from 1 to 10. Without reinforcement (γ = 1), stylization
effects are negligible. Stylization improves as γ increases but degrades with excessively high values.
Empirically, γ = 5 optimizes stylization without compromising structural fidelity or visual quality.
Fig. 5(c) shows that omitting Implicit Cross-Attention Guidance leads to unintended changes in
unedited regions. Incorporating cross-attention mechanisms significantly enhances structural fidelity
and overall quality. In Fig. 5(b), we replace CDFV with the stochastic latent refinement vector in
DDS [31]. In this ablation, for ’horse’ experiment, ICA and ER are kept, while for ’bear’ they
are omitted for a fair comparison. The results highlights the effectiveness of CDFV. For additional
qualitative and quantitative comparison and ablation results, please refer to the Appendix.

Figure 5: Ablation. (a)(c) demonstrate the effectiveness of ER and ICA. (b) highlights limitations
of popular approximation-based latent refinement methods [31] in video editing, including: low
convergence leading to unnatural changes and unpredictable convergence times; randomness bias
resulting in unsatisfactory structural fidelity. Refer to the supplementary material for more results.

5 Conclusion

We present DFVEdit, an efficient and effective zero-shot video editing framework tailored for Video
Diffusion Transformers. DFVEdit realizes video editing through the direct flow transformation
of the clean source latent. We theoretically unify editing and sampling from the continuous flow
perspective, propose CDFV to estimate the flow vector from the source video to the target video, and
further enhance the editing quality with ICA guidance and ER mechanism. Extensive experiments
demonstrate the efficacy of DFVEdit on Video DiTs.

9

(a) Ablation results on Embedding Reinforcement(ER)original𝛾=1𝛾=5𝛾=10(c) Ablation results on Implicit Cross Attention (ICA) Guidance (b) Ablation results on replacing CDFV with DDS vector.convergence problem in DDSw/ ICArandomness bias in DDSoriginalw/o ICAw/o ICAw/ ICAoriginalReferences

[1] Zhuoyi Yang, Jiayan Teng, Wendi Zheng, Ming Ding, Shiyu Huang, Jiazheng Xu, Yuanming
Yang, Wenyi Hong, Xiaohan Zhang, Guanyu Feng, et al. Cogvideox: Text-to-video diffusion
models with an expert transformer. arXiv preprint arXiv:2408.06072, 2024.

[2] Weijie Kong, Qi Tian, Zijian Zhang, Rox Min, Zuozhuo Dai, Jin Zhou, Jiangfeng Xiong, Xin
Li, Bo Wu, Jianwei Zhang, et al. Hunyuanvideo: A systematic framework for large video
generative models. arXiv preprint arXiv:2412.03603, 2024.

[3] William Peebles and Saining Xie. Scalable diffusion models with transformers. In Proceedings
of the IEEE/CVF International Conference on Computer Vision, pages 4195–4205, 2023.

[4] Ang Wang, Baole Ai, Bin Wen, Chaojie Mao, Chen-Wei Xie, Di Chen, Feiwu Yu, Haiming Zhao,
Jianxiao Yang, Jianyuan Zeng, et al. Wan: Open and advanced large-scale video generative
models. arXiv preprint arXiv:2503.20314, 2025.

[5] Kunyu Feng, Yue Ma, Bingyuan Wang, Chenyang Qi, Haozhe Chen, Qifeng Chen, and Zeyu
Wang. Dit4edit: Diffusion transformer for image editing. arXiv preprint arXiv:2411.03286,
2024.

[6] Vladimir Kulikov, Matan Kleiner, Inbar Huberman-Spiegelglas, and Tomer Michaeli.
Flowedit: Inversion-free text-based editing using pre-trained flow models. arXiv preprint
arXiv:2412.08629, 2024.

[7] Tianrui Zhu, Shiyi Zhang, Jiawei Shao, and Yansong Tang. Kv-edit: Training-free image editing

for precise background preservation. arXiv preprint arXiv:2502.17363, 2025.

[8] Yusuf Dalva, Kavana Venkatesh, and Pinar Yanardag. Fluxspace: Disentangled semantic editing

in rectified flow transformers. arXiv preprint arXiv:2412.09611, 2024.

[9] Litu Rout, Yujia Chen, Nataniel Ruiz, Constantine Caramanis, Sanjay Shakkottai, and Wen-
Sheng Chu. Semantic image inversion and editing using rectified stochastic differential equa-
tions. arXiv preprint arXiv:2410.10792, 2024.

[10] Guanlong Jiao, Biqing Huang, Kuan-Chieh Wang, and Renjie Liao. Uniedit-flow: Unleashing
inversion and editing in the era of flow models. arXiv preprint arXiv:2504.13109, 2025.

[11] Uriel Singer, Adam Polyak, Thomas Hayes, Xi Yin, Jie An, Songyang Zhang, Qiyuan Hu,
Harry Yang, Oron Ashual, Oran Gafni, et al. Make-a-video: Text-to-video generation without
text-video data. arXiv preprint arXiv:2209.14792, 2022.

[12] Jay Zhangjie Wu, Yixiao Ge, Xintao Wang, Stan Weixian Lei, Yuchao Gu, Yufei Shi, Wynne
Hsu, Ying Shan, Xiaohu Qie, and Mike Zheng Shou. Tune-a-video: One-shot tuning of image
diffusion models for text-to-video generation. In Proceedings of the IEEE/CVF International
Conference on Computer Vision, pages 7623–7633, 2023.

[13] Chaehun Shin, Heeseung Kim, Che Hyun Lee, Sang-gil Lee, and Sungroh Yoon. Edit-a-video:
Single video editing with object-aware consistency. In Asian Conference on Machine Learning,
pages 1215–1230. PMLR, 2024.

[14] Shaoteng Liu, Yuechen Zhang, Wenbo Li, Zhe Lin, and Jiaya Jia. Video-p2p: Video editing
with cross-attention control. In Proceedings of the IEEE/CVF Conference on Computer Vision
and Pattern Recognition, pages 8599–8608, 2024.

[15] Chenyang Qi, Xiaodong Cun, Yong Zhang, Chenyang Lei, Xintao Wang, Ying Shan, and Qifeng
Chen. Fatezero: Fusing attentions for zero-shot text-based video editing. In Proceedings of the
IEEE/CVF International Conference on Computer Vision, pages 15932–15942, 2023.

[16] Lingling Cai, Kang Zhao, Hangjie Yuan, Yingya Zhang, Shiwei Zhang, and Kejie Huang.
Freemask: Rethinking the importance of attention masks for zero-shot video editing. arXiv
preprint arXiv:2409.20500, 2024.

[17] Michal Geyer, Omer Bar-Tal, Shai Bagon, and Tali Dekel. Tokenflow: Consistent diffusion

features for consistent video editing. arXiv preprint arXiv:2307.10373, 2023.

10

[18] Yabo Zhang, Yuxiang Wei, Dongsheng Jiang, Xiaopeng Zhang, Wangmeng Zuo, and
Qi Tian. Controlvideo: Training-free controllable text-to-video generation. arXiv preprint
arXiv:2305.13077, 2023.

[19] Xiangpeng Yang, Linchao Zhu, Hehe Fan, and Yi Yang. Videograin: Modulating space-time
In The Thirteenth International Conference on

attention for multi-grained video editing.
Learning Representations.

[20] Yukun Wang, Longguang Wang, Zhiyuan Ma, Qibin Hu, Kai Xu, and Yulan Guo. Videodirector:
Precise video editing via text-to-video models. arXiv preprint arXiv:2411.17592, 2024.

[21] Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer. High-
resolution image synthesis with latent diffusion models. In Proceedings of the IEEE/CVF
conference on computer vision and pattern recognition, pages 10684–10695, 2022.

[22] Jiaming Song, Chenlin Meng, and Stefano Ermon. Denoising diffusion implicit models. arXiv

preprint arXiv:2010.02502, 2020.

[23] Levon Khachatryan, Andranik Movsisyan, Vahram Tadevosyan, Roberto Henschel, Zhangyang
Wang, Shant Navasardyan, and Humphrey Shi. Text2video-zero: Text-to-image diffusion models
are zero-shot video generators. In Proceedings of the IEEE/CVF International Conference on
Computer Vision, pages 15954–15964, 2023.

[24] Danah Yatim, Rafail Fridman, Omer Bar-Tal, Yoni Kasten, and Tali Dekel. Space-time diffusion
features for zero-shot text-driven motion transfer. In 2024 IEEE/CVF Conference on Computer
Vision and Pattern Recognition (CVPR), pages 8466–8476. IEEE Computer Society, 2024.

[25] Max Ku, Cong Wei, Weiming Ren, Huan Yang, and Wenhu Chen. Anyv2v: A plug-and-play
framework for any video-to-video editing tasks. arXiv e-prints, pages arXiv–2403, 2024.

[26] Jiuniu Wang, Hangjie Yuan, Dayou Chen, Yingya Zhang, Xiang Wang, and Shiwei Zhang.

Modelscope text-to-video technical report. arXiv preprint arXiv:2308.06571, 2023.

[27] Zhimin Li, Jianwei Zhang, Qin Lin, Jiangfeng Xiong, Yanxin Long, Xinchi Deng, Ying-
fang Zhang, Xingchao Liu, Minbin Huang, Zedong Xiao, et al. Hunyuan-dit: A powerful
multi-resolution diffusion transformer with fine-grained chinese understanding. arXiv preprint
arXiv:2405.08748, 2024.

[28] Chenglin Yang, Celong Liu, Xueqing Deng, Dongwon Kim, Xing Mei, Xiaohui Shen, and

Liang-Chieh Chen. 1.58-bit flux. arXiv preprint arXiv:2412.18653, 2024.

[29] Yang Song, Jascha Sohl-Dickstein, Diederik P Kingma, Abhishek Kumar, Stefano Ermon, and
Ben Poole. Score-based generative modeling through stochastic differential equations. arXiv
preprint arXiv:2011.13456, 2020.

[30] Yaron Lipman, Ricky TQ Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. Flow

matching for generative modeling. arXiv preprint arXiv:2210.02747, 2022.

[31] Amir Hertz, Kfir Aberman, and Daniel Cohen-Or. Delta denoising score. In Proceedings of the

IEEE/CVF International Conference on Computer Vision, pages 2328–2337, 2023.

[32] Ben Poole, Ajay Jain, Jonathan T Barron, and Ben Mildenhall. Dreamfusion: Text-to-3d using

2d diffusion. In The Eleventh International Conference on Learning Representations.

[33] Shiwei Zhang, Jiayu Wang, Yingya Zhang, Kang Zhao, Hangjie Yuan, Zhiwu Qin, Xiang Wang,
Deli Zhao, and Jingren Zhou. I2vgen-xl: High-quality image-to-video synthesis via cascaded
diffusion models. arXiv preprint arXiv:2311.04145, 2023.

[34] Andreas Blattmann, Tim Dockhorn, Sumith Kulal, Daniel Mendelevitch, Maciej Kilian, Do-
minik Lorenz, Yam Levi, Zion English, Vikram Voleti, Adam Letts, et al. Stable video diffusion:
Scaling latent video diffusion models to large datasets. arXiv preprint arXiv:2311.15127, 2023.

11

[35] Haoxin Chen, Yong Zhang, Xiaodong Cun, Menghan Xia, Xintao Wang, Chao Weng, and Ying
Shan. Videocrafter2: Overcoming data limitations for high-quality video diffusion models. In
Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages
7310–7320, 2024.

[36] Zangwei Zheng, Xiangyu Peng, Tianji Yang, Chenhui Shen, Shenggui Li, Hongxin Liu, Yukun
Zhou, Tianyi Li, and Yang You. Open-sora: Democratizing efficient video production for all.
arXiv preprint arXiv:2412.20404, 2024.

[37] Bin Lin, Yunyang Ge, Xinhua Cheng, Zongjian Li, Bin Zhu, Shaodong Wang, Xianyi He, Yang
Ye, Shenghai Yuan, Liuhan Chen, et al. Open-sora plan: Open-source large video generation
model. arXiv preprint arXiv:2412.00131, 2024.

[38] Cheng Lu, Yuhao Zhou, Fan Bao, Jianfei Chen, Chongxuan Li, and Jun Zhu. Dpm-
solver++: Fast solver for guided sampling of diffusion probabilistic models. arXiv preprint
arXiv:2211.01095, 2022.

[39] Daniel Garibi, Or Patashnik, Andrey Voynov, Hadar Averbuch-Elor, and Daniel Cohen-Or.
Renoise: Real image inversion through iterative noising. In European Conference on Computer
Vision, pages 395–413. Springer, 2024.

[40] Gilad Deutch, Rinon Gal, Daniel Garibi, Or Patashnik, and Daniel Cohen-Or. Turboedit: Text-
based image editing using few-step diffusion models. In SIGGRAPH Asia 2024 Conference
Papers, pages 1–12, 2024.

[41] Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller, Harry Saini,
Yam Levi, Dominik Lorenz, Axel Sauer, Frederic Boesel, et al. Scaling rectified flow trans-
formers for high-resolution image synthesis. In Forty-first international conference on machine
learning, 2024.

[42] Axel Sauer, Dominik Lorenz, Andreas Blattmann, and Robin Rombach. Adversarial diffusion
distillation. In European Conference on Computer Vision, pages 87–103. Springer, 2024.

[43] Trong-Tung Nguyen, Quang Nguyen, Khoi Nguyen, Anh Tran, and Cuong Pham. Swifte-
arXiv preprint

dit: Lightning fast text-guided image editing via one-step diffusion.
arXiv:2412.04301, 2024.

[44] Zeyinzi Jiang, Zhen Han, Chaojie Mao, Jingfeng Zhang, Yulin Pan, and Yu Liu. Vace: All-in-one

video creation and editing. arXiv preprint arXiv:2503.07598, 2025.

[45] Elia Peruzzo, Vidit Goel, Dejia Xu, Xingqian Xu, Yifan Jiang, Zhangyang Wang, Humphrey
Shi, and Nicu Sebe. Vase: Object-centric appearance and shape manipulation of real videos.
arXiv preprint arXiv:2401.02473, 2024.

[46] Patrick Esser, Johnathan Chiu, Parmida Atighehchian, Jonathan Granskog, and Anastasis
Germanidis. Structure and content-guided video synthesis with diffusion models. In Proceedings
of the IEEE/CVF international conference on computer vision, pages 7346–7356, 2023.

[47] Yuchao Gu, Yipin Zhou, Bichen Wu, Licheng Yu, Jia-Wei Liu, Rui Zhao, Jay Zhangjie Wu,
David Junhao Zhang, Mike Zheng Shou, and Kevin Tang. Videoswap: Customized video subject
swapping with interactive semantic point correspondence. In Proceedings of the IEEE/CVF
Conference on Computer Vision and Pattern Recognition, pages 7621–7630, 2024.

[48] Bojia Zi, Shihao Zhao, Xianbiao Qi, Jianan Wang, Yukai Shi, Qianyu Chen, Bin Liang, Rong
Xiao, Kam-Fai Wong, and Lei Zhang. Cococo: Improving text-guided video inpainting for
better consistency, controllability and compatibility. In Proceedings of the AAAI Conference on
Artificial Intelligence, volume 39, pages 11067–11076, 2025.

[49] Xiang Wang, Hangjie Yuan, Shiwei Zhang, Dayou Chen, Jiuniu Wang, Yingya Zhang, Yujun
Shen, Deli Zhao, and Jingren Zhou. Videocomposer: Compositional video synthesis with
motion controllability. Advances in Neural Information Processing Systems, 36, 2024.

12

[50] Chenlin Meng, Yutong He, Yang Song, Jiaming Song, Jiajun Wu, Jun-Yan Zhu, and Stefano
Ermon. Sdedit: Guided image synthesis and editing with stochastic differential equations. arXiv
preprint arXiv:2108.01073, 2021.

[51] Shuai Yang, Yifan Zhou, Ziwei Liu, and Chen Change Loy. Rerender a video: Zero-shot
text-guided video-to-video translation. In SIGGRAPH Asia 2023 Conference Papers, pages
1–11, 2023.

[52] Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloe Rolland, Laura Gustafson,
Tete Xiao, Spencer Whitehead, Alexander C Berg, Wan-Yen Lo, et al. Segment anything. In
Proceedings of the IEEE/CVF international conference on computer vision, pages 4015–4026,
2023.

[53] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez,
Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. Advances in neural information
processing systems, 30, 2017.

[54] Sunjae Yoon, Gwanhyeong Koo, Geonwoo Kim, and Chang D Yoo. Frag: Frequency adapting

group for diffusion video editing. arXiv preprint arXiv:2406.06044, 2024.

[55] Chang Liu, Rui Li, Kaidong Zhang, Yunwei Lan, and Dong Liu. Stablev2v: Stablizing shape

consistency in video-to-video editing. arXiv preprint arXiv:2411.11045, 2024.

[56] Max Ku, Cong Wei, Weiming Ren, Huan Yang, and Wenhu Chen. Anyv2v: A tuning-free
framework for any video-to-video editing tasks. Transactions on Machine Learning Research.

[57] Jiaming Song, Chenlin Meng, and Stefano Ermon. Denoising diffusion implicit models. In

International Conference on Learning Representations.

[58] Yang Song and Stefano Ermon. Improved techniques for training score-based generative models.

Advances in neural information processing systems, 33:12438–12448, 2020.

[59] Yang Song and Stefano Ermon. Generative modeling by estimating gradients of the data

distribution. Advances in neural information processing systems, 32, 2019.

[60] On the theory of the brownian motion. Physical review, 36(5):823, 1930.

[61] Richard Jordan, David Kinderlehrer, and Felix Otto. The variational formulation of the fokker–

planck equation. SIAM journal on mathematical analysis, 29(1):1–17, 1998.

[62] Peter E Kloeden, Eckhard Platen, Peter E Kloeden, and Eckhard Platen. Stochastic differential

equations. Springer, 1992.

[63] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffusion probabilistic models. Advances

in neural information processing systems, 33:6840–6851, 2020.

[64] Ligong Han, Song Wen, Qi Chen, Zhixing Zhang, Kunpeng Song, Mengwei Ren, Ruijiang Gao,
Anastasis Stathopoulos, Xiaoxiao He, Yuxiao Chen, et al. Proxedit: Improving tuning-free real
image editing with proximal guidance. In Proceedings of the IEEE/CVF Winter Conference on
Applications of Computer Vision, pages 4291–4301, 2024.

[65] Guillaume Couairon, Jakob Verbeek, Holger Schwenk, and Matthieu Cord. Diffedit: Diffusion-

based semantic image editing with mask guidance. arXiv preprint arXiv:2210.11427, 2022.

[66] Amir Hertz, Ron Mokady, Jay Tenenbaum, Kfir Aberman, Yael Pritch, and Daniel Cohen-Or.
Prompt-to-prompt image editing with cross attention control. arXiv preprint arXiv:2208.01626,
2022.

[67] Yuren Cong, Mengmeng Xu, Shoufa Chen, Jiawei Ren, Yanping Xie, Juan-Manuel Perez-Rua,
Bodo Rosenhahn, Tao Xiang, Sen He, et al. Flatten: optical flow-guided attention for consistent
text-to-video editing. In The Twelfth International Conference on Learning Representations.

[68] Jordi Pont-Tuset, Federico Perazzi, Sergi Caelles, Pablo Arbeláez, Alex Sorkine-Hornung,
and Luc Van Gool. The 2017 davis challenge on video object segmentation. arXiv preprint
arXiv:1704.00675, 2017.

13

[69] Pexels. Pexels free stock video clips and motion graphics. https://www.pexels.com.

Accessed: 2025-05-15.

[70] Shaoteng Liu, Yuechen Zhang, Wenbo Li, Zhe Lin, and Jiaya Jia. Video-p2p: Video editing
with cross-attention control. In Proceedings of the IEEE/CVF Conference on Computer Vision
and Pattern Recognition, pages 8599–8608, 2024.

[71] Jack Hessel, Ari Holtzman, Maxwell Forbes, Ronan Le Bras, and Yejin Choi. Clipscore: A
reference-free evaluation metric for image captioning. arXiv preprint arXiv:2104.08718, 2021.

14

A Additional theoretical details

A.1 Revisiting video editing from sampling perspective

Let {X edit
video editing as a controlled Markov chain with the following recursive relation:

t=0 define the state trajectory of the edited video in the sampling process. We formalize

t }T

(cid:16)

(cid:17)

X edit

X edit
t

t−1 = gθ2,t

, t)
t
(cid:125)
(cid:123)(cid:122)
(cid:124)
Canonical Denoiser
where State Transition gθ2,t is the differentiable transition function parameterized by learnable θ2,
ϵθ1 is the pretrained diffusion model with frozen θ1, Control Term C is the editing condition injector
with intensity λ ≥ 0.

+λ C(X edit
t
(cid:123)(cid:122)
(cid:124)
Control Term

, ϵθ1(X edit

, t, ∗)
(cid:125)

(17)

The formulation maintains consistency with standard diffusion sampling process when λ = 0 and
gθ2 = I, where I : X → X denotes the identity operator satisfying I(x) = x, ∀x ∈ X .:

X edit
t−1

(cid:12)
(cid:12) λ=0
gθ2 =I

≡ X orig
t−1

A.1.1 Unification with various editing methods

Existing popular editing paradigms emerge as special cases of our control framework:

1. Inversion-based editing (like Fatezero [15]):

√

αt−1
√
αt
(X edit
t

gθ2,t (a, b) =

(a + ∆βtb)

C(X edit

t

, t, ∗) = ϵedit
θ1
(cid:115)

∆βt =

, t)

t

, t) − ϵθ1 (X edit
(cid:114) 1 − αt
αt

−

1 − αt−1
αt−1

2. Latent-approximation-based editing (like DDS [31]):

gθ2,t(a, b) = Projθ2,t
C(xt, t, ∗) = ϵθ1(xt, t) − ϵθ1(xt, t) − ϵ

(a + ηb)

ϵ ∼ N (0, σ2

t I)

(18)

(19)

(20)

(21)

(22)

(23)

(24)

where αt is the DDPM noise schedule coefficient at step t, ∆βt is the noise scale difference term
maintaining consistency in the reverse process, ϵedit
is the edited noise prediction conditioned on the
θ1
target prompt, X edit
is the latent representation during the editing process. And P rojθ2,t is a shallow
approximation network with learnable parameter θ2 that directly refines the latent to the target latent,
η is the step size controlling parameter update strength, σt is the time-dependent noise scale for
stochastic refinement, and ϵ is the Gaussian noise enabling exploration in the latent space. These
formulations show how various editing methods are implicitly isomorphic with the sampling process.

t

A.1.2 Revisiting video editing from the continuous flow transformation perspective

For the sampling process of SDE:

dX = −

(cid:124)

1
2

β(t)X

(cid:123)(cid:122)
f (X,t)

(cid:125)

dt + (cid:112)β(t)
(cid:124) (cid:123)(cid:122) (cid:125)
g(t)

dW

For the inverse process of SDE:

(cid:20)

dX =

−

1
2

β(t)X − β(t)∇X log pt(X)

(cid:21)

dt + (cid:112)β(t)dW

15

(25)

(26)

when changing the discrete update formulation into continuous ∆t → 0, we define:

α(t) = e− (cid:82) t

0 β(s)ds,

σ(t) =

(cid:115)

1 − α(t)
α(t)

Using Taylor’s expansion,we have:

αt−1 ≈ α(t) − ˙α(t)∆t
√
αt−1
√
αt

β(t)∆t

≈ 1 −

1
2

X edit

t−1 ≈ X edit

t −

β(t)
2

(cid:0)X edit

t + σ(t)(ϵθ3 + λC)(cid:1) ∆t

(27)

(28)

(29)

(30)

Under the Euler discretization scheme with step size ∆t → 0 and gθ2 = I, the discrete process (17)
converges to the controlled SDE:

dX edit

t =

(cid:20)

−

β(t)
2

(cid:124)

X edit

t +

β(t)
2

∇ log pt(X edit

t

) + λ

β(t)
2

σ(t)C(X edit

t

(cid:123)(cid:122)
fθ1 (X edit
t

,t)

(cid:21)

, t)

(cid:125)

dt + (cid:112)β(t)
(cid:124) (cid:123)(cid:122) (cid:125)
g(t)

dW (31)

And our derived CDFV adheres to the minimum intervention principle from optimal control theory,
which theoretically guarantees computational efficiency:

E

min
λ,C

(cid:34)(cid:90) T

(cid:35)
∥C(Xt, t)∥2dt

0

s.t. dX = [fθ1(X, t) + λC(X, t)] dt + g(t)dW

(32)

C ∗(X, t) =

∇X log pedit

t

(X) − ∇X log pt(X)

σ(t)

(33)

In addition, we provide the simplified algorithm of DFVEdit as below:

B Additional experimental details

B.1 Experimental settings

We do quantitative and human evaluations with 8 quantitative metrics, including Temporal Con-
sistency (’CLIP-F’), Warping Error (’Ewarp’) [17], Prompt Alignment (’CLIP-T’), Masked PSNR
(’M.PSNR’), Perceptual Similarity (’LPIPS’), Relative GPU Memory Consumption (’VRAM’),
Relative CPU Memory Consumption (‘RAM’), Relative Inference Latency (’Latency’) and 3 metrics
for user study, including Text Alignment (’Edit’), Overall Frame Quality (’Quality’) and Temporal
Consistency and Realism (’Consistency’).

CLIP metrics. We employ the output logits of the official ViT-L-14 CLIP model to compute two
metrics: (1) the mean cosine similarity between all frame embeddings and the target text prompt
(CLIP-T), and (2) the average cosine similarity of consecutive frame embeddings of edited videos
(CLIP-F).

Masked PSNR. We quantify structural preservation by computing Masked PSNR on unedited regions,
following [70]. Using 10 DAVIS [68] videos, 30 diverse prompts and corresponding segmentation
annotations M provided by DAVIS, we calculate pixel-level differences between source (X0) and
edited (X1) videos within regions identified by inverted segmentation masks M ∗ = ¬M .

M.P SN R(X1, X0) = P SN R(B(X1, M ∗), B(X1, M ∗)

(34)

16

Algorithm 1 Simplified algorithm for DFVEdit
Require: source video X0, target and source prompt embeddings [C1, C0], Video DiT ϵθ1, encoder

E(·), decoder D(·), sampling timesteps T , ER scale γ(k)

Ensure: Edited video X1
1: Z0 ← E(X0)
2: ˆZT ← Z0
3: ˜C1 ← C1 + γ(k) ⊙ C1
4: for t ← T down to 1 do
Ztrans ← Φt([ ˆZt; Z0])
5:
v(t.c1),v(t,c0 )
←−−−−−−−−
∆vt
∆
∆v(t,Mt) ← Mt ⊙ [∆vt]
ˆZt−1 ← ˆZt − ∆v(t,Mt)

7:

6:

8:
9: end for
10: X1 ← D( ˆZ0)

ϵθ1(Ztrans, [ ˜C1, C0])

▷ Latent encoding
▷ Initialize target latent
▷ Embedding Reinforcement

▷ One-step forward process: q(zt|z0)
▷ Raw CDFV prediction

▷ Implicit Cross-Attention Guidance
▷ Latent update

▷ Video synthesis

Note:

▷ Flow map Φt implements the one-step forward process with standard method-specific

coefficients (DDPM/DDIM/Flow Matching).

▷ ICA mask Mt is computed from the specific layer of the Full Attention map (Section 3.3).

where B(. . . ) is the binary operation with a threshold of 0.3.

User study. We conducted a pairwise comparison study with 20 participants evaluating 80 video-
prompt pairs (30 from DAVIS, 50 from the website Pexels [69]). Participants rated three aspects:
(1) Text Alignment (prompt-video correspondence), (2) Frame Quality (visual artifacts), and (3)
Consistency (temporal coherence and motion preservation). Scores (0-100 scale) were aggregated by
trimming extremes and averaging remaining responses, yielding 1600 total ratings.

Relative Efficiency Metrics. We evaluate computational efficiency through three normalized metrics:
Relative CPU Memory Consumption means the ratio of average CPU Memory allocated during
editing to that average CPU allocated to original inference (only generation) with the same base
model. Relative Inference Latency means the ratio of the latency with editing to that of the original
inference latency with the same model. These relative metrics enable fair comparison across varying
base model requirements. Tab. T2 reports absolute values and experimental configurations. Reported
values include absolute peak allocated GPU/CPU memory consumption (MB), processing latency,
frame count (F ), and corresponding base models. The groups ’Stable Diffusion’, ’Zeroscope’, and
’CogvideoX’ represent the original generation results with base models, while other groups are the
editing results.

Table T2: Absolute empirical computational efficiency results.

Method
Stable Diffusion [21]
Zeroscope [26]
CogVideoX [1]
SDEdit [50]
FateZero [15]
FreeMask [16]
TokenFlow [17]
VideoDirector [20]
FLATTEN [67]
ControlVideo [18]
DMT [24]
Ours

GPU Memory (MB) CPU Memory (MB) Latency (s)
15.47
13.14
100.80
87.69
52.58
74.29
126.87
432.64
71.35
146.19
217.54
120.96

2865.00
3833.86
10522.26
11890.15
61416.08
98059.40
159475.48
6475.66
20936.98
4635.36
25572.34
9049.14

4134.31
4551.32
33110.36
33441.46
9576.13
7464.16
17040.29
24789.38
6385.01
36115.23
42500.24
31454.84

17

Stable Diffusion 1.5

Base Model
Stable Diffusion 1.5

F
8
8 Zeroscope
41 CogVideoX-5B
41 CogVideoX-5B
8
8 Zeroscope
8
8
8
8
8
41 CogVideoX-5B

Stable Diffusion 1.5
Stable Diffusion 1.5
Stable Diffusion 1.5
Stable Diffusion 1.5
Stable Diffusion 1.5

B.2 Experimental details on insight

In Fig. 1 of the main text, we present some visualizations of our insights: (a) presents the theoretical
attention memory consumption of different base models; (b) presents the theoretical inference latency
of FateZero [15] and KVEdit [7] when directly applying them to CogVideoX-5B, as well as the
practical inference latency of DFVEdit on CogVideoX-5B. Here, we provide more details on these
insights.

Attention memory explosion in DiT models. We analyze the memory consumption of attention
mechanisms in the Unet module of diffusion models versus the Transformer module of DiT models,
focusing on estimating the memory (GB) needed for storing attention score maps in float32 format
per timestep. Although attention score maps are rarely computed explicitly in base models due to
efficiency concerns, traditional editing methods often require their direct manipulation for attention
engineering. Therefore, explicit examination of these maps helps in identifying challenges in
adapting traditional editing techniques to modern DiT architectures. While our analysis centers on
the memory footprint of attention score maps within a single timestep, editing methods based on
attention engineering may involve caching or modifying attention maps across multiple timesteps,
and we highlight the significant computation overhead when applying attention-engineering-based
video editing methods to Video DiTs. As shown in Table T3, traditional diffusion models (e.g.,
Stable Diffusion and Zeroscope) exhibit multi-scale attention mechanisms with shapes varying
by layer. In contrast, modern Video DiTs like CogVideoX-5B employ fixed large-scale attention
([2, 48, 11490, 11490]), resulting in 283× higher memory than SD’s maximum (7 GB vs. 1871 GB).
This fundamental architectural shift explains the inefficiency of attention-based editing methods when
applied to Video DiTs.

Table T3: Peak attention memory consumption (GB) for full score maps (float32) per timestep.
Values with ∼ approximate ground truth with ±5% variance. F : processed frames. Asterisk (*)
indicates dynamic attention shapes.

Model
Stable Diffusion [21]*
HunyuanDiT [27]
Zeroscope [26]*
HunyuanVideo [2]
Wanx2.1-14B [4]
CogVideoX-5B [1]

Attention Shape Block Number Attention Memory (GB)
~7
~10
~25
~612
~794
~1871

Multi-scale
[2,4096,4096]
Multi-scale
[1,24,11520,11520]
[1,40,11264,11264]
[2,48,11490,11490]

32
80
64
48
40
40

Dtype F
1
float32
1
float32
8
float32
41
float32
41
float32
41
float32

Inference Latency Comparison. We adopt a theoretical estimation approach to evaluate the inference
latency for attention-engineering-based editing methods (FateZero [15] and KVEdit [7]) and measure
the practical inference latency of DFVEdit, since direct empirical testing of FateZero and KVEdit
with Video DiT is infeasible due to GPU memory and CPU RAM constraints. First, we conduct
performance analysis assuming unlimited CPU memory. Specifically, we measure execution times
per timestep and extrapolate to the total timesteps required for editing. Given that caching attention
maps, keys, and queries exceeds GPU capacity, all caching operations utilize CPU memory. This
methodology provides theoretical latency estimates for these methods in Video DiT contexts. The
selected approaches demonstrate that both traditional diffusion-based methods and image DiT-based
methods face significant resource overheads when directly applied to Video DiTs.

B.3 More experiment results

Embedding Reinforcement. Due to space limitation, we only visualize the embedding reinforcement
ablation results on stylization in the main text, here we additionally visualize the results on shape
editing. As shown in Fig. F6, at γ = 0, the distinctive traits of polar bears compared to brown
bears, such as their white fur and rounded ears, are effectively captured with high background fidelity.
Increasing γ to 1 enhances editing quality, more accurately portraying the polar bear’s elongated
neck and smaller head-to-body ratio. However, at γ = 5, there is a notable decline in video synthesis
quality, characterized by visible flickering and noise, alongside reduced background preservation. Our
experiments demonstrate that for optimal editing outcomes in shape modification, the ER method’s
hyperparameter γ should be set within the range of 0 to 1. For simplicity and efficiency, we typically
set γ to 0.3 in our studies, although values within this range generally yield satisfactory results.

18

On multi-objects editing. Our method, though not specifically designed for multi-object editing,
inherently adapts to such tasks through the editing region localization capability of CDFV. We
enhance the editing precision by combining: (1) Implicit Cross-Attention (ICA) derived from
Layer 16 transformer blocks (based on the observation that cross-attention masks exhibit a coarse-
to-fine change across denoising timesteps as found in FreeMask [16], with the layer index selection
method also following FreeMask), and (2) SAM masks with edge padding. Fig. F7 shows an example
of ICA extraction and visualization. This strategy operates in two phases: ICA guidance during early
denoising (t = T → 0.4T ) preserves shape flexibility while reducing background leakage, followed
by SAM-based mask guidance (t = 0.3T → 0).

As shown in Fig. F8, our method demonstrates robust multi-object editing capabilities across diverse
scenarios, achieving target object accuracy while maintaining non-edited region fidelity. The frame-
work handles both complex dynamic interactions with multiple objects in cluttered environments,
and fine-grained editing requiring precise motion retention. These findings not only underscore
the robustness and effectiveness of our proposed method but also lay a solid foundation for future
advancements in multi-object editing.

More results on attribute editing. Due to space limitations, we include the visualization results
of attribute editing in the Appendix. As shown in Fig. F9, our method demonstrates satisfactory
performance on attribute editing, enabling the natural and seamless integration of both added and
removed small objects within existing scenes.

More results on extension experiments. We have demonstrated additional results of applying
DFVEdit to the Wan2.1 base model in the main text. To further objectively evaluate the generality
and robustness of DFVEdit on Video DiTs, Figure F10 compares the performance of the same video
editing tasks across different base models using our method. This comparison aims to reveal the
variations in outcomes due to differences in models and to verify the robustness and generality of
our approach. The experimental results indicate that although different base models may lead to
slight variations in the editing outcomes, overall, all edited videos align well with the target prompt,
and the editing quality meets the expected standards. These findings reflect the high robustness and
generalization ability of our proposed method. Refer to the ’DFVEdit.mp4’ in the supplementary
material for the dynamic video display. The code will be public upon publication of this work.

C Limitations

Fig. F11 indicates limitations of our method. In zero-shot video editing, it is challenging to maintain
full detail fidelity in non-edited regions. Although our method outperforms others in improving
fidelity, achieving perfect detail fidelity remains difficult. Even with ICA guidance, some detail loss
occurs. Additionally, for editing traits with large variations, such as transforming a bicycle into a car,
our method cannot support significant shape variations. It is suitable only for shape editing tasks with
small layout variations.

19

Figure F6: Ablation results of ER on shape editing. ER strength γ (γ = 0 → 1 optimal, γ ≥ 5
degrades).

20

a man doing moonwalk -> a silver robot doing moonwalkOriginal𝛾 = 0𝛾 = 1𝛾 = 5𝛾 = 10Figure F7: Implicit Cross Attention extraction and visualization.

21

timestep=779timestep=959timestep=499(a) ICA Visualization(b) FA Visualization(c) ICA extracted from FAt=1000t=0Figure F8: Multi-object editing results. DFVEdit performs well on multi-object editing across
various scenarios: (1) complex dynamic interactions (person-vehicle) with cluttered backgrounds,
and (2) fine-grained object manipulation with detailed motions (two dogs).

22

Original Videoman -> naked chimpanzeeman ->  naked bear with sunglassesOriginal Videothe right dog -> the right cattwo dogs -> two foxesbike -> motorbikeFigure F9: Attribute editing results.

23

Original Videochimpanzee -> chimpanzee with sunglassesOriginal Videodogwith red tie -> fox with no tiechimpanzee -> chimpanzee with red hatdogwith red tie -> fox with black tieFigure F10: More extension experiment results.

Figure F11: Limitation.

24

a man doing moonwalk -> a silver robot doing moonwalkOriginalon CogvideoXon Wan2.1the left dog  and the right dog -> the left dog and the right red foxOriginalon CogvideoXon Wan2.1man -> naked chimpanzeeoriginalbike -> car