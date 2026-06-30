FUSIONEDIT: SEMANTIC FUSION AND ATTENTION MODULATION FOR
TRAINING-FREE IMAGE EDITING

Yongwen Lai1, Chaoqun Wang1†, Shaobo Min2

1School of Artificial Intelligence, South China Normal University, Guangzhou, China
2University of Science and Technology of China, Hefei, China

6
2
0
2

b
e
F
9

]

V
C
.
s
c
[

1
v
5
2
7
8
0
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

ABSTRACT

Text-guided image editing aims to modify specific regions ac-
cording to the target prompt while preserving the identity of the
source image. Recent methods exploit explicit binary masks to
constrain editing, but hard mask boundaries introduce artifacts and
reduce editability. To address these issues, we propose FusionEdit, a
training-free image editing framework that achieves precise and con-
trollable edits. First, editing and preserved regions are automatically
identified by measuring semantic discrepancies between source and
target prompts. To mitigate boundary artifacts, FusionEdit performs
distance-aware latent fusion along region boundaries to yield the
soft and accurate mask, and employs a total variation loss to en-
force smooth transitions, obtaining natural editing results. Second,
FusionEdit leverages AdaIN-based modulation within DiT atten-
tion layers to perform a statistical attention fusion in the editing
region, enhancing editability while preserving global consistency
with the source image. Extensive experiments demonstrate that our
FusionEdit significantly outperforms state-of-the-art methods. Code
is available at https://github.com/Yvan1001/FusionEdit.

Index Terms— Text-guided image editing, Training-free image

editing, Rectified flow models

1. INTRODUCTION

Text-guided image editing [1, 2, 3, 4] has gained increasing attention
in computer vision, enabling flexible modification of images accord-
ing to textual instructions while preserving the identity and structure
of the source image. With the progress of generative models [5, 6,
7], particularly recent rectified flow models such as FLUX [8] and
SD3 [9], high-quality image synthesis is now feasible. However,
adapting these powerful models for controllable and precise editing
remains significantly challenging.

Existing image editing approaches [10, 11, 12, 13] typically bal-
ance two objectives, i.e., preserving source content and aligning with
the target prompt. For source preservation, P2P [10] injects cross-
attention maps from reconstruction branch into editing branch. RF-
Solver-Edit [12] and PnP [14] reuses self-attention layer values from
source inversion. For target alignment, RF Inversion [13] employs
a time-dependent controller to adjust target semantic strength dur-
ing denoising. FluxSpace [15] enables disentangled target semantic
editing via leveraging their learned representations in rectified flow
models. Despite these advances, these methods lack spatial con-
straints, introducing unintended modifications outside the desired re-
gions. To address this issue, recent works incorporate explicit binary
masks from blend words or segmentation models to localize editing

† Corresponding author.

regions [16, 17, 18, 19, 20]. For example, LOCATEdit [17] explic-
itly uses blend words as additional input and employs graph-based
approach to enhance cross-attention maps. DCEdit [18] leverages
visual and textual self-attention to enhance the cross-attention maps
for editing region localization. While binary masks provide spatial
guidance, their rigid region boundaries inevitably produce hard arti-
facts and limit editability due to the strict separation of editing and
preserved regions.

In this paper, we propose FusionEdit, a novel training-free
framework to achieve precise and controllable image editing. Fu-
sionEdit first automatically determines editing regions by quanti-
fying semantic discrepancies between source and target prompts,
eliminating the reliance on external masks. To suppress boundary
artifacts, FusionEdit introduces distance-aware latent fusion along
region transitions, combined with a total variation (TV) loss to
ensure smooth and coherent soft mask. Furthermore, FusionEdit
designs disparity-aware attention modulation (DAM), integrating
AdaIN-based [21] modulation into DiT attention layers, enabling
statistical fusion of source appearance and target semantics to en-
hance editability while preserving global consistency. Extensive
experiments on the challenging benchmark demonstrate that Fu-
sionEdit achieves superior results compared with state-of-the-art
methods. The main contributions of this work are as follows:

• We propose FusionEdit, a training-free text-guided image
editing framework that achieves precise and controllable
editing.

• We design semantic-discrepancy-based localization, using
distance-aware latent fusion with soft mask for smooth and
natural editing, and introduce AdaIN-based attention modu-
lation to enhance editability and global semantic consistency.

• Comprehensive experiments show that FusionEdit establishes
state-of-the-art performance on the challenging benchmark.

2. PRELIMINARIES

Rectified flow (RF) models [22] establish a continuous mapping be-
tween the image data distribution X and a Gaussian prior N ∼
N (0, I) via an ordinary differential equation (ODE):

dX t = vθ(X t, t, C) dt,

(1)

where vθ is a pretrained velocity field, t ∈ [0, 1] denotes the
timestep variable, and C is the conditioning text prompt. A key
property of RF is that the marginal distribution satisfies a linear in-
terpolation X t ∼ (1−t)X +tN , which enables efficient sampling.
In text-guided image editing, given a source latent X src with
prompt C src and a target prompt C tar, the goal is to generate an

 
 
 
 
 
 
Fig. 1. Overview of the FusionEdit pipeline. Given a source image with source and target prompts, FusionEdit generates the semantic
discrepancy map from target- and source-conditioned velocity fields to produce an adaptive soft mask that guides localized editing. Disparity-
aware attention modulation (DAM) further injects global appearance statistics from the unmasked stream into the masked editing path,
enabling precise and consistent image editing.

edited latent X tar that aligns with C tar while preserving the iden-
tity of X src. Recent methods [23, 24, 25] leverage pretrained RF
models to construct an ODE trajectory from the source to the tar-
get distribution. Let X mid
denote the intermediate latent along this
trajectory, with initial condition X mid
= X src and final result
0 = X tar. Its evolution is given by:
X mid

1

t

dX mid

t = δV t dt,

(2)

where δV t = vθ(Z tar
, t, C src) represents the
, t, C tar) − vθ(Z src
semantic displacement field between the target and source prompts.
Here:

t

t

Z src

t = (1 − t)X src + tN , Z tar

t = X mid

t − tX src + tN , (3)

t

denotes the forward-noised source latent. Z tar

where Z src
projects
the intermediate latent X mid
into the same noise space, which al-
lows direct comparison of source- and target-conditioned velocities.
By solving the ODE backward from t = 1 to t = 0, the final edited
result X tar is obtained.

t

t

However, this process does not specify where the edits should
occur. To enforce spatial control, mask-based methods [17, 18] in-
troduce the binary mask M to restrict editing to specific regions:

tar

˜X

= M ⊙ X tar + (1 − M ) ⊙ X src,

(4)

where ⊙ denotes element-wise multiplication. Although effective,
binary masks produce rigid boundaries that lead to visual artifacts
and reduced editability due to the strict separation of editing and
preserved regions.

3. METHOD

In this paper, we propose a training-free framework termed Fu-
sionEdit for text-guided image editing.
It consists of two key
components: 1) adaptive soft mask generation for distance-aware la-
tent fusion, which accurately localizes editing regions with smooth
boundaries, and 2) disparity-aware attention modulation (DAM)
with AdaIN, which injects global source statistics to preserve visual
consistency. The overall pipeline is illustrated in Fig. 1.

3.1. Adaptive Soft Mask Generation

Accurately localizing editing regions is crucial for controllable text-
guided editing. Existing approaches often rely on external knowl-
edge, e.g., blend words or segmentation models, and produce rigid
binary masks, inevitably causing boundary artifacts and restricting
editability. To this end, we propose an adaptive soft mask generation
scheme that automatically identifies semantic editing regions with-
out explicit knowledge and enforces smooth transitions along region
boundaries.
Region Extraction via Semantic Discrepancy. We observe that
the difference between source and target prompts naturally indicates
regions to edit. To capture this, we compute a semantic discrepancy
map by contrasting target- and source-conditioned velocity fields at
an intermediate timestep T ′, which directly calculates the pixel-wise
L2 distance between these two velocity fields:

S = ∥vθ(Z src

T ′ , T ′, C tar) − vθ(Z src

T ′ , T ′, C src)∥2.

(5)

Here, T ′ is chosen in the early-to-middle denoising stage, where se-
mantic information is still preserved and not overwhelmed by noise,
making the discrepancy reliable. To reduce randomness, we repeat
the process several times and average the results, obtaining a stable
map ¯S that indicates potential editing regions.

Instead of pixel-wise thresholding, which is noisy, we divide ¯S
into non-overlapping patches and compute the mean discrepancy per
patch. Starting from the patch with maximum discrepancy, neigh-
boring patches with similar mean values are iteratively merged. This
region-growing strategy ensures spatially coherent editing regions,
forming a binary mask M R. Compared with k-means or Otsu
thresholding, our method avoids fragmented or noisy regions and
yields the mask aligned with semantic boundaries.
Soft Boundary Refinement. Although M R localizes editing re-
gions, its binary nature causes abrupt transitions. To mitigate this,
we convert M R into a soft mask M S via distance-aware strategy
and employ latent fusion combined with TV loss. Unlike binary
masks, this soft mask can achieve a smooth transition band in the
boundary area, which enables a smoother and more natural fusion of
the latents.

Encoder𝑿𝑠𝑟𝑐Souce Image𝐶𝑠𝑟𝑐𝐶𝑡𝑎𝑟Image migration viMM-DiT𝒗𝜃𝒁𝑇′𝑠𝑟𝑐𝑇′𝐶𝑠𝑟𝑐𝒗𝜃𝒁𝑇′𝑠𝑟𝑐𝑇′𝐶𝑡𝑎𝑟L2Difference𝑺𝐶𝑠𝑟𝑐𝐶𝑡𝑎𝑟Image migration vi MM-DiTSingle BlockEdited Result𝑿𝑡𝑎𝑟𝑴𝑆Region GrowingDistance-Aware Boundary Refinement11+exp(𝑘 )Image migration viMM-DiT𝑿𝑡𝑚𝑖𝑑×N×NDecoderAdaptive Soft Mask Generation𝑿𝑡𝑀=𝑴𝑆⊙𝑿𝑡𝑚𝑖𝑑+1−𝑴𝑆⊙𝑿𝑠𝑟𝑐Optimization𝓛𝑻𝑽𝑑𝑿𝑡𝑚𝑖𝑑=𝛿𝑽𝑡𝑑𝑡Image migration vi𝑉𝑙𝑟MM-DiT𝑿𝑡𝑚𝑖𝑑𝐾𝑙𝑟𝑄𝑙𝑟MapSemantic DiscrepancySoft MaskTotal Variation𝑉𝑙𝑉𝑙𝑟𝑉𝑙α ·AdaIN               + (1-α)·𝑄𝑙𝐾𝑙𝐷(𝑖,𝑗)−𝑑𝑚𝑎𝑥/2𝑑𝑿𝑡𝑚𝑖𝑑=𝛿𝑽𝑡𝑑𝑡Add Gaussian NoiseDisparity-Aware Attention ModulationA cat is sitting on …A dog is sitting on …Source Prompt：Target Prompt：𝐶sr𝑐𝐶𝑡𝑎𝑟 Table 1. Quantitative results on text-guided image editing. The
best result is bolded, and the second best is underlined. “*” denotes
mask-based methods.

Structure
Distance×103 ↓
41.69
32.04
22.80
38.46
27.53
26.98
22.36
14.52

PSNR ↑
20.6885
21.7840
23.8565
21.8626
22.3053
24.4400
25.4100
25.6451

Background Preservation
LPIPS×102 ↓ MSE×102 ↓

18.56
11.06
8.12
11.94
10.25
11.40
9.40
5.14

1.26
1.95
0.63
1.13
0.84
0.59
0.48
0.53

SSIM×102 ↑
70.78
77.84
86.94
80.48
80.41
83.45
85.00
90.91

CLIP Similariy
Whole ↑
25.5823
25.5277
25.5106
24.8166
24.9633
25.3400
25.4700
25.6491

Method

RF Inversion [13]
InfEdit [26]
FlowEdit[23]
LOCATEdit[17]*
MasaCtrl[16]*
RF-Solver-Edit[12] + DCEdit [18]*
FireFlow[27] + DCEdit[18]*
FusionEdit (Ours)*

Fig. 2. Qualitative comparisons on text-guided image editing. Our
FusionEdit achieves faithful modifications according to the target
prompt while preserving essential content of the source image.

Formally, for each pixel (i, j):

M S

(i,j) =






1+exp

1

(cid:0)
k (D(i,j)−dmax/2)
M R

(i,j)

(cid:1) ,

if D(i,j) ≤ dmax,

(6)

,

if D(i,j) > dmax,

where D(i,j) is the distance of pixel (i, j) to the nearest boundary,
dmax controls the width of the transition band, and k adjusts boundary
sharpness. Pixels within D(i,j) ≤ dmax form a smooth transition
band, while others remain identical to the binary mask. The fused
latent at timestep t is then expressed as:

Fig. 3. User study results. Our FusionEdit receives the highest num-
ber of user selections.

layer (timestep t omitted for clarity). We fuse them through adaptive
instance normalization (AdaIN) [21]:

l = α · AdaIN(Vl, V r
V ′

l ) + (1 − α) · Vl,

(9)

X M

t = M S ⊙ X mid

t + (1 − M S) ⊙ X src.

where:

(7)

This design ensures a smooth transition between the editing and pre-
served regions. To further eliminate artifacts, we optimize the fusion
by minimizing a total variation loss:

LT V =

(cid:88)

∥∇X M

t (i,j)∥2 + λ

(cid:88)

∥X M

t (i,j) − ˆX

M
t (i,j)∥2,

(i,j)∈Ωb

(i,j)∈Ωb

where Ωb denotes the boundary region, ∇X M
t
smoothness, ˆX
timestep t, and λ balances smoothness with fidelity.

(8)
enforces spatial
denotes the initial fusion result from Eq. 7 at

M
t

Through semantic discrepancy-based localization and soft
boundary refinement,
the proposed mask retains the fidelity of
preserved regions while enabling smooth and natural transitions in
editing regions.

3.2. Disparity-Aware Attention Modulation

While the soft mask confines editing to intended regions, its spa-
tial separation still suppresses cross-region semantic cues and ig-
nores the global style information that guides fine-grained align-
ment. To this end, we introduce a disparity-aware attention modula-
tion (DAM) module that adaptively injects global appearance statis-
tics captured from an unmasked generation stream into the masked
target editing process. These global statistics provide a compact de-
scription of the source-level visual semantics. By supplementing the
masked editing path with these statistics, DAM restores contextual
cues that masking suppresses, thereby alleviating the loss of fine-
grained editability while keeping the overall visual appearance con-
sistent with source.

Let Vl denote the value tensor of the masked editing path and
V r
the value tensor obtained from a parallel reference path that fol-
l
lows the same denoising process but without mask constraints at l-th

AdaIN(Vl, V r

l ) = σ(V r
l )

(cid:18) Vl − µ(Vl)
σ(Vl)

(cid:19)

+ µ(V r

l ),

(10)

and µ(·), σ(·) are the channel-wise mean and standard deviation.
This operation transfers the global feature statistics of the unmasked
stream into the masked editing branch, enriching the semantic con-
text while preserving the spatial attention pattern dictated by the
mask.

To control the strength of this fusion, we leverage the adaptive

weight α:

α = β · (1 − t) · (cid:2)1 − γ · ( ¯∆ − η)(cid:3),
(11)
where ¯∆ is the mean magnitude of ¯S, which quantifies the over-
all discrepancy between source and target prompts. β is the base
strength. γ, η control sensitivity and neutral threshold. We clip α to
[0, 1] for valid interpolation. This adaptive design ensures that DAM
injects global statistics strengthening detail recovery when prompts
are close and restraining fusion when large semantic changes are re-
quired.

4. EXPERIMENTAL RESULTS

4.1. Experimental Settings

Dataset Details. We evaluate our method on PIE-Bench [28], which
is a comprehensive benchmark containing 700 images across di-
verse scenes and editing categories. Each editing instance consists
of a source image with its corresponding source prompt and a tar-
get prompt, enabling systematic assessment of editing fidelity and
controllability.
Implementation Details. We adopt Flux [8] as rectified flow back-
bone. Following [23], we set the total timestep to 28, with source and
target guidance values of 1.5 and 5.5, respectively. The hyperparam-
eters are set as follows: intermediate timestep T ′ = 0.89; transition

RemovetheglassesSource ImageMasaCtrlFireFlowLOCATEditRF-Solver-EditAdd a birdMake parrots kiss each otherFlowEditOursTable 2. Quantitative effect of adaptive soft mask on editing perfor-
mance.
Method

Background Preservation
LPIPS×102 ↓ MSE×102 ↓

Structure
Distance×103 ↓
22.80
15.02

PSNR ↑
23.8565
25.9888

W/o Soft Mask
W/ Soft Mask

SSIM×102 ↑
86.94
91.15

CLIP Similariy
Whole ↑
25.5106
25.5197

8.12
4.95

0.63
0.46

Fig. 5. Visualization of semantic discrepancy map and soft mask.

Fig. 4. Comparison of editing results with binary mask vs. soft
mask.

band width dmax = 3; boundary sharpness k = 5; smoothness-
fidelity trade-off λ = 50; base fusion strength β = 0.1; disparity
sensitivity γ = 0.5; and neutral threshold η = 0.5. All experiments
are conducted on an NVIDIA 5880 GPU with 48 GB memory.
Evaluation Metrics. Following previous studies [17, 18, 28], we
employ CLIP-T [29], PSNR, LPIPS [30], MSE, SSIM [31], and
structure distance [32] for evaluation. Specifically, CLIP-T assesses
alignment between the edited image and the target prompt, while
other metrics evaluate content preservation of preserved regions by
comparing the edited image with the source image.

4.2. Comparison with State-of-the-art Methods

Text-Guided Image Editing. We compare our FusionEdit with
recent state-of-the-art approaches for text-guided image editing.
Quantitative results, shown in Table 1, indicate that our method
achieves excellent performance across most metrics. This highlights
the effectiveness of our soft fusion strategy and disparity-aware at-
tention modulation. Notably, while DCEdit [18] explicitly utilizes
additional blend words as input, FusionEdit surpasses it without
requiring extra supervision. Qualitative results in Fig. 2 further con-
firm these findings: FusionEdit achieves higher semantic accuracy in
editing regions while better preserving background fidelity, leading
to more natural and coherent results.
User Study. To complement quantitative evaluation, we conduct
a user study assessing the perceptual quality of FusionEdit against
competing methods. A total of 50 participants were presented with
the source image, source prompt, and target prompt, together with
editing results from different methods displayed in randomized or-
der. For each case, participants were asked to select the most visu-
ally satisfactory result, with a “Not Sure” option provided to avoid
forced choices. Each participant evaluated approximately 10 sets.
As shown in Fig. 3, FusionEdit receives the highest preference rate.

4.3. Ablation Study

Effect of Adaptive Soft Mask. FusionEdit generates an adaptive
soft mask to localize editing regions while ensuring smooth spatial
transitions. As shown in Table 2, removing the mask results in a sig-
nificant performance drop, particularly in background preservation
metrics, highlighting the importance of spatial guidance.

We further compare our adaptive soft mask with a binary mask
in Fig. 4. While binary masks can preserve background regions,

Fig. 6. Effect of disparity-aware attention modulation (DAM).

they often produce artifacts near editing boundaries, such as resid-
In
ual structures from the source image that remain unmodified.
contrast, our adaptive soft mask achieves better results by enabling
gradual boundary transitions and precise localization, leading to co-
herent and artifact-free edits.
Visualization of Semantic Discrepancy Map and Soft Mask. The
semantic discrepancy map, derived from the difference between
target- and source-conditioned velocity fields, guides the construc-
tion of the adaptive soft mask. As shown in Fig. 5, the discrepancy
map reliably highlights the regions requiring modification with-
out relying on external cues. After refinement, the resulting soft
mask produces smooth boundary transitions, mitigating artifacts and
leading to high-quality editing results.
Effect of Disparity-Aware Attention Modulation (DAM). DAM
transfers global appearance statistics from unmasked path into the
editing path, enhancing editability and preserving global semantics.
As illustrated in Fig. 6, removing DAM leads to restricted and incon-
sistent edits due to the suppression of cross-region cues by masking.
With DAM, editing becomes semantically accurate while preserving
global coherence with the source, validating its effectiveness.

5. CONCLUSION

In this paper, we propose FusionEdit, a novel training-free frame-
work for text-guided image editing with precision and controllabil-
ity. By quantifying semantic discrepancies between source and tar-
get prompts, FusionEdit localizes editing and preserved regions. A
distance-aware latent fusion with total variation regularization en-
sures smooth transitions across region boundaries. Furthermore, Fu-
sionEdit designs AdaIN-based attention modulation to enhance edit-
ing consistency and preserve global semantics. Experiments demon-
strate that FusionEdit outperforms state-of-the-art methods, achiev-
ing faithful preservation in preserved regions and precise alignment
with the target prompt in editing regions.

Tulip →LionCat →DogCabin →CarHorse →ZebraSource ImageBinaryMask Soft MaskSource ImageBinary MaskSoft MaskSource ImageSemantic Discrepancy MapSoft MaskEdited ResultEdited ResultReplace the goat with a horseSource ImageSoft MaskSemantic Discrepancy MapChange the expression on face from laughing to angryChange the cabin's color to goldenChange the ducks from rubber ones to plush onesMake the red squirrel reading a bookRemove the bat from the sceneChange the cat's eyes from open to closeChange the color of the hair from brown to blueRemove the balls from the kitten's playtimeMake the weather sunnySource ImageW/o DAMW/ DAMSource ImageW/o DAMW/ DAM6. ACKNOWLEDGMENTS

This work was supported by Guangdong Basic and Applied Basic Research
Foundation under grants 2024A1515140109 and 2023A1515110695.

7. REFERENCES

[1] Jiancheng Huang, Yifan Liu, Jiaxi Lv, and Shifeng Chen, “Entwined
Inversion: Tune-free inversion for real image faithful reconstruction
and editing,” in IEEE International Conference on Acoustics, Speech
and Signal Processing, 2024, pp. 2920–2924.

[2] Zechao Zhan, Dehong Gao, Jinxia Zhang, Jiale Huang, Yang Hu, and
Xin Wang, “MADiff: Text-guided fashion image editing with mask
prediction and attention-enhanced diffusion,” in IEEE International
Conference on Acoustics, Speech and Signal Processing, 2025, pp. 1–
5.

[3] Julia K. Lau, Rapha¨el C.-W. Phan, Sailaja Rajanala, Ingemar J. Cox,
and Arghya Pal, “GENIE: Socially unbiased generative text-to-image
editing,” in IEEE International Conference on Acoustics, Speech and
Signal Processing, 2025, pp. 1–5.

[4] Yi Huang, Jiancheng Huang, Yifan Liu, Mingfu Yan, Jiaxi Lv,
Jianzhuang Liu, Wei Xiong, He Zhang, Liangliang Cao, and Shifeng
Chen, “Diffusion model-based image editing: A survey,” IEEE Trans-
actions on Pattern Analysis and Machine Intelligence, 2025.

[5] Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser,
and Bj¨orn Ommer, “High-resolution image synthesis with latent dif-
fusion models,” in Proceedings of the IEEE Conference on Computer
Vision and Pattern Recognition, 2022, pp. 10684–10695.

[6] Chitwan Saharia, William Chan, Saurabh Saxena, Lala Li, Jay Whang,
Emily L Denton, Kamyar Ghasemipour, Raphael Gontijo Lopes, Burcu
Karagol Ayan, Tim Salimans, et al., “Photorealistic text-to-image diffu-
sion models with deep language understanding,” in Advances in Neural
Information Processing Systems, 2022, pp. 36479–36494.

[7] William Peebles and Saining Xie,

“Scalable diffusion models with
transformers,” in Proceedings of the IEEE International Conference
on Computer Vision, 2023, pp. 4195–4205.

[8] Black

“Flux,”
black-forest-labs/flux, 2024.

Forest Labs,

https://github.com/

[9] Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari,
Jonas M¨uller, Harry Saini, Yam Levi, Dominik Lorenz, Axel Sauer,
Frederic Boesel, et al., “Scaling rectified flow transformers for high-
resolution image synthesis,” in International Conference on Machine
Learning, 2024, pp. 12606–12633.

[10] Amir Hertz, Ron Mokady, Jay Tenenbaum, Kfir Aberman, Yael Pritch,
and Daniel Cohen-or, “Prompt-to-prompt image editing with cross-
attention control,” in International Conference on Learning Represen-
tations, 2023.

[11] Tianrui Zhu, Shiyi Zhang, Jiawei Shao, and Yansong Tang,

“KV-
EDIT: Training-free image editing for precise background preserva-
tion,” arXiv preprint arXiv:2502.17363, 2025.

[12] Jiangshan Wang, Junfu Pu, Zhongang Qi, Jiayi Guo, Yue Ma, Nisha
Huang, Yuxin Chen, Xiu Li, and Ying Shan, “Taming rectified flow
for inversion and editing,” in International Conference on Machine
Learning, 2025, pp. 1–11.

[13] Litu Rout, Yujia Chen, Nataniel Ruiz, Constantine Caramanis, Sanjay
Shakkottai, and Wen-Sheng Chu, “Semantic image inversion and edit-
ing using rectified stochastic differential equations,” in International
Conference on Learning Representations, 2025, pp. 1–14.

[14] Narek Tumanyan, Michal Geyer, Shai Bagon, and Tali Dekel, “Plug-
and-play diffusion features for text-driven image-to-image translation,”
in Proceedings of the IEEE Conference on Computer Vision and Pattern
Recognition, 2023, pp. 1921–1930.

[15] Yusuf Dalva, Kavana Venkatesh, and Pinar Yanardag, “FluxSpace: Dis-
entangled semantic editing in rectified flow transformers,” in Proceed-
ings of the IEEE Conference on Computer Vision and Pattern Recogni-
tion, 2025.

[16] Mingdeng Cao, Xintao Wang, Zhongang Qi, Ying Shan, Xiaohu Qie,
and Yinqiang Zheng,
“MasaCtrl: Tuning-free mutual self-attention
control for consistent image synthesis and editing,” in Proceedings
of the IEEE International Conference on Computer Vision, 2023, pp.
22560–22570.

[17] Achint Soni, Meet Soni, and Sirisha Rambhatla, “LOCATEdit: Graph
laplacian optimized cross attention for localized text-guided image edit-
ing,” arXiv preprint arXiv:2503.21541, 2025.

[18] Yihan Hu, Jianing Peng, Yiheng Lin, Ting Liu, Xiaochao Qu, Lu-
oqi Liu, Yao Zhao, and Yunchao Wei,
“DCEdit: Dual-level con-
trolled image editing via precisely localized semantics,” arXiv preprint
arXiv:2503.16795, 2025.

[19] Artur Shagidanov, Hayk Poghosyan, Xinyu Gong, Zhangyang Wang,
Shant Navasardyan, and Humphrey Shi, “Grounded-Instruct-Pix2Pix:
Improving instruction based image editing with automatic target
grounding,” in IEEE International Conference on Acoustics, Speech
and Signal Processing, 2024, pp. 6585–6589.

[20] Kunal Swami, Raghu Chittersu, Pranav Adlinge, Rajeev Irny,
Shashavali Doodekula, and Alok Shukla,
“PromptArtisan: Multi-
instruction image editing in single pass with complete attention con-
trol,” in IEEE International Conference on Acoustics, Speech and Sig-
nal Processing, 2025, pp. 1–5.

[21] Xun Huang and Serge Belongie, “Arbitrary style transfer in real-time
with adaptive instance normalization,” in Proceedings of the IEEE In-
ternational Conference on Computer Vision, 2017, pp. 1501–1510.
[22] Xingchao Liu, Chengyue Gong, and Qiang Liu, “Flow straight and
fast: Learning to generate and transfer data with rectified flow,” in
International Conference on Learning Representations, 2023, pp. 1–
15.

[23] Vladimir Kulikov, Matan Kleiner, Inbar Huberman-Spiegelglas, and
Tomer Michaeli, “FlowEdit: Inversion-free text-based editing using
pre-trained flow models,” Proceedings of the IEEE International Con-
ference on Computer Vision, 2025.

[24] Jeongsol Kim, Yeobin Hong, Jonghyun Park, and Jong Chul Ye,
“FlowAlign: Trajectory-regularized, inversion-free flow-based image
editing,” arXiv preprint arXiv:2505.23145, 2025.

[25] Chenxi Xie, Minghan Li, Shuai Li, Yuhui Wu, Qiaosi Yi, and Lei
Zhang, “DNAEdit: Direct noise alignment for text-guided rectified
flow editing,” arXiv preprint arXiv:2506.01430, 2025.

[26] Sihan Xu, Yidong Huang, Jiayi Pan, Ziqiao Ma, and Joyce Chai,
“Inversion-free image editing with language-guided diffusion models,”
in Proceedings of the IEEE International Conference on Computer Vi-
sion, 2024, pp. 9452–9461.

[27] Yingying Deng, Xiangyu He, Changwang Mei, Peisong Wang, and Fan
Tang, “FireFlow: Fast inversion of rectified flow for image semantic
editing,” in International Conference on Machine Learning, 2025, pp.
1–10.

[28] Xuan Ju, Ailing Zeng, Yuxuan Bian, Shaoteng Liu, and Qiang Xu,
“PnP Inversion: Boosting diffusion-based editing with 3 lines of code,”
in International Conference on Learning Representations, 2024, pp. 1–
13.

[29] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh,
Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela
Mishkin, Jack Clark, et al., “Learning transferable visual models from
natural language supervision,” in International Conference on Machine
Learning, 2021, pp. 8748–8763.

[30] Richard Zhang, Phillip Isola, Alexei A Efros, Eli Shechtman, and
Oliver Wang, “The unreasonable effectiveness of deep features as a
perceptual metric,” in Proceedings of the IEEE Conference on Com-
puter Vision and Pattern Recognition, 2018, pp. 586–595.

[31] Zhou Wang, Alan C Bovik, Hamid R Sheikh, and Eero P Simoncelli,
“Image quality assessment: from error visibility to structural similar-
ity,” IEEE transactions on image processing, pp. 600–612, 2004.
[32] Narek Tumanyan, Omer Bar-Tal, Shai Bagon, and Tali Dekel, “Splicing
vit features for semantic appearance transfer,” in Proceedings of the
IEEE Conference on Computer Vision and Pattern Recognition, 2022,
pp. 10748–10757.

