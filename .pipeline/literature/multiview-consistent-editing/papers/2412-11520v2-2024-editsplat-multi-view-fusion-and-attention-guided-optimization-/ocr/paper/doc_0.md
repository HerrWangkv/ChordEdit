5
2
0
2

r
p
A
7
1

]

V
C
.
s
c
[

2
v
0
2
5
1
1
.
2
1
4
2
:
v
i
X
r
a

EditSplat: Multi-View Fusion and Attention-Guided Optimization
for View-Consistent 3D Scene Editing with 3D Gaussian Splatting

Dong In Lee1 Hyeongcheol Park1

Jiyoung Seo1 Eunbyung Park2 Hyunje Park1

Ha Dam Baek1 Sangheon Shin3 Sangmin Kim3 Sangpil Kim1*

1Korea University

2Yonsei University

3Hanhwa Systems

Figure 1. Result of EditSplat. EditSplat enables flexible and high-quality editing of pre-trained 3D Gaussian Splatting models guided
solely by textual instructions. Through its design focused on multi-view consistency, efficient optimization, and precise semantic local
editing, Our approach demonstrates robust performance, producing realistic and fine-grained 3D scene modifications.

Abstract

Recent advancements in 3D editing have highlighted
the potential of text-driven methods in real-time, user-
friendly AR/VR applications. However, current methods
rely on 2D diffusion models without adequately consid-
ering multi-view information, resulting in multi-view in-
consistency. While 3D Gaussian Splatting (3DGS) signifi-
cantly improves rendering quality and speed, its 3D editing
process encounters difficulties with inefficient optimization,
as pre-trained Gaussians retain excessive source informa-
tion, hindering optimization. To address these limitations,
we propose EditSplat, a novel text-driven 3D scene edit-
ing framework that integrates Multi-view Fusion Guidance
(MFG) and Attention-Guided Trimming (AGT). Our MFG
ensures multi-view consistency by incorporating essential
multi-view information into the diffusion process, leverag-
ing classifier-free guidance from the text-to-image diffusion

*Corresponding author.

1

model and the geometric structure inherent to 3DGS. Ad-
ditionally, our AGT utilizes the explicit representation of
3DGS to selectively prune and optimize 3D Gaussians, en-
hancing optimization efficiency and enabling precise, se-
mantically rich local editing. Through extensive qualita-
tive and quantitative evaluations, EditSplat achieves state-
of-the-art performance, establishing a new benchmark for
text-driven 3D scene editing. Project website: https:
//kuai-lab.github.io/editsplat2024/

1. Introduction

Text-driven 3D scene editing, which enables manipulation
of 3D scenes using only text instructions, is gaining re-
search momentum. The goal is to edit 3D representations
accurately and efficiently through text prompts, facilitating
real-time, user-friendly 3D editing for film and game devel-
opment, digital content creation, or AR/VR applications.

InstructNeRF2NeRF (IN2N)

the
pipeline for text-driven 3D editing by leveraging 2D diffu-
sion model [41], such as InstructPix2Pix [4]. Subsequent

introduced

[12]

Source Views “face”“Make his face resemble that of a marble sculpture”“Turn him into a harry potter”“Make the bonsai snowy”“Change the bonsai flowers into autumn leaves”Source Views“bear statue”“Turn the bear statue into a polar bear”“Turn the bear statue into a wild boar”Source Views “lego bonsai” 
 
 
 
 
 
inspired by IN2N, iteratively
methods [9, 35, 51, 52],
edit rendered images while updating the underlying 3D
representation. However, these approaches independently
edit single views with 2D diffusion models, neglecting
multi-view consistency, as illustrated in Fig. 2-(a). More
recent methods [7, 8, 11] incorporate multi-view informa-
tion, but they lack a comprehensive strategy for consistent
view alignment. For example, [8, 11] use only a limited set
of key views, requiring additional diffusion passes or extra-
parameterized layers to integrate multi-view information.
Similarly, [7] trains a diffusion model to achieve multi-view
consistency, incurring high costs. Consequently, existing
methods still exhibit multi-view inconsistency, resulting
in noisy gradients that hinder optimization and produce
suboptimal outputs, such as minimal edits or blur outputs.

3D Gaussian Splatting (3DGS) [21] has emerged as a
foundational model in 3D representation, surpassing Neu-
ral Radiance Field (NeRF) [34] in rendering quality and
speed. Unlike NeRF’s implicit representations, 3DGS em-
ploys explicit anisotropic ellipsoids, enabling faster training
and high-quality reconstruction. However, editing a pre-
trained 3DGS model introduces inefficiency, as pre-trained
Gaussians tend to retain source visual and geometric details
excessively, impeding efficient convergence as illustrated in
Fig. 2-(b). This underscores the need to manage redundant
Gaussians for more effective optimization.

To tackle the limitations in both the multi-view inconsis-
tency and the optimization inefficiency of pre-trained Gaus-
sians in editing, we propose a novel 3D scene editing frame-
work, EditSplat. To ensure multi-view consistency be-
tween edited images, we propose a Multi-view Fusion Guid-
ance (MFG) method that ensures multi-view consistent
editing utilizing a 2D diffusion model and the geometric
structure inherent to 3DGS. Inspired by [7, 11], our method
projects initially edited multi-view images onto a target
view using 3DGS depth maps, enabling smooth blending
based on depth values across views to integrate multi-view
information. Leveraging classifier-free guidance in the text-
image diffusion process [4, 16], we carefully edit source
images based on text prompt by incorporating multi-view
fused images into the diffusion process, ensuring robust
alignment of edited images with multi-view details. To fur-
ther preserve source fidelity, we utilize the source images
as auxiliary guidance. By balancing guidance scores be-
tween multi-view fused images, source images, and text
prompts, our method enables the diffusion model to edit
source images to the multi-view-consistent outputs, align-
ing with essential multi-view information. Unlike iterative
editing approaches that require expensive optimization pro-
cesses during rendered image editing, our proposed Edit-
Splat edits source images directly, allowing for immediate
3DGS model optimization.

Additionally, we propose an Attention-Guided Trimming

Figure 2. Challenging cases. (a) Conventional 2D editing with-
out Multi-view Fusion Guidance (MFG) results in inconsistent
textures across different views (e.g., bear fur), whereas applying
MFG achieves consistent multi-view edits.
(b) Editing without
Attention-Guided Trimming (AGT) leads to inefficient optimiza-
tion, resulting in less edited regions (e.g., clown’s nose). AGT
effectively enhances optimization quality, producing richer colors.

(AGT) method to improve the optimization efficiency of
pre-trained Gaussians and enable semantically rich local
editing. Utilizing the explicit representation of 3DGS, we
assign attention weight to each Gaussian based on the atten-
tion map from the diffusion model. High attention weights
highlight semantically meaningful regions, indicating sub-
stantial visual and geometric changes required for effec-
tive edits. Thus, pre-trained Gaussians with high attention
weight generally need significant changes with the opti-
mization process and become redundant during the densi-
fication process as the number of Gaussians retaining ex-
cessive source information increases. To address this prob-
lem, we prune a suitable proportion of pre-trained Gaus-
sians with high attention weight before editing, allowing the
remaining Gaussians to achieve efficient densification and
In addition, we selectively optimize Gaus-
optimization.
sians with high attention weight, enabling semantic local
editing. Overall, the proposed AGT simplifies optimization
and improves semantic precision, enabling faster and more
efficient 3DGS editing.

We conduct extensive qualitative and quantitative exper-
iments to validate the high quality and effectiveness of Ed-
itSplat. Our key contributions are as follows:

• We propose a Multi-view Fusion Guidance (MFG)
method that integrates multi-view information into the
diffusion process to achieve robust alignment with multi-
view details, ensuring consistent multi-view editing.

• We introduce an Attention-Guided Trimming (AGT)
technique that prunes 3D Gaussians with high attention
weight and selectively optimizes them, enhancing opti-
mization efficiency and enabling semantic local editing.
• Through extensive qualitative and quantitative evalua-
tions, we demonstrate that EditSplat outperforms existing
methods in both performance and effectiveness.

2

(a). Multi-View Inconsistent2D Editing“Turn the bear statue into agrizzly bear”w/o MFGw/ MFG(b). Inefficient Optimization“Turn him into aclown”w/o AGTw/ AGTFigure 3. EditSplat Overview. EditSplat consists of two main methods: (1) Multi-view Fusion Guidance (MFG, Sec. 3.2), which aligns
multi-view information with text prompts and source images to ensure multi-view consistency; (2) Attention-Guided Trimming (AGT,
Sec. 3.3), which prunes pre-trained Gaussians for optimization efficiency and selectively optimizes Gaussians for semantic local editing.

2. Related Work

2D Image Editing. Despite advancements in 3D gener-
ative models [2, 6, 10, 20, 29, 32, 47, 55], their appli-
cation in 3D editing is constrained by limited 3D data
availability. To overcome this limitation, recent studies
have shifted towards leveraging large-scale 2D generative
models [17, 18, 37, 40, 44, 49], such as Text-to-Image
(T2I) diffusion models [41, 48, 54, 57], to enable more
flexible 3D editing. DreamBooth [43] proposes subject-
specific editing by fine-tuning the T2I diffusion model Ima-
gen [45]. Delta Denoising Score (DDS) [15] utilizes Score
Distillation Sampling (SDS) [38] for precise image mod-
ifications. Prompt-to-Prompt (P2P) [14] harnesses cross-
attention maps in the diffusion process for detailed edits. In-
structPix2Pix (IP2P) [4] enables instruction-driven editing
by fine-tuning Stable Diffusion [41] on a synthetic dataset
of image-text pairs generated using GPT-3 [5] and P2P [14].
Our EditSplat utilizes IP2P as a 2D image editor. Utilizing
its image guidance capability through classifier-free guid-
ance, EditSplat effectively integrates multi-view informa-
tion into the diffusion process, facilitating multi-view con-
sistent editing for enhancing 3D editing.
Text-driven 3D Scene Editing. Text-driven 3D scene
editing aims to modify 3D representations precisely and ef-
ficiently using textual instructions. Despite recent progress,
key challenges such as multi-view consistency, semantic lo-
calization, and optimization efficiency remain.

Recent advancements [26, 28, 36, 59] employ Score Dis-
tillation Sampling (SDS) [38], while iterative methods such
as InstructNerf2Nerf [12] and its extensions [9, 33, 35, 51,
52] repeatedly edit rendered images while optimizing the
underlying 3D representation. However, those works often
overlook multi-view information, leading to inconsistency.
Recent methods explicitly addressing multi-view consis-
tency, VICA-NeRF [11] and ConsistDreamer [7], employ
view projection strategies but suffer from noisy projection
outputs and computational overhead due to additional diffu-

sion steps [11] or extensive U-Net [42] training [7]. Other
approaches [8, 19] utilize the epipolar lines, though they
still struggle to preserve fine-grained details. Moreover,
3DEgo [23] employs classifier-free guidance with IP2P [4],
but its requirement for guidance from all frames in single-
view edits inevitably results in inconsistencies due to mis-
alignment viewpoint.

Furthermore, most existing methods [8, 9, 11, 23, 52]
rely on binary masks from the source image to localize the
editing area, which constrains edits and overlooks semantic
information when the target object is not clearly defined.

For multi-view consistency, we introduce a Multi-view
Fusion Guidance (MFG) involving sequential projection
and blending, avoiding noise issues and the additional train-
ing [7] or diffusion refinement [11]. Regarding semantic
localization, inspired by DreamEditor [59], EditSplat ex-
plicitly assigns attention maps to 3D Gaussians, achieving
higher semantic precision without binary mask constraints.
Additionally, as far as we know, we are the first to address
the optimization inefficiency inherent in pre-trained 3DGS
models by strategically pruning 3D Gaussians, enhancing
both densification and optimization efficiency.

3. Method

We propose a novel 3D editing framework, EditSplat,
(i)
carefully designed to achieve three key objectives:
multi-view consistent editing, (ii) efficient optimization,
and (iii) semantically rich local editing. To meet these
goals, we introduce Multi-view Fusion Guidance (MFG)
and Attention-Guided Trimming (AGT). MFG incorporates
essential multi-view information into the diffusion model to
ensure multi-view consistency. In AGT, attention weights
from the diffusion model are explicitly assigned to each
Gaussian in 3D Gaussian Splatting (3DGS). This enables
efficient convergence by pruning Gaussians with high at-
tention weight and selectively optimizing them for seman-
tic local editing. The overall pipeline is shown in Fig. 3.

3

Source Images“Turn the bear statue into a grizzly bear”Text Prompt…Multi-View ConsistencyPruningAttention-Weighted Pre-trained 3D-GSAttention-Guided Trimmed 3D-GSAttention WeightHL…Cross-Attention MapsDepth-based BlendingFilteringMulti-View Fused ImagesMulti-View FusionBackground RefinementAttention WeightingAttention Guided TrimmingScoringSAMAdjacent-View SelectionDiffusionNetwork…UnconditionedSource GuidanceMulti-View Fusion Guidance Noise SpaceMulti-ViewGuidanceText PromptGuidanceImage RewardDensification Direct Optimization2D-Edited Imageswith tialEdited ImagesIniFigure 4. Qualitative Comparison. EditSplat provides more intense and precise editing compared to other baselines. The leftmost column
shows source images, while the right columns show rendering images from edited 3DGS. In each corner of the images, we include different
views of the corresponding image to compare multi-view consistency. Note that our EditSplat outperforms both local and global editing.

In the following sections, we provide a review of 3DGS and
classifier-free guidance in Sec. 3.1, followed by our primary
methods: MFG in Sec. 3.2 and AGT in Sec. 3.3.

3.1. Preliminaries
3D Gaussian Splatting.
3D Gaussian Splatting [22] is
an explicit 3D scene representation using anisotropic Gaus-
sians to model complex structures. A set of 3D Gaussians
G represents the scene, where each 3D Gaussian g ∈ G is
defined by a center µ ∈ R3, a covariance matrix Σ ∈ R3×3,
spherical harmonic coefficients f ∈ Rk (with k indicating
the degrees of freedom), and opacity σ ∈ R. The covariance
matrix Σ is composed of a rotation matrix R and a scaling
matrix S as Σ = RSST RT . For rendering, a 3D Gaussian
function is defined as

g(x; µ, Σ) = e− 1

2 (x−µ)T Σ−1(x−µ).

(1)

Each 3D Gaussian g is projected into a 2D image space us-
ing a world-to-image projective transform, with its Jacobian
evaluated at µ. The final color of each pixel is calculated by
blending contributions from Gaussians along a ray:

C =

(cid:88)

i∈N

i−1
(cid:89)

ciαi

(1 − αj),

j=1

(2)

where blending weight αi ∈ R is defined as the density
value of g multiplied by σ, and c ∈ R3 is color of the Gaus-
sian. This tile-based approach supports real-time rendering,
with Gaussian parameters µ, Σ, f , and σ optimized to rep-
resent scenes accurately through photometric loss.

Classifier-free Guidance. Classifier-free diffusion guid-
ance [16] improves the alignment between generated out-
puts and conditioning prompts in tasks, such as image- or

4

SourceOursGaussianEditorDGEGaussCtrl“Make the bonsai snowy”“Turn the ground into a Namibian desert”“Turn him into a Minecraft character”“Make it autumn”“Make his face resemble that of a marble sculpture”text-conditional image generation by guiding sampling to-
ward regions where the implicit classifier pθ(h|zt) assigns
high probability to the target condition h. In models with
multiple guidance inputs, such as InstructPix2Pix [4] (IP2P)
used in our approach, the score network ϵθ(zt, hI , hT ) in-
corporates both an input image hI and a text instruction hT
for guide generation. Here, zt denotes the latent representa-
tion of the input image at timestep t with added noise, and
ϵθ represents the noise prediction network (e.g., U-net [42]).
To control the influence of each conditioning, guidance
scales sI and sT are introduced, adjusting the extent to
which the generated outputs align with the input image and
text instruction. The guided prediction ˜ϵθ is defined as:

˜ϵθ(zt, hI , hT ) = ϵθ(zt, ∅, ∅)

+ sI (ϵθ(zt, hI , ∅) − ϵθ(zt, ∅, ∅))
+ sT (ϵθ(zt, hI , hT ) − ϵθ(zt, hI , ∅)),

(3)

where sI and sT modulate the influence of the image con-
dition hI and text instruction hT . This balances conditioned
and unconditioned score estimates to guide generation, pri-
oritizing one or both types of conditioning.

3.2. Multi-View Fusion Guidance (MFG)

Recent studies [8, 9, 11, 12, 52] struggle with consistent
editing across views due to limited consideration of multi-
view information, resulting in multi-view inconsistency that
causes minimal edits or blurriness. To overcome this chal-
lenge, we focus on integrating essential multi-view details
into the 2D diffusion model, enabling consistent editing.

Multi-View Fusion. We first edit the whole source images
using the diffusion model. Inspired by [7, 11], we incorpo-
rate multi-view information by projecting and blending the
initially edited multi-view images onto each target view us-
ing depth maps from 3DGS. To enhance output quality, we
rank these images using ImageReward [53], which scores
fidelity and text alignment based on human feedback. Since
some initial edits are generally misaligned, we exclude the
bottom 15% of low-scoring images from projection.

For the multi-view projection process, we select the top
5 adjacent views, prioritizing them based on their proxim-
ity to the target view, determined by camera position and
orientation in world coordinates. To manage overlapping
pixels across multiple views, we implement an iterative al-
pha blending strategy guided by depth values. Starting from
the farthest pixel (i.e., highest depth value), pixel pairs are
blended iteratively in decreasing depth order. The final pixel
color is determined by aligning and unprojecting the multi-
view images into 3D space using depth maps and camera
parameters, followed by reprojecting onto the target view to
resolve overlapping pixel contributions. This approach en-
sures that each target view captures comprehensive details
shared across multiple views. To handle sparse background
regions and achieve seamless integration, we refine these

areas using SAM [25] to fill them with source content. This
sequential multi-view fusion strategy enriches each target
view with consistent and detailed information, reinforcing
alignment and coherence across all views. The resulting
multi-view fusion image hM for each target view serves
as an essential input for subsequent editing processes, inte-
grating comprehensive visual and geometric details shared
across the views. Note that further details are provided in
the supplementary material.

Alignment with Multi-View Information. To effectively
integrate multi-view fusion information into the diffusion
process and edit source images without additional train-
ing [7], extra-parameterized layers [8], or repeated diffu-
sion passes [11], we leverage classifier-free guidance. This
allows the direct incorporation of multi-view fusion details
into the diffusion process. According to Liu et al. [31], a
conditional diffusion model can combine score estimates
from multiple conditioning values. Building on this, we
adapt this approach, facilitating the implicit classifier pθ
to assign high probabilities to multi-view fused visual fea-
tures, color consistency, and structural properties. This en-
sures the edited images maintain a strong alignment with
multi-view fused images throughout the editing process.

Specifically, we provide the multi-view fusion image hM
as a guidance conditioning during source image editing.
This enhances alignment with multi-view details, ensuring
multi-view consistent editing. To maintain source fidelity,
we include the original source image hS as auxiliary guid-
ance, preserving its content. Our guided score prediction ˜ϵθ
is defined as follows:

˜ϵθ (zt, hS, hT , hM ) = ϵθ (zt, ∅, ∅)

+ sT (ϵθ (zt, hM , hT ) − ϵθ (zt, hM , ∅))
+ sM (ϵθ (zt, hM , ∅) − ϵθ (zt, ∅, ∅))
+ sS (ϵθ (zt, hS, ∅) − ϵθ (zt, ∅, ∅)) ,

(4)
where hM , hS, and hT correspond to the multi-view fusion
image, source image, and text prompt, respectively. Each
guidance input is modulated by its respective scale factor:
sM for Multi-view Fusion Guidance, sS for the source im-
age, and sT for the text prompt.

Our method efficiently directs the diffusion process to-
ward generating outputs that achieve seamless multi-view
consistency, including multi-view fusion images’ texture,
color, geometric, and source images. By balancing guid-
ance scores between sM , source images sS, and text
prompts sT , our approach enables the diffusion model
to align edits with essential multi-view information and
generate consistent outputs. Unlike iterative editing ap-
proaches [9, 12, 51, 52] that iteratively edit rendered im-
ages while updating the underlying 3D representation, our
approach directly edits the source image, ensuring precise
alignment with multi-view information and the text prompt.

5

3.3. Attention-Guided Trimming (AGT)

When editing a 3DGS, optimization inefficiency occurs as
pre-trained Gaussians tend to excessively retain source at-
tributes, obstructing effective optimization. Additionally,
previous methods [8, 9, 11, 52] using 2D binary masks
from SAM [25] for local editing often overlook semantic
regions, as these masks are extracted solely from the source
image rather than the edited output. This local editing issue
can lead to suboptimal results when the target object is not
clearly defined. These underlines the need to manage Gaus-
sians in editing. To improve efficiency and semantic local
editing, we trim Gaussians by pruning redundant Gaussians
and selectively optimizing those relevant, guided by atten-
tion maps from the diffusion model.

Attention Map. Attention maps from the text-to-image
diffusion U-Net’s cross-attention layers highlight regions
that require intensified focus for generation [14, 30], reveal-
ing the correlation between individual words and generated
, where Q is
image regions, computed as Softmax
the query matrix projected from the spatial features of the
noisy image with dimension q, and K is the key matrix pro-
jected from the textual embedding. In image editing diffu-
sion (IP2P), high attention weights similarly indicate areas
where edits should be concentrated, typically aligning with
regions of significant visual change.

(cid:16) QKT
√
q

(cid:17)

Attention Weighting 3D Gaussians. To assign atten-
tion weights to each pre-trained Gaussian, we first unpro-
ject multi-view-consistent cross-attention maps onto the 3D
Gaussians through inverse rendering [9]. These maps, re-
sized to rendering size using bilinear interpolation, corre-
spond to specific word tokens for the editing target in the
MFG editing process. Given the j-th Gaussian in the 3DGS,
we compute its cumulative attention weight wj by aggregat-
ing the attention map from each view v of all views V as:

wj =

1
v∈V |Sv,j|

(cid:80)

(cid:88)

(cid:88)

v∈V

s∈Sv,j

Softmax

(cid:19)

(cid:18) QvK T
√
q

s

, (5)

s

(cid:17)

where Sv,j denotes a set of indices of all attention weights
affected by the j-th Gaussian from the attention map for
(cid:16) QvKT
the v-th view. Softmax
∈ [0, 1] denotes an indi-
√
q
vidual attention weight at s from an attention map for the
v-th view. By aggregating attention weight across V , this
weighting mechanism ensures that each Gaussian reflects
the overall importance of multi-view attention maps, em-
phasizing regions that require pronounced geometrical or
visual changes during editing. Details on preparing the at-
tention map are in the supplementary material.

Trimming 3D Gaussians. After weighting attention map
to each Gaussian, we apply thresholding to obtain w′
j =
wj1{wj ≥ wthres} to exclude Gaussians with low attention

6

from the optimization by setting those gradients to zero, di-
recting updates solely toward Gaussians with high attention.
This selective optimization enhances precision by concen-
trating on semantically rich regions and aligning edits with
meaningful word-image correlations.

Pre-trained Gaussians with high attention weights hinder
optimization for editing, as these regions indicate areas re-
quiring substantial visual and geometric modifications. This
inefficiency is intensified as the number of Gaussians retain-
ing excessive source information increases during the den-
sification process.

To improve densification and optimization efficiency, we
prune an optimal proportion of Gaussians with high atten-
tion before training, focusing on essential areas for more
effective editing.

Gpruning = {gj | gj ∈ G, w′

j ≥ Top-k%(G)},

(6)

where Top-k%(G) returns the threshold weight for top k%
Gaussian and then Gpruning consists of Gaussians selected
for pruning, the top k% of Gaussians in G based on at-
tention weight w′
j. By removing Gpruning, this pruning step
eliminates redundant pre-trained Gaussians with high atten-
tion weight, allowing efficient densification and optimiza-
tion to concentrate on the remaining necessary Gaussians
and thereby enhancing overall efficiency.

Optimization for 3D Editing. Given the source Gaus-
sians trimmed by AGT, Gagt = G \ Gpruning, and its render-
ing function ˆIv, as well as the multi-view consistent edited
image I mf g
by MFG editing process, the final optimized
Gaussians Gedit is obtained by minimizing the editing loss
across all views V :

v

Gedit = arg min
Gagt

(cid:88)

v∈V

Ledit( ˆIv(Gagt), I mfg

v

),

(7)

where Ledit measures the discrepancy between rendered im-
age ˆIv(Gagt) and ˆI mf g
for each view v. We use combina-
tion of LPIPS [58] and L1 loss, weighted at a 1:1 ratio, as
commonly empolyed in 3D scene editing task [12].

v

4. Experiments

4.1. Implementation Details

Our EditSplat is built upon vanilla 3DGS [21] using Py-
Torch. We use InstructPix2Pix [4] (IP2P) as a 2D editor
with our proposed MFG, as described in 3.2. To validate
the 3D scene editing performance of EditSplat, we collect 4
scenes from IN2N [12], one scene from BlendedMVS [56],
and 3 scenes from Mip-NeRF360 [3], covering datasets
utilized in previous studies, including complex real-world
large 360° scenes. All experiments are conducted on a sin-
gle RTX A6000 GPU. The complete editing process takes
approximately 6 minutes for the “Face” scene in IN2N.

Figure 5. MFG ablation. The top row shows the results of 2D editing with and without MFG. With MFG, the 2D diffusion model produces
multi-view-consistent results. In the bottom row, we have images rendered from edited 3DGS based on the above images. Editing 3DGS
with view-consistent images results in clear outputs with high fidelity, while other cases produce inconsistent results with low fidelity.

Hyperparameters All experiments are conducted with
fixed hyperparameters across all scenes and prompts, ex-
cept for the number of epochs (ranging from 5 to 10). For a
fair comparison with baseline methods such as GaussianEd-
itor [9] and DGE [8], which adopt the IP2P [4] and set to
sT = 7.5, sI = 1.5, we set the guidance scales of MFG
to sT = 7.5, sM = 1.0, and sS = 0.5. Specifically, we
matched the text guidance scale sT with the baselines and
adjusted the image guidance scales such that the sum of sM
and sS equals sI , ensuring comparable experimental condi-
tions. In AGT, the threshold value for localization wthres is
set to 0.1, and the pruning proportion k is 0.15.

4.2. Baselines

We mainly compare EditSplat with the current state-of-
the-art methods that are based on 3DGS like ours: Gaus-
sianEditor [9], GaussCtrl [52], and DGE [8]. Although
both GaussianEditor and DGE employ IP2P as we do,
with instruction-based prompts, GaussCtrl utilizes Control-
Net [57], which uses description-like prompts. To en-
sure a fair comparison, we generate the source scene de-
scriptions to reproduce GaussCtrl’s input conditions. Since
these baselines represent the current leading approaches and
provide a comprehensive benchmark in 3DGS-based text-
driven 3D scene editing, we evaluate the performance of
EditSplat in comparison with them.

4.3. Qualitative Comparisons

Fig. 1 illustrates EditSplat’s ability to achieve multi-view
consistent editing and elaborate optimization for 3D scene
editing. In the first row, EditSplat modifies objects in a 360°
scene according to the text prompt, maintaining consistent
textures for both “wild boar” and “polar bear” across differ-
ent views. The second row shows EditSplat transforming
a man’s face into “Harry Potter” and a “marble sculpture”
with consistent results, despite the geometric complexity of
facial features. In the third row, EditSplat demonstrates pre-
cise editing of intricate objects, accurately altering leaves by
effectively optimizing Gaussians in targeted regions.

In Fig. 4, we compare EditSplat with recent editing base-

lines. Most baselines suffer from suboptimal visual changes
or blurring artifacts in rendered images due to multi-view
inconsistency of 2D-edited images.
In comparison, it is
clear that our method gives more pronounced edited results,
closely aligning with the given text prompt.

Notably, in the fourth row, prompted by “Turn him into
a Minecraft character,” GaussianEditor yields minimal edits
with artifacts in the facial region, while DGE and GaussC-
trl produce blurry and suboptimal results, respectively. In
contrast, our method produces clear outputs, achieving a
more authentic Minecraft-like appearance. This highlights
that our MFG is more effective guidance for diffusion than
depth-based conditioning in GaussCtrl, epipolar constraints
in DGE, or iterative dataset updating in GaussianEditor.

Additionally, EditSplat demonstrates superior perfor-
mance in global transformations and localized editing for
large real-world scenes. Specifically, in the last row with
the prompt “Make it autumn,” other methods fail to pre-
serve the original table color, whereas our method maintains
the table’s color while effectively modifying the surround-
ing foliage. This effectiveness arises from AGT’s selective
optimization of Gaussians based on the semantics of the at-
tention map corresponding to the prompt token “autumn,”
enabling precise and context-aware semantic localization.

4.4. Quantitative Comparisons

Despite the subjective nature of 3D scene generation and
editing, we adhere to established practices [8, 9, 13, 26,
36, 51, 52] by employing CLIP [39] for quantitative eval-
uation. Our comparison metrics include two types of CLIP
scores. CLIP text-image directional similarity captures the
alignment between changes in text captions and the corre-
sponding changes between rendered and source images in
CLIP space. Meanwhile, CLIP text-image similarity mea-
sures the alignment between the CLIP embeddings of the
target text and the rendered images. In addition, we per-
form user study based on human preference. The user study
was conducted with 100 participants via Amazon Mechani-
cal Turk [1]. All of our metrics are evaluated under 8 scenes
with 2 prompts each to ensure fair comparison and diverse

7

View-Inconsistent Images (w/o MFG)“Turn him into a Steve Jobs”View-Consistent Images (w/ MFG)View-Consistent Images (w/ MFG)“Turn him into a Vincent Van Gogh”View-Inconsistent Images (w/o MFG)Rendered Images2D-Edited ImagesSource ViewsMethod

GaussianEditor [9]
GaussCtrl [52]
DGE [8]

CLIPdir
0.0923
0.0979
0.1222

CLIPsim
0.2243
0.2336
0.2394

EditSplat (Ours)

0.1431

0.2531

User Study

0.1643
0.1987
0.2143

0.4227

Table 1. Quantitative Comparison. CLIPdir: CLIP text-image
direction similarity; CLIPsim: CLIP text-image similarity. User
study conducted to evaluate human preference.

feedback. As shown in Table 1, EditSplat achieves the high-
est scores across all categories, demonstrating superior per-
formance. This demonstrates that EditSplat yields results
that most closely align with the text prompt while achieving
the highest human perceptual quality. Details are provided
in the supplementary materials.

4.5. Ablation Study

To demonstrate the effectiveness of our proposed compo-
nents: Multi-view Fusion Guidance (MFG) and Attention-
Guided Trimming (AGT), we conducted an ablation study.
Multi-View Fusion Guidance (MFG). Fig. 2-(a) illus-
trates the impact of MFG on rendered results from edited
3DGS. MFG integrates multi-view information from edited
outputs and provides this guidance to the diffusion process,
facilitating consistent 2D edits that contribute to reliable 3D
editing. Without MFG, inconsistent 2D edits lead to sub-
optimal outcomes, such as blurring, artifacts, and minimal
visual changes in the rendered 3DGS images.

For example, as shown in Fig. 5, when prompted with
“Turn him into a Steve Jobs” and “Turn him into a Vincent
Van Gogh,” editing without MFG results in minimal visual
changes or blurriness and artifacts. Conversely, using MFG
produces consistent final renderings that accurately reflect
the intended 2D edits, underscoring the importance of MFG
in achieving high-quality 3D scene editing.
Attention-Guided Trimming (AGT).
In Fig. 2-(b), we
demonstrate AGT’s effectiveness in handling significant ge-
ometric transformations, such as reshaping the man’s nose
into a circular red clown nose. Applying AGT results in
a deeper red nose, showcasing its capability for substantial
visual and geometric modifications.

At the top-right of 2D edited images in Fig. 6, the cross-
attention map highlights the head region (in yellow) with
high attention weights, indicating areas that require con-
siderable visual and geometric adjustments. Without AGT,
pre-trained Gaussians retaining excessive source informa-
tion persist in these high-attention regions, hindering con-
vergence and leading to suboptimal 3D edits with remnants
of the original face shape and artifacts, particularly around
the nose. In contrast, AGT prunes these redundant Gaus-
sians, aligning the 3D scene more closely with the editing
guidance. This results in rendered images where the face
undergoes precise geometric changes that align with the 2D
edits, such as transforming into a “mannequin.”

Figure 6. AGT ablation. With our proposed AGT, rendered im-
ages from edited 3DGS have more significant geometric changes,
while others fail. As a result, the outcome aligns more closely with
the desired 2D-edited images.

Moreover, without AGT, local editing lacks control,
leading to unintended editing in non-target areas (e.g., the
clown’s jacket in Fig. 2-(b) and the background in Fig. 6).
With AGT, Gaussians with high attention weights are se-
lectively optimized, while those with low attention are ex-
cluded, ensuring precise local edits.

5. Conclusion

We introduce EditSplat, a robust 3D scene editing frame-
work comprising Multi-view Fusion Guidance (MFG) and
Attention-Guided Trimming (AGT). MFG addresses the
critical challenge of achieving multi-view consistency,
which often results in suboptimal outputs such as minimal
edits or blurred results. By integrating critical multi-view
information into the diffusion process, MFG ensures con-
sistent and precise edits across different viewpoints, facil-
itating editing of source images and direct optimization of
the 3D Gaussian Splatting model, unlike iterative editing
approaches. AGT enhances optimization efficiency and en-
ables precise and semantically rich local editing by pruning
pre-trained Gaussians and selectively optimizing those rel-
evant. Extensive evaluations of various complex real-world
scenes demonstrate that EditSplat achieves state-of-the-art
performance existing methods, setting a new benchmark for
text-driven 3D scene editing.

Limitations. EditSplat relies on the quality of 2D diffu-
sion models [4] and the depth maps rendered by 3DGS [21].
Current 2D diffusion models may struggle with complex or
nuanced prompts, potentially limiting the effectiveness of
3D editing guidance. Additionally, the rendering and depth
map quality of 3DGS are still developing, which can affect
the projection process in MFG. We expect that advance-
ments in both 2D diffusion models and 3DGS will enhance
the robustness and precision of our framework.

8

person30000 x161 x201x[37][208] “Turn him into a mannequin”img11,. [44][239]Rendered Images (w/o AGT) Rendered Images (w/ AGT)Source Views2D-Edited ImagesAcknowledgements

- Grant

This research was supported by Korea Research In-
stitute for defense Technology planning and advance-
ment
funded by Defense Acquisition Pro-
gram Administration(DAPA)((KRIT-CT-23-021), 90%),
the Ministry of Science and ICT (MSIT) of Korea, un-
der the National Research Foundation (NRF) grant (RS-
2024-00337548, 5%; RS-2025-00521602, 1%), the Cul-
ture, Sports and Tourism R&D Program through the Korea
Creative Content Agency grant funded by the Ministry of
Culture, Sports and Tourism in 2024 (International Collabo-
rative Research and Global Talent Development for the De-
velopment of Copyright Management and Protection Tech-
nologies for Generative AI, RS-2024-00345025, 3%), In-
stitute of Information & communications Technology Plan-
ning & Evaluation (IITP) grant funded by the Korea gov-
ernment(MSIT) (No. RS-2019-II190079, Artificial Intel-
ligence Graduate School Program(Korea University), 1%),
and Artificial intelligence industrial convergence cluster de-
velopment project funded by the Ministry of Science and
ICT(MSIT, Korea)&Gwangju Metropolitan City.

References

[1] Amazon mechanical turk. https://www.mturk.com/,

2005. 7, 6

[2] Titas Anciukeviˇcius, Zexiang Xu, Matthew Fisher, Paul Hen-
derson, Hakan Bilen, Niloy J Mitra, and Paul Guerrero. Ren-
derdiffusion: Image diffusion for 3d reconstruction, inpaint-
ing and generation. In Proceedings of the IEEE/CVF con-
ference on computer vision and pattern recognition, pages
12608–12618, 2023. 3

[3] Jonathan T Barron, Ben Mildenhall, Dor Verbin, Pratul P
Srinivasan, and Peter Hedman. Mip-nerf 360: Unbounded
In Proceedings of
anti-aliased neural radiance fields.
the IEEE/CVF conference on computer vision and pattern
recognition, pages 5470–5479, 2022. 6, 5

[4] Tim Brooks, Aleksander Holynski, and Alexei A Efros. In-
structpix2pix: Learning to follow image editing instructions.
In Proceedings of the IEEE/CVF Conference on Computer
Vision and Pattern Recognition, pages 18392–18402, 2023.
1, 2, 3, 5, 6, 7, 8

[5] Tom B Brown. Language models are few-shot learners.

arXiv preprint arXiv:2005.14165, 2020. 3

[6] Angel X Chang, Thomas Funkhouser, Leonidas Guibas,
Pat Hanrahan, Qixing Huang, Zimo Li, Silvio Savarese,
Manolis Savva, Shuran Song, Hao Su, et al. Shapenet:
An information-rich 3d model repository. arXiv preprint
arXiv:1512.03012, 2015. 3

[7] Jun-Kun Chen, Samuel Rota Bul`o, Norman M¨uller, Lorenzo
Porzi, Peter Kontschieder, and Yu-Xiong Wang. Consist-
dreamer: 3d-consistent 2d diffusion for high-fidelity scene
In Proceedings of the IEEE/CVF Conference on
editing.
Computer Vision and Pattern Recognition (CVPR), pages
21071–21080, 2024. 2, 3, 5

[8] Minghao Chen, Iro Laina, and Andrea Vedaldi. Dge: Direct
gaussian 3d editing by consistent multi-view editing. arXiv
preprint arXiv:2404.1892, 2024. 2, 3, 5, 6, 7, 8

[9] Yiwen Chen, Zilong Chen, Chi Zhang, Feng Wang, Xi-
aofeng Yang, Yikai Wang, Zhongang Cai, Lei Yang, Huaping
Liu, and Guosheng Lin. Gaussianeditor: Swift and control-
lable 3d editing with gaussian splatting. In Proceedings of
the IEEE/CVF Conference on Computer Vision and Pattern
Recognition, pages 21476–21485, 2024. 2, 3, 5, 6, 7, 8
[10] Matt Deitke, Dustin Schwenk, Jordi Salvador, Luca Weihs,
Oscar Michel, Eli VanderBilt, Ludwig Schmidt, Kiana
Ehsani, Aniruddha Kembhavi, and Ali Farhadi. Objaverse:
In Proceedings of
A universe of annotated 3d objects.
the IEEE/CVF Conference on Computer Vision and Pattern
Recognition, pages 13142–13153, 2023. 3

[11] Jiahua Dong and Yu-Xiong Wang.

Vica-nerf: View-
consistency-aware 3d editing of neural radiance fields. Ad-
vances in Neural Information Processing Systems, 36, 2024.
2, 3, 5, 6, 1

[12] Ayaan Haque, Matthew Tancik, Alexei A Efros, Aleksander
Holynski, and Angjoo Kanazawa. Instruct-nerf2nerf: Edit-
In Proceedings of the
ing 3d scenes with instructions.
IEEE/CVF International Conference on Computer Vision,
pages 19740–19750, 2023. 1, 3, 5, 6

[13] Runze He, Shaofei Huang, Xuecheng Nie, Tianrui Hui, Lu-
oqi Liu, Jiao Dai, Jizhong Han, Guanbin Li, and Si Liu.
Customize your nerf: Adaptive source driven 3d scene edit-
In Proceedings of
ing via local-global iterative training.
the IEEE/CVF Conference on Computer Vision and Pattern
Recognition, pages 6966–6975, 2024. 7

[14] Amir Hertz, Ron Mokady, Jay Tenenbaum, Kfir Aberman,
Yael Pritch, and Daniel Cohen-Or. Prompt-to-prompt im-
arXiv preprint
age editing with cross attention control.
arXiv:2208.01626, 2022. 3, 6

[15] Amir Hertz, Kfir Aberman, and Daniel Cohen-Or. Delta de-
noising score. In Proceedings of the IEEE/CVF International
Conference on Computer Vision, pages 2328–2337, 2023. 3
[16] Jonathan Ho and Tim Salimans. Classifier-free diffusion
guidance. arXiv preprint arXiv:2207.12598, 2022. 2, 4
[17] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising dif-
fusion probabilistic models. Advances in neural information
processing systems, 33:6840–6851, 2020. 3

[18] Jonathan Ho, Chitwan Saharia, William Chan, David J Fleet,
Mohammad Norouzi, and Tim Salimans. Cascaded diffu-
sion models for high fidelity image generation. Journal of
Machine Learning Research, 23(47):1–33, 2022. 3

[19] Nazmul Karim, Hasan Iqbal, Umar Khalid, Chen Chen, and
Jing Hua. Free-editor: zero-shot text-driven 3d scene editing.
In European Conference on Computer Vision, pages 436–
453. Springer, 2025. 3

[20] Animesh Karnewar, Andrea Vedaldi, David Novotny, and
Niloy J Mitra. Holodiffusion: Training a 3d diffusion model
In Proceedings of the IEEE/CVF con-
using 2d images.
ference on computer vision and pattern recognition, pages
18423–18433, 2023. 3

[21] Bernhard Kerbl, Georgios Kopanas, Thomas Leimk¨uhler,
and George Drettakis. 3d gaussian splatting for real-time

9

radiance field rendering. ACM Trans. Graph., 42(4):139–1,
2023. 2, 6, 8, 5

[22] Bernhard Kerbl, Georgios Kopanas, Thomas Leimk¨uhler,
and George Drettakis. 3d gaussian splatting for real-time
radiance field rendering. ACM Transactions on Graphics, 42
(4), 2023. 4, 1

[23] Umar Khalid, Hasan Iqbal, Azib Farooq, Jing Hua, and Chen
Chen. 3dego: 3d editing on the go! In European Conference
on Computer Vision, pages 73–89. Springer, 2025. 3
[24] Diederik P Kingma. Adam: A method for stochastic opti-

mization. arXiv preprint arXiv:1412.6980, 2014. 5

[25] Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao,
Chloe Rolland, Laura Gustafson, Tete Xiao, Spencer White-
head, Alexander C Berg, Wan-Yen Lo, et al. Segment any-
thing. In Proceedings of the IEEE/CVF International Con-
ference on Computer Vision, pages 4015–4026, 2023. 5, 6,
3

[26] Juil Koo, Chanho Park, and Minhyuk Sung. Posterior dis-
In Proceedings of the IEEE/CVF Con-
tillation sampling.
ference on Computer Vision and Pattern Recognition, pages
13352–13361, 2024. 3, 7

[27] Junnan Li, Dongxu Li, Caiming Xiong, and Steven Hoi.
Blip: Bootstrapping language-image pre-training for unified
vision-language understanding and generation. In Interna-
tional conference on machine learning, pages 12888–12900.
PMLR, 2022. 2

[28] Yuhan Li, Yishun Dou, Yue Shi, Yu Lei, Xuanhong Chen, Yi
Zhang, Peng Zhou, and Bingbing Ni. Focaldreamer: Text-
In Proceed-
driven 3d editing via focal-fusion assembly.
ings of the AAAI Conference on Artificial Intelligence, pages
3279–3287, 2024. 3

[29] Chen-Hsuan Lin, Jun Gao, Luming Tang, Towaki Takikawa,
Xiaohui Zeng, Xun Huang, Karsten Kreis, Sanja Fidler,
Ming-Yu Liu, and Tsung-Yi Lin. Magic3d: High-resolution
text-to-3d content creation. In Proceedings of the IEEE/CVF
Conference on Computer Vision and Pattern Recognition,
pages 300–309, 2023. 3

[30] Bingyan Liu, Chengyu Wang, Tingfeng Cao, Kui Jia, and
Jun Huang. Towards understanding cross and self-attention
in stable diffusion for text-guided image editing. In Proceed-
ings of the IEEE/CVF Conference on Computer Vision and
Pattern Recognition, pages 7817–7826, 2024. 6

[31] Nan Liu, Shuang Li, Yilun Du, Antonio Torralba, and
Joshua B Tenenbaum. Compositional visual generation with
composable diffusion models. In European Conference on
Computer Vision, pages 423–439. Springer, 2022. 5

[32] Qihao Liu, Yi Zhang, Song Bai, Adam Kortylewski, and
Alan Yuille. Direct-3d: Learning direct text-to-3d generation
on massive noisy 3d data. In Proceedings of the IEEE/CVF
Conference on Computer Vision and Pattern Recognition,
pages 6881–6891, 2024. 3

[33] Chaofan Luo, Donglin Di, Xun Yang, Yongjia Ma, Zhou
Xue, Chen Wei, and Yebin Liu. Trame: Trajectory-anchored
multi-view editing for text-guided 3d gaussian splatting ma-
nipulation. arXiv preprint arXiv:2407.02034, 2024. 3
[34] Ben Mildenhall, Pratul P Srinivasan, Matthew Tancik,
Jonathan T Barron, Ravi Ramamoorthi, and Ren Ng. Nerf:

Representing scenes as neural radiance fields for view syn-
thesis. Communications of the ACM, 65(1):99–106, 2021. 2,
1

[35] Ashkan Mirzaei, Tristan Aumentado-Armstrong, Marcus A
Brubaker, Jonathan Kelly, Alex Levinshtein, Konstantinos G
Derpanis, and Igor Gilitschenski. Watch your steps: Local
In European
image and scene editing by text instructions.
Conference on Computer Vision, pages 111–129. Springer,
2025. 2, 3, 1

[36] JangHo Park, Gihyun Kwon, and Jong Chul Ye. Ed-nerf:
Efficient text-guided editing of 3d scene with latent space
nerf. In The Twelfth International Conference on Learning
Representations, 2024. 3, 7

[37] William Peebles and Saining Xie. Scalable diffusion models
with transformers. In Proceedings of the IEEE/CVF Inter-
national Conference on Computer Vision, pages 4195–4205,
2023. 3

[38] Ben Poole, Ajay Jain, Jonathan T Barron, and Ben Milden-
hall. Dreamfusion: Text-to-3d using 2d diffusion. arXiv
preprint arXiv:2209.14988, 2022. 3

[39] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya
Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry,
Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning
transferable visual models from natural language supervi-
sion. In International conference on machine learning, pages
8748–8763. PMLR, 2021. 7, 1, 2, 5

[40] Aditya Ramesh, Prafulla Dhariwal, Alex Nichol, Casey Chu,
and Mark Chen. Hierarchical text-conditional image gener-
ation with clip latents. arXiv preprint arXiv:2204.06125, 1
(2):3, 2022. 3

[41] Robin Rombach, Andreas Blattmann, Dominik Lorenz,
Patrick Esser, and Bj¨orn Ommer. High-resolution image
In Proceedings of
synthesis with latent diffusion models.
the IEEE/CVF conference on computer vision and pattern
recognition, pages 10684–10695, 2022. 1, 3

[42] Olaf Ronneberger, Philipp Fischer, and Thomas Brox. U-
net: Convolutional networks for biomedical image segmen-
tation. In Medical image computing and computer-assisted
intervention–MICCAI 2015: 18th international conference,
Munich, Germany, October 5-9, 2015, proceedings, part III
18, pages 234–241. Springer, 2015. 3, 5

[43] Nataniel Ruiz, Yuanzhen Li, Varun Jampani, Yael Pritch,
Michael Rubinstein, and Kfir Aberman. Dreambooth: Fine
tuning text-to-image diffusion models for subject-driven
In Proceedings of the IEEE/CVF conference
generation.
on computer vision and pattern recognition, pages 22500–
22510, 2023. 3

[44] Chitwan Saharia, William Chan, Huiwen Chang, Chris Lee,
Jonathan Ho, Tim Salimans, David Fleet, and Mohammad
Norouzi. Palette:
In
ACM SIGGRAPH 2022 conference proceedings, pages 1–10,
2022. 3

Image-to-image diffusion models.

[45] Chitwan Saharia, William Chan, Saurabh Saxena, Lala
Li, Jay Whang, Emily L Denton, Kamyar Ghasemipour,
Raphael Gontijo Lopes, Burcu Karagol Ayan, Tim Salimans,
et al. Photorealistic text-to-image diffusion models with deep
language understanding. Advances in neural information
processing systems, 35:36479–36494, 2022. 3

10

deep features as a perceptual metric. In Proceedings of the
IEEE Conference on Computer Vision and Pattern Recogni-
tion (CVPR), 2018. 6

[59] Jingyu Zhuang, Chen Wang, Liang Lin, Lingjie Liu, and
Guanbin Li. Dreameditor: Text-driven 3d scene editing with
neural fields. In SIGGRAPH Asia 2023 Conference Papers,
pages 1–10, 2023. 3

[46] Christoph Schuhmann, Romain Beaumont, Richard Vencu,
Cade Gordon, Ross Wightman, Mehdi Cherti, Theo
Coombes, Aarush Katta, Clayton Mullis, Mitchell Worts-
man, et al. Laion-5b: An open large-scale dataset for training
next generation image-text models. Advances in Neural In-
formation Processing Systems, 35:25278–25294, 2022. 2
[47] J. Ryan Shue, Eric Ryan Chan, Ryan Po, Zachary Ankner,
Jiajun Wu, and Gordon Wetzstein. 3d neural field generation
In Proceedings of the IEEE/CVF
using triplane diffusion.
Conference on Computer Vision and Pattern Recognition
(CVPR), pages 20875–20886, 2023. 3

[48] Chenyang Si, Ziqi Huang, Yuming Jiang, and Ziwei Liu.
In Proceedings of
Freeu: Free lunch in diffusion u-net.
the IEEE/CVF Conference on Computer Vision and Pattern
Recognition, pages 4733–4743, 2024. 3

[49] Jiaming Song, Chenlin Meng, and Stefano Ermon. Denois-
ing diffusion implicit models. In International Conference
on Learning Representations, 2021. 3, 5

[50] Patrick von Platen, Suraj Patil, Anton Lozhkov, Pedro
Cuenca, Nathan Lambert, Kashif Rasul, Mishig Davaadorj,
Dhruv Nair, Sayak Paul, William Berman, Yiyi Xu, Steven
Liu, and Thomas Wolf. Diffusers: State-of-the-art diffu-
sion models. https://github.com/huggingface/
diffusers, 2022. 5

[51] Yuxuan Wang, Xuanyu Yi, Zike Wu, Na Zhao, Long Chen,
and Hanwang Zhang. View-consistent 3d editing with gaus-
sian splatting. In European Conference on Computer Vision,
pages 404–420. Springer, 2025. 2, 3, 5, 7

[52] Jing Wu, Jia-Wang Bian, Xinghui Li, Guangrun Wang, Ian
Reid, Philip Torr, and Victor Adrian Prisacariu. Gaussctrl:
multi-view consistent text-driven 3d gaussian splatting edit-
ing. arXiv preprint arXiv:2403.08733, 2024. 2, 3, 5, 6, 7, 8,
11

[53] Jiazheng Xu, Xiao Liu, Yuchen Wu, Yuxuan Tong, Qinkai
Li, Ming Ding, Jie Tang, and Yuxiao Dong.
Imagere-
ward: Learning and evaluating human preferences for text-
to-image generation. Advances in Neural Information Pro-
cessing Systems, 36, 2024. 5, 2

[54] Sihan Xu, Yidong Huang, Jiayi Pan, Ziqiao Ma, and Joyce
Inversion-free image editing with natural language.

Chai.
arXiv preprint arXiv:2312.04965, 2023. 3

[55] Yinghao Xu, Hao Tan, Fujun Luan, Sai Bi, Peng Wang, Ji-
ahao Li, Zifan Shi, Kalyan Sunkavalli, Gordon Wetzstein,
Zexiang Xu, and Kai Zhang. DMV3d: Denoising multi-
view diffusion using 3d large reconstruction model. In The
Twelfth International Conference on Learning Representa-
tions, 2024. 3

[56] Yao Yao, Zixin Luo, Shiwei Li, Jingyang Zhang, Yufan Ren,
Lei Zhou, Tian Fang, and Long Quan. Blendedmvs: A large-
scale dataset for generalized multi-view stereo networks. In
Proceedings of the IEEE/CVF conference on computer vi-
sion and pattern recognition, pages 1790–1799, 2020. 6
[57] Lvmin Zhang, Anyi Rao, and Maneesh Agrawala. Adding
conditional control to text-to-image diffusion models.
In
Proceedings of the IEEE/CVF International Conference on
Computer Vision, pages 3836–3847, 2023. 3, 7, 5

[58] Richard Zhang, Phillip Isola, Alexei A. Efros, Eli Shecht-
man, and Oliver Wang. The unreasonable effectiveness of

11

EditSplat: Multi-View Fusion and Attention-Guided Optimization for
View-Consistent 3D Scene Editing with 3D Gaussian Splatting

Supplementary Material

Overview

This supplementary material introduces further details and
experimental results of our proposed method, EditSplat.

• Sec. A introduces additional results of EditSplat, includ-
ing comparison of CLIP score trends over iteration with
baselines.

• Sec. B provides a detailed explanation of Multi-View Fu-
sion Guidance (MFG), including the multi-view fusion
process and the formulation of MFG.

• Sec. C elaborates on Attention-Guided Trimming (AGT)
details, including preparing attention maps and further
analysis of ablation study on pruning method, a key com-
ponent of AGT, across iterations.

• Sec. D outlines the experimental setup, including imple-

mentation details and user study.

A. Additional Results

A.1. Extensive Results

We present extensive results to demonstrate the capabil-
ity of EditSplat to handle a variety of scenarios, including
large-scale scenes and complex text instructions, as shown
in Fig. 15 and Fig. 16.

Video Results and Supplementary Files. To further
demonstrate our method with additional results not included
in the main and this supplementary paper, we provide ren-
dered videos and a project page.

Comparison of CLIP Score Trends. We present a graph
in Fig. 7 that illustrates the trends of CLIP [39] text-image
directional similarity and CLIP text-image similarity across
iterations for baselines on the “Face” scene in IN2N [12]
with text prompt “Make his face resemble that of a marble
sculpture.” The graph highlights the optimization effective-
ness and performance trajectory of EditSplat compared to
the baselines throughout iterations.

The results demonstrate that EditSplat achieves supe-
rior semantic alignment with the given instructions and im-
proved optimization efficiency compared to the baselines.
Both EditSplat’s CLIP text-image directional similarity and
CLIP text-image similarity scores are the highest and in-
crease significantly faster, indicating superior convergence
efficiency. These results suggest that the AGT technique
improves optimization efficiency, while the MFG editing
process ensures multi-view consistency.

Figure 7. Comparison of CLIP Scores Across Iterations.. This
figure compares the CLIP similarities between EditSplat and other
baseline models over iterations. The results highlight the superior
effectiveness of EditSplat in maintaining semantic alignment with
the given instructions.

A.2. Comparison with NeRF-based Method

We compare our EditSplat framework with recent Neural
Radiance Fields (NeRF)[34]-based approaches that were
not included in the main paper’s baselines, as those fo-
cused on state-of-the-art models that utilize 3D Gaussian
Splatting (3DGS)[22]. Specifically, we evaluate EditSplat
against InstructNeRF2NeRF (IN2N)[12], Vica-NeRF[11],
and WatchYourSteps [35], as illustrated in Fig. 14.

The results demonstrate that NeRF-based methods pro-
duce outputs that are less aligned with target prompts
and exhibit inferior editing quality compared to EditSplat.
These methods often suffer from blurriness, artifacts, and
minimal edits, with limited capability for precise local edit-
ing. In contrast, EditSplat achieves clear and high-quality
rendered results with accurate local and global edits. More-
over, EditSplat completes the 3D editing process for the
“Face” scene in the IN2N dataset in approximately 6 min-
utes, while NeRF-based methods require over 50 minutes,

1

0.140.160.180.20.220.240.260100200300400500560CLIP Text-Image Similarity Over TimeEditSplat (Ours)GaussianEditorDGEGaussCtrlIterationsCLIP Text-Image Similarity00.020.040.060.080.10.120.140.160100200300400500560CLIP Text-Image Direction Similarity Over TimeEditSplat (Ours)GaussianEditorDGEGaussCtrlIterationsCLIP Text-Image Directional SimilarityFigure 8. Multi-View Fusion Guidance (MFG) 2D Editing Process. MFG resolves multi-view inconsistency in the initially edited
images through a multi-view fusion process that integrates information from multiple views to produce multi-view fused images. These
fused images are subsequently incorporated into the diffusion process, ensuring consistent editing across all views.

with WatchYourSteps taking nearly four hours. These com-
parisons underscore EditSplat’s superior efficiency, higher-
quality edits, and better alignment with target prompts.

B. Multi-View Fusion Guidance (MFG) Details

B.1. Multi-View Fusion
Filtering. The ImageReward model [53] is trained on 137k
pairs of expert comparisons and evaluates image fidelity and
text-image alignment based on human preferences. This
model’s scoring capabilities surpass those of CLIP [39],
Aesthetic [46], and BLIP [27], as demonstrated in the orig-
inal paper. We leverage the ImageReward model to rank
the initially edited images by their alignment with the text
prompt and select the top 85% of high-scoring images. This
filtering step improves the quality of the multi-view fused
images, ensuring more accurate integration across views.
We provide the ImageReward’s capability in our filtering
process in Fig. 13.
Depth-based Multi-View Fusion. Following the filtering
step, we project the top-ranked initially edited images to
each target view. Specifically, we select the top 5 adjacent
views based on proximity to the target view. A naive pro-
jection from multiple views to a single target view leads
to suboptimal results, including inaccuracies and blurriness
caused by the improper handling of overlapping pixels. To
address this, we employ an iterative alpha blending strategy
guided by depth values, enhancing both consistency and ac-
curacy in the fused results. The algorithm for multi-view fu-
sion is detailed in Algorithm 1. In Algorithm 1, the input se-
lected source data {(I i
src, ξi
i=1 represents the
selected initially edited images, their corresponding depth
maps from 3DGS [21], extrinsic camera parameters, and in-
trinsic camera parameters, respectively. The target camera
parameters {(ξj
trg and in-
trinsic K j
trg parameters for each of the N target views. Here,
N represents the total number of views, while N ′ denotes
the number of selected images.

j=1 define the extrinsic ξj

src)}N ′

trg, K j

src, K i

src, Di

trg)}N

Input

Algorithm 1: Depth-based Multi-View Fusion in MFG
src)}N ′
i=1,

src, Di
: Selected source data {(I i
Target camera parameters {(ξj
Output: Multi-view fused images {I j

src, K i
src, ξi
trg, K j
trg)}N
j=1
trg ∈ RH×W ×3}N

j=1

3

1 foreach target view j = 1 to N do
Select Nearest Source Views:
2
Isel ← Select 5 nearest views to ξj
Initialization:
I j
trg ← 0 tensor of size (3, H, W )

5

4

trg from {I i

src}N ′

i=1

6

7

8

9

10

11

12

13

14

15

16

17

18

19

20

21

Reprojection:
foreach source view i in Isel do

RGB colors.

src, ξj

trg, K j

trg)

3D points, Ci:

// Pi:
(Pi, Ci) ∈ RHW ×3, ui ∈ RHW ×2
src, ξi
(Pi, Ci) ← Reproject(I i
ui ← MapToPixelCoordinates(Pi)
// ui within image bounds.
// Ilist, Dlist:
Ilist[i][ui] ← Ci, Dlist[i][ui] ← depth of Pi

src, K i

src, Di

List of RGB, depth.

end

Blending Based on Depth:
Sort (Dlist, Ilist) in descending order by Dlist.
foreach (Dl, Il) in (Dlist, Ilist) do

if l = 0 then
w ← 1

else

w ← Dl

Dl+Dprev

end
trg ← (1 − w) · Il + w · I j
I j

trg

end

22
23 end
24 return {I j

trg}N

j=1

2

●bear : 19, 76, 17, 45●3 42 34Initially Edited ImagesMulti-view Fused ImagesView-Consistent 2D Edited ImagesSource Views“Turn the bear statue into a grizzly bear”“Turn him into a 1950s movie star”Figure 9. Ablation Study on Pruning in AGT. The top row illustrates the inefficiency of 3DGS optimization during editing. High-attention
regions, which require significant modifications, remain under-edited due to the presence of numerous source Gaussians. In contrast, the
application of pruning through AGT effectively removes Gaussians in high-attention areas, enabling more accurate and efficient editing.
As demonstrated in the bottom row, this approach allows for better optimization even with fewer iterations.

Background Refinement. The initial multi-view fused im-
ages Itrg often exhibit a sparse background, while the tar-
get editing object in the image, which is often located in the
center of the scene, appears dense. This issue arises due
to the limitations of reprojection caused by discrepancies
in camera viewpoints. To address this, we refine Itrg by re-
placing its sparse background with the background from the
corresponding source image, using SAM [25] to preserve
the original background. First, as the source image’s object
is generally misaligned with the target object’s range, we
extract a binary mask Mtrg of the target object from Itrg:

Mtrg(x, y) =

(cid:40)

1
0

if (x, y) belongs to the target object,
otherwise.

(8)
Using Mtrg, we isolate the background from the source im-
age Isrc as:

Bsrc(x, y) = Isrc(x, y) · (1 − MT (x, y)).

(9)

Finally, the refined multi-view fused image hM is obtained
by combining the target object from Itrg with the back-
ground from Isrc, ensuring seamless integration:

(cid:40)

hM (x, y) =

Itrg(x, y),
Isrc(x, y),

if Mtrg(x, y) = 1,
if Mtrg(x, y) = 0.

(10)

This process effectively replaces the sparse background in
Itrg while preserving the target object, resulting in smoother
and more cohesive multi-view fused images hM .

We illustrate the intermediate results of the MFG edit-
ing process in Fig. 8. The initially edited images exhibit
misaligned edits with the text prompt and lack consistency
In contrast, the multi-view fused images
across views.
produced through the multi-view fusion process are well-
aligned with the text prompt, consistent across views, and

3

incorporate multi-view information. Finally, the 2D edited
images ensure multi-view consistency and precise align-
ment with the text prompt.

B.2. Alignment with Multi-View Information

To seamlessly incorporate multi-view information during
the editing process, we extend the classifier-free guidance
method. This allows the integration of multi-view fusion
details into the diffusion process to facilitate multi-view
consistent editing. Below is our Multi-view Fusion Guid-
ance, an extended score estimate for multi-view aligned
editing with classifier-free guidance, as specified in the
main paper:

˜ϵθ (zt, hS, hT , hM ) = ϵθ (zt, ∅, ∅)

+ sT (ϵθ (zt, hM , hT ) − ϵθ (zt, hM , ∅))
+ sM (ϵθ (zt, hM , ∅) − ϵθ (zt, ∅, ∅))
+ sS (ϵθ (zt, hS, ∅) − ϵθ (zt, ∅, ∅)) ,

(11)
Here, hM represents the multi-view fusion image, hS is the
source image, and hT corresponds to the text prompt. The
guidance strength for each conditioning is modulated by the
respective scale factors sM , sS, and sT .
Conditional Probability Formulation.
In our approach,
the conditional probability distribution P (z|hM , hS, hT )
can be expressed as:

P (z|hM , hS, hT ) =

P (z, hM , hS, hT )
P (hM , hS, hT )

=

P (hT |hM , hS, z)P (hM |hS, z)P (hS|z)P (z)
P (hM , hS, hT )

(12)

w/ AGT PruningIteration 0Iteration 56 Iteration 112Iteration 168Iteration 224# of prunned gaussians: 1296k = 0.15w/o AGT Pruning# of prunned gaussians: 0k = 0“Turn him into a Tolkien elf”Figure 10. Influence of Guidance Scale sM . Qualitative analysis
of sM in MFG for 3D editing. Higher sM improves multi-view
consistency, but excessively large value reduces the editing effect.

Figure 11. Influence of wthres. Qualitative comparison of wthres
in AGT for local editing. Lower wthres fails to preserve original
structures, while higher values overly restrict the editing scope.

Log Probability and Score Estimation. Taking the loga-
rithm of the conditional probability results in:

log(P (z|hM , hS, hT )) = log(P (hT |hM , hS, z))

+ log(P (hM |hS, z))
+ log(P (hS|z))
+ log(P (z))
− log(P (hM , hS, hT ))

(13)

Calculating the gradient with respect to z and rearranging
terms, we obtain:

∇z log(P (z|hM , hS, hT )) = ∇z log(P (z))

+ ∇z log(P (hS|z))
+ ∇z log(P (hM |hS, z))
+ ∇z log(P (hT |hM , hS, z))

(14)

Guidance Interpretation. Each guidance scale (e.g., sM ,
sS, and sT ) effectively shifts the probability mass toward
outputs that align with the corresponding conditioning. For
instance, sM biases the implicit classifier pθ toward assign-
ing higher probabilities to multi-view information, thereby
ensuring consistent 2D editing across views and enhancing
the quality of the resulting 3D edits (see Fig. 10). However,
excessively increasing sM reduces the influence of the text
guidance scale sT , resulting in less pronounced editing ef-
fects. Conversely, sS preserves the original content from
the source image, and sT promotes adherence to the pro-
vided text prompts. By carefully balancing these guidance
scales, our model effectively achieves multi-view consistent
edits that accurately reflect both structural and color details
specified by textual instructions.

Figure 12. Ablation study on pruning threshold k in AGT.
The figure illustrates the training progress under different prun-
ing thresholds k using the same source images and text prompt as
in Fig. 9. Excessively high values of k result in the removal of too
many Gaussians, hindering the editing process.
C. Attention-Guided Trimming (AGT) Details

C.1. Extracting Attention Map

When the latent representation of the input image added
noise and the text prompt are fed into the diffusion model
for denoising, we select the semantic keyword that repre-
sents the intended editing outcome (e.g., “autumn” in the
instruction “Make it autumn” or “clown” in “Turn him into
a clown”). We then extract all cross-attention maps asso-
ciated with this keyword, which are computed during the
MFG editing process. These attention maps are resized
to rendering resolution using bilinear interpolation, aggre-
gated, and normalized to the [0, 1] range using Min-Max
normalization. This process allows us to accurately assign
these semantic maps to each Gaussian, ensuring they con-
tain meaningful regions for pruning, facilitating efficient
optimization, and selectively optimizing semantically rich
local editing.

C.2. Qualitative Analysis over Iterations

We further validate the effectiveness of AGT by analyzing
the editing results across iterations. Notably, the ablation
study presented here analyzes the effect of pruning inde-
pendently within AGT while maintaining its selective opti-
mization for local editing.

Fig. 9 highlights the contrast in edited results with and
without pruning the Gaussians. Based on the instruction
“Turn him into a Tolkien elf”, the attention map on the far
left identifies the ear as the most prominent region, requir-
ing significant modifications in the source scene. For opti-
mal editing, our AGT first assigns attention weights to each

4

“Make him appear like paper with folded edges”𝑠𝑚=0.1𝒔𝒎=𝟏.𝟎𝑠𝑚=2.0“Make it autumn”𝑤𝑡ℎ𝑟𝑒𝑠=0.01𝒘𝒕𝒉𝒓𝒆𝒔=𝟎.𝟏𝑤𝑡ℎ𝑟𝑒𝑠=0.2k = 0.15k = 1k = 5Iteration = 0Iteration = 112Iteration = 224source Gaussians. Then, the top 0.15% of Gaussians (1,296
in total) based on assigned weights, are pruned. The ren-
dered image in the bottom row at iteration 0 shows that the
upper part of the ear has been cleared. As a result, the ear is
edited more effectively into the desired elf ear. In contrast,
the top row shows that the remaining source Gaussians in
the unpruned case interfere with the convergence.

Fig. 12 illustrates how editing quality varies with differ-
ent pruning threshold k%. Especially in the third row, prun-
ing the top 5% of Gaussians results in excessively empty
regions, requiring additional iterations to fill these gaps.
Conversely, when k% is appropriately set to 0.15%, opti-
mal editing is achieved. Through heuristic analysis across
various scenes, we find that pruning the top 0.15% of Gaus-
sians is the most suitable approach for overall scenes.

In addition, both Fig. 9 and Fig. 12 demonstrate that the
attention weights assigned by AGT effectively reflect the
semantic importance of the editing regions. Given the text
instruction “Turn him into a Tolkien elf”, the ear, rather than
the head, should undergo more significant changes. Our re-
sults highlight that our AGT accurately reflects this seman-
tic importance during editing and that pruning an appropri-
ate percentage of Gaussians ensures effective convergence
toward the target.

C.3. Analysis of Local Editing

We provide an analysis of local editing in Attention-Guided
Trimming (AGT), focusing specifically on the impact of the
threshold wthres for semantic local editing. As illustrated in
Fig. 11, varying wthres significantly affects the balance be-
tween preserving original scene details and effectively ap-
plying the intended semantic edits.

When the threshold wthres is set too low, attention-
guided selection becomes excessively inclusive, causing
unintended modifications beyond the target area. Con-
sequently, critical structural elements of
the original
scene—such as the table in Fig. 11—fail to be properly pre-
In contrast, higher values of wthres significantly
served.
narrowing the scope of editing. Although this helps main-
tain structural integrity by protecting essential regions, it
simultaneously limits the effectiveness of the semantic edit-
ing. As demonstrated in our qualitative evaluation, the ed-
its within regions of secondary semantic importance (e.g.,
grass or background foliage in Fig. 11) become overly con-
strained, resulting in less pronounced visual changes and
diminishing the overall impact of the edit.

Therefore, selecting an appropriate wthres is critical to
achieving an optimal trade-off between preserving essen-
tial structures of the original scene and effectively imple-
menting localized semantic editing. Our experiments re-
veal that intermediate values of wthres successfully balance
these competing objectives, enabling precise and semantic
localized editing.

Figure 13. Filtering To prevent misaligned images from nega-
tively affecting MFG, we leverage ImageReward [53] to rank the
initially edited images. Only the top 85% of these images, based
on their rankings, are utilized for MFG, ensuring high-quality in-
puts.

D. Experiment Set Up

D.1. Implementation Details

EditSplat utilizes the vanilla 3DGS [21] framework for 3D
reconstruction. For each scene, we train the model for
30,000 iterations to serve as the source scene. All 3DGS
training phases employ the Adam optimizer [24], an iden-
tical learning rate with vanilla 3DGS. We apply the same
densification strategy across all scenes, with a densification
interval of 100 and a gradient threshold of 0.01.
use

Instruct-
library [50] with
from Diffusers
Pix2Pix(IP2P)
our novel method, MFG. In a more detailed setup, we
perform 20 sampling steps using the DDIM scheduler [49],
with noise sampled from t ∈ [0.7, 0.98].

editor, we

2D image

For

the

[4]

D.2. Evaluation

Quantitative. We adopt a train/test split
for our
datasets following the methodology suggested by Mip-
NeRF360 [3], taking every 8th image for test. Our evalu-
ation metrics include measuring text-image directional sim-
ilarity and text-image similarity using CLIP [39]. The text
descriptions used for calculating CLIP similarity are de-
tailed in Tab. 2. In Tab. 3, we summarize the instructions
employed for 3D editing. For one of our comparison base-
lines, GaussCtrl [52], which does not support instruction-
based editing, Tab. 3 provides the source and target scene
descriptions used in its evaluation. Additionally, since
GaussCtrl leverages a different 2D image editor, such as
ControlNet [57], we set its guidance scale to the recom-
mended value of 5.

5

Only use Top 85% filtered first editsFilter out✅“Turn the bear statue into a grizzly bear”“a photo of a grizzly bear”Human Preference ModelImageRewardUser Study. To ensure a fair and rigorous user study,
we recruit 100 participants through Amazon Mechanical
Turk [1], a widely-used platform for human evaluation. Par-
ticipants are provided with images rendered from the source
scene along with the corresponding text prompt used for
editing. They are tasked with evaluating how well the edited
images align with the given text prompt and assessing the
overall quality of the edits. The choices include rendered
views edited by our method and those generated by baseline
models, all presented in a randomized order to prevent par-
ticipants from inferring which model produced which im-
ages. Furthermore, the randomization is applied separately
for each scene to ensure unbiased evaluation across differ-
ent examples. This setup allows us to measure both the se-
mantic accuracy of the edits and the perceived quality of the
rendered images, as shown in Fig. 17.

6

Figure 14. Qualitative Comparison with NeRF-Based Methods. EditSplat provides more intense and precise editing compared to recent
NeRF-based methods. The leftmost column displays the source images, while the subsequent columns show rendered images. To evaluate
multi-view consistency, different views of the corresponding images are included in each corner. Notably, EditSplat demonstrates superior
performance in both local and global editing tasks.

7

SourceOursIN2NWatchYourStepsVICA-NeRF“Make the bonsai snowy”“Turn the ground into a Namibian desert”“Turn him into a Minecraft character”“Make it autumn”“Make his face resemble that of a marble sculpture”●Face: 38 / 3●bonsai: 32 / 282●bicycle: 103 / 166●person: 223 / 36●garden: 71 /24Figure 15. Additional extensive results 1. We present extensive qualitative results to highlight the robustness and versatility of our
proposed method. Our EditSplat ensures multi-view consistency and provides flexible editing, ranging from fine-grained modifications to
global stylization.

8

“Make the scene appear as though it’s underwater”“Make it autumn”“Turn him into a Pixar character”“Make him look like a robot with metallic skin and mechanical joints”“Turn the horse statue into a jade carving”Figure 16. Additional extensive results 2. We present extensive qualitative results to highlight the robustness and versatility of our
proposed method. Our EditSplat ensures multi-view consistency and provides flexible editing, ranging from fine-grained modifications to
global stylization.

9

“Turn the horse statue into a wooden carving”“Make the scene look foggy”“Make the entire scene look as if it’s painted in watercolor style”“Transform him into a comic book character”“Make him wear a suit”Scene
bear

Source Description
a photo of a bear

bear

a photo of a bear

bicycle

a photo of a park

bicycle

a photo of a park

bonsai

a photo of a plant

bonsai

a photo of a plant

face

face

fangzhou

fangzhou

garden

garden

person

a photo of a face of a
man
a photo of a face of a
man
a photo of a face of a
man
a photo of a face of a
man
a photo of an
outdoor garden
a photo of an
outdoor garden
a photo of a person

person

a photo of a person

stone horse

stone horse

a photo of a horse
statue
a photo of a horse
statue

Target Description
a photo of a wild
boar
a photo of a metallic
robot bear
a photo of a
Namibian desert
a watercolor style
paint of a park
a photo of a plant,
snowy
a photo of a plant
made of paper

a photo of a marble
sculpture
a photo of a face of a
man, made of paper
a photo of a face of
Jocker
a photo of a face of
Steve Jobs
a photo of an outdoor
garden in autumn
a photo of a garden
in underwater
a photo of a person
wearing a suit
a photo of a person
in Minecraft
a photo of a horse
made of wood
a photo of a horse
made of jade

Editing Instruction
Turn the bear statue into a wild boar

Turn the bear statue into a metallic robot

Turn the ground into a Namibian desert

Make the entire scene look as if it’s
painted in watercolor style
Make the bonsai snowy

Change the bonsai to look like it’s made
of paper, folded into intricate origami
shapes
Make his face resemble that of a marble
sculpture
Make him appear like he’s made of paper
with folded edges
Turn him into a Jocker

Turn him into a Steve Jobs

Make it autumn

Make the scene appear as though it’s
underwater
Make him wear a suit

Turn him into a Minecraft character

Turn the horse statue into a wooden
carving
Turn the stone horse into a jade carving

Table 2. Details of the descriptions used for the CLIP similarity. CLIP similarity is computed as the cosine similarity between
embeddings in the CLIP space. The source description depicts the scene before editing, while the target description represents the desired
edited scene. Both descriptions are transformed into text embeddings in the CLIP space and are used to evaluate the semantic alignment of
the 3D scene.

10

Scene
bear

Editing Instruction
Turn the bear statue into a wild boar

bear

Turn the bear statue into a metallic robot

bicycle

Turn the ground into a Namibian desert

Source Description
a photo of a bear
statue in the forest
a photo of a bear
statue in the forest
a photo of a bicycle
at grass

bicycle

Make the entire scene look as if it’s
painted in watercolor style

a photo of a bicycle
at grass

bonsai

bonsai

face

face

Make the bonsai snowy

Change the bonsai to look like it’s made
of paper, folded into intricate origami
shapes

a photo of a bonsai
in the desk
a photo of a bonsai
in the desk

Make his face resemble that of a marble
sculpture
Make him appear like he’s made of paper
with folded edges

a photo of a face of a
man
a photo of a face of a
man

fangzhou

Turn him into a Jocker

fangzhou

Turn him into a Steve Jobs

garden

garden

Make it autumn

Make the scene appear as though it’s
underwater

person

Make him wear a suit

a photo of a face of a
man
a photo of a face of a
man
a photo of a fake
plant on a table in
the garden
a photo of a fake
plant on a table in
the garden
a photo of a person

person

Turn him into a Minecraft character

a photo of a person

stone horse

Turn the horse statue into a wooden
carving

stone horse

Turn the stone horse into a jade carving

a photo of a stone
horse statue in front
of the museum
a photo of a stone
horse statue in front
of the museum

Target Description
a photo of a wild
boar in the forest
a photo of a metallic
robot in the forest
a photo of the
bicycle at the
namibian desert
a photo of a bicycle
scene as if it’s
painted in watercolor
style
a photo of a snowy
bonsai
a photo of a tree
made of paer, folded
into intricate origianl
shapes
a photo of a marble
sculpture
a photo of a man
made of paper with
folded edges
a photo of a Joker

a photo of a Steve
Jobs
a photo of a garden
scene with autumn

a photo of a garden
scene appear as
though underwater
a photo of a man
wearing a suit
a photo of a
Minecraft character
a photo of a wooden
carving statue in
front of the museum
a photo of a stone
horse of a jade
carving

Table 3. Detailed text prompts used for 3D scene editing. While models using IP2P as a 2D image editor can perform editing directly
based on instructions, model employing inversion-based 2D image editor such as GaussCtrl [52] requires both source and target descrip-
tions. To ensure a fair comparison, we designed the source and target descriptions to ensure that the semantic difference between source
and target accurately reflects the given editing instructions.

11

Figure 17. User Study Survey Form. Participants are presented with the source 3D scene and four edited scenes, which include results
from three baselines and our EditSplat. These edited scenes are randomly shuffled for each question to prevent bias. Participants evaluate
the edits based on how well they align with the given text prompt and their overall quality.

12

