6
2
0
2

y
a
M
1
3

]

V
C
.
s
c
[

1
v
0
8
3
1
0
.
6
0
6
2
:
v
i
X
r
a

Training-Free Image Inversion for One-Step
Diffusion Models

Tao Wua, Senmao Lib, Yaxing Wangf, Shiqi Yangc, Kai Wangd,a,e,∗,
Joost van de Weijera

aComputer Vision Center, Universitat Autonoma de Barcelona, Barcelona, 08193, Spain
bMohamed bin Zayed University of Artificial Intelligence (MBZUAI), Abu Dhabi, United Arab Emirates
cIndependent Researcher, Tokyo, Japan
dProgram of Computer Science, City University of Hong Kong (Dongguan), 523808, China
eCity University of Hong Kong, Hong Kong SAR, China
fJilin University, 130012, Changchun, Jilin, China

Abstract

In this work, we introduce a novel training-free inversion (TFinv) framework for one-
step diffusion models, addressing key challenges in real image inversion and editing.

We first identify two critical factors hampering real-image inversion and editing: (1)

Initial Latent Editability, which is related to the distance between the initial noise and

the ideal Gaussian distribution, and (2) Caption Gap, which means the alignment be-
tween text captions and image representations. Both factors influence inversion effi-
ciency and the editability of one-step diffusion models. Then, we propose two novel

techniques: iterative noise alignment (iterNA), which minimizes the distribution gap
to align with the normal Gaussian distribution, and suffix learning (suffL), which en-
hances text-to-image caption alignment by introducing learned suffix prompt tokens.

These techniques enable precise inversion of input images into their initial noise rep-

resentations and facilitate image editing. Furthermore, we propose a mask-based edit-

ing technique for localized edits while preserving background integrity. Comprehen-

sive experiments on the PIE-Bench dataset validate that our method TFinv not only
achieves state-of-the-art performance in one-step diffusion editing, but also signifi-

∗Corresponding author
Email addresses: taowu@cvc.uab.es (Tao Wu), senmao.li@mbzuai.ac.ae (Senmao Li),

yaxing@jlu.edu.cn (Yaxing Wang), albert.yang147@gmail.com (Shiqi Yang),
kai.wang@cityu-dg.edu.cn (Kai Wang), joost@cvc.uab.es (
Joost van de Weijer)

 
 
 
 
 
 
cantly outperforms existing multistep approaches in efficiency. The code is available at

https://github.com/tttao-uwu/TFinv.git.

Keywords: Image Editing, One-Step Diffusion Models, Diffusion Inversion

1. Introduction

Recent T2I diffusion models [1, 2] excel in generating high-quality, text-aligned

images but rely on computationally demanding multistep sampling [3], gradually refin-

ing noise into coherent visuals. To address the limitation, recent research has explored

methods to significantly reduce the number of sampling steps. Techniques employing

few-step sampling or even one-step generation [2, 4] through distillation have emerged

as promising solutions. These methods maintain high visual fidelity while substan-
tially improving efficiency, enabling more efficient manipulation for downstream ap-

plications, such as image editing [5, 6, 7, 8, 9].

For text-guided image editing [10, 11, 12], existing approaches often utilize the

DDIM [3] inversion process to approximate the initial noise corresponding to a source

image. This enables accurate reconstruction of the source image and facilitates con-

tent modification aligned with the guided text, while preserving non-edited regions.

Starting from the inverted noise, techniques such as attention manipulation and hi-

jacking [10, 13] are applied iteratively at each denoising step to introduce edits while
maintaining the integrity of background elements. While effective, these methods rely

on two computationally intensive multistep processes—inversion and editing—making
them unsuitable with few-step diffusion models. Recent efforts [5, 6] have sought to im-
prove efficiency by adopting few-step diffusion models such as SD-Turbo [4], which

reduce the number of sampling steps required for both inversion and editing. These ap-

proaches further incorporate additional guidance mechanisms to achieve disentangled

and precise editing based on text prompts. For instance, TurboEdit [5] focuses on few-
step diffusion-based editing by shifting the noise schedule with timestep offsets, but
it performs poorly with one-step diffusion models. On the other hand, SwiftEdit [14]
achieves one-step diffusion-based inversion and editing via training an inversion net-

work, but this method requires resource-intensive training on large datasets for each

2

specific one-step diffusion model and that significantly limits its applicability in di-

verse scenarios.

Image editing is inherently iterative, where a good user experience crucially de-

pends on rapid feedback across multiple refinement cycles. This creates a strong
demand for efficient editing with one-step diffusion models. However, a fundamen-
tal bottleneck remains: inverting one-step diffusion models. Existing inversion tech-
niques [3, 15, 16, 8] fail to reliably reconstruct input images or support effective editing.
These shortcomings arise primarily from diffusion gaps [17] and signal leakage [18],
which disrupt the inversion process. These shortcomings arise primarily from diffusion

gaps [17] and signal leakage [18], which disrupt the inversion process. In this work,

we start with an analysis of reconstruction challenges across diverse caption sources,

which we term as the caption gap. Our findings in Fig. 1 reveal that inaccurate or

misaligned captions lead to more biased initial noise distributions, making it harder

to reconstruct the input image. This highlights the critical role of highly aligned im-

age captions in the inversion process. Additionally, we examine the initialization of
the noisy latent using DDIM inversion with varying diffusion steps to reveal the initial

latent editability, as shown in Fig. 2. While increasing the number of inversion steps

brings the initial noise distribution closer to the Gaussian distribution, it also signifi-
cantly complicates the reconstruction, underscoring the trade-off between distribution
alignment and reconstruction difficulty.

Building on our observations, we present the first Training-Free Inversion (TFinv)
framework for one-step diffusion models, introducing two key techniques for real image
inversion: Iterative Noise Alignment (iterNA) and Suffix Learning (suffL). More specif-

ically, iterNA ensures that the initial noise aligns closely with the ideal distribution,

represented as a standard Gaussian distribution, by optimizing a Kullback–Leibler di-
vergence objective. In addition, suffL further refines the reconstruction by learning a set
of suffix prompts of the captions that complement the reconstruction details, enhanc-

ing fidelity and preserving intricate features. These innovations enable the inversion

of input images into their initial noise representations, allowing accurate image recon-

struction and seamless editing. Once the inversion process is complete, editing is per-

formed by simply modifying the source prompts to the target prompts. Furthermore,

3

Figure 1: To explore how the caption gap influences
the one-step diffusion inversion and editing, we ana-

Figure 2: DDIM inversion (DInvτ) presents a trade-
off between editability and reconstruction while with

lyze the impact of various caption conditions on the

the same input caption. A smaller number τ of DDIM

inversion process, including incorrect captions, null-

steps makes it more challenging to update the latent

text captions, human-written general captions, and

variable zT into a normal Gaussian distribution, yet

captions generated by LLaVa [19, 20].

it maintains more structural layout information for

image reconstruction in the initial latent space.

we propose an efficient mask-based editing technique that generates masks directly
from the trained inversion network and guidance prompts, enabling effective blending

and control of edit strength while preserving background elements.

To the best of our knowledge, this work is the first to propose training-free image
editing leveraging one-step diffusion models. Our approach not only achieves sig-

nificantly faster performance compared to existing few-step editing methods but also
delivers competitive results in terms of editing quality, demonstrating its efficacy and

practicality. In summary, our main contribution include:

• We conduct an examination of the inversion process by analyzing various input cap-

tions and diverse inversion steps. This comprehensive evaluation provides an in-

depth understanding of two key factors:
the highly aligned captions for accurate
inversion and the inherent editing-reconstruction trade-off problem associated with

varying inversion steps.

• Based on these observations, we introduce the first training-free image inversion and

4

0.0790.0640.0640.060Cross-AttnReconstructionMSE"A photo of a cat"Null-Text: " ""A photo of twobirds""A photo of twobirds sitting on abranch"CaptionsEditingReconstruction0.03570.02650.02510.0274MSEediting framework, TFinv, specifically designed for one-step diffusion models. Our

approach leverages two novel real-image inversion techniques of our proposal: the
iterative noise alignment (iterNA) and suffix learning (suffL).

• Furthermore, we propose a cross-attention-based technique for mask-guided editing,

enabling flexible and precise control over the editing strength. This approach inte-

grates a mask generation process, ensuring that edits are seamlessly applied to the

target regions while preserving critical background details.

• Through extensive experiments on the PIE-Bench dataset [21], our method, TFinv,

achieves state-of-the-art performance in text-guided image editing compared to ex-
isting approaches utilizing one-step diffusion models.

2. Related works

2.1. Text-to-Image Diffusion Models

Text-to-image diffusion models [1, 22] have achieved remarkable performance in

image generation. These models enable users to input a text prompt and generate

images of unprecedented quality, thanks to their powerful image synthesis capabil-
ities. However, the iterative denoising process required in diffusion models makes

the inference process time-consuming. To address this challenge, distillation tech-
niques [23, 24] have been proposed to speed up the multi-step diffusion models into

few-step ones [25, 4]. In step with advances in generative AI, rapid progress has been
In particular, T2I diffusion models [1, 22]
made in text-to-image (T2I) generation.
emerged as more efficient models surpassing GANs [26, 27], VAEs [28], autoregres-

sive [29, 30, 31] and flow-based [32] models in T2I generation.

2.2. Few-step Diffusion Models

Several attempts have been made to accelerate the sampling process of diffusion
models by introducing additional training beyond the base diffusion model. One of

the most representative methods is the Consistency Models [33, 34], which leverage
the inherent properties of ODE samplers within diffusion models to train a new model

5

by minimizing the difference between points along identical trajectories. More re-
cently, distillation techniques [24] have been applied to diffusion models, allowing

faster training of student models by pre-trained teachers [4, 25]. For example, SD-

Turbo [4] introduces a discriminator combined with a score distillation loss to improve

performance. SwiftBrush [25] adapts variational score distillation, initially developed

for text-to-3D, into the text-to-image domain. In this work, we mainly build TFinv on

the SD-Turbo [4] to accomplish the training-free real image inversion and editing.

2.3. Text-guided Image editing

Text-guided image editing methods [35, 36, 37] of recent researches [38] in this

topic adopt the large pretrained T2I models [39, 40] for controllable image editing.

Among them, Imagic [41] and P2P [10] attempt structure-preserving editing via Stable
Diffusion (SD) models.

Imagic [41] requires fine-tuning the entire model for each

image. P2P [10] has no need to fine-tune the model and retrains the image structure

by assigning cross-attention maps from the original image to the edited one in the

corresponding text token.

2.4. Diffusion Inversion

As an important solution for text-guided image editing, diffusion-based inversion [12,

36, 42] can be performed naively by optimizing the latent representation, which shows

potential in editing tasks by deterministically calculating and encoding context infor-

mation into a latent space and then reconstructing the original image using this latent

representation. DDIM inversion [43] shows that a given real image can be recon-

structed by DDIM sampling [3]. DDIM provides a good starting point to synthesize
a given real image. However, DDIM is found lacking for text-guided diffusion mod-

els when classifier-free guidance (CFG) is applied, which is necessary for meaningful

editing. Leveraging optimization on null-text embedding, NTI [15] further improved

the image reconstruction quality when CFG is applied and retained the rich text-guided

editing capabilities of the SD model [1]. To enable text-guided editing on one-step dif-

fusion models, prior approaches such as TurboEdit [5] adapt the training-free DDPM-
Inversion [8] for 4-step diffusion models. In contrast, methods like TurboEdit [6] and

6

Figure 3: Our method TFinv is composed of two stages: the iterative noise alignment (iterNA) and suffix
learning (suffL). The iterNA stage focuses on refining the noisy latent ˜zT , ensuring it aligns closely with

the ideal normal Gaussian distribution while maintaining the ability to reconstruct the real image z0. The
suffL stage further enhances reconstruction quality by updating the textual conditioning mechanism, which
is achieved by introducing additional learnable suffix tokens appending to the textual prompt. These tokens

contribute to improving reconstruction without compromising the flexibility of the editing process. Finally,
real image editing is performed effortlessly by modifying the conditional textual prompts. This process can

be further augmented by employing our cross-attention-based mask mechanism depicted in Sec. 3.3, which

preserves critical background details while focusing edits on specified regions.

SwiftEdit [14] employ resource-intensive training of specifically designed networks to
predict the inverted noises. In this paper, we focus on achieving effective and efficient
prompt-based editing performance on one-step diffusion models—a challenge that ex-

isting methods have yet to address.

3. Method

In this section, we present TFinv, a novel training-free framework for image editing
within one-step diffusion models. In section 3.1, we provide an introduction to the
fundamental concepts of the diffusion model. Subsequently, we expound upon the

design of our framework in Section 3.2, which includes two stages, namely iterNA and
suffL. Finally, we delve into the editing process in Section 3.3.

7

UNet"A round cake"UNet"A round cake <s1> <s2> <s3>"Stage 2: SuffLImage EditingUNetTarget Prompt"A round cake <s1> <s2> <s3>""A square cake <s1> <s2> <s3>""A round donut<s1> <s2> <s3>""A round chocolatecake <s1> <s2><s3>""A roundmacaroon <s1><s2> <s3>"Stage 1: IterNA3.1. Preliminaries

3.1.1. Latent Diffusion Models

Latent Diffusion Model (LDM) [1] is the most widely applied T2I diffusion models
and the distillation teacher model for current few-step diffusion models [4, 2], which

consists of two main components: (i) An auto-encoder — that transforms an image I
into a latent code z0 = E(I) while the decoder reconstructs the latent code back to the
original image such that D(E(I)) ≈ I; and (ii) Diffusion model — can be conditioned

using class labels, segmentation masks, or textual input. Let ψξ(P) represent the tex-

tual conditioning mechanism that converts a condition P into a conditional vector for

LDMs. The LDM model is refined using the noise reconstruction loss:

LLDM = Ez0∼E(x),ϵ∼N(0,1)∥ϵ − ϵθ(zt, t, ψξ(P))∥2
2

(1)

The backbone ϵθ is a conditional UNet which predicts the added noise. In particu-
lar, text-guided diffusion models aim to generate an image from the random noise zT
and a conditional prompt P. We further itemize textual condition as Ctext = ψξ(P).

where ψξ is the CLIP text encoder [44]. The cross-attention map is derived from

ϵθ(zt, t, Ctext). They are computed from the deep features of noisy image ζ(zt) which
are projected to a query matrix Qt = lQ(ζ(zt)), and the textual embedding which is
projected to a key matrix K = lK(Ctext). Then the attention map is computed according
to: At = so f tmax(Qt · KT /

d) where d is the latent dimension, and the cell [At]i j

√

defines the weight of the j-th token on the latent pixel i. After predicting the noise,
diffusion schedulers [3, 45] are used to predict the latent zt−1. As an example with the

deterministeic DDIM scheduler [46], the formula is:
√

(cid:18) (cid:113)

(cid:113)

zt +

αt−1

1
αt−1

− 1 −

zt−1 =

(cid:113) αt−1
αt

(cid:19)

1
αt

− 1

· ϵθ(zt, t, Ctext)

(2)

where αt is a predefined scalar function.

To accelerate the diffusion sampling process, various methods distill the original
sampling steps Tteacher = [1, T ] of the teacher model into few student anchor steps
T student = υ1, υ2, ..., υn where n = 1, 2, 4 in most cases. More specifically, one-step
diffusion model G aims to transform a noise input zT ∼ N(0, 1) directly into an image
latent without any iterative denoising steps, hence z0 = G(zT , T, Ctext). In this paper,

8

we build on the state-of-the-art one-step diffusion model SD-Turbo [4] as the backbone

for real image inversion and editing.

3.1.2. DDIM inversion

Different from inferring a real image from Gaussian noise as in DDIM sampling,

DDIM Inversion aims finding an initial noise zT that reconstructs the input latent code

z0 upon sampling. Since we aim at precisely reconstructing a given image for future

editing, we employ the deterministic DDIM sampling [3]:

zt+1 =

√

¯αt+1 fθ(zt, t, Ctext) + (cid:112)

1 − ¯αt+1ϵθ(zt, t, Ctext)

(3)

where ¯αt+1 is the scaling factor defined and fθ(zt, t, Ctext) predicts the final denoised

latent z0 as:

fθ(zt, t, Ctext) = (cid:104)

zt −

(cid:112)

(cid:105)
1 − ¯αtϵθ(zt, t, Ctext)

/

√

¯αt

(4)

We denote the DDIM inversion to return the initial latent ˜zT by τ steps as ˜zT = DInvτ.

3.2. Training-Free Inversion (TFinv)

Our method framework diagram is shown in Fig 3. Given the real image I for edit-
ing, the first step is to compute an initial noise ˜zT = DInvτ through DDIM inversion

as the starting point for both reconstruction and editing tasks. However, our analysis

(Fig. 1) reveals that the misalignment between the image and the text prompt, namely

the caption gap, significantly impedes convergence during image reconstruction. Fur-

thermore, as shown in Fig. 2, naively applying one-step DDIM inversion results in

reduced editability. We hypothesize that this reduction in editability stems from the

source image patterns being retained in the inverted initial noise ˜zT . This retention

imposes constraints on the initial latent editability, a phenomenon consistent with pre-
vious observations [14, 15]. From the view of diffusion model training, the issues of

distribution gaps [17] and signal leakage [18] naturally arise due to inherent proper-
ties of the diffusion process. These terms describe a shared phenomenon: after DDIM

inversion, the latent zT —generated by adding Gaussian noise to z0—deviates from a

true standard Gaussian distribution. Instead, it retains residual patterns or priors from
the input image. This leads to a biased noise distribution during the forward diffusion,

9

causing structural layout to persist even at high noise levels. Such residual bias disrupts

the alignment needed for accurate reconstruction in the reverse T2I generation from zT

to z0. Moreover, this issue becomes more pronounced with fewer inversion steps τ

in the DDIM process. A reduced τ exacerbates the distribution gap, thereby ampli-

fying the misalignment during reconstruction and further diminishing the flexibility
required for effective editing. These findings highlight the critical need for alternative
techniques like iterNA and suffL to address these challenges.

3.2.1. Stage 1: Iterative Noise Alignment (iterNA)

After obtaining the initial noisy latent ˜zT = DInvτ, we reconstruct the predicted real
image using the one-step diffusion model G as: ˜z0 = G(˜zT , T, Ctext). Unlike methods
that train new T2I diffusion models [47] or introduce additional modules [6, 14] to

bridge the image appearance gap, we iteratively update the latent ˜zT by minimizing a

combination of the reconstruction loss and the KL divergence:

+ λ · DKL(˜zT ||N(0, 1))

L1 = ∥z0 − ˜z0∥2
2
˜zT = ˜zT − ∇˜zT L1

(5)

(6)

where λ is a trade-off parameter. Updated with both losses Lmse and LKL, the noisy

latent is able to reconstruct the input image I while getting close to the ideal normal

distribution. After updating the latent with Niter steps, we denote the final noisy latent
as ¯zT = ˜zNiter

and freeze it in the following processes.

T

3.2.2. Stage 2: Suffix Learning (suffL)

In the second stage, we aim to enhance the representation of input caption condi-

tions. Instead of directly updating the input prompt embeddings Ctext, which may lead
to overfitting to the input image and degrade editability, we introduce several suffix
tokens to aid in restoring the input images. These suffix tokens, denoted as ⟨s∗⟩, are

randomly initialized and appended to the input text prompt. They serve solely for re-

construction purposes and do not carry any semantic meaning. We further denote the
number of suffix tokens as Ns∗. For example, for Ns∗ = 3, given the input text prompt

10

P=“A photo of a round cake”, the rewritten prompt with suffix tokens becomes: P∗=“A

photo of a round cake ⟨s1⟩⟨s2⟩⟨s3⟩”.

The corresponding textual embedding is then updated as: C∗

text

= ψξ(P∗). With the

updated textual embedding, the generated image is obtained as: ¯z0 = G(¯zT , T, C∗
During training, the suffix tokens are optimized using the MSE loss:

text).

L2 = ∥z0 − ¯z0∥2
2

s∗ = s∗ − ∇s∗L2

(7)

(8)

This ensures the suffix tokens complement the reconstruction process without com-

promising editing flexibility.

3.3. Text-Guided Image Editing

After performing the proposed diffusion inversion (TFinv), we can achieve text-

guided image editing by simply modifying the source prompt into the desired target

prompt. The naive editing result can be expressed as: ¯zedit

= G(¯zT , T, Cedit
text), where the
= ψξ(Pedit). And the editing prompt is
target prompt embedding is computed as Cedit
text
also appended with the additional Ns∗ suffixes Ns∗ for consistency. For instance, if the

0

user wants to modify “a round cake” into “a square cake”, the editing prompt becomes:
Pedit =“A photo of a square cake ⟨s1⟩⟨s2⟩⟨s3⟩” by appending these three new learned
suffix tokens. This simple modification in the prompt allows for flexible and efficient

text-guided image editing, leveraging the reconstructed latent and maintaining high

editability.

4. Experiments

In this section, we provide comprehensive information about the dataset bench-

marks and evaluation metrics employed in Section 4.1. Subsequently, we delve into

the compared methods in Section 4.2 and the implementation details in Section 4.3.

Following that, the experimental results, including qualitative and quantitative com-

parisons, are presented in Sections 4.4. Lastly, we show the ablation study outlined in

Section 4.5.

11

4.1. Dataset and Evaluation Metrics

We evaluate the proposed method using the PIE-Bench dataset [21], which con-

sists of 700 images from both natural and artificial scenes. Each image is annotated

with one of 10 editing types. For fair benchmarking, we adopt seven evaluation met-

rics from Direct-Inversion [21] to assess the quality of image editing. Specifically, the

evaluation includes: 1) Edit prompt-image consistency with both the entire image and

the edited regions, measuring the alignment between the edits and the text prompt. 2)

Structure-Dist [48] for assessing structural preservation during editing. 3) Background

preservation metrics, including PSNR, LPIPS [49], MSE, and SSIM [50], to quantify

the retention of unedited regions. While edit prompt-image consistency evaluates ed-

itability, the remaining CLIP-based [44] metrics assess the preservation of the original

image’s knowledge and details. All experiments were conducted on a single NVIDIA

A40 GPU, and we report the average performance across all images in the dataset.

4.2. Compared Methods

We compare our method TFinv against several state-of-the-art image inversion
and editing approaches designed for few-step diffusion models. Specifically, we in-

clude Null-Text Inversion (NTI) [15], DDPM-Inv [8], ReNoise [7], TurboEdit [5],

FlowAlign [51] and SwiftEdit [14]. We reproduce their results using the PIE-Bench [42]

dataset, a benchmark specifically curated for evaluating text-guided image inversion

and editing tasks. To ensure a fair comparison, we evaluate these methods under con-
figurations of 1, 2 and 4 sampling steps. This setup highlights the efficiency and effec-
tiveness of each method under constrained diffusion settings, allowing us to benchmark

performance on both reconstruction and editing tasks.

4.3. Implementation Details

Our method, TFinv, is built upon the SD-Turbo [4] one-step model as the back-
bone. To optimize both the noisy latent zT and the suffix tokens s∗ during the two

updating stages, we employ the AdamW optimizer [52] with a learning rate of 2e−2.
Two stages totally involve Niter = 600 iterations. The initialization of the noisy latent

12

Figure 4: Qualitative comparison over the PIE-Bench dataset [42] demonstrates that our method, TFinv,
surpasses existing approaches in the context of few-step diffusion model-based editing tasks. Numbers in
the brackets denote the number of diffusion model steps.

˜zT is achieved through DDIM inversion [3] with τ = 30 steps to strike a balance be-
tween effective inversion and editability. The trade-off hyperparameter is λ = 1.0 by

default.

4.4. Experimental Results

4.4.1. Qualitative Comparisons

The main qualitative comparisons are presented in Fig. 4. None of the baseline
methods achieve satisfactory image editing using one-step diffusion models. Specifi-

cally, NTI [15] preserves the input image reconstruction with high fidelity but fails to

generate meaningful edits. TurboEdit [5] and DDPM-Inv [8] produce blurry outputs,

demonstrating poor performance in both reconstruction and editing. FlowAlign [51] is
able to respond to the designated editing regions, yet it still fails to generate effective

edits.

13

A cup of coffeewith drawing oftulip putted onthe wooden plateA cup of coffeewith drawing oflion putted on thewooden plateTFInv (1)TurboEdit (1)NTI (1)ReNoise (1)DDPM-Inv (1)The arctic skyA castle in the arctic skyTwo birds sitting on a branchTwo origami birds sitting on a branchA cat shown in a low polygonal styleA fox shown in a low polygonal styleSource PromptTarget PromptInput ImageA cat shown in a low polygonal styleA fox shown in a low polygonal styleFlowAlign (1)A cat shown in a low polygonal styleA fox shown in a low polygonal styleTable 1: Quantitative Comparison with NTI [15], DDPM-Inv [8], ReNoise [7], TurboEdit [5],

FlowAlign [51] and SwiftEdit [14] over 7 evaluation metrics derived from the PIE-Bench [42]. The one-
step NTI is not included and proves ineffective for image editing, as demonstrated in Fig. 4 and Sec. 4.4.

Note that SwiftEdit [14]method requires training on a large-scale dataset.

Metrics

Steps

Method

Structure

Background Preservation

CLIP Similarity

Distance×103 ↓

PSNR ↑ LPIPS×103 ↓ MSE×104 ↓

SSIM×102 ↑ Whole ↑ Edited ↑

NTI+P2P [15]

DDPM-Inv+P2P [8]

ReNoise [7]

TurboEdit [5]

FlowAlign [51]

Swiftedit [14]

TFinv (Ours)

2

4

1

2

4

1

2

4

1

2

4

1

2

4

1

1

41.14

65.46

181.14

184.58

177.51

263.08

267.08

274.49

233.07

99.51

79.87

74.08

72.60

76.22

15.76

19.22

20.29

17.79

10.44

9.98

8.92

9.39

9.59

9.19

12.44

16.81

16.80

17.51

17.58

17.54

23.33

24.15

144.22

180.01

531.64

536.54

501.01

559.44

571.63

581.38

469.09

266.73

227.65

267.75.09

185.29

171.24

77.00

79.18

134.10

236.21

1066.27

1193.75

1521.06

1379.86

1317.77

1440.29

649.82

264.30

271.30

787.48

263.53

253.44

55.00

56.63

73.98

70.77

37.99

39.32

45.34

38.71

36.91

35.90

38.24

59.30

64.45

38.24

79.02

79.08

82.14

24.25

25.97

18.39

19.62

21.51

15.64

15.60

15.64

20.76

25.29

24.03

21.56

21.61

22.73

20.96

22.57

17.36

17.78

18.50

16.49

16.44

16.41

18.82

22.11

21.07

19.55

19.64

20.05

25.16

21.25

82.6

24.26

21.34

In general, for few-step diffusion model-based editing, NTI aligns with user target

prompts but still struggles to maintain consistency with the input image, particularly

distorting the background information. And all the compared methods distort the over-

all image content during editing, with the background often entirely lost. In contrast,

our proposed method, TFinv, achieves significantly better results even with the one-step
diffusion model. It demonstrates superior reconstruction quality while faithfully imple-

menting user-intended edits, preserving the integrity of the input image, including its
background. This underscores the efficacy of our approach in real-image inversion and

editing.

14

4.4.2. Quantitative Comparisons

As corroborated by our qualitative comparisons, the numeric results presented in
Table 1 further validate the efficiency and effectiveness of our proposed method, TFinv.

While NTI [15] achieves higher scores in certain reconstruction metrics, it does so at

the cost of completely bypassing the image editing stage, resulting in no meaningful ed-
its. This trade-off highlights the limitations of NTI when considering tasks that require

both accurate reconstruction and flexible, high-quality editing. As for the other meth-

ods, only TurboEdit [5] shows a marginal advantage in terms of the CLIP-score [44].
However, the qualitative results already decisively demonstrate the ineffectiveness of

this method, as it causes significant blurring of the background and a noticeable down-

grade in image quality. The large distance to our method in other metrics, such as

MSE, LPIPS, and SSIM, further corroborates this observation, confirming that Tur-

boEdit fails to provide a satisfactory solution for image editing when considering both

qualitative and quantitative factors. ReNoise [7] and DDPM-Inv [8], exhibit signifi-

cantly poorer performance compared to our method TFinv. This is evident from both

quantitative metrics and qualitative evaluations.

The aforementioned methods are all based on U-Net architectures. We further

compare our approach with FlowAlign [51], a flow-based method, which still lags

significantly behind our method. In addition, we compare against SwiftEdit [14], a

training-based approach, and observe comparable performance. It is worth noting that

SwiftEdit requires large-scale pretraining. In contrast, our method is training-free, rely-

ing only on the optimization of tokens and latents, which also results in lower memory

consumption.

In general, TFinv not only reconstructs images effectively but also enables precise

and user-preferred edits, maintaining a balance between editability and reconstruction

quality. This demonstrates the robustness and versatility of our approach compared to

existing methods.

15

Table 2: Time (in seconds) for 1–50 effective edits across different editing methods.

Method

1 edit

5 edits

10 edits

20 edits

50 edits

NTI+P2P [15] (50 steps)

DDIM-Inv+P2P [10] (50 steps)

ReNoise [7] (4 steps)

TFinv (Ours) (1 step)

134

25

5

120.4

670

125

25

122

1,340

2,680

250

50

124

500

100

128

6,700

1,250

250

145

4.4.3. Computational Efficiency

In terms of computational cost, each image undergoes the inversion process only

once, which takes approximately 2 minutes. Afterward, each image editing operation

requires only a single step and can be completed in about 0.4 seconds. We measured the

time required for 1–50 edits and compared it with standard multi-step editing methods

with the results presented in Table 2. The results indicate that a single edit takes 120.4

seconds, which is longer than conventional multi-step methods. However, for 50 edits,

the total time is only 145 seconds—significantly less than the 6,700 seconds required
by NTI+P2P [15] and the 1,250 seconds required by DDIM+P2P [10].

Table 3: Ablation study on the cross-attention-based mask mechanism.

Mask

Structure Dist.×103 ↓

Background Preservation

PSNR ↑ LPIPS×103 ↓ MSE×104 ↓

SSIM×102 ↑

✓

✗

8.36

25.04

28.82

22.76

41.02

100.48

24.15

78.12

86.37

80.76

4.5. Ablation Studies

4.5.1. Cross-Attention Guided Editing

For improved background preservation during text-guided image editing, we in-

vestigate the localization information encoded within cross-attention maps obtained

during the DDIM inversion process. As stated in previous research [10, 53, 13], these

maps inherently contain rich spatial and semantic information about how the model

16

Table 4: Ablation studies on token design and caption sources.

Setting

Config

#Tokens

Structure

Dist.×103 ↓

PSNR ↑

CLIP Similarity

Whole ↑ Edited ↑

Prefix
Suffix
Suffix
Suffix

-

-

-

-

-

-

PIE-Bench

LLaVA

Token Position & Number

1

1

3

5

3

3

14.18

25.06

16.36

13.89

25.75

23.04

25.52

25.73

23.22

24.81

23.82

23.08

21.66

22.66

22.02

21.07

Caption Source

16.36

19.89

25.52

23.93

23.82

24.23

22.02

22.36

Table 5: Ablation study on the hyperparameter λ.

λ

Structure Dist.×103 ↓

PSNR ↑

SSIM×102 ↑

0.1

1

5

10

50

15.11

15.87

17.17

17.13

16.73

25.60

25.52

25.12

25.25

24.78

85.34

85.30

84.95

84.65

84.07

CLIP Similarity

Whole ↑ Edited ↑

23.75

23.82

23.76

23.68

23.51

21.47

22.02

22.10

21.56

21.59

interprets the image regions in relation to the input text prompt. By visualizing the av-

erage cross-attention maps [At]i j, t ∈ [1, T ] during the inversion DInvτ, we derive the

average cross-attention maps corresponding to the main object as [A]ob j. Afterwards,
we normalize it into the range [0, 1] as mask M = [A]ob j/{max([A]ob j)−min([A]ob j)}.

During the editing process, we use the mask to merge the output from the original real

17

image branch and the editing branch as:

ˆzedit
0

= ¯zedit
0

· M + ¯z0 · (1 − M)

(9)

This formula effectively achieves image editing tasks while ensuring robust background

preservation. By leveraging cross-attention maps to guide the fusion of edited and orig-
inal image latents, it strikes a trade-off between maintaining the background fidelity and

applying precise text-guided edits to the target regions. In Fig. 7, we present the editing
effects with and without masks.

Table 3 compares the performance with and without the proposed mask mechanism.

Incorporating the cross-attention-based mask mechanism enhances background preser-

vation, ensuring that non-edited regions retain their original structure and appearance.

However, this comes at the cost of a slight decrease in image editing performance, par-
ticularly in terms of edit prompt alignment. Given this trade-off, we consider the mask

mechanism as an optional choice tailored for tasks that prioritize background integrity

in real image editing scenarios.

4.5.2. Ablate prefix and suffix tokens

Table 4 and Fig.5 present the ablation results on the usage of prefix and suffix to-

kens, which aims to solve the caption gap issue. While applying prefix tokens can

achieve reasonable image reconstruction, it significantly compromises the editing ca-

pability due to the substantial distortion introduced to the text embeddings. In contrast,
leveraging suffix token learning ensures both accurate reconstruction and effective edit-
ing. Notably, the use of 3 suffix tokens strikes an optimal trade-off, balancing the fi-

delity of reconstruction and the flexibility of editing in our proposed method, TFinv.

4.5.3. Caption Source

Table 4 provides an analysis of the influence of caption sources on both inversion

and editing performance. Among the evaluated sources, LLaVa [54]-generated cap-

tions demonstrate superior ability to describe input images accurately, enhancing text-

image alignment during editing. While the improved alignment contributes to better

editing outcomes, it comes at a slight cost in terms of preserving the original image’s

18

structure and background integrity. These findings underscore the trade-off between

semantic alignment and structural fidelity, emphasizing the importance of carefully se-

lecting or generating captions tailored to specific editing objectives.

Additionally, Fig 6 demonstrates that TFinv is robust in text-guided image editing
with longer captions. It effectively handles repeated object-related terms, accurately

applying complex textual guidance while preserving the semantic coherence and struc-

tural integrity of the images.

4.5.4. Hyperparameters

We conducted an ablation study to systematically determine appropriate hyperpa-

rameters for λ in Eq. 6. We varied λ across a range of [0.1, 50.0] and evaluated the

impact on both image reconstruction and editing performance. The results of five rep-

resentative trials are summarized in Table 5. Notably, our experiments indicate that λ is

the optimal choice, achieving the best balance between maintaining input image fidelity
during reconstruction and enabling effective user-guided editing. As such, λ = 1.0 has

been set as the default value throughout this paper. These findings highlight the sensi-

tivity of λ and its critical role in balancing reconstruction and editing performance.

4.5.5. Backbone

To further evaluate the effectiveness and generalizability of the proposed method,
we conduct experiments across different generative backbones. In addition to the re-

sults on SD-Turbo, we apply TFinv to the LCM model for validation.

As shown in Fig. 8, even when the underlying generative model is replaced, our

method consistently achieves reliable and accurate editing results, while preserving se-

mantic consistency and structural details. These results demonstrate that the proposed

approach is not tied to a specific generative framework and exhibits strong generaliza-

tion capability.

4.6. Limitations and Discussions

4.6.1. Limitations

The proposed method has several limitations. While the inference process requires

only one step for editing, the inversion procedure remains computationally intensive:

19

Figure 5: We analyze the impact of prefix token learning and suffix token learning on performance, consid-

ering the number of additional tokens (in brackets) in each case. While prefix tokens contribute positively to

image reconstruction (right-side figure), they heavily influence the text embeddings. This strong influence

often distorts the alignment between the prompt and the image, thereby compromising editing flexibility.
Adding suffix tokens—especially with 3 additional tokens—strikes a balance between reconstruction quality
and editing capability. The suffix tokens operate independently of the main prompt semantics, relieving the
caption gap while preserving the inherent flexibility required for effective image editing.

20

A dog is lyingdown on a whitebackgroundA white tiger onthe bround groundA cartoon of a boywalking with hisdog in autumnA lion is lyingdown on a whitebackgroundA white cat on thebround groundA cartoon of a girlwalking with hisdog in autumnInput ImagePrefix (1)Suffix (1)Suffix (3)Suffix (5)Prefix (1)(Reconstruction)Suffix (1)(Reconstruction)Suffix (3)(Reconstruction)Suffix (5)(Reconstruction)A dog is lyingdown on a whitebackgroundA white tiger onthe bround groundA cartoon of a boywalking with hisdog in autumnA lion is lyingdown on a whitebackgroundA white cat on thebround groundA cartoon of a girlwalking with hisdog in autumnInput ImageFigure 6: We further demonstrate the robustness of our method in handling text-guided image editing

with longer captions with editing (left) and reconstruction (right) results. Notably, our approach TFinv
remains effective even when object-related terms are repeated multiple times within the input caption. This

highlights its capability to accurately interpret and apply complex textual guidance, ensuring that edits align

with the input prompt while preserving the semantic coherence and structural integrity of the images.

Figure 7: We explore the cross-attention-based mask mechanism and observe that it significantly improves

background preservation during the editing process. This advantage is particularly evident in the bottom

image, where the street lamp—a critical background element—is well-preserved.

21

A brown and white dog lyingon a white background. Thedog appears to be relaxed andenjoying its time. The dog'stongue is sticking out, addinga playful and friendly vibe tothe scene.A boy walking his dog on aleash. The dog is positioned onthe left side of the boy, and theboy is walking on the rightside.The boy is wearing abackpack, which is visible onhis back.A white tiger lying on theground in a dirt area. Thetiger appears to be relaxedand enjoying the sun.Input ImageSuffix (3)Suffix (3)(Reconstruction)A brown and white lion lyingon a white background. Thelion appears to be relaxedand enjoying its time.The lion's tongue is stickingout, adding a playful andfriendly vibe to the scene.A white cat lying on theground in a dirt area.The cat appears to be relaxedand enjoying the sun.A girl walking his dog on aleash. The dog is positioned onthe left side of the girl, andthe girl is walking on the rightside.The girl is wearing abackpack, which is visible onhis back.A cute dogholding a red heartA cute dogholding a pinkheartA park benchand red trees ina flat styleA park benchand pink treesin a flat styleInput Imagew/ Maskw/o MaskFigure 8: Qualitative comparison of editing results across different generative frameworks (SD-Turbo and

LCM), demonstrating the generalization capability of the proposed method.

a standard setting of 600 optimization steps takes approximately 2 minutes per im-

age. Although inversion is required only once per image, the overall runtime is still

dominated by this stage, which limits scalability in large-scale or real-time applica-
tions.This observation reflects a trade-off between training-free editing flexibility and
computational efficiency. In addition, the number of optimization steps is also a factor

to consider. While too many optimization steps can preserve the background well, they
can weaken editing capabilities, which reflects the trade-off between reconstruction and

editing.

4.6.2. Discussions

The proposed method enables image editing without requiring model fine-tuning,
making it readily applicable to pretrained diffusion models. This advantage signif-

icantly lowers the barrier to deployment and removes the dependence on additional

training data or costly retraining procedures. Such flexibility highlights the potential of

the method for practical and scalable applications.

However, the current approach still involves a relatively high optimization cost,
which may limit its efficiency in real-world scenarios. Future work could address this

22

A modern bedroom with a bed and apainting on thewallPen and inksketch of a modernbedroom  with abed and a paintingon the wallInput ImageSource PromptTarget PromptEdited ImageA lake withmountains in thebackgroundOil painting of alake withmountains in thebackgroundInput ImageSource PromptTarget PromptEdited Imagelimitation by investigating more effective initialization strategies and designing more
efficient optimization algorithms, thereby improving both computational efficiency and

usability.

In addition, the method is currently restricted to U-Net–based architectures. Con-
sidering the growing importance of transformer-based diffusion frameworks, such as

MMDiT, extending the proposed approach to these models represents an important

direction for future research and could further broaden its applicability.

5. Conclusion

In this paper, we introduce a novel, training-free inversion (TFinv) framework for
text-guided image editing utilizing one-step diffusion models, overcoming the caption

gap and initial latent editability issues. By proposing innovative techniques such as
iterative noise alignment (iterNA) and suffix learning (suffL), we enable accurate real
image inversion and seamless editing within the one-step diffusion framework. Fur-

thermore, our cross-attention-based mask editing mechanism ensures precise, localized
modifications while preserving background details, offering a unique balance between
flexibility and efficiency. Extensive experiments demonstrate that our method, TFinv,

achieves state-of-the-art editing performance, outperforming existing methods in terms

of both speed and quality. This work represents a significant step toward making high-

quality, real-time image editing practical for a wide range of applications, including

on-device deployments, paving the way for future advancements in the field.

References

[1] R. Rombach, A. Blattmann, D. Lorenz, P. Esser, B. Ommer, High-resolution im-
age synthesis with latent diffusion models, in: Proceedings of the IEEE/CVF Con-

ference on Computer Vision and Pattern Recognition (CVPR), 2022, pp. 10684–

10695.

[2] S. Luo, Y. Tan, L. Huang, J. Li, H. Zhao, Latent consistency models: Synthesizing

high-resolution images with few-step inference, arXiv preprint arXiv:2310.04378

(2023).

23

[3] J. Song, C. Meng, S. Ermon, Denoising diffusion implicit models, in: Interna-

tional Conference on Learning Representations, 2021.

[4] A. Sauer, D. Lorenz, A. Blattmann, R. Rombach, Adversarial diffusion distilla-

tion, ECCV (2024).

[5] G. Deutch, R. Gal, D. Garibi, O. Patashnik, D. Cohen-Or, Turboedit: Text-based
image editing using few-step diffusion models, in: SIGGRAPH Asia 2024 Con-

ference Papers, 2024, pp. 1–12.

[6] Z. Wu, N. Kolkin, J. Brandt, R. Zhang, E. Shechtman, Turboedit: Instant text-

based image editing, in: European Conference on Computer Vision, Springer,

2025, pp. 365–381.

[7] D. Garibi, O. Patashnik, A. Voynov, H. Averbuch-Elor, D. Cohen-Or, Renoise:

Real image inversion through iterative noising, in: European Conference on Com-

puter Vision, Springer, 2024, pp. 395–413.

[8] I. Huberman-Spiegelglas, V. Kulikov, T. Michaeli, An edit friendly ddpm noise
space: Inversion and manipulations, in: Proceedings of the IEEE/CVF Confer-

ence on Computer Vision and Pattern Recognition, 2024, pp. 12469–12478.

[9] S. Wang, Y. Yan, X. Yang, R. Zhang, Q. Wang, G. Cheng, K. Huang, Point2pix-
zero: Point-driven refined diffusion for multi-object image editing, Pattern Recog-

nition 170 (2026) 112041.

[10] A. Hertz, R. Mokady, J. Tenenbaum, K. Aberman, Y. Pritch, D. Cohen-Or,

Prompt-to-prompt image editing with cross attention control, ICLR (2023).

[11] N. Tumanyan, M. Geyer, S. Bagon, T. Dekel, Plug-and-play diffusion features for
text-driven image-to-image translation, in: Proceedings of the IEEE/CVF Con-

ference on Computer Vision and Pattern Recognition, 2023, pp. 1921–1930.

[12] D. Miyake, A. Iohara, Y. Saito, T. Tanaka, Negative-prompt inversion: Fast
image inversion for editing with text-guided diffusion models, arXiv preprint

arXiv:2305.16807 (2023).

24

[13] K. Wang, F. Yang, S. Yang, M. A. Butt, J. van de Weijer, Dynamic prompt learn-

ing: Addressing cross-attention leakage for text-based image editing, NeurIPS

(2023).

[14] T.-T. Nguyen, Q. Nguyen, K. Nguyen, A. Tran, C. Pham, Swiftedit: Light-
text-guided image editing via one-step diffusion, arXiv preprint

ning fast

arXiv:2412.04301 (2024).

[15] R. Mokady, A. Hertz, K. Aberman, Y. Pritch, D. Cohen-Or, Null-text inversion

for editing real images using guided diffusion models, CVPR (2023).

[16] S. Li, J. van de Weijer, T. Hu, F. S. Khan, Q. Hou, Y. Wang, J. Yang, Stylediffu-

sion: Prompt-embedding inversion for text-based editing, Computational Visual

Media Conference (2024).

[17] Y. Zhang, J. Xing, E. Lo, J. Jia, Real-world image variation by aligning diffusion

inversion chain, Advances in Neural Information Processing Systems 36 (2024).

[18] M. N. Everaert, A. Fitsios, M. Bocchio, S. Arpa, S. Süsstrunk, R. Achanta,

Exploiting the signal-leak bias in diffusion models,
in: Proceedings of the
IEEE/CVF Winter Conference on Applications of Computer Vision, 2024, pp.

4025–4034.

[19] H. Liu, C. Li, Q. Wu, Y. J. Lee, Visual instruction tuning, Advances in neural

information processing systems 36 (2024).

[20] H. Liu, C. Li, Y. Li, Y. J. Lee, Improved baselines with visual instruction tuning,
in: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern

Recognition, 2024, pp. 26296–26306.

[21] X. Ju, A. Zeng, Y. Bian, S. Liu, Q. Xu, Direct inversion: Boosting diffusion-based

editing with 3 lines of code, arXiv preprint arXiv:2310.01506 (2023).

[22] C. Saharia, W. Chan, S. Saxena, L. Li, J. Whang, E. Denton, S. K. S.

Ghasemipour, B. K. Ayan, S. S. Mahdavi, R. G. Lopes, et al., Photorealistic text-
to-image diffusion models with deep language understanding, NeurIPS (2022).

25

[23] T. Yin, M. Gharbi, R. Zhang, E. Shechtman, F. Durand, W. T. Freeman, T. Park,
One-step diffusion with distribution matching distillation, in: CVPR, 2024, pp.

6613–6623.

[24] W. Luo, T. Hu, S. Zhang, J. Sun, Z. Li, Z. Zhang, Diff-instruct: A universal
approach for transferring knowledge from pre-trained diffusion models, NeurIPS

36 (2023).

[25] T. H. Nguyen, A. Tran, Swiftbrush: One-step text-to-image diffusion model with

variational score distillation, CVPR (2024).

[26] T. Karras, M. Aittala, S. Laine, E. Härkönen, J. Hellsten, J. Lehtinen, T. Aila,

Alias-free generative adversarial networks, in: NeurIPS, Vol. 34, 2021, pp. 852–

863.

[27] M. Pernuš, C. Fookes, V. Štruc, S. Dobrišek, Fice: Text-conditioned fashion-

image editing with guided gan inversion, Pattern Recognition 158 (2025) 111022.

[28] D. P. Kingma, M. Welling, Auto-encoding variational bayes, arXiv preprint

arXiv:1312.6114 (2013).

[29] P. Esser, R. Rombach, B. Ommer, Taming transformers for high-resolution image

synthesis, in: CVPR, 2021, pp. 12873–12883.

[30] A. Razavi, A. Van den Oord, O. Vinyals, Generating diverse high-fidelity images

with vq-vae-2, in: NeurIPS, 2019.

[31] A. Van Den Oord, N. Kalchbrenner, K. Kavukcuoglu, Pixel recurrent neural net-

works, in: ICML, 2016.

[32] L. Dinh, J. Sohl-Dickstein, S. Bengio, Density estimation using real nvp, ICLR

(2017).

[33] Y. Song, P. Dhariwal, M. Chen, I. Sutskever, Consistency models, in: Interna-

tional Conference on Machine Learning, PMLR, 2023, pp. 32211–32252.

26

[34] S. Luo, Y. Tan, L. Huang, J. Li, H. Zhao, Latent consistency models: Synthesizing

high-resolution images with few-step inference, arXiv preprint arXiv:2310.04378

(2023).

[35] C. Tang, K. Wang, J. van de Weijer, Iterinv: Iterative inversion for pixel-level t2i

models, Neurips 2023 workshop on Diffusion Models (2023).

[36] C. Tang, K. Wang, F. Yang, J. van de Weijer, Locinv: Localization-aware inver-

sion for text-guided image editing, arXiv preprint arXiv:2405.01496 (2024).

[37] Y. Lin, Y.-W. Chen, Y.-H. Tsai, L. Jiang, M.-H. Yang, Text-driven image editing
via learnable regions, in: Proceedings of the IEEE/CVF conference on computer

vision and pattern recognition, 2024, pp. 7059–7068.

[38] J. Huang, Y. Liu, J. Qin, S. Chen, Kv inversion: Kv embeddings learning for text-

conditioned real image action editing, arXiv preprint arXiv:2309.16608 (2023).

[39] H. Chang, H. Zhang, J. Barber, A. Maschinot, J. Lezama, L. Jiang, M.-H. Yang,

K. Murphy, W. T. Freeman, M. Rubinstein, et al., Muse: Text-to-image gener-

ation via masked generative transformers, International Conference on Machine

Learning (2023).

[40] A. Ramesh, P. Dhariwal, A. Nichol, C. Chu, M. Chen, Hierarchical text-

conditional image generation with clip latents, arXiv preprint arXiv:2204.06125

(2022).

[41] B. Kawar, S. Zada, O. Lang, O. Tov, H. Chang, T. Dekel, I. Mosseri, M. Irani,
Imagic: Text-based real image editing with diffusion models, CVPR (2023).

[42] X. Ju, A. Zeng, Y. Bian, S. Liu, Q. Xu, Direct inversion: Boosting diffusion-based

editing with 3 lines of code, arXiv preprint arXiv:2310.01506 (2023).

[43] P. Dhariwal, A. Nichol, Diffusion models beat gans on image synthesis, Advances

in Neural Information Processing Systems 34 (2021) 8780–8794.

[44] A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, G. Sastry,

A. Askell, P. Mishkin, J. Clark, et al., Learning transferable visual models from

27

natural language supervision, in: International conference on machine learning,

PMLR, 2021, pp. 8748–8763.

[45] C. Lu, Y. Zhou, F. Bao, J. Chen, C. Li, J. Zhu, Dpm-solver: A fast ode solver for
diffusion probabilistic model sampling in around 10 steps, Advances in Neural

Information Processing Systems 35 (2022) 5775–5787.

[46] J. Song, C. Meng, S. Ermon, Denoising diffusion implicit models, ICLR (2021).

[47] N. Starodubcev, M. Khoroshikh, A. Babenko, D. Baranchuk, Invertible consis-

tency distillation for text-guided image editing in around 7 steps, NeurIPS (2024).

[48] N. Tumanyan, O. Bar-Tal, S. Bagon, T. Dekel, Splicing vit features for semantic
appearance transfer, in: Proceedings of the IEEE/CVF Conference on Computer

Vision and Pattern Recognition, 2022, pp. 10748–10757.

[49] R. Zhang, P. Isola, A. A. Efros, E. Shechtman, O. Wang, The unreasonable ef-

fectiveness of deep features as a perceptual metric, in: Proceedings of the IEEE

conference on computer vision and pattern recognition, 2018, pp. 586–595.

[50] Z. Wang, E. P. Simoncelli, A. C. Bovik, Multiscale structural similarity for im-

age quality assessment, in: The Thrity-Seventh Asilomar Conference on Signals,

Systems & Computers, 2003, Vol. 2, Ieee, 2003, pp. 1398–1402.

[51] J. Kim, Y. Hong, J. Park, J. C. Ye, Flowalign: Trajectory-regularized, inversion-

free flow-based image editing, ICLR (2026).

[52] I. Loshchilov, F. Hutter, Decoupled weight decay regularization, arXiv preprint

arXiv:1711.05101 (2017).

[53] N. Tumanyan, M. Geyer, S. Bagon, T. Dekel, Plug-and-play diffusion features for

text-driven image-to-image translation, CVPR (2023).

[54] H. Touvron, T. Lavril, G. Izacard, X. Martinet, M.-A. Lachaux, T. Lacroix,
B. Rozière, N. Goyal, E. Hambro, F. Azhar, et al., Llama: Open and efficient

foundation language models, arXiv preprint arXiv:2302.13971 (2023).

28

