6
2
0
2

r
a

M
5
1

]

V
C
.
s
c
[

1
v
6
2
5
4
1
.
3
0
6
2
:
v
i
X
r
a

LatSearch: Latent Reward-Guided Search for
Faster Inference-Time Scaling in Video Diffusion

Zengqun Zhao1, Ziquan Liu1, Yu Cao1, Shaogang Gong1, Zhensong Zhang3,
Jifei Song3, Jiankang Deng2, Ioannis Patras1

1Queen Mary University of London, 2Imperial College London, 3Huawei R&D UK
https://zengqunzhao.github.io/LatSearch

Fig. 1: Text-to-video generations, comparing a vanilla model with LatSearch, a novel
faster inference-time scaling method in video generation. LatSearch significantly im-
proves sample quality by leveraging latent reward-guided computation allocation dur-
ing inference, enabling early evaluation of noisy latents and the selection of credible
candidates along the diffusion trajectory.

Abstract. The recent success of inference-time scaling in large language
models has inspired similar explorations in video diffusion. In particular,
motivated by the existence of “golden noise” that enhances video quality,
prior work has attempted to improve inference by optimising or searching
for better initial noise. However, these approaches have notable limita-
tions: they either rely on priors imposed at the beginning of noise sam-
pling or on rewards evaluated only on the denoised and decoded videos.
This leads to error accumulation, delayed and sparse reward signals, and
prohibitive computational cost, which prevents the use of stronger search
algorithms. Crucially, stronger search algorithms are precisely what could
unlock substantial gains in controllability, sample efficiency and genera-
tion quality for video diffusion, provided their computational cost can be

Prompt: A butterfly‘s wings changfrom white to yellow.Prompt: A clear glass of orange juice is gently poured into a glass of water.Prompt: Two white sheep are eating grass.Wan 1.3BWan 1.3B+LatSearchWan 1.3BWan 1.3B+LatSearchWan 1.3BWan 1.3B+LatSearch 
 
 
 
 
 
2

reduced. To fill in this gap, we enable efficient inference-time scaling for
video diffusion through latent reward guidance, which provides interme-
diate, informative and efficient feedback along the denoising trajectory.
We introduce a latent reward model that scores partially denoised la-
tents at arbitrary timesteps with respect to visual quality, motion qual-
ity, and text alignment. Building on this model, we propose LatSearch,
a novel inference-time search mechanism that performs Reward-Guided
Resampling and Pruning (RGRP). In the resampling stage, candidates
are sampled according to reward-normalised probabilities to reduce over-
reliance on the reward model. In the pruning stage, applied at the final
scheduled step, only the candidate with the highest cumulative reward is
retained, improving both quality and efficiency. We evaluate LatSearch
on the VBench-2.0 benchmark and demonstrate that it consistently im-
proves video generation across multiple evaluation dimensions compared
to the baseline Wan2.1 model. Compared with the state-of-the-art, our
approach achieves comparable or better quality while reducing runtime
by up to 79%.

Keywords: Video generation · Diffusion models · Latent reward models

1

Introduction

Given the wide range of applications of video generation, such as video edit-
ing [25], customisation [26], image animation [13], and world modelling [1], there
has been a growing interest in transferring the success of inference-time scaling
observed in large language models (LLMs) to diffusion-based video generation
models [30,34]. A natural way for better fidelity is to increase the number of de-
noising steps, which directly improves sample fidelity. However, recent research
has shown that inference-time scaling extends further than simply increasing
denoising steps [34]. Several studies have demonstrated the effectiveness of so-
called “golden noise”, specific initial noise realisations that reliably lead to higher-
quality generations, highlighting the significant role of noise initialisation in the
final generation quality [2, 27, 42, 63]. Consequently, many works now attempt
to allocate additional computation at inference time to improve the fidelity and
consistency of generated videos [20, 34, 37, 56].

A key problem in inference-time scaling for video diffusion lies in the inabil-
ity to evaluate intermediate latents reliably. Lacking such evaluations prohibits
a model from supporting more flexible strategies, such as early stopping for ef-
ficiency, resulting in errors introduced at the initial stage being accumulated
throughout the long denoising trajectory. Existing methods, however, largely
overlook this problem. Noise optimisation techniques bias the initialisation by
injecting noise into a reference video, applying temporal warping or optical flow,
or fusing frequency components of denoised latents [7, 9, 54, 59, 60]. However,
once the trajectory begins, they lack mechanisms to monitor and correct in-
termediate states. Noise search methods instead generate multiple candidates
and select the best based on fully decoded videos. Such models leverage strate-
gies such as Best-of-N sampling, beam search, evolutionary algorithms, or path

3

search [20, 34, 37, 46, 56]. These methods typically depend on reward models
or verifiers, which are chosen from standard metrics (FID, IS, DINO, CLIP),
or video-specific reward functions [31]. More recently, uncertainty measures de-
rived from attention maps have also been considered [27]. However, current noise
search methods operate only on final outputs, causing them to incur high compu-
tational cost from full video decoding and suffer from reward delay [29], limiting
their usefulness in guiding generation.

To address this limitation, we propose LatSearch, a faster and better infer-
ence time scaling method that integrates a latent reward model into video diffu-
sion. Unlike conventional verifiers that operate only on final decoded videos, our
reward model evaluates partially denoised latents at arbitrary timesteps, provid-
ing intermediate feedback on generation progress to facilitate efficient inference-
time search. By introducing process-level supervision, LatSearch can identify
and prune low-quality candidates early, thereby reducing unnecessary denoising
steps. This not only mitigates error accumulation and reward delay but also
avoids the heavy cost of repeatedly decoding full videos, making a more effi-
cient and effective search procedure possible. To enable inference-time search
guided by intermediate latents, we propose a latent reward model that evaluates
partially denoised latents at arbitrary timesteps with respect to visual quality,
motion quality, and text alignment. This model directly guides the search process
by scoring intermediate latents, enabling more fine-grained candidate selection
than final-video evaluation. For training, we construct a dataset of (prompt,
latent, timestep, video score, latent similarity) tuples, where latent similarity
measures the correspondence between an intermediate latent and the final clean
latent. The model is optimised with both a regression loss and a latent prefer-
ence loss to improve accuracy and robustness in intermediate reward estimation.
Building on this model, LatSearch introduces Reward-Guided Resampling and
Pruning (RGRP) to refine noise candidates during generation. The resampling
stage is inspired by importance sampling: instead of deterministically picking the
highest-reward candidate, we sample candidates according to reward-normalised
probabilities. This prevents over-reliance on the reward model, which may be im-
perfect. The pruning stage, applied at the final scheduled timestep, selects the
single candidate with the highest cumulative reward across timesteps, reducing
redundancy and significantly lowering the computational cost of the remaining
denoising process.

In summary, the main contributions of this work are as follows:

– We propose a reward model that evaluates partially denoised latents at arbi-
trary timesteps, providing process-level supervision on visual quality, motion
quality, and text alignment. Since intermediate latents lack explicit seman-
tics, we introduce a similarity-based grounding strategy and combine regres-
sion with preference losses to make latent-level reward estimation feasible.
– Building on this reward model, we design an inference-time scaling algo-
rithm that incorporates intermediate supervision directly into the denoising
trajectory. Candidates are probabilistically resampled according to reward-
normalised weights, duplicates are removed via uniqueness pruning, and cu-

4

mulative rewards are used for final selection, making latent reward actionable
for efficient search.

– On VBench2.0, LatSearch consistently improves video generation across cre-
ativity, commonsense, controllability, human fidelity, and physics. Compared
with state-of-the-art inference-time scaling methods, our approach achieves
comparable or better quality while reducing runtime by up to 79%.

2 Related Work
We review related work in two areas most relevant to our study: video generation
methods and inference-time scaling for diffusion models.
Video Generation. Early studies on video generation explored diverse parad-
igms, including VAEs [4, 47], GANs [6, 24], and autoregressive models [14, 18].
More recently, diffusion-based approaches have become the dominant paradigm
[13,19,57], achieving superior visual fidelity and scalability by extending the suc-
cess of image diffusion models. Progress in video diffusion has generally followed
two directions: (i) foundational models, which adapt image diffusion architec-
tures to the temporal domain, and (ii) enhancements, which improve fidelity,
efficiency, and controllability. In the text-to-video (T2V) setting, early models
extended U-Net–based image diffusion backbones with temporal modules, as in
Stable Video Diffusion (SVD) [5]. Subsequent works introduced improved train-
ing strategies for temporal coherence and motion quality, exemplified by Mod-
elScope [52], VideoCrafter [10], and AnimateDiff [19]. More recently, Diffusion
Transformers (DiTs) [40] have emerged as stronger backbones, offering improved
scalability and modelling capacity. At the same time, training objectives have
evolved beyond conventional denoising losses toward flow-based formulations,
enabling more efficient and stable optimisation. Works such as UViT [3] and Gen-
tron [11] first demonstrated the feasibility of Transformer-only backbones, inspir-
ing large-scale systems like Hunyuan Video [28], CogVideoX [57], and Wan [51].
Building on these foundation models, subsequent research has explored generat-
ing longer videos [35,39,43], improving temporal coherence [33,36,41], leveraging
human feedback [22, 31, 58, 64], enhancing controllability [12, 55], and improving
generation efficiency [50]. In our work, we build on the state-of-the-art Wan
model as the foundation for video generation, and investigate inference-time
scaling through latent reward guidance. While prior work has explored latent
reward models for few-shot video generation [16], they are limited to evaluating
the final denoised latent. In contrast, our approach evaluates intermediate states
across denoising timesteps, enabling more fine-grained and effective guidance.
Inference-Time Scaling for Diffusion Models. There is growing interest
in inference-time scaling for diffusion models, inspired by its success in large
language models (LLMs) [30, 34]. A straightforward scaling strategy is to in-
crease the number of denoising steps, which generally improves sample fidelity.
However, recent studies show that inference-time scaling extends far beyond
this [34]. In particular, the choice of initial noise has been identified as a key
factor in generation quality, with the notion of “golden noise” underscoring its
importance [2, 27, 42, 63]. As a result, many methods now dedicate additional
computation at inference time to either optimise the initial noise or search for

5

Fig. 2: An overview of a latent reward model (left) and the proposed latent reward-
guided inference-time search method, LatSearch (right). On the left, input latent tokens
are patchified, fused with timestep embeddings, and projected by a ViT encoder. To-
gether with instruction tokens, text prompts, and special query tokens ([VQ], [MQ],
[TA]), these form the input to a large language model. The model is trained using
a combination of regression and preference losses. On the right, LatSearch maintains
multiple candidate trajectories during a diffusion process. Candidates are periodically
scored by the latent reward model, resampled with uniqueness to encourage diversity,
and finally pruned based on cumulative rewards before decoding into the final video.

better noise samples [20, 34, 37, 56]. Noise optimisation approaches inject priors
into noise initialisation, for example by adding noise to a reference video [60],
warping noise via temporal correlation or optical flow [7, 9], or fusing frequency
components of denoised latents [54, 59]. While fusion-based methods avoid re-
liance on external inputs, they often require more iterations. Noise search ap-
proaches instead generate multiple candidates and evaluate the resulting videos.
Techniques include Best-of-N sampling [46], beam search [37, 56], evolutionary
search [20], and search-over-path strategies [34]. Candidate evaluation typically
relies on reward models or verifiers, ranging from traditional metrics such as
FID [21], IS [45], DINO [8], and CLIP [44], to video-specific reward models de-
signed for temporal quality assessment [31]. Beyond explicit search, recent work
has also explored estimating noise quality directly from model attention maps
using uncertainty-based measures [27]. Existing inference-time scaling methods
optimise or search over initial noise and evaluate only final videos, lacking inter-
mediate guidance. In contrast, we propose a latent reward model that assesses
partially denoised latents at arbitrary timesteps, providing fine-grained feedback
on visual quality, motion, and text alignment.

3 Method

Our approach, LatSearch, integrates a latent reward model with a reward-guided
search mechanism to scale video diffusion at inference time. In this section, we
first review the preliminaries of video diffusion models, then introduce a latent
reward model that provides intermediate evaluations throughout the denoising
process, and finally describe how these signals are incorporated into a reward-
guided search strategy for efficient and high-quality video generation.

ViT	ModelLatent	TokensInstructions[VQ][MQ]Prompt[TA]... ...... ...... ...Large	Language	ModelLinear	ProjectionLatent	PatchfierPreference	LossRegression	LossLatent	ALatent	BVQ	MQ	TA[2.95,					1.35,					0.04]Rewards	PredictionTimesteps	Embedding𝒟!"#$%#Latent Reward ModelTrainableFrozenPruningResamplingCandidates	Generation𝑡=0..............................LatSearchVideo	Diffusion	Process𝑧4𝑧456𝑧47𝑧48...𝑧459𝑧459!LatentReward	Model𝑧46𝑥Decoder𝑧4567𝑧4566𝑧4568𝑧4567𝑧4596𝑧4598𝑧7𝑧459!6𝑧459!8𝑧459!!𝑧459!!6𝑡=𝑇(𝑃𝑟𝑜𝑚𝑝𝑡+𝑇𝑒𝑚𝑝𝑙𝑎𝑡𝑒,𝐿𝑎𝑡𝑒𝑛𝑡,𝑇𝑖𝑚𝑒𝑠𝑡𝑒𝑝).........6

3.1 Preliminaries
Latent text-to-video diffusion models encode an F -frame clean video {x(i)}N
i=1 ∈
RF ×C×H×W into latent representations {z(i)
i=1 using an encoder E, where
C, H, W denote the channel, height, and width of each frame. For convenience,
we denote z0 = {z(i)
i=1 ∼ p0(z). The forward diffusion process [15] gradually
perturbs z0 into a noised latent zt according to

0 }N

0 }N

q(zt | z0) = N(cid:0)zt;

√

1 − ¯αt z0, ¯αtI(cid:1),

(1)

where ¯αt is the noise schedule coefficient at timestep t.

In text-to-video generation, a prompt p is encoded into a condition c =
Etext(p), which guides the denoising process. The training objective minimises
the mean squared error between the true noise ϵ ∼ N (0, I) and the predicted
noise:

Ez0,ϵ,t,c

(cid:104)

∥ϵ − ϵθ(z, t, c)∥2 (cid:105)
,

(2)

where ϵθ(zt, t, c) is the noise predictor parameterized by θ.

After training, we generate videos by solving the reverse diffusion ODE [49]
using the UniPC sampler [61], a second-order predictor–corrector framework
designed for fast and accurate sampling. The ODE is expressed as

dzt
dt

= fθ(zt, t, c),

(3)

where fθ is derived from ϵθ under the probability-flow formulation. To strengthen
text guidance, we apply classifier-free guidance (CFG) [23]:

θ (zt, t, c) = ϵθ(zt, t, ∅) + w(cid:2)ϵθ(zt, t, c) − ϵθ(zt, t, ∅)(cid:3),
ϵ w

(4)

where w ∈ R≥0 is the guidance scale and ∅ denotes the null text prompt.

At each denoising step ts → ts−1 with step size hs, UniPC applies a second-

order update of the form

zts−1 = zts + hs
2

(cid:16)

fθ(zts, ts, c) + fθ( ˜zts−1 , ts−1, c)

(cid:17)

,

(5)

where ˜zts−1 = zts + hsfθ(zts, ts, c) serves as a predictor. Finally, the terminal
latent z0 is decoded by D into an N -frame RGB video, {x(i)}N

i=1 = D(z0).

3.2 Latent Reward Model
To enable intermediate evaluations during video diffusion, we design a latent
reward model that can assign quality scores to partially denoised latents without
decoding to the video space. We first describe the construction of the training
dataset, then detail the architecture of the reward model, and finally present the
objective function used to optimise it.
Latent Reward Data Construction. Most reward assessors operate on ren-
dered videos and return video-level scores, making it nontrivial to supervise
rewards directly on latent representations. Concretely, given a prompt p and the

7

final denoised (“clear”) latent z0, the video-level reward vector is obtained on the
decoded video

r = (cid:0)rVQ, rMQ, rTA(cid:1)⊤

= R(cid:0)D(z0), p(cid:1),

(6)

where D is the decoder, p is the prompt, and R denotes external verifiers or hu-
man annotations for visual quality (VQ), motion quality (MQ), and text align-
ment (TA) [31]. However, our reward model must evaluate intermediate latents
zt extracted along the denoising trajectory. Since direct latent-level ground truth
is unavailable, we propose a similarity-grounded credit assignment. Specifically,
we ground video-level rewards to intermediate latents by measuring how much an
intermediate latent zt “contributes” to the final clear latent z0 via its similarity
to the clear latent. We define a cosine-based similarity, rescaled to [0, 1]:

st =

(cid:18)

1
2

1 +

⟨zt, z0⟩
∥zt∥2 ∥z0∥2

(cid:19)

∈ [0, 1].

(7)

The similarity st quantifies how close zt is to z0 in a task-relevant representation.
Finally, we assign latent-level targets by crediting each dimension of the video-
level reward proportionally to st:

˜rt = st · r = (cid:0)st rVQ, st rMQ, st rTA(cid:1)⊤

.

This yields the latent reward dataset

Dlatent = (cid:8) (zt, p, ˜rt, t) : t ∈ T (cid:9),

(8)

(9)

where T is the set of sampled timesteps.
Model Architecture. The reward model takes three inputs: a latent represen-
tation zt ∈ RF/4×C′×H/8×W/8 (where F , C ′, H, and W denotes video frames
number, latent channel, video height, and video width), the denoising step t, and
the text prompt p. These inputs are unified into a token sequence and processed
by a transformer-based backbone. Latent tokens: The intermediate latent ten-
sor zt is patchified by a lightweight 3D convolutional encoder, which partitions
the spatiotemporal volume into non-overlapping blocks and projects them into
embedding vectors. This yields a sequence of video tokens that capture both
spatial appearance and temporal motion. Step embedding: The denoising step
t is mapped to a learnable embedding vector et through an embedding layer.
This embedding is concatenated with the token sequence to provide the model
with explicit temporal information about the diffusion process. Prompt tokens:
The text prompt p is formatted using an instruction-style template designed for
reward modeling [31], and tokenized into instruction tokens. Special query to-
kens [VQ], [MQ], and [TA] are appended to the sequence to request predictions
for visual quality, motion quality, and text–video alignment, respectively. The
overall structure is illustrated on the left of Figure 2.

The unified token sequence is then processed by a transformer-based back-
bone, which outputs hidden states for the query tokens. Finally, the hidden states

8

corresponding to the three reward query tokens are extracted and projected by
a linear layer to obtain scalar scores:

ˆr = Linear

(cid:16)

h[VQ], h[MQ], h[TA](cid:17)

,

(10)

where h[·] denotes the hidden state of each query token. This yields the predicted
rewards (ˆrVQ, ˆrMQ, ˆrTA).
Training Objective. A latent reward model Rψ is optimised with a combina-
tion of a regression loss and a preference loss, showing in Appendix Algorithm 1.
Given the latent tensor zt, prompt p, and denoising step t, the model predicts
reward scores ˆr = Rψ(zt, p, t) across three dimensions. Since the latent reward
dataset Dlatent = {(zt, p, ˜rt, t)} already incorporates the similarity weighting,
the regression target for each dimension is ˜rd
t , where d ∈ {VQ, MQ, TA}. The
regression loss is therefore

reg = (cid:13)
Ld

(cid:13)ˆrd − ˜rd
t

(cid:13)
2
2.
(cid:13)

(11)

While regression provides absolute supervision, it does not enforce relative
ordering among candidates. Inspired by reinforcement learning from human feed-
back (RLHF) [38], we introduce a preference loss that encourages the model to
predict higher scores for better samples. For each pair (i, j) in a minibatch, we
define

∆ˆrd

ij = ˆrd

i − ˆrd
j ,

ij = I[rd
yd

i > rd
j ],

(12)

where yd
d. The preference loss is then formulated as:

ij denotes the ground-truth preference label for pair (i, j) in dimension

Ld

pref =

1
|Pd|

(cid:88)

(i,j)∈Pd

log(cid:0)1 + exp(cid:0) − (2yd

ij − 1) ∆ˆrd
ij

(cid:1)(cid:1) ,

(13)

where Pd is the set of preference pairs. This is equivalent to applying binary
cross-entropy on pairwise score differences.

The final loss is a weighted sum over dimensions d and both objectives:

(cid:88)

(cid:0)λd

L =
d∈{VQ,MQ,TA}

reg Ld

reg + λd

pref Ld

pref

(cid:1).

(14)

We optimise the reward model parameters ψ using stochastic gradient descent.
Regression loss anchors the predictions to absolute reward magnitudes, while
preference loss shapes the reward landscape to preserve relative orderings, anal-
ogous to the role of preference modelling in RLHF.

3.3 Latent Search with Reward-Guided Resampling and Pruning
We consider inference-time search as an importance-sampling-inspired procedure
on latent trajectories. Standard samplers such as DDIM [48] or UniPC [61] follow
a single trajectory, which may fall into suboptimal modes. To improve robustness,
we maintain a set of N candidate trajectories, inspired by sequential Monte

9

Carlo (SMC) methods [17], and iteratively refine this set during denoising. The
algorithm of the proposed latent search method is in Appendix Algorithm 2.
Candidate generation. At the initial timestep T , we generate candidates by
perturbing a base Gaussian noise z(0)
T with isotropic perturbations ϵi ∼ N (0, I):

z(i)
T =

(cid:112)

1 − η2 z(0)

T + η ϵi,

i = 1, . . . , N,

(15)

where η controls the candidate diversity. Each candidate is evolved independently
with a diffusion sampler.
Reward-guided resampling with uniqueness. Let Zt = {(z(i)
i=1 be
t
the candidate set at step t, where σi is the seed identity of candidate i (deter-
mined by its initial noise). At scoring steps t ∈ S, where S is the search schedule,
we obtain rewards r(t)
, p, t) and convert them to normalized weights

, σi)}N

i = Rψ(z(i)

t

π(t)
i =

exp(τ r(t)
i )
k=1 exp(τ r(t)
k )

(cid:80)N

,

π(t)
i = 1,

(cid:88)

i

(16)

where τ > 0 is a temperature.

keep the unique seeds only:

We then draw n(t) ∼ Multinomial(cid:0)N ; π(t)

1 , . . . , π(t)

N

(cid:1) with replacement, and

I (t) = supp(cid:0)n(t)(cid:1) = { i | n(t)

i > 0 },

t = (cid:8) (z(i)
Z +

t

, σi) : i ∈ I (t)(cid:9). (17)

The uniqueness operator, supp(·), removes multiplicities (duplicates of the same
seed) and thus avoids wasting compute on identical trajectories, in which the
survival probability of candidate i after uniqueness is 1 − (cid:0)1 − π(t)
. This
increases monotonically with its weight π(t)

i
Between two scoring steps, there are many intermediate denoising updates,

(cid:1)N

.

i

during which candidates evolve independently via the diffusion sampler.
Cumulative weighting and final pruning. We accumulate evidence across
scoring steps via an additive criterion c(t)
i = 0. At
the final scheduled step t′ = max(S), if multiple candidates remain, we prune
by selecting the seed with the highest cumulative weight:

i = c(t−1)

, in which c(0)

+ π(t)
i

i

i⋆ = arg max
i∈I(t′ )

c(t′)

i

,

z0 = z(i⋆)

0

.

(18)

The surviving latent z0 is then decoded into the final video.

Overall, LatSearch follows the spirit of importance sampling: multiple can-
didate trajectories are proposed in latent space, weighted according to reward
scores that act as surrogate importance factors, and resampled to balance ex-
ploration and exploitation. The final pruning step selects the most consistently
high-reward trajectory, yielding the decoded video.
4 Experiments

In this section, we evaluate the efficacy of our LatSearch through extensive ex-
periments on a large-scale text-to-video generation task. We will first detail

10

the implementations and then compare our method to other state-of-the-art
inference-time scaling methods for video generation. We finally present the abla-
tion studies. Additional qualitative comparisons and detailed experimental anal-
yses are provided in the Appendix.

4.1 Experimental Settings

Implementations. We adopt Qwen2-VL-3B [53] as the backbone for our re-
ward model, owing to its strong performance on multimodal understanding tasks
and its suitability for video–language alignment. To construct the latent reward
pairs dataset, we first sample 1,000 text prompts that are non-overlapping with
VBench-2.0. Using these prompts, we generate 5,000 videos with different ran-
dom seeds, while also storing the corresponding latents at selected timesteps and
their similarity to the final denoised latent. The dataset is partitioned into 80%
for training and 20% for testing. For latent reward model training, we initialise
the learning rate at 1e-4 and reduce it to 1e-5 at the 10th epoch. The model is
trained with a batch size of 4 and stopped at the 15th epoch. Both the regression
loss and preference loss are weighted equally with a coefficient of 1.0. We adopt
Wan2.1-1.3B [51] as the baseline video generative model, where inference steps
are set to 50 and the CFG scale to 5.0 as suggested in [51]. Following [20], each
generated video consists of 33 frames at a resolution of 832 × 480. For LatSearch,
the scoring schedule is applied at timesteps 10, 15, and 20. All experiments are
conducted on NVIDIA A100 GPUs.
Evaluation. To evaluate the performance of each method, we use VBench-
2.0 [62], a comprehensive benchmark that automatically evaluates video gen-
erative models for their intrinsic faithfulness. Specifically, VBench-2.0 assesses
video performance across five emerging dimensions beyond superficial faithful-
ness: Human Fidelity, Controllability, Creativity, Physics, and Commonsense.
The scores range from 0 to 100, with a higher score indicating better perfor-
mance in the corresponding aspects. For each noise prior, we generate 3,860
videos for VBench-2.0 evaluation. Detailed implementation settings and evalua-
tion protocols are provided in Appendix Sec. B.

4.2 Comparisons to State of the Art

To validate the effectiveness of our method for video inference-time scaling, we
first compare it against existing inference-time scaling approaches on VBench-
2.0. Specifically, we evaluate against methods that optimise the initial noise,
including FreeInit [54] and FreqPrior [59], as well as search-based approaches,
including VideoReward [31] and EvoSearch [20]. We report results across the
five evaluation dimensions of VBench-2.0, along with their averaged scores, and
also provide the inference time of each method. Full per-dimension evaluation
results are reported in Appendix Sec. C.4.

The main comparison results are reported in Table 1. For methods that opti-
mise the initial noise, although they do not significantly increase computational
cost, the absence of an effective verifier limits their effectiveness: simply extract-
ing temporal features from the latent space and feeding them back into the
initial noise fails to improve video generation quality. In contrast, search-based

11

Table 1: Comparison of inference-time scaling methods for video generation on
VBench-2.0. The table includes both optimisation-based and search-based approaches.
† indicates the use of DPM-Solver++ [32]. Bold numbers indicate the best results,
while underlined numbers indicate the second-best. ↑ denotes performance degrada-
tion and ↓ denotes performance increase.

Methods

Baseline

FreeInit [ECCV’24]
FreqPrior [ICLR’25]
VideoReward [NeurIPS’25]
EvoSearch† [arXiv’25]

LatSearch (Ours)
LatSearch† (Ours)

Creativity Commonsense Controllability Human Fidelity Physics

Average

Inference Time (s)

53.81

46.80
53.70
55.07
59.25

58.12
57.53

55.63

59.41
55.61
57.91
61.09

59.37
57.36

21.99

22.03
20.35
23.15
26.18

22.69
23.96

82.11

85.22
83.61
82.21
86.73

82.59
84.01

45.98

35.65
38.60
45.67
41.80

51.90

77.21 ± 0.26

49.82(−2.08) ↓ 308.87 ± 0.22(×4.00)
50.37(−1.53) ↓ 142.46 ± 0.81(×1.85)
52.80(+0.90) ↑ 283.63 ± 2.42(×3.67)
55.01(+3.11) ↑ 783.76 ± 3.15(×10.15)

46.44
53.84(+1.94) ↑ 182.43 ± 6.53(×2.36)
53.41 55.25(+3.35) ↑ 164.41 ± 4.79(×2.13)

Table 2: Comparison of varied search budgets N on VBench-2.0.

Search Budget N Creativity Commonsense Controllability Human Fidelity Physics
45.98

Baseline

55.63

53.81

21.99

82.11

Average

Inference Time (s)

51.90

77.21 ± 0.26

4
6
8

57.70
58.12
58.47

54.70
59.37
58.87

22.00
22.69
22.26

83.63
82.59
84.00

46.03
52.81(+0.91) 132.71 ± 2.55(×1.72)
46.44
53.84(+1.94) 182.43 ± 6.53(×2.36)
47.05 54.13(+2.23) 225.56 ± 15.57(×2.92)

approaches rely on output reward optimisation, either via greedy or evolution-
ary algorithms. While these methods improve quality, they require several times
more search time than the baseline, undermining efficiency. Our approach differs
in that it evaluates the latent states directly at intermediate steps and employs
a probabilistic sampling strategy to retain promising candidate seeds adaptively.
As shown in Table 1, our best configuration improves video quality by 3.35%
over the baseline, while requiring only 2.13× more computation. Compared to
FreqPrior, under the same computational budget, our method achieves a 2.44%
higher quality score. When compared with EvoSearch, although our method
achieves only a modest 0.24% gain in quality, it is 4.77× faster. Additional qual-
itative comparisons are provided in Appendix Sec. D.

4.3 Ablation Analysis

We conduct ablation studies to better understand the key design choices of
LatSearch. Additional analyses on credit assignment strategies, preference loss,
temperature sensitivity, and scoring schedules are provided in Appendix Sec. C.1
and C.2, together with a human preference study in Appendix Sec. C.3.
Effect of Search Budget N . We evaluate how the number of candidate trajec-
tories N influences the performance of LatSearch. As reported in Table 2, increas-
ing the search budget leads to consistent improvements across all VBench-2.0
dimensions. Moving from N = 4 to N = 6 yields noticeable gains, particularly in
Creativity, Commonsense, and Human Fidelity, demonstrating that maintaining
a larger pool of latent trajectories enables the search mechanism to explore richer
solution paths. Further increasing the budget to N = 8 continues to improve
performance, indicating that the proposed latent-level scoring and resampling
procedure can effectively utilise additional candidates when available. However,
the benefits gradually saturate with growing N . Although N = 8 produces the
strongest results, its marginal improvement over N = 6 is smaller compared to
the earlier jump from N = 4. Importantly, the increase in computational cost
remains moderate because evaluations are performed directly in latent space,

12

Fig. 3: Qualitative comparison with search-based video generation methods. Video-
Reward achieves strong semantic alignment but suffers from poor temporal dynamics.
EvoSearch improves both semantics and dynamics, yet requires heavy search cost. Our
LatSearch reaches comparable quality to EvoSearch while being nearly 5× faster. Re-
sults are better viewed with zoom-in.

Table 3: Video generation results on the Wan2.1-14B backbone.
Average

Methods Creativity Commonsense Controllability Human Fidelity Physics

Baseline
LatSearch

55.21
56.28

56.18
57.64

21.79
22.52

89.74
91.45

39.96
40.17 53.61(+1.03)

52.58

Table 4: Comparison of VBench-2.0 results under different search strategies and latent
reward model settings. A beam-search–style strategy is used for the variant without
our PGRP. PL denotes a latent reward model trained with preference loss.

Methods PL RGRP Creativity Commonsense Controllability Human Fidelity

Physics

Average

Inference Time (s)

Baseline ×
✓
LatSearch ×
✓

×

×
✓
✓

53.81

55.63

21.79

89.74

39.96

52.58

77.21 (±0.26)

56.63(+2.82)
56.44(+2.64)
58.12(+4.31)

57.07(+1.44)
58.51(+2.89)
59.37(+3.74)

22.34(+0.35)
22.28(+0.29)
22.69(+0.70)

82.54(+0.43)
84.33(+2.22)
82.59(+0.48)

43.16(−2.82)
171.23(±1.42)(×2.22)
45.54(−0.45)
182.43(±6.53)(×2.36)
46.44(+0.46) 53.84(+1.94) 182.43(±6.53)(×2.36)

52.35(+0.45)
53.42(+1.52)

avoiding repeated decoding into video space. This property allows LatSearch to
scale gracefully with search budget while remaining computationally practical.
Adaptability. To assess the generality of our approach, we evaluate LatSearch
on a larger video diffusion backbone. Because the method operates entirely in
latent space and does not rely on architecture-specific components, it naturally
extends to different model scales. When applied to the Wan2.1-14B backbone,
as the results shown in Table 3, LatSearch consistently improves video quality
across all VBench-2.0 dimensions, demonstrating that latent-level reward guid-
ance remains effective regardless of backbone capacity. These results confirm
that the proposed method is model-agnostic and can adapt reliably to stronger
or larger-generation models without modification.
Effectiveness of the RGRP. We compare RGRP with a beam search–style
approach that relies solely on cumulative reward scores. Concretely, both meth-
ods follow the same setting of scoring latent candidates at scheduled denoising
timesteps. The difference is that the beam search baseline retains a fixed num-
ber of seeds purely based on accumulated rewards, while our RGRP method
incorporates probabilistic resampling and pruning guided by reward signals. As
shown in Table 4, RGRP achieves consistently better results across most of the
five evaluation dimensions. On average, it improves video quality by 0.42% com-
pared to the beam search–style baseline, while incurring only a marginal increase
in computation. These results highlight the benefit of probabilistic selection in
balancing exploration and exploitation, leading to more robust search outcomes
than deterministic reward accumulation. This demonstrates that RGRP miti-
gates overfitting to accumulated reward signals and promotes more diverse yet
high-quality candidate selection.

Latency: 77.22s (Baseline)Latency: 284.66s (VideoReward)Latency: 782.34s (EvoSearch)Latency: 133.47s (Ours)Prompt: A giraffe with the wings of a bat, soaring above the trees in a mysterious flight.13

Table 5: VBench-2.0 evaluation results under different credit assignment strategies.
Creativity Commonsense Controllability Human Fidelity Physics

Methods

Average

Baseline

Uniform
Exponential
L2 Error
Cosine Similarity

53.81

54.98
54.50
55.78
58.12

55.63

52.40
52.09
56.64
59.37

21.99

21.44
21.63
22.20
22.69

82.11

84.98
83.03
82.12
82.59

45.98

47.75
49.30
46.95
46.44

51.90

52.31(+0.41)
52.11(+0.21)
52.74(+0.84)
53.84(+1.94)

Different Credit Assignment Strategies. To investigate how reward signals
should be propagated across denoising steps, we evaluate several credit assign-
ment strategies, including Uniform, Exponential, L2 Error, and Cosine Similar-
ity weighting. As shown in Table 5, Cosine Similarity achieves the best over-
all performance, improving the VBench-2.0 average score from 51.90 to 53.84.
This strategy notably enhances Creativity and Commonsense while maintaining
stable performance across Controllability and Physical plausibility. In contrast,
Uniform and Exponential weighting provide only marginal gains, suggesting that
naïvely distributing rewards across timesteps is insufficient. We hypothesise that
Cosine Similarity better aligns latent updates with semantic consistency, en-
abling more effective guidance during latent reward model training.
the Preference
Effectiveness of
Loss. To validate the effectiveness of
incorporating preference loss into the
latent reward model, we conduct ex-
periments from two perspectives: (1)
the consistency between the latent re-
ward and the video-level verifier, and
(2) the improvement in video genera-
tion quality under our proposed Lat-
Search framework. For the first perspec-
tive, we construct approximately 446K
latent pairs in the test set, with prefer-
ences computed from the corresponding
video scores and similarity to the final
clean latent. As shown in Figure 4, compared with regression loss, preference
loss improves the alignment accuracy by 3.1%, 2.65%, 2.96%, 3.54%, and 3.21%
at denoising steps of 10, 15, 20, 25, and 30, respectively. This demonstrates the
effectiveness of preference learning. Furthermore, we directly validate the prefer-
ence loss within our latent search method without RGRP. As shown in Table 4,
the use of preference loss leads to a 1.07% improvement in video quality. This
further highlights the effectiveness of our search algorithm: as the latent reward
model becomes stronger, our method consistently achieves better performance.
These results confirm that preference-based supervision is not only beneficial at
the model level but also translates into measurable improvements in downstream
video generation.
Inference Time Comparison. Table 6 presents a detailed runtime breakdown
across different methods. VideoReward and EvoSearch incur substantial com-
putational overhead due to repeated full video decoding and the maintenance

Fig. 4: Comparison of VQ, MQ, and TA
accuracy across different loss function set-
tings and denoising steps.

1015202530Latent Denoising Steps65.067.570.072.575.077.580.082.585.0Accuracy (%)Comparison of VQ, MQ, and TA AccuracyVQ w/o PLVQ w/ PLMQ w/o PLMQ w/ PLTA w/o PLTA w/ PL14

Table 6: Inference time comparison across different methods.
Methods DiT Time (↓) Decoder Time (↓) Reward Time (↓) Total Time (↓) VBench-2.0 Results (↑)
Baseline

67.46 ± 0.71
VideoReward 266.71 ± 0.40
EvoSearch 756.66 ± 1.27
LatSearch
156.11 ± 5.11

1.85 ± 0.26
10.12 ± 0.54
31.99 ± 0.96
1.88 ± 0.24

0
0.56 ± 0.33
1.92 ± 1.04
1.03 ± 0.06

69.31 ± 0.76
277.39 ± 0.75
790.57 ± 1.90
159.02 ± 5.12

51.82
52.80
55.01
55.25

of multiple candidate trajectories, resulting in significantly increased DiT and
decoder costs. For example, EvoSearch requires 756.66 seconds of DiT compu-
tation and 31.99 seconds of decoding on average, leading to a total runtime of
790.57 seconds.

In contrast, LatSearch operates directly in the latent space, keeping decoder
usage nearly identical to the baseline (1.88 vs. 1.85 seconds) and introducing
only a lightweight latent reward evaluation cost with 1.03 seconds. This effi-
ciency stems from the low overhead of latent-space operations: each DiT for-
ward step takes only 1.35 seconds, while latent reward evaluation requires 0.84
seconds per latent, substantially cheaper than full video decoding. As a result,
LatSearch achieves the best VBench-2.0 performance at 55.25% while requiring
only 159.02 seconds in total runtime, which is nearly 5× faster than EvoSearch
and substantially more efficient than VideoReward, requiring 277.39 seconds.

5 Conclusion

We have presented LatSearch, a new inference-time scaling framework for video
diffusion that addresses the limitations of existing methods, which either impose
priors on initial noise or evaluate only final decoded videos. By introducing a
latent reward model for intermediate evaluation and integrating it with Reward-
Guided Resampling and Pruning (RGRP), LatSearch achieves both higher video
quality and improved efficiency. Specifically, it attains 2.44% higher fidelity qual-
ity under equal compute cost, and is 4.77× faster when achieving the same
fidelity quality, compared to state-of-the-art methods. Experiments on VBench-
2.0 demonstrate consistent improvements across diverse evaluation dimensions,
highlighting latent reward guidance as a promising direction for scalable and
efficient video generation.

6 Limitations & Future Work

Limitations. While LatSearch demonstrates consistent performance improve-
ments and considerable inference-time savings, several limitations remain. Firstly,
our resampling-and-pruning procedure is inspired by Sequential Monte Carlo
methods, yet theoretical convergence guarantees are difficult to establish due to
the learned and approximate nature of the latent reward model. Consequently,
although empirically effective, we do not claim formal optimality of the search
procedure. Secondly, we rely on cosine-similarity weighting to transform video-
level rewards into latent-level supervision. Although ablations show this strategy
performs best among tested alternatives, it remains an approximation of true
semantic contribution. More principled or learned temporal credit-assignment
functions may further improve latent-reward consistency.

15

Future Work. Firstly, developing a lightweight temporal similarity estimator,
potentially contrastive or self-supervised, could provide a more accurate credit-
assignment mechanism, directly addressing the current approximation bottle-
neck. Secondly, since two dimensions of our reward model (visual quality and mo-
tion quality) are modality-agnostic, LatSearch can be extended to audio–video
generation, video editing, and instruction-guided transformations, by replacing
the text-alignment objective with a task-specific alignment module.

References

1. Agarwal, N., Ali, A., Bala, M., Balaji, Y., Barker, E., Cai, T., Chattopadhyay, P.,
Chen, Y., Cui, Y., Ding, Y., et al.: Cosmos world foundation model platform for
physical ai. arXiv preprint arXiv:2501.03575 (2025) 2

2. Ban, Y., Wang, R., Zhou, T., Gong, B., Hsieh, C.J., Cheng, M.: The crystal ball
hypothesis in diffusion models: Anticipating object positions from initial noise. In:
ICLR (2025) 2, 4

3. Bao, F., Nie, S., Xue, K., Cao, Y., Li, C., Su, H., Zhu, J.: All are worth words: A

vit backbone for diffusion models. In: CVPR. pp. 22669–22679 (2023) 4

4. Bhagat, S., Uppal, S., Yin, Z., Lim, N.: Disentangling multiple features in video
sequences using gaussian processes in variational autoencoders. In: ECCV. pp.
102–117. Springer (2020) 4

5. Blattmann, A., Dockhorn, T., Kulal, S., Mendelevitch, D., Kilian, M., Lorenz, D.,
Levi, Y., English, Z., Voleti, V., Letts, A., et al.: Stable video diffusion: Scaling
latent video diffusion models to large datasets. arXiv preprint arXiv:2311.15127
(2023) 4

6. Brooks, T., Hellsten, J., Aittala, M., Wang, T.C., Aila, T., Lehtinen, J., Liu, M.Y.,
Efros, A., Karras, T.: Generating long videos of dynamic scenes. NeurIPS 35,
31769–31781 (2022) 4

7. Burgert, R., Xu, Y., Xian, W., Pilarski, O., Clausen, P., He, M., Ma, L., Deng, Y.,
Li, L., Mousavi, M., et al.: Go-with-the-flow: Motion-controllable video diffusion
models using real-time warped noise. In: CVPR. pp. 13–23 (2025) 2, 5

8. Caron, M., Touvron, H., Misra, I., Jégou, H., Mairal, J., Bojanowski, P., Joulin,
A.: Emerging properties in self-supervised vision transformers. In: ICCV. pp. 9650–
9660 (2021) 5

9. Chang, P., Tang, J., Gross, M., Azevedo, V.C.: How i warped your noise: a

temporally-correlated noise prior for diffusion models. In: ICLR (2024) 2, 5
10. Chen, H., Xia, M., He, Y., Zhang, Y., Cun, X., Yang, S., Xing, J., Liu, Y., Chen,
Q., Wang, X., et al.: Videocrafter1: Open diffusion models for high-quality video
generation. arXiv preprint arXiv:2310.19512 (2023) 4

11. Chen, S., Xu, M., Ren, J., Cong, Y., He, S., Xie, Y., Sinha, A., Luo, P., Xiang, T.,
Perez-Rua, J.M.: Gentron: Diffusion transformers for image and video generation.
In: CVPR. pp. 6441–6451 (2024) 4

12. Chen, W., Ji, Y., Wu, J., Wu, H., Xie, P., Li, J., Xia, X., Xiao, X., Lin, L.: Control-
a-video: Controllable text-to-video diffusion models with motion prior and reward
feedback learning. arXiv preprint arXiv:2305.13840 (2023) 4

13. Dalal, K., Koceja, D., Xu, J., Zhao, Y., Han, S., Cheung, K.C., Kautz, J., Choi,
Y., Sun, Y., Wang, X.: One-minute video generation with test-time training. In:
CVPR. pp. 17702–17711 (2025) 2, 4

16

14. Deng, H., Pan, T., Diao, H., Luo, Z., Cui, Y., Lu, H., Shan, S., Qi, Y., Wang,
X.: Autoregressive video generation without vector quantization. arXiv preprint
arXiv:2412.14169 (2024) 4

15. Dhariwal, P., Nichol, A.: Diffusion models beat gans on image synthesis. NeurIPS

34, 8780–8794 (2021) 6

16. Ding, Z., Jin, C., Liu, D., Zheng, H., Singh, K.K., Zhang, Q., Kang, Y., Lin,
Z., Liu, Y.: Dollar: Few-step video generation via distillation and latent reward
optimization. arXiv preprint arXiv:2412.15689 (2024) 4

17. Doucet, A., De Freitas, N., Gordon, N.: An introduction to sequential monte carlo
methods. In: Sequential Monte Carlo methods in practice, pp. 3–14. Springer (2001)
9

18. Gu, Y., Mao, W., Shou, M.Z.: Long-context autoregressive video modeling with

next-frame prediction. arXiv preprint arXiv:2503.19325 (2025) 4

19. Guo, Y., Yang, C., Rao, A., Liang, Z., Wang, Y., Qiao, Y., Agrawala, M., Lin, D.,
Dai, B.: Animatediff: Animate your personalized text-to-image diffusion models
without specific tuning. In: ICLR (2024) 4

20. He, H., Liang, J., Wang, X., Wan, P., Zhang, D., Gai, K., Pan, L.: Scaling
image and video generation via test-time evolutionary search. arXiv preprint
arXiv:2505.17618 (2025) 2, 3, 5, 10, 21

21. Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., Hochreiter, S.: Gans trained
by a two time-scale update rule converge to a local nash equilibrium. NeurIPS 30
(2017) 5

22. Hiranaka, A., Chen, S.F., Lai, C.H., Kim, D., Murata, N., Shibuya, T., Liao, W.H.,
Sun, S.H., Mitsufuji, Y.: Hero: Human-feedback efficient reinforcement learning for
online diffusion model finetuning. In: ICLR (2024) 4

23. Ho, J., Salimans, T.: Classifier-free diffusion guidance.

arXiv preprint

arXiv:2207.12598 (2022) 6

24. Hsieh, J.T., Liu, B., Huang, D.A., Fei-Fei, L.F., Niebles, J.C.: Learning to de-
compose and disentangle representations for video prediction. NeurIPS 31 (2018)
4

25. Kara, O., Kurtkaya, B., Yesiltepe, H., Rehg, J.M., Yanardag, P.: Rave: Random-
ized noise shuffling for fast and consistent video editing with diffusion models. In:
CVPR. pp. 6507–6516 (2024) 2

26. Karras, J., Holynski, A., Wang, T.C., Kemelmacher-Shlizerman, I.: Dreampose:
Fashion image-to-video synthesis via stable diffusion. In: ICCV. pp. 22623–22633
(2023) 2

27. Kim, K., Kim, S.: Model already knows the best noise: Bayesian active noise selec-
tion via attention in video diffusion model. arXiv preprint arXiv:2505.17561 (2025)
2, 3, 4, 5

28. Kong, W., Tian, Q., Zhang, Z., Min, R., Dai, Z., Zhou, J., Xiong, J., Li, X., Wu, B.,
Zhang, J., et al.: Hunyuanvideo: A systematic framework for large video generative
models. arXiv preprint arXiv:2412.03603 (2024) 4

29. Liao, X., Wei, W., Qu, X., Cheng, Y.: Step-level reward for free in rl-based t2i

diffusion model fine-tuning. arXiv preprint arXiv:2505.19196 (2025) 3

30. Liu, F., Wang, H., Cai, Y., Zhang, K., Zhan, X., Duan, Y.: Video-t1: Test-time

scaling for video generation. arXiv preprint arXiv:2503.18942 (2025) 2, 4

31. Liu, J., Liu, G., Liang, J., Yuan, Z., Liu, X., Zheng, M., Wu, X., Wang, Q., Qin,
W., Xia, M., et al.: Improving video generation with human feedback. In: NeurIPS
(2025) 3, 4, 5, 7, 10, 21

17

32. Lu, C., Zhou, Y., Bao, F., Chen, J., Li, C., Zhu, J.: Dpm-solver++: Fast solver for
guided sampling of diffusion probabilistic models. Machine Intelligence Research
pp. 1–22 (2025) 11

33. Luo, Y., Zhao, X., Chen, M., Zhang, K., Shao, W., Wang, K., Wang, Z., You, Y.:
Enhance-a-video: Better generated video for free. arXiv preprint arXiv:2502.07508
(2025) 4

34. Ma, N., Tong, S., Jia, H., Hu, H., Su, Y.C., Zhang, M., Yang, X., Li, Y., Jaakkola,
T., Jia, X., et al.: Scaling inference time compute for diffusion models. In: CVPR.
pp. 2523–2534 (2025) 2, 3, 4, 5

35. Ma, Y., Chen, J., Di, D., Xie, Q., Fan, L., Chen, W., Gou, X., Zhao, N., Yang,
X.: Tuning-free long video generation via global-local collaborative diffusion. arXiv
preprint arXiv:2501.05484 (2025) 4

36. Nam, H., Kim, J., Lee, D., Ye, J.C.: Optical-flow guided prompt optimization for

coherent video generation. In: CVPR. pp. 7837–7846 (2025) 4

37. Oshima, Y., Suzuki, M., Matsuo, Y., Furuta, H.: Inference-time text-to-video align-

ment with diffusion latent beam search. In: NeurIPS (2025) 2, 3, 5

38. Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., Zhang,
C., Agarwal, S., Slama, K., Ray, A., et al.: Training language models to follow
instructions with human feedback. NeurIPS 35, 27730–27744 (2022) 8

39. Ouyang, W., Xiao, Z., Yang, D., Zhou, Y., Yang, S., Yang, L., Si, J., Pan, X.:
Tokensgen: Harnessing condensed tokens for long video generation. arXiv preprint
arXiv:2507.15728 (2025) 4

40. Peebles, W., Xie, S.: Scalable diffusion models with transformers. In: ICCV. pp.

4195–4205 (2023) 4

41. Peruzzo, E., Xu, D., Xu, X., Shi, H., Sebe, N.: Ragme: Retrieval augmented video
generation for enhanced motion realism. In: ICMR. pp. 1081–1090 (2025) 4
42. Qi, Z., Bai, L., Xiong, H., Xie, Z.: Not all noises are created equally: Diffusion
noise selection and optimization. arXiv preprint arXiv:2407.14041 (2024) 2, 4
43. Qiu, H., Xia, M., Zhang, Y., He, Y., Wang, X., Shan, Y., Liu, Z.: Freenoise: Tuning-

free longer video diffusion via noise rescheduling. In: ICLR (2023) 4

44. Radford, A., Kim, J.W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry,
G., Askell, A., Mishkin, P., Clark, J., et al.: Learning transferable visual models
from natural language supervision. In: ICML. pp. 8748–8763 (2021) 5

45. Salimans, T., Goodfellow, I., Zaremba, W., Cheung, V., Radford, A., Chen, X.:

Improved techniques for training gans. NeurIPS 29 (2016) 5

46. Singhal, R., Horvitz, Z., Teehan, R., Ren, M., Yu, Z., McKeown, K., Ranganath,
R.: A general framework for inference-time scaling and steering of diffusion models.
arXiv preprint arXiv:2501.06848 (2025) 3, 5

47. Skorokhodov, I., Tulyakov, S., Elhoseiny, M.: Stylegan-v: A continuous video gener-
ator with the price, image quality and perks of stylegan2. In: CVPR. pp. 3626–3636
(2022) 4

48. Song, J., Meng, C., Ermon, S.: Denoising diffusion implicit models. arXiv preprint

arXiv:2010.02502 (2020) 8

49. Song, Y., Sohl-Dickstein, J., Kingma, D.P., Kumar, A., Ermon, S., Poole, B.: Score-
based generative modeling through stochastic differential equations. In: ICLR
(2020) 6

50. Sun, Y., Wu, J., Cao, Y., Xu, C., Wang, Y., Cao, W., Luo, D., Wang, C., Fu, Y.:
Swiftvideo: A unified framework for few-step video generation through trajectory-
distribution alignment. arXiv preprint arXiv:2508.06082 (2025) 4

18

51. Wan, T., Wang, A., Ai, B., Wen, B., Mao, C., Xie, C.W., Chen, D., Yu, F., Zhao,
H., Yang, J., et al.: Wan: Open and advanced large-scale video generative models.
arXiv preprint arXiv:2503.20314 (2025) 4, 10

52. Wang, J., Yuan, H., Chen, D., Zhang, Y., Wang, X., Zhang, S.: Modelscope text-

to-video technical report. arXiv preprint arXiv:2308.06571 (2023) 4

53. Wang, P., Bai, S., Tan, S., Wang, S., Fan, Z., Bai, J., Chen, K., Liu, X., Wang,
J., Ge, W., et al.: Qwen2-vl: Enhancing vision-language model’s perception of the
world at any resolution. arXiv preprint arXiv:2409.12191 (2024) 10

54. Wu, T., Si, C., Jiang, Y., Huang, Z., Liu, Z.: Freeinit: Bridging initialization gap

in video diffusion models. In: ECCV. pp. 378–394 (2024) 2, 5, 10, 21

55. Xiao, Z., Zhou, Y., Yang, S., Pan, X.: Video diffusion models are training-free

motion interpreter and controller. NeurIPS 37, 76115–76138 (2024) 4

56. Yang, H., Tang, F., Hu, M., Yin, Q., Li, Y., Liu, Y., Peng, Z., Gao, P., He, J., Ge,
Z., et al.: Scalingnoise: Scaling inference-time search for generating infinite videos.
arXiv preprint arXiv:2503.16400 (2025) 2, 3, 5

57. Yang, Z., Teng, J., Zheng, W., Ding, M., Huang, S., Xu, J., Yang, Y., Hong, W.,
Zhang, X., Feng, G., et al.: Cogvideox: Text-to-video diffusion models with an
expert transformer. In: ICLR (2024) 4

58. Yuan, H., Zhang, S., Wang, X., Wei, Y., Feng, T., Pan, Y., Zhang, Y., Liu, Z.,
Albanie, S., Ni, D.: Instructvideo: Instructing video diffusion models with human
feedback. In: CVPR. pp. 6463–6474 (2024) 4

59. Yuan, Y., Guo, Y., Wang, C., Zhang, W., Xu, H., Zhang, L.: Freqprior: Improving
video diffusion models with frequency filtering gaussian noise. In: ICLR (2025) 2,
5, 10, 21

60. Zhang, X., Duan, Z., Gong, D., Liu, L.: Training-free motion-guided video gen-
eration with enhanced temporal consistency using motion consistency loss. arXiv
preprint arXiv:2501.07563 (2025) 2, 5

61. Zhao, W., Bai, L., Rao, Y., Zhou, J., Lu, J.: Unipc: A unified predictor-corrector
framework for fast sampling of diffusion models. NeurIPS 36, 49842–49869 (2023)
6, 8

62. Zheng, D., Huang, Z., Liu, H., Zou, K., He, Y., Zhang, F., Zhang, Y., He, J., Zheng,
W.S., Qiao, Y., et al.: Vbench-2.0: Advancing video generation benchmark suite
for intrinsic faithfulness. arXiv preprint arXiv:2503.21755 (2025) 10

63. Zhou, Z., Shao, S., Bai, L., Zhang, S., Xu, Z., Han, B., Xie, Z.: Golden noise for
diffusion models: A learning framework. arXiv preprint arXiv:2411.09502 (2024)
2, 4

64. Zhu, B., Jiang, Y., Xu, B., Yang, S., Yin, M., Wu, Y., Sun, H., Wu, Z.: Aligning
anime video generation with human feedback. arXiv preprint arXiv:2504.10044
(2025) 4

19

Appendix

This appendix provides supplementary materials that support the main paper.
We first present the detailed algorithms of the proposed latent reward model
training and the latent reward-guided inference-time search procedure. We then
describe the experimental settings in greater detail, including the calculation of
VBench-2.0 metrics and the implementation details of all compared methods.
In addition, we provide extended experimental results, covering ablation studies
of the latent reward model, sensitivity analyses of key search hyperparameters,
human preference evaluation, and full per-dimension VBench-2.0 results across
different methods and model backbones. Finally, we include additional qualita-
tive comparisons to further illustrate the advantages of LatSearch.

Contents of this appendix.

– Section A: Algorithms. Detailed pseudocode for latent reward model

training and latent reward-guided inference-time search.

– Section B: Detailed Experimental Settings. Metric definitions, imple-

mentation details, and evaluation protocols.

– Section C: Additional Experimental Results. Ablation studies, hyper-
parameter sensitivity analysis, human preference study, and full VBench-2.0
results.

– Section D: Qualitative Comparisons. Additional visual examples com-

paring the baseline model and LatSearch.

A Algorithms
In this section, we present the detailed algorithms for latent reward model train-
ing (Alg. 1) and latent reward-guided inference-time search (Alg. 2).

Algorithm 1: Training the Latent Reward Model

Input: Training set {(z, p, rVQ, rMQ, rTA, st, t)} (latent tensors z, prompt p,

reward labels rd,

latent similarity s, denoising step t). Model Rψ; optimizer O; loss weights
λd
reg, λd
Output: Updated reward model parameters ψ.
for epoch = 1 . . . E do

pref

.

for batch ∈ dataloader do

ˆr = Rψ(z, p, t)
for each dimension d do
Ld
reg ← ∥ˆrd − rd∥2
For all pairs (i, j):
ij ← I[rd
∆ˆrd
ij ← ˆrd
yd
i − ˆrd
j ,
pref ← BCEWithLogits(∆ˆrd
Ld
(cid:0)λd

(cid:1)

L ← (cid:80)
O.zero_grad(); Backpropagate ∇ψL; O.step()

reg + λd

prefLd

regLd

pref

d

i > rd
j ]
ij, yd
ij)

// Predict [ˆrVQ, ˆrMQ, ˆrTA]

// Regression loss

// Preference loss

// Combined loss
// Optimization

20

Algorithm 2: Latent Reward-Guided Inference Time Search

Input: Prompt p; frame number F ; resolution (H, W ); sampling steps T ;
guidance scale w; search schedule S; number of candidates N ; noise
mixing η; reward verifier ˆRψ.

Output: Generated video x.

T ∼ N (0, I); sample perturbations ϵi ∼ N (0, I) for

Initialization:
Sample base noise z(0)
i = 1, . . . , N − 1;
Construct candidate set z(i)
Initialize weights wi ← 1/N and cumulative weights ci ← 0;
Instantiate N independent diffusion schedulers.

T ← (cid:112)1 − η2 z(0)

T + η ϵi;

for j = 1 to T do

for i = 1 to N do

ˆϵ ← ϵθ(zt, t, ∅) + w(cid:2)ϵθ(zt, t, c) − ϵθ(zt, t, ∅)(cid:3)
z(i)
tj−1

← SamplerStep(z(i)
tj

, ˆϵ)

// Evaluate and resample candidates
if j ∈ S then

// CFG
// One sampler step

tj−1

ci ← ci + wi

, p, tj) for i = 1, . . . , N

ri ← R(z(i)
wi ← Softmax(ri);
Resample indices I ∼ Multinomial(w)
Retain unique {z(i), ci}i∈I and their schedulers; set N ← |I|
// Final pruning
if j = max(S) then

i⋆ ← arg maxi ci; retain only z(i⋆) and scheduler; set N ← 1

Decode: x ← VAE.decode(z0)
return x

B Detailed Experimental Settings

Calculation of VBench-2.0 Matrices. We report evaluation results based on
the VBench-2.0 metrics. Specifically, each high-level score is computed as the
mean of several fine-grained dimensions:

– Creativity Score = average of Diversity and Composition.
– Commonsense Score = average of Motion Rationality and Instance Preser-

vation.

– Controllability Score = average of Dynamic Spatial Relationship, Dy-
namic Attribute, Motion Order Understanding, Human Interaction, Com-
plex Landscape, Complex Plot, and Camera Motion.

– Human Fidelity Score = average of Human Anatomy, Human Identity,

and Human Clothes.

– Physics Score = average of Mechanics, Thermotics, Material, and Multi-

View Consistency.

21

Table C.1: Comparison of VQ, MQ, and TA accuracy across different credit assign-
ment strategies and denoising steps.

Steps

VQ Accuracy

MQ Accuracy

TA Accuracy

Average Accuracy

Uni. Exp. L2 Cos. Uni. Exp. L2 Cos. Uni. Exp. L2 Cos. Uni. Exp. L2 Cos.

10
15
20
25
30

72.48 72.72 74.81 73.57 67.36 68.27 68.68 70.99 81.15 80.57 80.56 80.54 73.66 73.85 74.68 75.03
73.56 73.94 75.20 74.76 69.40 69.84 70.34 71.22 81.26 80.66 81.22 80.85 74.74 74.81 75.59 75.61
73.85 73.13 75.56 75.97 69.38 69.15 70.69 72.11 81.46 81.25 81.13 81.10 74.90 74.51 75.79 76.39
73.88 73.42 76.07 76.96 68.86 69.36 70.74 72.67 81.36 81.19 81.47 81.31 74.70 74.66 76.09 76.98
74.27 73.77 76.76 77.10 68.63 69.82 70.72 73.07 81.27 81.34 81.58 81.07 74.72 74.98 76.35 77.08

Average 73.61 73.40 75.68 75.67 68.73 69.29 70.23 72.01 81.30 81.00 81.19 80.97 74.54 74.56 75.70 76.22

Finally, the Total Score is obtained by averaging the above five high-level scores:
Creativity, Commonsense, Controllability, Human Fidelity, and Physics.
Implementations of Compared Methods. We compare our approach with
two types of baselines: (i) noise-optimisation methods, including FreeInit [54]
and FreqPrior [59], and (ii) search-based methods, including VideoReward [31]
and EvoSearch [20]. All methods use a random seed of 42.

– FreeInit [54]: We follow the original setup, using 4 extra sampling iterations
and applying a Butterworth filter with a normalised spatial-temporal cutoff
frequency of 0.25 as the low-pass filter.

– FreqPrior [59]: Following the paper’s setting, we use 2 extra sampling itera-
tions and the same Butterworth filter configuration as FreeInit. The timestep
t is set to 768, and the ratio cosθ is set to 0.8.

– VideoReward [31]: We adopt a best-of-N search strategy. Specifically, we
sample 4 different initial noise tensors, denoise each through the full trajec-
tory, and decode them into videos. The video reward model is then used to
evaluate video quality, motion quality, and text alignment, after which we
select the highest-scoring video as the final output.

– EvoSearch [20]: We employ the configuration with the best performance,
setting the population size schedule to {6, 3, 3} and the evolution schedule
to {5, 20}. Following the paper, we use the DPM++ solver, with an elite
size of 3 and a mutation rate of 0.2.

C Additional Experimental Results

In this section, we provide additional experimental results to further validate the
latent reward model and the search procedure of our method.

C.1 Latent Reward Model Analysis and Ablations

Credit Assignment Strategies. Tables C.1 and C.2 evaluate different latent
credit-assignment strategies from both reward prediction accuracy and down-
stream video quality perspectives. Uniform weighting consistently underperforms
across denoising steps, indicating that treating all latent states equally fails to
capture their varying semantic relevance during the generation process. Expo-
nential weighting improves performance at earlier steps but exhibits less stabil-
ity across later stages, suggesting that aggressively prioritizing early latents may

22

Table C.2: VBench-2.0 evaluation results per dimension under different credit assign-
ment strategies.

Methods

Diversity

Composition

Motion
Rationality

Instance
Preservation

Dynamic
Spatial
Relationship

Dynamic
Attribute

Baseline

Uniform
Exponential
L2 Error
Cosine Similarity

65.85

68.49
67.68
66.65
68.33

41.76

41.46
41.31
44.90
47.90

25.29

27.01
28.74
29.59
32.76

85.96

77.78
75.44
83.68
85.97

30.92

30.72
29.95
29.57
29.95

11.36

11.72
12.45
15.38
15.38

Methods

Baseline

Uniform
Exponential
L2 Error
Cosine Similarity

Methods

Baseline

Uniform
Exponential
L2 Error
Cosine Similarity

Motion
Order
Understanding

Human
Interaction

Complex
Landscape

Complex
Plot

Camera
Motion

Human
Anatomy

16.84

19.53
19.53
19.19
20.88

54.00

46.00
48.33
50.11
50.67

16.22

17.33
18.44
18.89
17.56

11.33

10.89
10.03
9.90
11.44

13.27

13.89
12.65
12.35
12.96

80.67

79.93
78.86
76.24
77.97

Human
Identity

Human
Clothes

Mechanics Thermotics Material

Multi-View
Consistency

68.41

77.73
74.79
75.09
74.37

97.24

97.27
95.45
95.02
95.43

60.33

55.91
56.91
64.52
62.50

55.47

58.33
56.55
54.07
50.37

32.84

43.33
43.04
36.49
37.97

35.28

33.43
40.68
32.71
34.93

Fig. C.1: Training curves of the latent reward model: regression loss and reference loss.

introduce bias as the generation progresses. In contrast, L2-error and cosine-
similarity based strategies achieve consistently stronger performance across VQ,
MQ, and TA accuracy. Notably, cosine similarity yields the best overall balance,
achieving the highest average accuracy across denoising steps and translating
into stronger VBench-2.0 performance in motion rationality, instance preserva-
tion, and motion order understanding. This indicates that similarity-based as-
signment provides a more reliable mechanism for identifying semantically mean-
ingful latent states and enables more stable supervision for the latent reward
model.

23

Table C.3: Comparison of VQ, MQ, and TA accuracy across different loss function
settings and denoising steps. PL denotes preference loss.

Latent
Denoising Steps

VQ Accuracy MQ Accuracy TA Accuracy Average Accuracy

w/o PL w/ PL w/o PL w/ PL w/o PL w/ PL w/o PL w/ PL

10
15
20
25
30

71.50 73.57 66.46 70.99 77.84 80.54 71.93
72.51 74.76 67.88 71.22 78.50 80.85 72.96
72.99 75.97 69.20 72.11 78.10 81.10 73.43
73.52 76.96 68.63 72.67 78.18 81.31 73.44
74.49 77.10 69.49 73.07 77.62 81.07 73.87

75.03
75.61
76.39
76.98
77.08

Training Curves of the Latent Reward Model. Figure C.1 shows the train-
ing dynamics of the latent reward model under regression and ranking objectives.
Both losses exhibit stable convergence, with ranking loss decreasing steadily
alongside regression error. The smooth optimization behavior indicates that the
joint training objective does not introduce instability and effectively enhances
the model’s discriminative capability without sacrificing regression fidelity.
Effect of Preference Loss. Table C.3 demonstrates that incorporating prefer-
ence loss consistently improves reward prediction accuracy across all denoising
steps. Compared to the regression-only objective, preference supervision leads
to noticeable gains in MQ and TA accuracy, resulting in an overall average im-
provement of approximately 1–2%. The advantage becomes more evident at later
denoising stages, suggesting that preference learning helps refine fine-grained
distinctions between latent trajectories when the generation process approaches
semantic convergence.
C.2 Sensitivity to Search Hyperparameters
We analyse the robustness of LatSearch with respect to three key hyperparam-
eters.

(i) Search Budget N . Increasing N enhances exploration but raises compute
cost. As shown in Table C.4, performance improves monotonically from N =4
to N =8, confirming that the search mechanism scales reliably with additional
candidates.

(ii) Temperature τ . Varying τ ∈ {0.5, 1.0, 2.0} leads to only small changes
in VBench-2.0 scores (Table C.5), indicating that the resampling step is stable
across a wide temperature range.

(iii) Scoring-timestep schedule S. The choice of scoring timesteps is crucial
because reward quality varies substantially across the diffusion trajectory. We
avoid applying scoring at very early steps because latents in these stages are
dominated by noise and contain almost no semantic content, making reward
estimation unstable and non-informative.

Conversely, we do not apply scoring at very late timesteps primarily due to
computational cost. For instance, with N =6 candidates and a DiT forward time
of 1.35 s per step, scoring within the [10,20] interval increases total inference time
by approximately 67.5–135 s (best–worst case). Scoring within [30,40], however,
increases the cost to 202–270 s, resulting in a 2–3 times runtime increase. This
conflicts with our motivation of enabling early, efficient search.

For this reason, we intentionally apply search as early as possible once se-
mantically meaningful structure emerges. Our ablations in Table C.6 confirm

24

Table C.4: Impact of search budget, temperature, and search schedule on VBench-2.0
performance across all dimensions.

Methods

Diversity

Composition

Motion
Rationality

Instance
Preservation

Dynamic
Spatial
Relationship

Dynamic
Attribute

Baseline

Search Budget N = 4
Search Budget N = 6
Search Budget N = 8
Temperature τ = 0.5
Temperature τ = 1.0
Temperature τ = 2.0
{10, 15}
{10, 15, 20}
{10, 15, 20, 25}
{10, 15, 20, 25, 30}

Methods

Baseline

Search Budget N = 4
Search Budget N = 6
Search Budget N = 8
Temperature τ = 0.5
Temperature τ = 1.0
Temperature τ = 2.0
{10, 15}
{10, 15, 20}
{10, 15, 20, 25}
{10, 15, 20, 25, 30}

Methods

Baseline

Search Budget N = 4
Search Budget N = 6
Search Budget N = 8
Temperature τ = 0.5
Temperature τ = 1.0
Temperature τ = 2.0

{10, 15}
{10, 15, 20}
{10, 15, 20, 25}
{10, 15, 20, 25, 30}

65.85

70.32
68.33
69.19

66.99
68.33
69.19

69.07
68.33
68.13
65.23

41.76

45.08
47.90
47.75

46.49
47.90
47.64

46.94
47.90
46.46
45.57

25.29

31.03
32.76
31.61

29.89
32.76
31.61

31.61
32.76
28.16
29.31

85.96

78.36
85.97
86.12

86.61
85.97
84.85

80.70
85.97
85.44
85.95

30.92

31.41
29.95
29.47

28.50
29.95
24.15

30.43
29.95
32.85
29.47

11.36

15.02
15.38
12.46

13.92
15.38
15.38

15.75
15.38
17.95
15.38

Motion
Order
Understanding

Human
Interaction

Complex
Landscape

Complex
Plot

Camera
Motion

Human
Anatomy

16.84

19.87
20.88
20.51

18.86
20.88
17.51

17.85
20.88
14.82
15.82

54.00

48.33
50.67
50.67

51.67
50.67
51.67

49.00
50.67
50.33
49.00

16.22

18.00
17.56
18.21

17.11
17.56
17.56

17.11
17.56
17.33
16.22

11.33

10.23
11.44
9.65

9.14
11.44
10.12

9.01
11.44
10.54
10.44

13.27

11.11
12.96
14.82

13.58
12.96
14.51

15.43
12.96
14.81
14.81

80.67

78.42
77.97
78.51

78.18
77.97
79.31

78.92
77.97
78.66
77.73

Human
Identity

Human
Clothes

Mechanics Thermotics Material

Multi-View
Consistency

68.41

76.51
74.37
77.10

79.04
74.37
72.95

73.17
74.37
72.61
73.33

97.24

95.95
95.43
96.38

96.38
95.43
94.09

95.05
95.43
96.86
94.09

60.33

56.57
62.50
62.11

56.67
62.50
58.54

59.50
62.50
60.80
61.75

55.47

52.24
50.37
56.55

51.49
50.37
51.13

49.21
50.37
52.59
50.56

32.84

41.56
37.97
35.23

38.96
37.97
36.14

38.96
37.97
35.44
36.71

35.28

33.76
34.93
34.29

38.64
34.93
39.46

21.20
34.93
37.61
32.34

this design: too few scoring points (e.g., {10, 15}) provide insufficient temporal
coverage, while too many (e.g., {10, 15, 20, 25, 30}) accumulate uncertainty from
similarity-derived targets and degrade performance. A moderate, well-spaced
mid-range schedule, {10, 15, 20}, achieves the best trade-off between discrimina-
tive power and computational efficiency.

25

Table C.5: Sensitivity analysis of the temperature parameter τ on VBench-2.0.
Temperature Creativity Commonsense Controllability Human Fidelity Physics Average

0.5
1.0
2.0

56.74
58.12
58.42

58.25
59.37
58.23

21.83
22.69
21.56

84.53
82.59
82.12

46.44
46.44
46.32

53.56
53.84
53.33

Table C.6: Effect of scoring timestep schedules on VBench-2.0.

Search
Scheduler

Baseline

{10, 15}
{10, 15, 20}
{10, 15, 20, 25}
{10, 15, 20, 25, 30}

Creativity Commonsense Controllability

53.81

58.01
58.12
57.30
55.40

55.63

56.16
59.37
56.80
57.63

21.99

22.08
22.69
22.66
21.59

Human
Fidelity

82.11

82.38
82.59
82.71
81.72

Physics

Average

Inference
Time (s)

45.98

51.90

77.21 ± 0.26
42.22 52.17 (+0.27) 154.63 ± 3.06
46.44 53.84 (+1.94) 182.43 ± 6.53
46.61 53.22 (+1.32) 186.47 ± 8.58
45.34 52.34 (+0.44) 198.48 ± 10.99

Table C.7: Human pairwise preference rates.

Criterion

Preference for LatSearch

Visual Quality
Motion Quality
Video-Text Alignment

Average

72.15%
75.29%
78.51%

75.32%

C.3 Human Preference Study

To further validate the perceptual quality of LatSearch beyond VBench-2.0 met-
rics, we conducted a pairwise human preference study. Specifically, we sampled
40 video pairs generated by the baseline model and LatSearch across diverse
categories, including animals, humans, natural scenery, and architecture. Each
pair was evaluated by 30 participants, who were asked to choose which video
was better along three key criteria:

– Visual Quality: clarity, level of detail, and absence of artifacts;
– Motion Quality: temporal consistency, smoothness, and physical realism;
– Video–Text Alignment: fidelity of subjects, actions, and scenes to the prompt.

Results in Table C.7 indicate that participants expressed a clear preference
for LatSearch across all criteria, demonstrating that the improvements observed
in automated metrics also align with human subjective judgment.

C.4 Full VBench-2.0 Results Across All Methods and Backbones
For completeness, we present the per-dimension VBench-2.0 results across all
methods and backbones in Table C.8, complementing the overall scores reported
in the main paper.

D Qualitative Comparisons

26

Table C.8: VBench-2.0 evaluation results per dimension across different methods. †
indicates the use of DPM-Solver++.

Methods

Diversity

Composition

Motion
Rationality

Instance
Preservation

Dynamic
Spatial
Relationship

Dynamic
Attribute

Baseline (Wan2.1-1.3B)

+ FreeInit
+ FreqPrior
+ VideoReward
+ EvoSearch†

+ LatSearch (w/o RGRP)
+ LatSearch
+ LatSearch†

Baseline (Wan2.1-14B)
+ LatSearch

65.85

55.49
66.35
62.74
71.88

66.18
68.33
69.19

62.34
66.18

41.76

38.11
41.04
47.40
46.62

46.70
47.90
45.87

48.08
46.39

25.29

27.01
27.01
31.61
35.05

29.89
32.76
28.16

28.73
29.31

85.96

91.81
84.21
84.21
87.13

87.13
85.97
86.55

83.62
85.97

30.92

29.95
28.50
31.88
35.75

33.82
29.95
29.95

24.15
25.60

11.36

9.16
6.59
13.92
11.72

13.92
15.38
13.55

13.55
13.19

Methods

Baseline

+ FreeInit
+ FreqPrior
+ VideoReward
+ EvoSearch†

+ LatSearch (w/o RGRP)
+ LatSearch
+ LatSearch†

Baseline (Wan2.1-14B)
+ LatSearch

Methods

Baseline

+ FreeInit
+ FreqPrior
+ VideoReward
+ EvoSearch†

+ LatSearch (w/o RGRP)
+ LatSearch
+ LatSearch†

Baseline (Wan2.1-14B)
+ LatSearch

Motion
Order
Understanding

Human
Interaction

Complex
Landscape

Complex
Plot

Camera
Motion

Human
Anatomy

16.84

17.17
16.50
17.51
21.88

18.86
20.88
19.87

22.29
18.58

54.00

53.00
48.33
54.33
65.67

48.67
50.67
57.33

55.33
61.67

16.22

18.00
21.33
18.22
19.78

17.78
17.56
17.78

14.44
16.22

11.33

11.85
11.63
11.69
9.94

9.31
11.44
10.69

12.90
12.17

13.27

15.12
9.57
14.51
18.52

13.58
12.96
18.52

9.87
10.19

80.67

81.53
79.61
78.93
82.24

79.54
77.97
79.62

87.24
89.53

Human
Identity

Human
Clothes

Mechanics Thermotics Material

Multi-View
Consistency

68.41

75.22
73.55
71.33
80.19

76.15
74.37
74.22

83.82
85.28

97.24

98.93
97.69
96.39
97.77

97.30
95.43
98.18

98.16
99.54

60.33

52.14
53.09
60.17
54.76

53.97
62.50
61.72

52.17
52.03

55.47

44.48
53.03
57.97
47.65

51.52
50.37
46.57

47.88
47.14

32.84

32.47
27.27
33.33
35.16

40.26
37.97
37.50

36.20
38.81

35.28

13.52
21.04
31.24
29.63

36.39
34.93
67.85

23.60
22.71

27

Fig. D.1: Comparison of text-to-video generation results between the baseline model
(top) and LatSearch (bottom) for each prompt.

Prompt: A bear with the antlers of a deer, roaming the forest with a regal presence.Prompt: A clear glass of oil is gently poured into a glass of milk.Prompt: A cloud changes from small to large as it gathers moisture.28

Fig. D.2: Comparison of text-to-video generation results between the baseline model
(top) and LatSearch (bottom) for each prompt.

Prompt: A dog is on the right of a sofa, then the dog runs to the front of the sofa.Prompt: A lion with the wings of an eagle, soaring through the sky with majestic ease.Prompt: A man is riding a bike.29

Fig. D.3: Comparison of text-to-video generation results between the baseline model
(top) and LatSearch (bottom) for each prompt.

Prompt: A whale with the wings of a bat, soaring over the ocean surface under the full moon.Prompt: A woman is dancing.Prompt: One person adjusts the glasses of another.