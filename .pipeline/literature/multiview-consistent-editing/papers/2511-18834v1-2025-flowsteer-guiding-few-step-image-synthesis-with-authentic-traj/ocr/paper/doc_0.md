5
2
0
2

v
o
N
4
2

]

V
C
.
s
c
[

1
v
4
3
8
8
1
.
1
1
5
2
:
v
i
X
r
a

FlowSteer: Guiding Few-Step Image Synthesis with Authentic Trajectories

Lei Ke1 Hubery Yin2 Gongye Liu3

Zhengyao Lv4

Jingcai Guo5

Chen Li2 Wenhan Luo3 Yujiu Yang1*

Jing Lyu2

1Tsinghua University
2WeChat Vision, Tencent Inc.
3The Hong Kong University of Science and Technology

4The University of Hong Kong

5The Hong Kong Polytechnic University

kl23@mails.tsinghua.edu.cn, yang.yujiu@sz.tsinghua.edu.cn

Abstract

With the success of flow matching in visual generation,
sampling efficiency remains a critical bottleneck for its
practical application. Among flow models’ accelerating
methods, ReFlow has been somehow overlooked although
it has theoretical consistency with flow matching. This
is primarily due to its suboptimal performance in prac-
tical scenarios compared to consistency distillation and
In this work, we investigate this is-
score distillation.
sue within the ReFlow framework and propose FlowSteer,
a method unlocks the potential of ReFlow-based distilla-
tion by guiding the student along teacher’s authentic gen-
eration trajectories. We first identify that Piecewised Re-
Flow’s performance is hampered by a critical distribu-
tion mismatch during the training and propose Online Tra-
jectory Alignment(OTA) to resolve it.
Then, we intro-
duce a adversarial distillation objective applied directly on
the ODE trajectory, improving the student’s adherence to
the teacher’s generation trajectory. Furthermore, we find
and fix a previously undiscovered flaw in the widely-used
FlowMatchEulerDiscreteScheduler that largely
degrades few-step inference quality. Our experiment result
on SD3 demonstrates our method’s efficacy.

1. Introduction

Flow matching [16, 17] has rapidly established itself as
a leading paradigm in visual generation, surpassing tradi-
tional diffusion models [5, 8] in synthesizing high-fidelity
content. Its core strength lies in learning straight, efficient
generation trajectories, which theoretically enables high-
quality synthesis in few steps. However, due to the complex
data mapping, the learned trajectories are rarely perfectly
linear, flow models still face inference efficiency issue.

*Corresponding author.

(a) Teacher Trajectory Mismatch.

(b) Inter-Stage Distribution Mismatch.

Figure 1. Two key mismatches caused by off-trajectory training.
(a) Teacher Trajectory Mismatch: The teacher’s trajectory de-
viates from its own generation process. (b) Inter-Stage Distribu-
tion Mismatch: Linear interpolation introduces distribution mis-
match between consecutive stages, leading to error accumulation.

To address this, many acceleration techniques have been
developed. Among them, ReFlow [18] aims to straighten
models’ ODE trajectory to achieve few-step inference.
Building on this principle, Piecewise Rectified Flow (PeR-
Flow) [40] further enhances few-step generation by employ-
ing a divide-and-conquer strategy. It partitions the full gen-
eration trajectory into multiple shorter stages and straight-
ens each segment individually. Although it has theoreti-
cal consistency with flow matching, ReFlow-based meth-
ods [18, 37, 40] have been somewhat overlooked by the
community because of their suboptimal performance in
practical applications. In this work, we diagnose a critical
distribution issue within PeRFlow through both theoretical
analysis and empirical evidence. We then introduce On-
line Trajectory Alignment(OTA) to resolve it. Furthermore,
we apply adversarial distillation directly on the teacher-and-
student trajectories to further enhance performance.

Online Trajectory Alignment We identify that PeR-
Flow’s performance is fundamentally limited by a critical
training-inference mismatch problem that affects both the

1

 
 
 
 
 
 
• We introduce adversarial distillation to ReFlow-based
method. By applying it on ODE trajectory, discrimina-
tor forces the student’s trajectory to mimic the teacher’s.
• We find and fix a previously overlooked flaw in the widely
used FlowMatchEulerDiscreteScheduler that
harms few-step generation. By fixing it with only a
few lines of code, we demonstrate our improved sched-
uler boosts performance for both few-step distillation and
distillation-free pretrained models.

2. Related Work

Diffusion Model Diffusion models [1, 5, 8, 33] have es-
tablished themselves as a leading class of generative mod-
els, renowned for their ability to synthesize high-quality
and diverse samples. The core idea involves a two-stage
process: a forward process that gradually adds noise over
many steps, and a reverse process where a neural network
is trained to denoise the smaple step-by-step [5, 30]. Within
inference, the model starts from pure noise and iteratively
applies this learned denoising function, progressively refin-
ing the noise into a coherent sample. While it achieves great
success in visual generation [22, 25, 38, 44], audio gener-
ation [7, 35] and text generation [24, 41], a major limita-
tion remains. The iterative nature of the reverse process
requires numerous sequential steps [31], making inference
slow. Therefore, improving the inference speed of diffusion
models has become a key area of research.

Diffusion Acceleration Among acceleration methods,
step distillation has emerged as a prominent strategy . Its
basic goal is to train a student model to replicate the output
of a multi-step teacher in fewer steps and can be categorized
into Progressive Distillation(PD) [27], Consistency Distilla-
tion(CD) [9, 19, 20, 26, 32, 34, 36], Distribution Matching
Distillation(DMD) [42, 43], Adversarial Aistillation [15,
28, 29, 39] and Rectified Flow(ReFlow) [16, 18, 37, 40].
To mitigate the high computational cost of this approach,
PD introduced a staged process that iteratively halves the
number of sampling steps, though this multi-stage training
can be cumbersome. CD [19, 20, 32, 34] trains the student
to map any point along a single generation trajectory to the
same final output. This concept was later relaxed into trajec-
tory consistency [9, 36]. Rather than enforcing point-wise
correspondence along a trajectory, DMD [42, 43] focus on
matching the student’s output distribution to the real distri-
bution using score function theory [33]. To further improve
the perceptual quality of the distilled models, adversarial
distillation [29] employs a discriminator to align the stu-
dent’s output distribution with a target, which can be the real
data distribution [39] or output distribution from the teacher
model [28]. Besides, ReFlow [18] aims to straighten the
generation trajectory into a linear path for efficient sam-
pling. This concept was advanced by PerFlow [40], which

Figure 2. Trajectory Divergence between Authentic and Piece-
wise Paths. (Top) States from the teacher’s authentic, continuous
32-step trajectory at key timesteps (t = 8, 16, 24, 32). (Bottom)
States from a piecewise trajectory, where each 8-step stage is re-
initialized via linear interpolation. A visible divergence emerges
at t = 16 and grows.

teacher and the student, the two most important components
in distillation. For the teacher, this leads to a Teacher Tra-
jectory Mismatch, as shown in Figure 1a and Figure 2. Dur-
ing training, the teacher denoises from linearly interpolated
starting points that lies off its authentic inference trajectory.
Consequently, the distillation targets provided to the student
are based on suboptimal trajectories that the teacher would
never follow during actual inference, fundamentally dam-
ages the guidance. For the student, this causes an Inter-
Stage Distribution Mismatch, as illustrated in Figure 1b.
The training process initializes each stage with a fresh in-
terpolated start point; while during inference, each stage re-
ceives the output from the previous stage. In Section 4.1,
we prove that this mismatch is inherent to PeRFlow’s de-
sign, persisting even under a perfect optimization. Our On-
line Trajectory Alignment (OTA) resolves both problems
by training on authentic teacher trajectories, ensuring the
teacher operates on-trajectory and training matches infer-
ence distributions.

Adversarial distillation on trajectory Adversarial distil-
lation has been proved as a well-established technique for
enhancing few-step distillation [2, 14, 15, 28, 29, 39, 42],
but its application on ReFlow ramains unexplored. We
propose to directly impose an adversarial loss between the
teacher and student trajectories. This encourages the stu-
dent trajectory to more faithfully mimic the teacher’s, ulti-
mately resulting in significant performance gains. Further-
more, we identify and rectify a critical flaw in the standard
FlowMatchEulerDiscreteScheduler that impairs
performance in the few-step generation.

In summary, our contributions are as follows.

• We resolve a fundamental issue in PeRFlow. We reveals
that PeRFlow suffers from a training-inference distribu-
tion mismatch, causing suboptimal teacher trajectory and
student’s error. We propose OTA to solve it.

2

uses a piecewise linear trajectory to improve few-step re-
sults. However, their performance has struggled to match
other top-tier methods in previous work [4, 26], hindering
their practical application.

Flow Matching and Rectified Flow ReFlow is rooted in
Flow Matching [16, 17], which models the generation pro-
cess as a continuous flow from a simple noise distribution
to the data distribution by learning a corresponding velocity
field. Sampling is then performed by solving an ordinary
differential equation (ODE) guided by this learned field.
However, a key challenge is that noise-data pairs used in
training are unorganized, causing the learned marginal ve-
locity field is typically curved [11], leading to significant er-
rors when using large step sizes in numerical ODE solvers.
To address this, Rectified Flow [12, 18, 37] introduces an
iterative ”reflow” procedure.
It repeatedly generates data
pairs from a trained model to enable organized noise-image
pairs and uses them to train a subsequent model, progres-
sively creating straighter and more direct trajectories that
are easier to solve with fewer steps. This core idea has
been extended in various ways; for instance, InstaFlow [18]
applied consecutive reflow processes to large-scale text-to-
image models, while PeRFlow [40] improved few-step per-
formance by partitioning the trajectory and applying local-
ized straightening within each segment.

3. Background on PeRFlow

Piecewise Rectified Flow (PeRFlow) was proposed to im-
prove reflow in few-step generation. It employs a divide-
and-conquer strategy, partitioning the full generation tra-
jectory from time t = 1 to t = 0 into K distinct stages,
{[tk, tk−1)}K

k=1.

The core idea is to approximate the teacher’s curved tra-
jectory within each stage as a straight line. To achieve
this, PeRFlow generates training pairs (ztk , ztk−1 ) for each
stage. The starting point ztk is computed by adding noise to
a real image z0 according to the teacher’s forward process:

ztk = σkϵ + (1 − σk)z0,

(1)

where σk = σ(tk) and ϵ ∼ N (0, I). The corresponding
endpoint ztk−1 is then obtained by using the teacher model
as an ODE solver Φ to evolve ztk to time tk−1, i.e., ztk−1 =
Φ(ztk , tk, tk−1).

The student model, parameterized as a velocity field
vθ(zt, t), is trained to match the constant velocity required
to travel from ztk to ztk−1 . The target velocity is defined as
v∗ = (ztk−1 − ztk )/(tk−1 − tk). The model is optimized
by minimizing the following loss over all stages:

L =

K
(cid:88)

E

(cid:90) tk

k=1

tk−1

∥vθ(zt, t) − v∗∥2dt,

(2)

where zt is a linear interpolation between ztk and ztk−1 .

3

Table 1. We sample 1k prompts from COCO. Starting from an
interpolated point significantly degrades teacher performance.

Method

PickScore ↑ HPSv2 ↑

Teacher (Authentic)
Teacher (Interpolated)

22.58
22.39

29.43
28.63

4. Method

4.1. Limitations in PeRFlow

The piecewise training strategy of PeRFlow introduces two
fundamental limitations, and lead to error accumulation
during inference.

Teacher Trajectory Mismatch The first limitation arises
from the definition of the initial conditions for each seg-
mented trajectory. The protocol prescribes the starting point
of each stage as a linear interpolation between the final im-
age z0 and initial noise z1. This formulation differs from
a real inference process, where the state at time tk is the
result of evolving from an earlier state along the teacher’s
non-linear vector field. Crucially, the point derived from
this prescribed interpolation does not coincide with the cor-
responding state on the teacher’s true trajectory.

We provide empirical evidence for this performance gap
in Figure 2 (visual) and Table 1 (quantitative). Figure 2
meticulously illustrates how the piecewise path diverges
from the authentic one. The top row displays intermediate
states (t = 8, 16, 24, 32) from a single, continuous 32-step
inference by the teacher model. The bottom row simulates
the PeRFlow data-making process: the state at t = 8 is gen-
erated by running the teacher for 8 steps from pure noise,
which aligns perfectly with the authentic path. However,
the state at t = 16 is generated by starting from a linearly
interpolated point at t = 8 and then running the teacher for
another 8 steps. This re-initialization immediately forces
the model onto a suboptimal, “off-trajectory” path, caus-
ing a visible and growing discrepancy at t = 16 and beyond.
Since the states shown in the figure are intermediate steps
and thus not suitable for final image quality assessment, we
designed a targeted experiment to quantify the performance
degradation on the final output. As detailed in Table 1,
we compare two settings on 1000 samples from the COCO
dataset: (1) the teacher’s standard, uninterrupted 32-step in-
ference, which serves as the true performance benchmark;
and (2) a process mimicking the final segmented trajectory,
where we start from a linear interpolation at t = 24 and run
the teacher for the remaining 8 steps. The resulting drop
in PickScore and HPSv2 confirms that this misalignment
of stage boundaries imposes a fundamental and measurable
limit on the achievable performance.

Algorithm 1 PeRFlow Training
Input: Teacher vT , Student vS, Dataset D, Stages K
1: Initialize student model vS
2: repeat
3:
4:
5:
6:
7:
8:
9:
10:
11:
12: until convergence

Sample z0 ∼ D and ϵ ∼ N (0, I)
Sample stage k ∈ {1, . . . , K}
ztk ← (1 − tk)z0 + tkϵ
ztk−1 ← ODESolve(vT , ztk , tk, tk−1)
vtarget ← (ztk−1 − ztk )/(tk−1 − tk)
Sample t ∼ U (tk−1, tk)
zt ← Interpolate(ztk , ztk−1 , t)
L ← ∥vS(zt, t) − vtarget∥2
Update vS using ∇L

// Off-Trajectory

Inter-Stage Distribution Mismatch Another critical
limitation is a distribution mismatch at the boundaries be-
tween consecutive stages. During training, the starting point
of each stage, ztk , is defined as a linear interpolation be-
tween a ground-truth image z0 and pure noise. However,
during inference, the process is sequential: the output of the
first stage serves as the input for the second. We formally
prove that these two distributions—the ideal starting point
for the next stage and the actual output from the current
stage—are inherently different. This mismatch is unavoid-
able unless the teacher model is already a perfect Rectified
Flow model, even if the student is perfectly trained. The
detailed proof is provided in Supplementary Material 7.

4.2. Online Trajectory Alignment

Motivated by backward distillation [10], we introduce On-
line Trajectory Alignment (OTA) to rectify the deficiencies
inherent in PeRFlow’s piecewise strategy. Specifically, the
starting state ztk for a given stage is no longer derived from
a static interpolation.

As delineated in Algorithm 2, the starting state ztk for a
given stage [tk, tk−1] is no longer derived from a linear in-
terpolation between data and noise. Instead, it is generated
by solving the teacher’s probability flow ODE from initial
noise z1 ∼ N (0, I) down to time tk:

ztk = z1 +

(cid:90) tk

1

vT (z(s), s)ds.

(3)

This on-policy state generation mechanism yields two prin-
cipal advantages that directly counteract the limitations of
PeRFlow. First, ztk resides on the teacher’s true trajec-
tory resolves the teacher trajectory mismatch and allowing
the student to learn from the teacher’s uncompromised dy-
namics. Second, this approach ensures that the distribution
of starting points in training mirrors the distribution of in-
termediate states encountered during sequential inference,

Algorithm 2 OTA Training (Ours)
Input: Teacher vT , Student vS, Dataset D, Stages K
1: Initialize student model vS
2: repeat
3:
4:
5:
6:
7:
8:
9:
10:
11:
12: until convergence

Sample z0 ∼ D and ϵ ∼ N (0, I)
Sample stage k ∈ {1, . . . , K}
ztk ← ODESolve(vT , ϵ, 1, tk)
ztk−1 ← ODESolve(vT , ztk , tk, tk−1)
vtarget ← (ztk−1 − ztk )/(tk−1 − tk)
Sample t ∼ U (tk−1, tk)
zt ← Interpolate(ztk , ztk−1 , t)
L ← ∥vS(zt, t) − vtarget∥2
Update vS using ∇L

// On-Trajectory

thus closing the inter-stage distribution mismatch. The al-
gorithmic distinction is detailed in Table 2. Although OTA
incurs an additional computational cost for the online gen-
eration of ztk , this is a principled trade-off that proves es-
sential for minimizing error propagation and achieving a
higher-fidelity distillation.

4.3. Adversarial Distillation on ODE Trajectory

To further enhance the fidelity of the few-step student
model, we integrate an adversarial training objective into
our framework. This encourages the student to produce
trajectories that are perceptually indistinguishable from the
teacher’s. Our discriminator utilizes the backbone of a pre-
trained diffusion model, and following LADD [28], we ap-
pend a discriminator head to it.

Within our experiments, we focus on 4-step distillation.
In this context, the student model (vS) acts as a genera-
tor, and its goal is to produce a 4-step trajectory to mimic
teacher model(vT )’s many-steps trajectory. The training is
guided by two main loss components. The first is the ad-
versarial loss, Ladv. The student operates over a discrete set
of timesteps, TS = {t1, t2, t3, t4}. We sample a timestep
t from this set using a probability distribution p(t). Let zT
t
be a state on the teacher’s trajectory and zS
t be the corre-
sponding state on the student’s. The student is trained to
maximize the discriminator’s output for its generated states:

Ladv = −E

t ∼vS ,t∼p(t)[D(zS
zS

t , t)].

(4)

To stabilize training, we incorporate a feature matching
loss [21]. This loss minimizes the L2 distance between
intermediate feature representations from the student and
teacher within the discriminator. Let Dl(zt, t) be the fea-
ture map from the l-th layer of the discriminator’s back-

4

Table 2. Performance comparison between the original and our improved scheduler under few-step inference. Our method demonstrates
superior performance, especially at 4 steps, which is critical for distilled models. Experiments are conducted on SD3M.

Setting

Shift = 3, N = 32
Shift = 3, N = 10
Shift = 3, N = 4

Shift = 1, N = 32
Shift = 1, N = 10
Shift = 1, N = 4

Original Scheduler

Our Improved Scheduler

PickScore ↑ HPSv2 ↑ PickScore ↑

HPSv2 ↑

22.61
21.86
19.31

22.27
20.56
18.50

29.50
26.55
15.91

28.04
21.09
12.11

22.62
21.95
20.11

22.29
20.74
18.97

29.51
27.04
19.34

28.10
21.88
14.15

bone. The loss is defined as:

5. Experiment

L
(cid:88)

LFM =

E

t ,zT
zS

t ,t∼p(t)

(cid:2)∥Dl(zT

t , t) − Dl(zS

t , t)∥2

(cid:3) ,

l=1

(5)
where L is the number of backbone layers. The student’s
final objective is a weighted sum of the distillation loss, the
adversarial loss, and the feature matching loss:

Lstudent = Ldist + λadvLadv + λFMLFM.

(6)

4.4. FlowMatchEulerDiscreteScheduler is flawed

The standard FlowMatchEulerDiscreteScheduler,
while effective for a large number of inference steps, ex-
hibits a structural flaw in the few-step regime. The process
begins by setting up a full schedule of 1000 timesteps.
For an N -step inference, the original scheduler samples
N points from this list and then separately appends the
final state where σ = 0. This leads to a critical issue:
the step size from the last sampled sigma to zero is not
proportional to the other steps. For instance, with a shift
of 3, this jump is from a sigma of 0.0089 to 0, which
can degrade quality in few-step generation. To address
this, we propose an improved scheduler. After setting
the initial 1000 timesteps, we first augment the schedule
by appending the terminal state (σ = 0). Then, for an
N -step inference, we sample N + 1 points using a linear
space across this complete, augmented range. This ensures
that all step intervals, including the final one to zero, are
proportionally scaled. The pseudo-code for this improved
scheduler is provided in Supplementary Material 8, and its
performance comparison is detailed in Table 2.

The results in Table 2 demonstrate, the performance dif-
ference between the two schedulers is negligible at a high
number of inference steps. However, as the number of steps
decreases, our improved scheduler shows a clear and signif-
icant advantage over the original one in both PickScore and
HPSv2 metrics. It implies our improved scheduler is more
suitable for step distillation, where inference is almost ex-
clusively performed in the few-steps condition.

5

In this section, we conduct experiments to validate the ef-
fectiveness of our proposed method. Our approach inte-
grates several key components, including online trajectory
alignment, adversarial distillation and improved scheduler.
We first outline the experimental setup, then present quan-
titative and qualitative results, and conclude with a detailed
ablation study.

5.1. Experiment Configuration

Models and Datasets Our experimental is based on two
advanced text-to-image diffusion models: Stable Diffu-
sion 3 Medium and Stable Diffusion 3.5 Large. Both
models leverage the Multimodal Diffusion Transformer
(MMDiT) [25] architecture. We use the prompt of Flux-
Reason-6M [3] dataset as our training dataset and creates
generation trajectories online. To enable efficient adapta-
tion, we employ LoRA [6] training for both two, signifi-
cantly reducing the number of trainable parameters while
preserving the integrity of the original pretrained weights.

CFG Distillation We aim to create a guidance-free gen-
erator to accelerate the inference process. To this end,
we employ the CFG-Distillation methodology [23], which
transfers the knowledge from a guided teacher model to
a guidance-free student model. The teacher model using
a Classifier-Free Guidance scale sampled uniformly from
the interval U[7, 13] and the student model is trained on a
fixed guidance scale at ω = 0. This process bakes the text-
guidance into the model’s weights, eliminating the need for
the dual forward pass required by CFG at inference time.

5.2. Quantitative Results

The main quantitative results are presented in Table 3. On
the SD3-Medium backbone, our method demonstrates a
clear performance advantage over existing methods on NFE
of 4. Firstly, our approach significantly surpasses PeR-
Flow [40], also evidenced by the results on the SD3.5-
Large. We also observe that our method outperforms CD-

Figure 3. An overview of our proposed FlowSteer. (1) OTA online generates on-trajectory starting points for each stage by simulating
the teacher’s own process. (2) A discriminator combined by DiT backbone and discriminator head force the student’s trajectory to mimic
teacher’s. (3) We build sub-trajectory basicly on our improved scheduler, for both teacher and student.

Table 3. Quantitative comparison on the COCO 10k and GenEval. NFE denotes the Number of Function Evaluations. † indicates our
implementation. Obj.: Object; Attr.: Attribution Binding.

Method

NFE

Backbone: SD3-Medium

SD3-Medium (Pre-trained) 20 × 2
4 × 2
PCM [36] (Shift=1)
4 × 2
PCM [36] (Shift=3)
4 × 2
PCM [36] (Stochastic)
4 × 2
Hyper-SD [26]
4 × 1
Flash Diffusion [2]
PeRFlow† [40]
4 × 1
4 × 1
Ours

COCO 10k

GenEval

PickScore HPSv2 CLIP Score Overall Single Obj. Two Obj. Counting Colors Position Attr.

22.41
22.12
22.28
22.07
22.28
22.37
22.19
22.39

28.02
27.81
27.68
27.79
28.04
27.35
26.36
28.60

32.78
32.32
32.05
32.50
32.31
32.51
32.55
32.81

0.6639
0.6121
0.6339
0.6247
0.6336
0.6672
0.6357
0.6859

0.9875
0.9906
0.9969
0.9906
0.9969
0.9938
0.9969
1.0000

0.8131
0.6919
0.7273
0.7576
0.7601
0.7551
0.7289
0.8182

0.5281
0.5375
0.5656
0.5344
0.5594
0.5844
0.5625
0.6125

0.8298
0.8298
0.8059
0.8059
0.8324
0.8750
0.7952
0.8245

0.2625
0.2125
0.2175
0.2250
0.2000
0.2950
0.2650
0.3150

0.5625
0.4100
0.4900
0.4350
0.4525
0.5000
0.4650
0.5450

Backbone: SD3.5-Large

PeRFlow† [40]
Ours

4 × 1
4 × 1

22.29
22.61

27.14
28.47

32.73
32.87

0.6439
0.6780

0.9875
0.9906

0.7778
0.8561

0.5906
0.6406

0.7952
0.8005

0.2735
0.2475

0.4750
0.5325

based methods(PCM [36] and Hyper-SD [26]) and DMD-
based method(Flash Diffusion [2]). It is worth noting that
both PCM and Hyper-SD utilize classifier-free guidance
(CFG) with scales of 1.2 and 3, respectively. This necessi-
tates two forward passes for both methods, effectively dou-
bling their inference time compared to other methods. Since
disabling this guidance results in a significant drop in image
quality, we followed their official settings to ensure a fair
comparison.

5.3. Qualitative Comparison

In addition to quantitative analysis, we provide a visual
evaluation in Figure 4 and Figure 5. Specifically, Figure 4
showcases a direct comparison between our method and
other methods using 4 sampling steps. Figure 5 presents
a collection of high-quality images generated by our model.

Both of them demonstrate our model can produce high-
quality and aestheticly appeaing images.

5.4. Ablation Study

To validate our design choices and understand the contri-
bution of each component, we conduct a series of compre-
hensive ablation studies on the SD3-Medium model. We
structure our analysis into three parts: we first determine
the optimal discriminator configuration, then analyze the
timestep sampling strategy, and finally evaluate the impact
of our core methodological contributions. All experiments
are conducted on SD3M using 4-step inference.

5.4.1. Discriminator Configuration

We begin by investigating the optimal architectural and
training settings for the discriminator. We ablate four key

6

Figure 4. Qualitative comparison with other methods at 4 steps(8 NFE for PCM and 4 NFE for others). Our model generates images with
higher quality and better text-image consistency.

Figure 5. Diverse high-quality images generated by our method using four NFE. These examples demonstrate our proposed method can
produce aesthetically appealing and diverse results.

aspects: the backbone depth, the number of discriminator
heads, the backbone training strategy, and the GAN loss
function. The results are presented in Table 4. We find
a 12-block backbone provides the best trade-off between
model capacity and performance. A single discriminator
head on the final block’s features, which provides a global
assessment, is more effective than per-block supervision.
Full fine-tuning of the backbone is crucial, significantly out-

performing parameter-efficient methods. Finally, consistent
with modern GAN training practices, Hinge Loss delivers
the most stable and effective results.

5.4.2. Timestep Sampling Strategy

The allocation of sampling steps across the diffusion tra-
In
jectory is pivotal for optimizing few-step generation.
our 4-step framework, we explore how different probabil-
ity distributions for timestep T sampling impact final im-

7

Table 4. Ablation study on the discriminator configuration. The best-performing setting in each category is highlighted. We choose
some blocks of pretrained diffusion model as backbone and then add some discriminator heads to it.

(a) Effect of backbone depth

Backbone Depth

PickScore ↑ HPSv2 ↑

6 Blocks
12 Blocks
18 Blocks
24 Blocks (Full)

22.13
22.39
22.16
22.29

27.55
28.60
27.80
28.25

(c) Effect of discriminator heads

Discriminator Heads

PickScore ↑ HPSv2 ↑

1 Head (on last block)
12 Heads (Per-block)

22.39
22.15

28.60
27.44

(b) Effect of backbone training strategy

Backbone Training

PickScore ↑ HPSv2 ↑

Frozen
LoRA
Full Fine-tuning

22.28
22.27
22.39

27.45
28.07
28.60

(d) Effect of GAN loss function

GAN Loss Function

PickScore ↑ HPSv2 ↑

LSGAN
WGAN
Hinge Loss

22.32
21.96
22.39

27.64
27.28
28.60

Table 5. Ablation on timestep sampling probabilities over four
discrete generation stages. The chosen strategy is highlighted.

Table 6. Ablation study on the key components of our method.

Timesteps’ probabilities

PickScore ↑ HPSv2 ↑

0.4, 0.2, 0.2, 0.2
0.4, 0.1, 0.1, 0.4
0.3, 0.2, 0.2, 0.3
0.4, 0.3, 0.2, 0.1
0.1, 0.2, 0.3, 0.4

22.39
22.23
22.27
22.17
22.31

28.60
28.69
28.50
27.98
28.35

Method Configuration

PickScore ↑ HPSv2 ↑

Baseline

Baseline + OTA
Baseline + Adv. Distillation
Baseline + Scheduler

Ours (Full Method)

22.19

22.23
22.18
22.50

22.39

26.36

26.79
27.73
27.75

28.60

age quality. We conducted an ablation study by partitioning
the generation process into four stages (from high to low
noise) and assessing five distinct distributions as shown in
Table 5. Some works [13, 25] hold that a ”U-shaped” dis-
tribution is optimal and we actually find distribution (0.4,
0.1, 0.1, 0.4) maximized the HPSv2 score. Nevertheless,
we found that a front-loaded distribution (0.4, 0.2, 0.2, 0.2)
achieved the highest PickScore without a significant com-
promise in its HPSv2 score. Therefore, we finally adopt
the front-loaded strategy and we believe it provides a more
balanced and practically advantageous performance.

5.4.3. Ablations of Key Components

Finally, to quantify the impact of our core contributions, we
start from a baseline model and incrementally add our pro-
posed components: adversarial distillation, Online Trajec-
tory Alignment (OTA), and the improved scheduler. The
results in Table 6 demonstrate the individual and collective
benefits of our method.

The improved scheduler provides the most significant in-
dividual performance uplift, highlighting its critical role in
few-step generation. Adversarial distillation also delivers
a strong boost to the HPSv2 score, confirming its power
in enhancing perceptual realism. While Online Trajectory
Alignment (OTA) shows a more modest numerical gain in
isolation, we hold it represents the core idea of FlowSteer-
Tarjectory Alignment.
It directly resolves the training-

inference discrepancy in prior work [13, 20, 36, 40], en-
suring the student learns from authentic trajectories rather
than artificial interpolated ones. We posit that this princi-
pled alignment creates a stable and correct foundation, the
powerful synergistic effect observed in our full model val-
idates this hypothesis. It demonstrates that OTA provides
the proper on-trajectory data that allows both the adversar-
ial loss and the improved scheduler to function optimally,
leading to the overall success of our method.

6. Discussion

The core idea of FlowSteer is simple: to make student mod-
els learn from the teacher’s real generation process, not an
artificial one. We first identified previous mrthod’s critical
flaw leading to both suboptimal guidance from the teacher
and error accumulation for the student during inference,
and then propose OTA to address it. OTA ensures that
the student’s training perfectly mirrors its inference, clos-
ing the training-inference gap. Furthermore, by applying
adversarial distillation directly on generation trajectories,
we give the student more fine-grained feedback, encour-
aging the student not just to reach a good destination, but
to follow a realistic path to get there. Finally, our fixed
FlowMatchEulerDiscreteScheduler yields a sur-
prisingly large performance boost. This underscores the ne-
cessity of carefully scrutinizing every component when op-

8

timizing for extreme efficiency.

In conclusion, FlowSteer demonstrates that by system-
atically aligning the training process with the realities of
inference, we can unlock the full potential of ReFlow-based
distillation. Through the synergistic combination of on-
trajectory data generation (OTA), process-level adversarial
feedback, and a corrected sampling scheduler, we have el-
evated this distillation paradigm to be highly competitive
with other state-of-the-art acceleration techniques for mod-
ern, large-scale generative models.

9

References

[1] Yogesh Balaji, Seungjun Nah, Xun Huang, Arash Vahdat, Ji-
aming Song, Qinsheng Zhang, Karsten Kreis, Miika Aittala,
Timo Aila, Samuli Laine, et al. ediff-i: Text-to-image dif-
fusion models with an ensemble of expert denoisers. arXiv
preprint arXiv:2211.01324, 2022. 2

[2] Clement Chadebec, Onur Tasar, Eyal Benaroche, and Ben-
jamin Aubin. Flash diffusion: Accelerating any conditional
diffusion model for few steps image generation. In Proceed-
ings of the AAAI Conference on Artificial Intelligence, pages
15686–15695, 2025. 2, 6

[3] Rongyao Fang, Aldrich Yu, Chengqi Duan, Linjiang Huang,
Shuai Bai, Yuxuan Cai, Kun Wang, Si Liu, Xihui Liu, and
Hongsheng Li. Flux-reason-6m & prism-bench: A million-
scale text-to-image reasoning dataset and comprehensive
benchmark. arXiv preprint arXiv:2509.09680, 2025. 5
[4] Kevin Frans, Danijar Hafner, Sergey Levine, and Pieter
In The
Abbeel. One step diffusion via shortcut models.
Thirteenth International Conference on Learning Represen-
tations, 2025. 3

[5] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising dif-
fusion probabilistic models. Advances in neural information
processing systems, 33:6840–6851, 2020. 1, 2

[6] Edward J Hu, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li,
Shean Wang, Lu Wang, Weizhu Chen, et al. Lora: Low-
rank adaptation of large language models. In International
Conference on Learning Representations. 5

[7] Rongjie Huang, Jiawei Huang, Dongchao Yang, Yi Ren,
Luping liu, Mingze Li, Zhenhui Ye, Jinglin Liu, Xiang Yin,
text-to-audio generation
and Zhou Zhao. Make-an-audio:
In Proceedings
with prompt-enhanced diffusion models.
of the 40th International Conference on Machine Learning,
pages 13916–13932, 2023. 2

[8] Tero Karras, Miika Aittala, Timo Aila, and Samuli Laine.
Elucidating the design space of diffusion-based generative
models. Advances in neural information processing systems,
35:26565–26577, 2022. 1, 2

[9] Dongjun Kim, Chieh-Hsin Lai, Wei-Hsiang Liao, Naoki Mu-
rata, Yuhta Takida, Toshimitsu Uesaka, Yutong He, Yuki
Mitsufuji, and Stefano Ermon. Consistency trajectory mod-
els: Learning probability flow ode trajectory of diffusion. In
ICLR, 2024. 2

[10] Jonas Kohler, Albert Pumarola, Edgar Sch¨onfeld, Artsiom
Sanakoyeu, Roshan Sumbaly, Peter Vajda, and Ali Tha-
bet. Imagine flash: Accelerating emu diffusion models with
arXiv preprint arXiv:2405.05224,
backward distillation.
2024. 4

[11] Sangyun Lee, Beomsu Kim, and Jong Chul Ye. Minimizing
trajectory curvature of ode-based generative models. In In-
ternational Conference on Machine Learning, pages 18957–
18973. PMLR, 2023. 3

[12] Sangyun Lee, Zinan Lin, and Giulia Fanti.

Improving the
training of rectified flows. Advances in neural information
processing systems, 37:63082–63109, 2024. 3

[13] Sangyun Lee, Zinan Lin, and Giulia Fanti.

Improving the
training of rectified flows. Advances in neural information
processing systems, 37:63082–63109, 2024. 8

[14] Shanchuan Lin, Anran Wang, and Xiao Yang.

Sdxl-
Progressive adversarial diffusion distillation.

lightning:
arXiv preprint arXiv:2402.13929, 2024. 2

[15] Shanchuan Lin, Xin Xia, Yuxi Ren, Ceyuan Yang, Xuefeng
Xiao, and Lu Jiang. Diffusion adversarial post-training for
In Forty-second International
one-step video generation.
Conference on Machine Learning, 2025. 2

[16] Yaron Lipman, Ricky TQ Chen, Heli Ben-Hamu, Maximil-
ian Nickel, and Matthew Le. Flow matching for generative
modeling. In International Conference on Learning Repre-
sentations, 2023. 1, 2, 3

[17] Xingchao Liu, Chengyue Gong, and Qiang Liu.

Flow
straight and fast: Learning to generate and transfer data with
rectified flow. In International Conference on Learning Rep-
resentations (ICLR), 2023. 1, 3

[18] Xingchao Liu, Xiwen Zhang, Jianzhu Ma, Jian Peng, et al.
Instaflow: One step is enough for high-quality diffusion-
based text-to-image generation. In International Conference
on Learning Representations, 2024. 1, 2, 3

[19] Cheng Lu and Yang Song. Simplifying, stabilizing and scal-
In International

ing continuous-time consistency models.
Conference on Machine Learning, 2025. 2

[20] Simian Luo, Yiqin Tan, Longbo Huang, Jian Li, and Hang
Latent consistency models: Synthesizing high-
Zhao.
resolution images with few-step inference. arXiv preprint
arXiv:2310.04378, 2023. 2, 8

[21] Zhengyao Lv, Chenyang Si, Tianlin Pan, Zhaoxi Chen,
Kwan-Yee K Wong, Yu Qiao, and Ziwei Liu. Dual-expert
consistency model for efficient and high-quality video gen-
eration. In Proceedings of the IEEE/CVF International Con-
ference on Computer Vision, pages 14983–14993, 2025. 4

[22] Guoqing Ma, Haoyang Huang, Kun Yan, Liangyu Chen, Nan
Duan, Shengming Yin, Changyi Wan, Ranchen Ming, Xi-
aoniu Song, Xing Chen, et al. Step-video-t2v technical re-
port: The practice, challenges, and future of video founda-
tion model. arXiv preprint arXiv:2502.10248, 2025. 2
[23] Chenlin Meng, Robin Rombach, Ruiqi Gao, Diederik
Kingma, Stefano Ermon, Jonathan Ho, and Tim Salimans.
On distillation of guided diffusion models. In Proceedings
of the IEEE/CVF conference on computer vision and pattern
recognition, pages 14297–14306, 2023. 5

[24] Shen Nie, Fengqi Zhu, Zebin You, Xiaolu Zhang, Jingyang
Ou, Jun Hu, JUN ZHOU, Yankai Lin, Ji-Rong Wen, and
Chongxuan Li. Large language diffusion models. In ICLR
2025 Workshop on Deep Generative Model in Machine
Learning: Theory, Principle and Efficacy, 2025. 2

[25] William Peebles and Saining Xie. Scalable diffusion models
with transformers. In Proceedings of the IEEE/CVF inter-
national conference on computer vision, pages 4195–4205,
2023. 2, 5, 8

[26] Yuxi Ren, Xin Xia, Yanzuo Lu, Jiacheng Zhang, Jie Wu,
Pan Xie, Xing Wang, and Xuefeng Xiao. Hyper-sd: Trajec-
tory segmented consistency model for efficient image syn-
thesis. Advances in Neural Information Processing Systems,
37:117340–117362, 2024. 2, 3, 6

[27] Tim Salimans and Jonathan Ho. Progressive distillation for
fast sampling of diffusion models. In International Confer-
ence on Learning Representations, 2022. 2

10

[42] Tianwei Yin, Micha¨el Gharbi, Taesung Park, Richard Zhang,
Eli Shechtman, Fredo Durand, and Bill Freeman.
Im-
proved distribution matching distillation for fast image syn-
thesis. Advances in neural information processing systems,
37:47455–47487, 2024. 2

[43] Tianwei Yin, Micha¨el Gharbi, Richard Zhang, Eli Shecht-
man, Fredo Durand, William T Freeman, and Taesung Park.
One-step diffusion with distribution matching distillation. In
Proceedings of the IEEE/CVF conference on computer vi-
sion and pattern recognition, pages 6613–6623, 2024. 2
[44] Tianwei Yin, Qiang Zhang, Richard Zhang, William T Free-
man, Fredo Durand, Eli Shechtman, and Xun Huang. From
slow bidirectional to fast autoregressive video diffusion mod-
In Proceedings of the Computer Vision and Pattern
els.
Recognition Conference, pages 22963–22974, 2025. 2

[28] Axel Sauer, Frederic Boesel, Tim Dockhorn, Andreas
Blattmann, Patrick Esser, and Robin Rombach. Fast high-
resolution image synthesis with latent adversarial diffusion
In SIGGRAPH Asia 2024 Conference Papers,
distillation.
pages 1–11, 2024. 2, 4

[29] Axel Sauer, Dominik Lorenz, Andreas Blattmann, and Robin
In European
Rombach. Adversarial diffusion distillation.
Conference on Computer Vision, pages 87–103. Springer,
2024. 2

[30] Jascha Sohl-Dickstein, Eric Weiss, Niru Maheswaranathan,
and Surya Ganguli. Deep unsupervised learning using
In International confer-
nonequilibrium thermodynamics.
ence on machine learning, pages 2256–2265. pmlr, 2015. 2
[31] Jiaming Song, Chenlin Meng, and Stefano Ermon. Denois-
ing diffusion implicit models. In International Conference
on Learning Representations, 2020. 2

[32] Yang Song and Prafulla Dhariwal. Improved techniques for
training consistency models. In International Conference on
Machine Learning, 2024. 2

[33] Yang Song, Jascha Sohl-Dickstein, Diederik P Kingma, Ab-
hishek Kumar, Stefano Ermon, and Ben Poole. Score-based
generative modeling through stochastic differential equa-
In International Conference on Learning Represen-
tions.
tations, 2021. 2

[34] Yang Song, Prafulla Dhariwal, Mark Chen, and Ilya
Sutskever. Consistency models. In International Conference
on Machine Learning, pages 32211–32252. PMLR, 2023. 2
[35] Zeyue Tian, Yizhu Jin, Zhaoyang Liu, Ruibin Yuan, Xu Tan,
Qifeng Chen, Wei Xue, and Yike Guo. Audiox: Diffusion
transformer for anything-to-audio generation. arXiv preprint
arXiv:2503.10522, 2025. 2

[36] Fu-Yun Wang, Zhaoyang Huang, Alexander Bergman,
Dazhong Shen, Peng Gao, Michael Lingelbach, Keqiang
Sun, Weikang Bian, Guanglu Song, Yu Liu, et al. Phased
consistency models. Advances in neural information pro-
cessing systems, 37:83951–84009, 2024. 2, 6, 8

[37] Fu-Yun Wang, Ling Yang, Zhaoyang Huang, Mengdi Wang,
and Hongsheng Li. Rectified diffusion: Straightness is not
your need in rectified flow. In International Conference on
Learning Representations, 2025. 1, 2, 3

[38] Chenfei Wu, Jiahao Li, Jingren Zhou, Junyang Lin, Kaiyuan
Gao, Kun Yan, Sheng-ming Yin, Shuai Bai, Xiao Xu, Yilei
Chen, et al. Qwen-image technical report. arXiv preprint
arXiv:2508.02324, 2025. 2

[39] Yanwu Xu, Yang Zhao, Zhisheng Xiao, and Tingbo Hou.
Ufogen: You forward once large scale text-to-image gener-
In Proceedings of the IEEE/CVF
ation via diffusion gans.
Conference on Computer Vision and Pattern Recognition,
pages 8196–8206, 2024. 2

[40] Hanshu Yan, Xingchao Liu, Jiachun Pan, Jun Hao Liew,
Qiang Liu, and Jiashi Feng. Perflow: Piecewise rectified flow
as universal plug-and-play accelerator. Advances in Neural
Information Processing Systems, 37:78630–78652, 2024. 1,
2, 3, 5, 6, 8

[41] Jiacheng Ye, Zhihui Xie, Lin Zheng, Jiahui Gao, Zirui
Wu, Xin Jiang, Zhenguo Li, and Lingpeng Kong. Dream
arXiv preprint
7b: Diffusion large language models.
arXiv:2508.15487, 2025. 2

11

FlowSteer: Guiding Few-Step Image Synthesis with Authentic Trajectories

Supplementary Material

7. Proof of Inter-Stage Distribution Mismatch

Here, we provide the detailed proof that a distribution mis-
match occurs at stage boundaries unless the teacher model
is a perfect Rectified Flow model.

Let the joint distribution of data and noise be p(z0, ϵ) =
pdata(z0)N (ϵ|0, I). The condition for a seamless transition
between stages requires that the distribution of the teacher’s
evolved state at time tk−1, denoted ˆztk−1 , matches the pre-
scribed distribution of the ideal starting state ztk−1 . A nec-
essary condition for this is that their expectations match:

Ez0,ϵ[ˆztk−1 ] = Ez0,ϵ[ztk−1 ].

(7)

The teacher’s output ˆztk−1 is obtained by integrating its ve-
locity field vT from a starting point ztk . Taking the expec-
tation over the integral form gives:

E[ztk ] + E

(cid:20)(cid:90) tk−1

tk

(cid:21)

vT (z(s), s)ds

= E[ztk−1 ].

(8)

Using the linearity of expectation and Fubini’s theorem to
swap the expectation and integral, we get:

(cid:90) tk−1

tk

E[vT (z(s), s)]ds = E[ztk−1 ] − E[ztk ].

(9)

The expectation of the state zt = (1 − σ(t))z0 + σ(t)ϵ is
E[zt] = (1 − σ(t))E[z0] = (1 − σ(t))µdata, where µdata is
the mean of the data distribution and E[ϵ] = 0. Substituting
this into the right-hand side of Eq. 9 yields:

E[ztk−1 ] − E[ztk ] = (1 − σ(tk−1))µdata − (1 − σ(tk))µdata
(10)

= (σ(tk) − σ(tk−1))µdata.

By dividing both sides of Eq. 9 by (tk−1−tk) and taking the
limit as tk−1 → tk, the left side becomes the instantaneous
expected velocity, and the right side becomes the derivative
of −σ(t) multiplied by µdata:

Ezt∼p(z,t)[vT (zt, t)] = −σ′(t)µdata.

(11)

This equation represents a powerful constraint. It dictates
that for a seamless transition, the mean of the teacher’s vec-
tor field, when averaged over the entire distribution of states
p(z, t) at time t, must follow a predetermined path solely
defined by the data mean µdata and the noise schedule σ(t).
However, a general teacher model vT (e.g., a pre-trained
diffusion model) possesses complex, non-linear dynamics
and is not guaranteed to satisfy this condition. This condi-
tion is only naturally satisfied if the teacher itself is a perfect

Algorithm 3 sigma sampling logic. Our method (blue
marker) samples from a pre-completed schedule, while the
original (red marker) appends σ = 0 post-sampling.

1:
2:
3:

4:
5:
6:

// — Original Method —

indices = linspace(0, 999, N)
s sampled = sigmas[indices]
return append(s sampled, 0)

// — Our Improved Method —

s full = append(sigmas, 0)
indices = linspace(0, 1000, N+1)
return s full[indices]

Table 7. Generated sigma values for N=4 inference steps.

Setting

Generated Sigma Values

Original Method

Shift=1
Shift=3

[1.000, 0.667, 0.334, 0.001, 0.000]
[1.000, 0.858, 0.602, 0.009, 0.000]

Our Improved Method

Shift=1
Shift=3

[1.000, 0.750, 0.500, 0.250, 0.000]
[1.000, 0.900, 0.751, 0.502, 0.000]

Rectified Flow model, where the velocity field is specifi-
cally constructed to ensure linear trajectories on average.
Forcing a general teacher to satisfy this condition contra-
dicts the premise that it has a complex, non-linear trajectory
that requires distillation. Therefore, a distribution mismatch
is inevitable.

8. Improved Scheduler Details

As discussed, FlowMatchEulerDiscreteScheduler
exhibits a structural flaw in the few-step inference. The
original implementation samples N sigmas from the full
schedule and then appends the terminal state (σ = 0)
separately. This results in a final step size that is not
proportional to the preceding steps, which can degrade
image quality.

To rectify this, we propose an improved sampling strat-
egy. Our method first augments the full sigma schedule with
the terminal σ = 0 state. Then, it samples N +1 points from
this complete schedule. This ensures that all step intervals
are proportionally scaled.

The unified logic, highlighting the divergence between
the original and our improved method, is presented in Al-
gorithm 3. A concrete example of the resulting sigma values
for a 4-step inference is shown in Table 7.

1

