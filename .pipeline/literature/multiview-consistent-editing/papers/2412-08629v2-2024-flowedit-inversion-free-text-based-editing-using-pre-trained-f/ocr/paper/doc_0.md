FlowEdit: Inversion-Free Text-Based Editing Using Pre-Trained Flow Models

Vladimir Kulikov Matan Kleiner

Inbar Huberman-Spiegelglas

Tomer Michaeli

Technion – Israel Institute of Technology

5
2
0
2

l
u
J

2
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
9
2
6
8
0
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

Figure 1. FlowEdit. We present an inversion-free, optimization-free and model agnostic method for text-based image editing using pre-
trained flow models. As opposed to the editing-by-inversion paradigm, FlowEdit constructs an ODE that directly maps the source image
distribution to the target image distribution (corresponding to the source and target prompts). This ODE achieves a lower transport cost
and thus leads to better structure preservation, achieving state of the art results on complex editing tasks. From left to right, top to bottom,
the first five images were obtained with FLUX and the rest with Stable Diffusion 3. Text indicates changes in the prompts.

Abstract

Editing real images using a pre-trained text-to-image (T2I)
diffusion/flow model often involves inverting the image into
its corresponding noise map. However, inversion by itself
is typically insufficient for obtaining satisfactory results,
and therefore many methods additionally intervene in the
sampling process. Such methods achieve improved results
but are not seamlessly transferable between model archi-
tectures. Here, we introduce FlowEdit, a text-based editing

method for pre-trained T2I flow models, which is inversion-
free, optimization-free and model agnostic. Our method
constructs an ODE that directly maps between the source
and target distributions (corresponding to the source and
target text prompts) and achieves a lower transport cost
than the inversion approach. This leads to state-of-the-art
results, as we illustrate with Stable Diffusion 3 and FLUX.
Code and examples are available on the project’s webpage.

Real imageEdited imageReal imageEdited imageReal imageEdited imagethishomeCatRaccoonFLOWDragonLizardVolcanoMountainBACONBREADDalmatian dogw/o catBread…in Pixar styleLOVEWhite dogw/ catSteakMan jumping 
 
 
 
 
 
1. Introduction

Diffusion and flow models generate samples through an it-
erative process, which starts from pure noise and employs
denoising-like steps. Beyond data generation, many meth-
ods employ pre-trained diffusion/flow models for editing
real signals [5, 8, 15, 17–19, 22, 23, 26, 32, 33, 40, 49, 53].
While some techniques rely on test-time optimization [18,
23], many methods aim for optimization-free approaches.
A common first step in the latter category of methods is in-
version, i.e. extracting the initial noise vector that presum-
ably generates the signal one wishes to edit. This noise vec-
tor is then used to generate the edited signal by injecting
a different condition to the model, such as a modified text
prompt [22, 35, 50, 52].

In the context of image editing, many works noted that
this editing-by-inversion paradigm often leads to insuffi-
cient fidelity to the source image (see e.g. [22]). To over-
come this, some methods attempt to reduce the errors in-
curred in the inversion process [14, 35]. However, this
rarely eliminates the problem as even when editing gener-
ated images, for which the initial noise is precisely known,
editing-by-inversion commonly fails to preserve structure.
Other methods intervene in the sampling process by in-
jecting internal model representations (e.g. attention maps)
recorded during the inversion process [6, 19, 49]. These
methods achieve improved fidelity but are not easily trans-
ferable across model architectures and sampling schemes.

In this work, we present FlowEdit, a text-based edit-
ing method for pre-trained text-to-image (T2I) flow models,
which breaks away from the editing-by-inversion paradigm.
FlowEdit is optimization-free and model agnostic, making
it easily transferable between models. Rather than mapping
the image to noise and the noise back to an edited image,
it constructs a direct path between the source and target
distributions (corresponding to the source and target text
prompts). This path is shorter than that achieved by inver-
sion, and thus maintains better fidelity to the source image.
We evaluate FlowEdit on diverse edits using FLUX [27] and
Stable Diffusion 3 (SD3) [12], and show that it achieves
state-of-the-art results across the board (see Fig. 1).

Our method is motivated by a novel reinterpretation of
editing-by-inversion as a direct path between the source and
target distributions. Armed with this observation, we derive
an alternative direct path that has a lower transport cost, as
we show on synthetic examples.

2. Related work

To edit a real image using a pre-trained diffusion model,
some methods use optimization over the image itself [18,
24, 25, 36]. These methods utilize the generative prior of a
T2I diffusion model as a loss, which they optimize to push
the image to comply with the user-provided prompt. Re-

cently, Yang et al. [54] suggested a similar method for flow
models. These methods are resource intensive at test-time.
Many zero-shot editing methods do not require optimiza-
tion. The first step of most of these methods is image-to-
noise inversion [5, 6, 9, 19, 22, 45, 48–50, 52]. However,
the noise map obtained through naive inversion [46, 52]
is generally unsuitable for effective editing [19, 22, 35].
This is often attributed to the inaccurate inversion pro-
cess, leading to attempts to improve the inversion accu-
racy [16, 34, 35, 50]. Yet, even exact inversion on synthetic
data leads to unsatisfactory editing [22]. To address this,
many methods extract during the inversion stage structural
information implicitly encoded within the model architec-
ture. They then inject it in the sampling process to achieve
better structure preservation [5, 6, 19, 37, 49]. These meth-
ods are typically tailored for specific model architectures
and sampling methods, limiting their transferability to new
settings, such as to flow models [12, 27]. Several re-
cent methods were proposed for editing with flow models
[3, 44, 51]. However, these methods rely on inversion and
in some cases also on feature injection, and thus suffer from
the same limitations as their diffusion-model counterparts.
Unlike previous works, our method does not rely on in-
version. It maps from source to target distributions without
traversing through the Gaussian distribution. It also avoids
optimization and does not intervene in the model internals,
making it easily adaptable to new models.

3. Preliminaries

3.1. Rectified Flow models

Generative flow models attempt to construct a transporta-
tion between the distributions of two random vectors, X0
and X1, defined by an ordinary differential equation (ODE)
over time t

[0, 1],

∈

dZt = V (Zt, t) dt.

(1)

Here, V is a time-dependent velocity field, usually parame-
terized by a neural network, which has the property that if
the boundary condition at t = 1 is Z1 = X1, then Z0 is
distributed like X0. It is common to choose X1
(0, I),
which allows to easily draw samples from the distribution
of X0. This is done by initializing the ODE at t = 1 with a
sample of a standard Gaussian vector, and numerically solv-
ing the ODE backwards in time to obtain a sample Z0 from
the distribution of X0 at time t = 0.

∼ N

Rectified flows [2, 29, 31] are a particular type of flow
models, which are trained such that the marginal at time t
corresponds to a linear interpolation between X0 and X1,

Zt

(1

∼

−

t)X0 + tX1.

(2)

Rectified flows have the desired property that their sampling
paths are relatively straight. This allows using a small num-
ber of discretization steps when solving the ODE.

Figure 2. Editing by inversion vs. FlowEdit. (a) In inversion based editing, the source image Z src
is first mapped to the noise space
0
by solving the forward ODE conditioned on the source prompt (left path). Then, the extracted noise is used to solve the reverse ODE
conditioned on the target prompt to obtain Z tar
0 (right path). The images at the bottom visualize this transition. (b) We reinterpret inversion
as a direct path between the source and target distributions (bottom path). This is done by using the velocities calculated during the
inversion and sampling (green and red arrows) to calculate an editing direction (orange arrow) that drives the evolution of the direct path
Z inv
through an ODE. The resulting path is noise-free, as demonstrated by the images at the bottom. (c) FlowEdit traverses a shorter direct
t
path, Z FE
and use that direction to
create ˆZ tar
t (gray parallelogram). We then calculate the corresponding velocities and average over multiple realizations (not shown
t
in the figure) to obtain the next ODE step (orange arrow). The images at the bottom demonstrate our noise-free path.

t , without relying on inversion. At each timestep, we directly add random noise to ˆZ src

0 to obtain ˆZ src

from Z FE

t

Text-to-image flow models employ a velocity field
V (Xt, t, C) that depends on a text prompt C. Such models
are trained on pairs of text and image data, (C, X0), so as to
C.
allow sampling from the conditional distribution of X0

|

3.2. Image editing using ODE inversion
Suppose we are given a real image, X src, which we want to
edit by providing a text prompt csrc describing the image and
a text prompt ctar describing the desired edit. A common
approach to do so is by using a pre-trained text-conditioned
diffusion/flow model and employing inversion. Specifically,
let us denote the text conditioned velocities as V src(Xt, t) ≜
V (Xt, t, csrc) and V tar(Xt, t) ≜ V (Xt, t, ctar). Methods re-
lying on inversion start by extracting the initial noise map
corresponding to the source image. This is done by travers-
ing the forward process defined by the ODE

dZ src

t = V src(Z src
t

, t) dt,

(3)

starting at t = 0 from the source image, Z src
reaching a noise map Z src
path shown on the left of Fig. 2a. Then, the reverse ODE,

0 = X src, and
1 at t = 1. The process Z src
is the
t

Editing by inversion tends to produce unsatisfactory re-
sults, and is thus usually accompanied by feature map injec-
tion. While the sub-optimal results are commonly blamed
on the inaccurate discretization of the ODE, they are also
encountered when editing generated images and using their
ground-truth initial noise maps [22]. Our method retains the
simplicity of editing by inversion and achieves state of the
art results without any intervention in the model internals.

4. Reinterpretation of editing by inversion

Before presenting FlowEdit, we reinterpret the editing-by-
inversion approach. This will serve to motivate our method.
Inversion based editing transports between the source
and target distributions, while passing through the distribu-
tion of Gaussian noise. However, this approach can also be
expressed as a direct path between the source and target dis-
tributions. Namely, we can construct a path Z inv
that starts
at t = 1 in the source distribution and reaches the target
distribution at t = 0. Specifically, given the forward and
reverse flow trajectories, Z src

t , we define

t and Z tar

t

dZ tar

t = V tar(Z tar

t , t) dt,

(4)

Z inv

t = Z src

0 + Z tar

t −

Z src
t

.

(5)

is solved backward in time, starting from t = 1 with the
extracted noise, Z tar
1 , and reaching an edited image
Z tar
0 at t = 0. This is the path shown on the right of Fig. 2a.

1 = Z src

Note that when going from t = 1 to t = 0 we transition
from the source image, Z inv
1 = Z src
1 =
Z src
0 . This path is depicted

1 ), to the edited image, Z inv

0 = X src (because Z tar

0 = Z tar

Tiger →Cat(c)Editing Using FlowEdit……Tiger →Cat(b)Reinterpretation of Editing by Inversion ……Tiger →Noise→Cat𝑍𝑡src𝑍𝑡tar(a)Editing by ODE Inversion𝑍0FE𝑍𝑡FE𝑉𝑡Δ𝑉𝑡src𝑍𝑡src𝑍𝑡tar𝑉𝑡tar𝑉𝑡Δ𝑉𝑡src𝑍𝑡invመ𝑍𝑡srcመ𝑍𝑡tar𝑉𝑡tar𝒩(0,𝐼)𝒩(0,𝐼)𝑍1src𝑍0src𝑍1tar𝑍0tar…………𝑍0src𝑍1src/𝑍1tar𝑍0tar𝑍1inv𝑍0inv𝑍𝑡inv𝑍0FE𝑍1FE𝑍𝑡FE𝑍1src𝑍0src𝑍1tar𝑍0tar𝒩(0,𝐼)𝑍1inv𝑍0inv𝑍1FEመ𝑍0srct (Z src
t

is substantial, and therefore the vector V ∆

, Z tar
Z tar
t )
t
captures only differences in coarse image structures. As t
gets smaller, the noise level drops and higher frequency con-
tents are unveiled. In other words, the path (7) constitutes
a sort of autoregressive coarse-to-fine evolution from Z src
0
to Z tar
0 . This can be seen in the images at the bottom of
Fig. 2b, where the first features that get modified are the
coarse structures, and the last features to get updated are
the fine textures. See App. J for additional illustrations.

5. FlowEdit

,

−

−

)
}

15√
2

15√
2

, 15√
2

), ( 15√
2

The fact that editing-by-inversion can be expressed as a
direct ODE does not imply that it induces a desirable
pairing between source and target samples.
Figure 3
shows a simple example, where the source and target dis-
tributions are Gaussian mixtures with modes centered at
(
, respec-
and
{
tively. A good editing method should map each mode in the
source distribution to its closest mode in the target distribu-
tion. In the context of image editing, this means that source
images are modified as little as possible, while transporting
to the target distribution. However, as seen on the bottom
right of Fig. 3, this is not what happens in inversion. The
reason the induced pairings look the way they look can be
understood by inspecting how samples are mapped to their
“initial” Gaussian noise component (bottom left).

15, 0), (0, 15)
}

(
−

{

Our goal is to construct an alternative mapping, which
leads to lower distances between the source and target sam-
ples. Our method, which we coin FlowEdit, is illustrated on
the top right of Fig. 3. As can be seen, it maps each mode
in the source distribution to its nearest mode in the target
distribution. Compared to editing-by-inversion, FlowEdit
achieves less than twice as low a transportation cost, mea-
sured by the average squared distance between source sam-
ples and their paired target samples. We emphasize that our
method is based on a heuristic, which is not guaranteed to
precisely map to the target distribution. In particular, it does
not necessarily coincide with the optimal transport map-
ping. Yet, as we will see in the context of images, it achieves
state-of-the-art results in terms of structure preservation (i.e.
small transportation cost) while adhering to the target text
prompt (generating samples in the target distribution).

How can we depart from the pairings dictated by inver-
sion? Our key idea is to use multiple random pairings, and
average their associated velocity fields. More concretely,
we propose to use the same ODE as (7), but to replace the
inversion path Z inv
t by a different random process with the
same marginals. Then, at each timestep, we average the di-
rections corresponding to different realizations of that pro-
cess. Specifically, consider the alternative forward process

ˆZ src

t = (1

−

t)Z src

0 + tNt,

(8)

Figure 3. Source to target pairings for editing-by-inversion and
FlowEdit. Samples from the two modes in the source distribu-
tion are colored in blue and red (top left). As can be seen in the
right panes, FlowEdit results in separated blue and red modes,
as opposed to editing-by-inversion, where the modes are inter-
mixed, indicating higher transport cost in terms of MSE. This can
be explained by the Gaussian in the bottom left, through which the
editing-by-inversion path must traverse before reaching the target.
Please see the supplementary video for animated visualizations.

at the bottom of Fig. 2b, in which the gray parallelogram
visualizes the relation (5).

Let us express (5) as an ODE. Differentiating both sides

of (5) and substituting (3) and (4), this relation becomes

dZ inv

t = V ∆
t (Z src
t
t ) = V tar(Z tar

, Z tar

t ) dt,

(6)

, Z tar

t (Z src
t

where V ∆
, t). This is
visualized by the green, red, and orange arrows in Fig. 2b.
Now, isolating Z tar
from (5) and substituting it into (6), we
t
get that the direct path is the solution of the ODE

V src(Z src

t , t)

−

t

dZ inv

t = V ∆

t (Z src
t

, Z inv

t + Z src

Z src

0 ) dt

(7)

t −
0 at t = 1.

with boundary condition Z inv

1 = Z src
There exist, of course, many paths connecting Z src
0
and Z tar
0 . What is so special about the path defined by (7)?
It turns out that images along this path are noise-free, as
shown at the bottom of Fig. 2b. The reason this happens
is that the noisy images Z tar
contain roughly the
t
same noise constituent. Therefore, the vectors V tar(Z tar
t , t)
and V src(Z src
, t), which point at the source and target distri-
butions, respectively, remove roughly the same noise com-
ponent, so that the difference vector V ∆
t ) (orange
arrow in Fig. 2b), encompasses the difference only between
the clean image predictions.

and Z src

t (Z src
t

, Z tar

t

t

How do images evolve along this direct path? At the be-
t and

ginning of the path (t close to 1), the noise level in Z src

FlowEditSource distributionTarget distributionEditing by Inversion𝑍𝑡inv𝑍𝑡src𝑍𝑡tar𝑍𝑡FEAlgorithm 1 Simplified algorithm for FlowEdit

Input: real image X src, (cid:8)ti
Output: edited image X tar
Init: Z FE
= X src
tmax
0
for i = nmax to 1 do

(cid:9)T
i=0, nmax, navg

ti)X src + tiNti
+ Z src

X src

(0, 1)

Nti ∼ N
Z src
(1
ti ←
−
Z FE
Z tar
ti −
ti
ti ←
V ∆
V tar(Z tar
, ti)
ti ←
ti
−
Z FE
Z FE
+ (ti−1
ti−1 ←
ti
end for
Return: Z FE

0 = X tar
0

V src(Z src
ti
ti)V ∆
ti

−

Optionally
average navg
samples

, ti)

Figure 4. Cats and dogs experiment. We generated 1000 cat
images using diverse prompts and edited them to dog images using
both FlowEdit and inversion. FlowEdit outperforms editing by
inversion, achieving a lower transport costs and better FID and
KID scores (computed against 1000 generated dog images).

where Nt is a Gaussian process that is statistically indepen-
dent of Z src
(0, 1) for every
0
t

and has marginals Nt
[0, 1]. We construct a path Z FE

∼ N

∈

dZ FE

t = E

(cid:104)
t ( ˆZ src
V ∆

t

, Z FE

t + ˆZ src

t by solving the ODE
(cid:12)
(cid:12)Z src
Z src
(cid:12)
0 )

dt

(cid:105)

0

t −

(9)

with boundary condition Z FE
1 = Z src
0 at t = 1. Note that the
expectation here is w.r.t. ˆZ src
(equivalently Nt). Also note
t
that we need not specify the covariance function of Nt as
(9) depends only on the marginals of the process ˆZ src
and
t
not on its entire distribution law.

t + ˆZ src

A schematic illustration is shown in Fig. 2c. The point
ˆZ src
on the left corresponds to a single draw of Nt. The
t
distribution of ˆZ src
at time t is shown in cyan. For each
t
such draw, we calculate ˆZ tar
t = Z FE
0 , as in the
editing-by-inversion ODE. This is indicated by the gray par-
and ˆZ tar
allelogram. Now, given ˆZ src
t , we compute the ve-
t
V src( ˆZ src
t ) = V tar( ˆZ tar
locity field V ∆
, t) to
t , t)
t
obtain an update direction. This is illustrated by the green,
red, and orange arrows. We repeat this multiple times and
average the resulting orange arrows (not shown in the fig-
ure) to obtain the final update direction.

t ( ˆZ src

t −

, ˆZ tar

Z src

−

t

5.1. Practical considerations

ti
{

T
In practice, a discrete set of timesteps
i=0 is used to
}
drive the editing process, where T is the number of dis-
cretization steps. Additionally, the expectation in (9) is
approximated by averaging navg model predictions at each
timestep. As opposed to the theoretical expectation opera-
tor, when taking navg to be small, the covariance function
of Nt starts playing a role. To obtain a good approxima-
tion, it is possible to exploit the averaging that naturally oc-
curs across timesteps. We do so by choosing the covariance
function of Nt to satisfy E[NtNs] = 0 for every
> δ,
where δ is the ODE discretization step, so that the noise
becomes independent across timesteps.

s
|

−

t

|

Note that the averaged velocity term in (9) corresponds
Z src
0 ],

to the difference E[V tar( ˆZ tar

E[V src( ˆZ src
t

t , t)

Z src
0 ]
|

−

, t)
|

t and ˆZ src

which could be computed by sampling ˆZ tar
inde-
pendently. However, we choose to compute them with the
same noise instances, which further improves robustness to
small values of navg. This is aligned with the observation
of Hertz et al. [18] in the context of diffusion models, that
calculating a difference between correlated noisy marginals
reduces artifacts. See Sec. 5.2 for further discussion.

t

nmax

Similarly to [22, 33], we define an integer that deter-
T ,
mines the starting timestep for the process 0
≤
≤
= X src.
meaning that the process is initialized with Z FE
tnmax
When nmax = T , the full edit path is traversed and the
strongest edit is obtained. When nmax < T , the first
(T
nmax) timesteps are skipped, effectively shortening the
edit path. This is equivalent to inversion, where weaker ed-
its are obtained by inverting up to timestep nmax, and sam-
pling from there. We illustrate the effect of nmax in App. C.
Algorithm 1 provides a simplified overview of our algo-

−

rithm. For a more detailed version, please see Alg. S1.

5.2. Relation to optimization based methods

Superficially, FlowEdit may seem similar to optimization
based methods like DDS [18] and PDS [25]. These tech-
niques, introduced for diffusion rather than flow, attempt
to minimize a loss that measures the alignment between
the model’s noise predictions with the source and target
prompts. They approximate the gradient of the loss us-
ing only forward-passes through the model. For example,
in DDS, the update step is the difference between the two
noise predictions, which can be considered similar to our
t ( ˆZ src
V ∆
t ) direction. However, as we show in App. L,
t
writing V ∆
t ) in terms of noise predictions reveals
that it is different from both the DDS and the PDS updates.
One may still wonder whether FlowEdit can be viewed
as an optimization process, only for a different loss. Specif-
ically, similarly to DDS, which attempts to minimize the
norm of the difference between noise predictions in dif-
fusion models, maybe FlowEdit attempts to minimize the
norm of the difference between velocity predictions in flow

, ˆZ tar
t ( ˆZ src

, ˆZ tar

t

Generated cats distributionFlowEditdogs distributionEditing by Inversion dogs distributionFigure 5. FlowEdit results. FlowEdit successfully edits diverse images using various editing prompts. The edits preserve the structure of
the original image, changing only the specified region. FLUX was used for the first and third rows and SD3 for the second and fourth rows.

models? In App. L, we show that this optimization view-
point is unjustified even for DDS. Namely, the DDS iter-
ations do not decrease the DDS loss; they rather tend to
increase it. Moreover, if allowed to continue beyond the
default number of iterations, the quality of the edited im-
age deteriorates. The optimization viewpoint is unnatural
also because unlike standard optimizers, FlowEdit does not
choose timesteps at random but rather uses a monotonically
nmax
decreasing schedule
i=0 . Additionally, it must use a
}
learning rate of exactly dt = ti−1
ti at iteration i (namely,
the sum of all step-sizes must be 1). Any slight deviation
from this learning rate causes the results to deteriorate sig-
nificantly (see App. L).

ti
{

−

5.3. Comparison to editing by (exact) inversion

To demonstrate the reduced transport cost of FlowEdit com-
pared to editing-by-inversion, we evaluate both methods on

a synthetic dataset of model-generated images. This way,
the initial noise maps are known, ensuring the inversion is
exact and eliminating potential issues of approximate inver-
sion. The dataset consists of 1000 cat images generated by
SD3 using variations of the prompt “a photo of cat” gen-
erated by Llama3 [11]. We edit these images using both
FlowEdit and inversion, with the target prompt identical to
the source prompt, except for replacing “cat” with “dog”.
We calculate the transport cost for both methods by mea-
suring the MSE between source and edited images in the
model’s latent space, as well as LPIPS [55] on the decoded
images. As expected, FlowEdit achieves a lower transport
cost (1376 vs. 2239 for MSE, 0.15 vs. 0.25 for LPIPS), in-
dicating superior preservation of the structure and seman-
tics of the source image. Figure 4 shows a small qualitative
comparison for the cat-to-dog edits.

To assess the alignment of our edits with the target distri-

Real imageEdited imageReal imageEdited imageReal imageEdited imageBikesVespaRabbitPuppyBeerTop hatCrownWooden statueSolLunaHusky lookingPink toy hourseBaseballCoconutWolf howlingMilkHorsePenguinsDeerGerman shepherdClownfishGoldfishOrigamiWomanFigure 6. Qualitative comparisons. With both SD3 (left) and FLUX (right), FlowEdit better adheres to the target prompt while simulta-
neously preserving the structure of the original image. The value next to SDEdit indicates the strength.

bution, we generated 1000 dog images with SD3, using the
same target prompts but with “dog” instead of “cat”. We
followed by calculating FID [20] and KID [4] between the
generated dog images and the edited dog images, for both
methods. Our method achieves lower FID (51.14 vs. 55.88)
and KID (0.017 vs. 0.023), indicating that similarly to in-
version, our ODE path is able to produce images from the
target distribution. See App. M for more details and results.

1.5 [30] and manually refined. The source prompts have
little effect on FlowEdit’s results. In particular, they can be
omitted (App. I). For each image, several handcrafted target
prompts are provided to facilitate diverse edits. Overall, the
dataset consists of over 250 text-image pairs, and is used to
evaluate our and the competing methods. The dataset, in-
cluding source and target prompt pairs, is available on our
official github repository.

6. Experiments

Implementation details.
In our experiments we use the
official weights of SD3 medium [47] and FLUX.1 dev [28],
available at HuggingFace, as the base T2I flow models. For
SD3 we use T = 50 steps, with nmax = 33. SD3 employs
CFG [21] for their text conditioning. We set the source and
target scales to 3.5 and 13.5, respectively. For FLUX we
use T = 28 steps, with nmax = 24. FLUX takes CFG as
an input conditioning, which we set to the values of 1.5 for
the source conditioning, and 5.5 for the target. For both
methods we use navg = 1 (see Sec. 5.1 and App. K). We use
these hyperparameters for all the results in Figs. 5,6,7.

Dataset. Our dataset consists of a diverse set of over 70
real images of dimension 10242 from the DIV2K dataset [1]
and from royalty free online sources [38, 39]. Each im-
age has a source prompt, which was obtained from LLaVA-

Competing methods. We compare our method against
several competing text-based real image editing methods
that use flow models. The first is editing by ODE inver-
sion, which we apply with the same hyperparameters as our
method. The second is SDEdit [33], which is easily applied
to flow models by adding noise to the source image up to
a specified nmax step and then performing regular sampling
conditioned on a target prompt to obtain the edit. The pa-
rameter nmax controls the strength of the edit. Additionally,
we compare to iRFDS [54], which is an SDS-based editing
method for flow models. We use their official implementa-
tion and hyperparameters, which are available only for SD3.
Furthermore, we compare to RF-Inversion [44]. As an offi-
cial implementation is not available at the time of writing,
we implement it based on the provided pseudo-code and
the hyperparameters reported in the SM, which are avail-
able only for FLUX. Finally, we compare to RF Edit [51]

Stable Diffusion 3FLUXA large tiger standing in a swamp →A large lionstanding in a swampA tall white lighthouse, illuminated by bright light →The Big Ben, illuminated by bright lightA gas station with a CAFE sign →A gas station with a FREEsignA three layer cake decorated with fruits →A three layer cake decorated with strawberriesfigureReal imageSDEdit0.4ODE Inv.iRFDSFlowEditSDEdit0.75ODE Inv.RF Inv.RF EditFlowEditFigure 7. Quantitative comparisons. FlowEdit achieves a favor-
able balance between text adherence (CLIP) and structure preser-
vation (LPIPS) compared to other methods. Connected markers
represent different hyperparameters (see App. B).

using their official implementation, which is also available
only for FLUX. Whenever possible, we performed a hyper-
parameters search for each method to identify the optimal
settings for editing. The final parameters used to create
the edited images in the paper are detailed in App. B. We
do not compare FlowEdit to text-based image editing tech-
niques for diffusion models [6, 22, 49], as these are not eas-
ily adapted to flow models, and a direct comparison would
not be fair due to model differences.

Qualitative evaluation. Figures 1, 5, S1 show editing re-
sults obtained with FlowEdit across a diverse set of im-
ages and target prompts, including localized edits to text
and objects, modifications of multiple objects at once, pose
changes, etc. Our edits exhibit good structural preservation
of the source image, and simultaneously maintain good ad-
herence to the target text. Figure 6 shows comparisons be-
tween FlowEdit and the competing methods for both SD3
and FLUX. FlowEdit is the only method that consistently
adheres to the text prompt while preserving the structure
of the original image. For example, FlowEdit is the only
method that can both change the large text on the gas station
sign (third row) and preserve the cars and background of the
source image. Some methods, like RF-Inversion, are able to
change the text on the sign but fail to maintain the structure
of the original image, while others, such as iRFDS, some-
what preserve the structure but fail to fully change the sign.
In the last row, while all methods perform the required edit
(changing the decoration to strawberries), only FlowEdit
(for both SD3 and FLUX) preserves the background accu-
rately. Other methods introduce additional, unintended ele-
ments such as furniture and flowers. See App. B for more
qualitative comparisons.

Quantitative evaluation. We numerically evaluate the re-
sults of FlowEdit and the other methods using LPIPS [55]
to measure the semantic structure preservation (lower is bet-
ter) and CLIP [41] to assess text adherence (higher is bet-

Figure 8. Text-based style editing. FlowEdit changes the style of
an image at the cost of slightly deviating from the original image
structure. SD3 was used for the first row and FLUX for the second.
Hyperparameters used for these results are reported in App. D.

ter). Figure 7 displays these results for SD3 (left) and FLUX
(right), with varied hyperparameters. The plots show that
FlowEdit achieves a favorable balance between structure
preservation and text adherence. The other methods either
maintain the structure of original image at the cost of a weak
edit or modify the image with little regard to its original
semantics. Additional quantitative evaluations and details,
including additional similarity metrics beyond LPIPS, are
provided in App. B.

Text-based style editing. The hyperparameters used for
the previous experiments lead to strong structure preserva-
tion and are thus not optimal for style editing. Figure 8
demonstrates the results of FlowEdit for text-based style
editing, where by allowing some deviation from the orig-
inal structure, we gain stylistic flexibility. To achieve these
results, we simply remove the dependence on the source
image in the final generation steps, as discussed in App. D.

7. Conclusion and limitations

We introduced FlowEdit – an inversion-free, optimization-
free and model agnostic method for text-based image edit-
ing using pre-trained flow models. Our approach constructs
a direct ODE between the source and target distributions
(corresponding to source and target text prompts), with-
out passing through the standard Gaussian distribution as in
inversion-based editing. Evaluations on synthetic datasets
show that FlowEdit achieves lower transport costs, and thus
stronger structure preservation. This translates to state-of-
the-art performance across various editing tasks, as we il-
lustrated with FLUX and SD3. While FlowEdit’s strong
structure preservation is beneficial for precise editing tasks,
it can become a limitation when substantial modifications
to large regions of the image are desired. This is illustrated
in Fig. S6 in the context of pose and background editing.

0.330.340.35CLIP→0.150.250.350.45←LPIPSStableDiﬀusion3ODEInv.SDEditiRFDSOurs0.310.320.330.34CLIP→0.150.250.35FLUXODEInv.SDEditRFInv.RFEditOursReal imageEdited imageReal imageEdited image…in minecraftstyle…in watercolor style…in Disney style…inanime styleHouse by a lakeLighthouseDogKid runningReferences

[1] Eirikur Agustsson and Radu Timofte. Ntire 2017 challenge
on single image super-resolution: Dataset and study. In Pro-
ceedings of the IEEE conference on computer vision and pat-
tern recognition workshops, pages 126–135, 2017.

[2] Michael Samuel Albergo and Eric Vanden-Eijnden. Build-
In The
ing normalizing flows with stochastic interpolants.
Eleventh International Conference on Learning Representa-
tions, 2023.

[3] Omri Avrahami, Or Patashnik, Ohad Fried, Egor Nemchi-
nov, Kfir Aberman, Dani Lischinski, and Daniel Cohen-
Or. Stable flow: Vital layers for training-free image editing.
arXiv preprint arXiv:2411.14430, 2024.

[4] Mikołaj Bi´nkowski, Dougal J. Sutherland, Michael Arbel,
and Arthur Gretton. Demystifying MMD GANs. In Interna-
tional Conference on Learning Representations, 2018.
[5] Manuel Brack, Felix Friedrich, Katharia Kornmeier, Linoy
Tsaban, Patrick Schramowski, Kristian Kersting, and
Apolin´ario Passos. Ledits++: Limitless image editing using
text-to-image models. In Proceedings of the IEEE/CVF Con-
ference on Computer Vision and Pattern Recognition, pages
8861–8870, 2024.

[6] Mingdeng Cao, Xintao Wang, Zhongang Qi, Ying Shan, Xi-
aohu Qie, and Yinqiang Zheng. Masactrl: Tuning-free mu-
tual self-attention control for consistent image synthesis and
editing. In Proceedings of the IEEE/CVF International Con-
ference on Computer Vision, pages 22560–22570, 2023.
[7] Mathilde Caron, Hugo Touvron, Ishan Misra, Herv´e J´egou,
Julien Mairal, Piotr Bojanowski, and Armand Joulin. Emerg-
ing properties in self-supervised vision transformers. In Pro-
ceedings of the IEEE/CVF international conference on com-
puter vision, pages 9650–9660, 2021.

[8] Nathaniel Cohen, Vladimir Kulikov, Matan Kleiner, Inbar
Huberman-Spiegelglas, and Tomer Michaeli. Slicedit: Zero-
shot video editing with text-to-image diffusion models using
spatio-temporal slices. In Proceedings of the 41st Interna-
tional Conference on Machine Learning, pages 9109–9137.
PMLR, 2024.

[9] Gilad Deutch, Rinon Gal, Daniel Garibi, Or Patashnik, and
Daniel Cohen-Or. Turboedit: Text-based image editing using
few-step diffusion models. In SIGGRAPH Asia 2024 Con-
ference Papers, pages 1–12, 2024.

[10] Sander Dieleman. Diffusion is spectral autoregression, 2024.
[11] Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Ab-
hishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil
Mathur, Alan Schelten, Amy Yang, Angela Fan, et al. The
llama 3 herd of models. arXiv preprint arXiv:2407.21783,
2024.

[12] Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim
Entezari, Jonas M¨uller, Harry Saini, Yam Levi, Dominik
Lorenz, Axel Sauer, Frederic Boesel, et al. Scaling recti-
fied flow transformers for high-resolution image synthesis.
In Forty-first International Conference on Machine Learn-
ing, 2024.

[13] Stephanie Fu, Netanel Tamir, Shobhita Sundaram, Lucy
Chai, Richard Zhang, Tali Dekel, and Phillip Isola. Dream-
sim: Learning new dimensions of human visual similarity

using synthetic data. Advances in Neural Information Pro-
cessing Systems, 36, 2024.

[14] Daniel Garibi, Or Patashnik, Andrey Voynov, Hadar
Averbuch-Elor, and Daniel Cohen-Or. Renoise: Real im-
age inversion through iterative noising. In Computer Vision
– ECCV 2024, pages 395–413, 2024.

[15] Ren´e Haas, Inbar Huberman-Spiegelglas, Rotem Mulayoff,
Stella Graßhof, Sami S Brandt, and Tomer Michaeli. Dis-
covering interpretable directions in the semantic latent space
of diffusion models. In 2024 IEEE 18th International Con-
ference on Automatic Face and Gesture Recognition (FG),
pages 1–9. IEEE, 2024.

[16] Ligong Han, Song Wen, Qi Chen, Zhixing Zhang, Kunpeng
Song, Mengwei Ren, Ruijiang Gao, Anastasis Stathopou-
los, Xiaoxiao He, Yuxiao Chen, et al. Proxedit: Improving
tuning-free real image editing with proximal guidance.
In
Proceedings of the IEEE/CVF Winter Conference on Appli-
cations of Computer Vision, pages 4291–4301, 2024.
[17] Ayaan Haque, Matthew Tancik, Alexei A Efros, Aleksander
Holynski, and Angjoo Kanazawa. Instruct-nerf2nerf: Edit-
In Proceedings of the
ing 3d scenes with instructions.
IEEE/CVF International Conference on Computer Vision,
pages 19740–19750, 2023.

[18] Amir Hertz, Kfir Aberman, and Daniel Cohen-Or. Delta de-
noising score. In Proceedings of the IEEE/CVF International
Conference on Computer Vision, pages 2328–2337, 2023.

[19] Amir Hertz, Ron Mokady, Jay Tenenbaum, Kfir Aberman,
Yael Pritch, and Daniel Cohen-or. Prompt-to-prompt image
editing with cross-attention control. In The Eleventh Inter-
national Conference on Learning Representations, 2023.
[20] Martin Heusel, Hubert Ramsauer, Thomas Unterthiner,
Bernhard Nessler, and Sepp Hochreiter. Gans trained by a
two time-scale update rule converge to a local nash equilib-
rium. Advances in neural information processing systems,
30, 2017.

[21] Jonathan Ho and Tim Salimans. Classifier-free diffusion
guidance. In NeurIPS 2021 Workshop on Deep Generative
Models and Downstream Applications, 2021.

[22] Inbar Huberman-Spiegelglas, Vladimir Kulikov, and Tomer
Michaeli. An edit friendly ddpm noise space: Inversion and
manipulations. In Proceedings of the IEEE/CVF Conference
on Computer Vision and Pattern Recognition, pages 12469–
12478, 2024.

[23] Bahjat Kawar, Shiran Zada, Oran Lang, Omer Tov, Huiwen
Chang, Tali Dekel, Inbar Mosseri, and Michal Irani. Imagic:
Text-based real image editing with diffusion models. In Pro-
ceedings of the IEEE/CVF Conference on Computer Vision
and Pattern Recognition, pages 6007–6017, 2023.

[24] Jeongsol Kim, Geon Yeong Park, and Jong Chul Ye. Dream-
sampler: Unifying diffusion sampling and score distillation
for image manipulation. In Computer Vision – ECCV 2024,
pages 398–414. Springer Nature Switzerland, 2024.

[25] Juil Koo, Chanho Park, and Minhyuk Sung. Posterior dis-
In Proceedings of the IEEE/CVF Con-
tillation sampling.
ference on Computer Vision and Pattern Recognition, pages
13352–13361, 2024.

[26] Mingi Kwon, Jaeseok Jeong, and Youngjung Uh. Diffu-
In The

sion models already have a semantic latent space.

Eleventh International Conference on Learning Representa-
tions, 2023.

[27] Black Forest Labs. Flux. https://github.com/
black-forest-labs/flux, 2024. Accessed: 2024-
11-14.

[28] Black Forest Labs.

Official weights of FLUX.1 dev.
https : / / huggingface . co / black - forest -
labs/FLUX.1-dev, 2024. Accessed: 2024-11-14.
[29] Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maxim-
ilian Nickel, and Matthew Le. Flow matching for genera-
tive modeling. In The Eleventh International Conference on
Learning Representations, 2023.

[30] Haotian Liu, Chunyuan Li, Yuheng Li, and Yong Jae Lee.
Improved baselines with visual instruction tuning. In Pro-
ceedings of the IEEE/CVF Conference on Computer Vision
and Pattern Recognition, pages 26296–26306, 2024.
[31] Xingchao Liu, Chengyue Gong, and qiang liu. Flow straight
and fast: Learning to generate and transfer data with rectified
flow. In The Eleventh International Conference on Learning
Representations, 2023.

[32] Hila Manor and Tomer Michaeli. Zero-shot unsupervised
and text-based audio editing using DDPM inversion. In Pro-
ceedings of the 41st International Conference on Machine
Learning, pages 34603–34629. PMLR, 2024.

[33] Chenlin Meng, Yutong He, Yang Song, Jiaming Song, Jia-
jun Wu, Jun-Yan Zhu, and Stefano Ermon. SDEdit: Guided
image synthesis and editing with stochastic differential equa-
tions. In International Conference on Learning Representa-
tions, 2022.

[34] Daiki Miyake, Akihiro Iohara, Yu Saito, and Toshiyuki
Tanaka. Negative-prompt inversion: Fast image inversion
for editing with text-guided diffusion models. In Proceed-
ings of the Winter Conference on Applications of Computer
Vision (WACV), pages 2063–2072, 2025.

[35] Ron Mokady, Amir Hertz, Kfir Aberman, Yael Pritch, and
Daniel Cohen-Or. Null-text inversion for editing real im-
In Proceedings of
ages using guided diffusion models.
the IEEE/CVF Conference on Computer Vision and Pattern
Recognition, pages 6038–6047, 2023.

[36] Hyelin Nam, Gihyun Kwon, Geon Yeong Park, and
Jong Chul Ye. Contrastive denoising score for text-guided
the
latent diffusion image editing.
IEEE/CVF Conference on Computer Vision and Pattern
Recognition, pages 9192–9201, 2024.

In Proceedings of

[37] Gaurav Parmar, Krishna Kumar Singh, Richard Zhang, Yijun
Li, Jingwan Lu, and Jun-Yan Zhu. Zero-shot image-to-image
translation. In ACM SIGGRAPH 2023 Conference Proceed-
ings, pages 1–11, 2023.

[38] Pexels. Pexels - free stock photos & videos. https://

www.pexels.com, 2024. Accessed: 2024-11-14.

[39] PxHere. Pxhere - free images & free stock photos. https:

//pxhere.com/, 2024. Accessed: 2024-11-14.

[40] Chenyang Qi, Xiaodong Cun, Yong Zhang, Chenyang Lei,
Xintao Wang, Ying Shan, and Qifeng Chen. Fatezero: Fus-
In
ing attentions for zero-shot text-based video editing.
Proceedings of the IEEE/CVF International Conference on
Computer Vision, pages 15932–15942, 2023.

[41] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya
Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry,
Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning
transferable visual models from natural language supervi-
sion. In International conference on machine learning, pages
8748–8763. PMLR, 2021.

[42] Severi Rissanen, Markus Heinonen, and Arno Solin. Gen-
In The
erative modelling with inverse heat dissipation.
Eleventh International Conference on Learning Representa-
tions, 2023.

[43] Robin Rombach, Andreas Blattmann, Dominik Lorenz,
Patrick Esser, and Bj¨orn Ommer. High-resolution image
In Proceedings of
synthesis with latent diffusion models.
the IEEE/CVF conference on computer vision and pattern
recognition, pages 10684–10695, 2022.

[44] Litu Rout, Yujia Chen, Nataniel Ruiz, Constantine Carama-
nis, Sanjay Shakkottai, and Wen-Sheng Chu. Semantic im-
age inversion and editing using rectified stochastic differen-
In The Thirteenth International Conference
tial equations.
on Learning Representations, 2025.

[45] Dvir Samuel, Barak Meiri, Haggai Maron, Yoad Tewel, Nir
Darshan, Shai Avidan, Gal Chechik, and Rami Ben-Ari.
Lightning-fast image inversion and editing for text-to-image
In The Thirteenth International Confer-
diffusion models.
ence on Learning Representations, 2025.

[46] Jiaming Song, Chenlin Meng, and Stefano Ermon. Denois-
ing diffusion implicit models. In International Conference
on Learning Representations, 2021.

[47] StablityAI.

Official weights of SD3 medium dif-
fusers. https://huggingface.co/stabilityai/
stable-diffusion-3-medium-diffusers, 2024.
Accessed: 2024-11-14.

[48] Linoy Tsaban and Apolin´ario Passos. Ledits: Real image
editing with ddpm inversion and semantic guidance. arXiv
preprint arXiv:2307.00522, 2023.

[49] Narek Tumanyan, Michal Geyer, Shai Bagon, and Tali
Plug-and-play diffusion features for text-driven
Dekel.
image-to-image translation. In Proceedings of the IEEE/CVF
Conference on Computer Vision and Pattern Recognition,
pages 1921–1930, 2023.

[50] Bram Wallace, Akash Gokul, and Nikhil Naik. Edict: Exact
diffusion inversion via coupled transformations. In Proceed-
ings of the IEEE/CVF Conference on Computer Vision and
Pattern Recognition, pages 22532–22541, 2023.

[51] Jiangshan Wang, Junfu Pu, Zhongang Qi, Jiayi Guo, Yue Ma,
Nisha Huang, Yuxin Chen, Xiu Li, and Ying Shan. Tam-
ing rectified flow for inversion and editing. arXiv preprint
arXiv:2411.04746, 2024.

[52] Chen Henry Wu and Fernando De la Torre. A latent space
of stochastic diffusion models for zero-shot image editing
and guidance. In Proceedings of the IEEE/CVF International
Conference on Computer Vision, pages 7378–7387, 2023.

[53] Jay Zhangjie Wu, Yixiao Ge, Xintao Wang, Stan Weixian
Lei, Yuchao Gu, Yufei Shi, Wynne Hsu, Ying Shan, Xiaohu
Qie, and Mike Zheng Shou. Tune-a-video: One-shot tuning
In
of image diffusion models for text-to-video generation.
Proceedings of the IEEE/CVF International Conference on
Computer Vision, pages 7623–7633, 2023.

[54] Xiaofeng Yang, Chen Cheng, Xulei Yang, Fayao Liu, and
Guosheng Lin. Text-to-image rectified flow as plug-and-play
priors. In The Thirteenth International Conference on Learn-
ing Representations, 2025.

[55] Richard Zhang, Phillip Isola, Alexei A Efros, Eli Shecht-
man, and Oliver Wang. The unreasonable effectiveness of
deep features as a perceptual metric. In Proceedings of the
IEEE conference on computer vision and pattern recogni-
tion, pages 586–595, 2018.

A. Additional results

Figure S1 shows additional editing results obtained with FlowEdit.

Figure S1. Additional FlowEdit results. FLUX was used for the first, third, and fifth rows, and SD3 for the second, fourth and sixth rows.

Real imageEdited imageReal imageEdited imageReal imageEdited imageBulldogLionCatFoxBronzeGlass sculptureParrotLOVELegoDogBlack bearSilver statueFOODCAFEGrizzly bearCat and dogCatKidCakeMountainDogsWolvesRobotSTOPMale deerOwlFemale deerTreeCherry blossomLizardFrogGlass sculptureGolden statueManLighthouseRapunzel’s towerB. Comparisons

B.1. Additional qualitative comparisons

Figure S2 shows additional comparisons between FlowEdit and the competing methods with both SD3 (left) and FLUX
(right). The value next to SDEdit indicates the editing strength (see App. B.2).

Figure S2. Additional qualitative comparisons.

Stable Diffusion 3FLUXA German shepherd dog standing in a snowy field →A huskydog standing in a snowy fieldA colorful parrot perching on a tree branch →A gray pigeonperching on a tree branchA board display the words “FREE WIFI” →A board display the words “FREE HUGS”A slice of red cake with white frosting →A slice of chocolatecake with white frostingA neon sign of a restaurant called Luna →A neon sign of a restaurant called SolA dalmatian dog looking up →A Cheetahlooking to the cameraReal imageSDEdit0.4ODE Inv.iRFDSFlowEditSDEdit0.75ODE Inv.RF Inv.RF EditFlowEditB.2. Additional details on the experiment settings

We compare FlowEdit against the baseline methods of ODE inversion (Sec. 3.2) and SDEdit using both FLUX and SD3, as
well as against RF-Inversion, RF Edit (FLUX) and iRFDS (SD3). We were not able to compare to Stable Flow [3], as their
method is not compatible with Nvidia RTX A6000 (which we used for running FlowEdit, as well as all the other methods)
even with cpu offloading and when changing the image size from 1024

1024 to 512

512.

Figure 7 in the main text presents the CLIP vs. LPIPS results for FlowEdit and the competing methods with both SD3 and
FLUX. Below, we detail the hyperparameters used for SD3 (Tab. S1) followed by those for FLUX (Tabs. S2, S3, S4). The
results shown in Figs. 6, S2 and Tabs. S5 and S6 were obtained using the parameters listed in Tabs. S1, S2 and S3. The bold
entries indicate the specific settings used when multiple hyperparameter options were tested.

×

×

B.2.1. Stable Diffusion 3 hyperparameters

In Fig. 7 in the main text both FlowEdit and ODE Inversion are shown with three options for the CFG target scale, as detailed
in Tab. S1, from left to right. For SDEdit the different values of nmax represents different strength settings ranging from 0.2
to 0.8 in intervals of 0.1. The markers in the figure indicate results with these strength values from left to right.

Table S1. SD3 hyperparameters.

T steps

nmax

CFG @ source

CFG @ target

SDEdit
ODE Inv.
iRFDS

FlowEdit

50
50

50

10, 15, 20, 25, 30, 35, 40
33

-
3.5

13.5
13.5, 16.5, , 19.5

official implementation and hyperparameters

33

3.5

13.5, 16.5, , 19.5

B.2.2. FLUX hyperparameters

In Fig. 7 in the main text both FlowEdit and ODE Inversion are shown with three options for the CFG target scale, as detailed
in Tab. S2, from left to right.

For SDEdit the different values of nmax represent different strength values, corresponding to 0.25, 0.5, 0.75. The markers

in the figure indicate results with these strength values from left to right.

Table S2. FLUX hyperparameters.

T steps

nmax

CFG @ source CFG @ target

SDEdit
ODE Inv.
FlowEdit

28
28
28

7, 14, 21
20, 24
24

-
1.5
1.5

5.5
3.5, 4.5, 5.5
3.5, 4.5, 5.5

For RF-Inversion, we explore multiple sets of hyperparmeters, as the paper does not report specific ones for general editing.

Following the SM of their work, we experimented with several combinations, detailed in Tab. S3 using their notations.

Table S3. RF-Inv. hyperparameters.

T steps

s starting time

τ stopping time

η strength

28

0

8, 7, 6

0.9, 1.0

For RF Edit, we explore multiple injection scales as the paper does not report the injection scale used for image editing.

All hyperparameters used for RF Edit are listed in Tab. S4 using their notations.

Lastly, as can be seen in Fig. 7, ODE Inversion on FLUX with these hyperparameters achieves a high CLIP score at the
cost of a high LPIPS score, indicating it does not balance these metrics effectively. By varying nmax, ODE Inversion could
achieve lower (better) LPIPS scores at the cost of lower (worse) CLIP scores. Figure S3 illustrates the CLIP and LPIPS scores
for the different methods using FLUX. Specifically, ODE Inversion is also shown with nmax = 20 in addition to nmax = 24 as

Table S4. RF Edit. hyperparameters.

Steps Guidance

Injection

30

2

2, 3, 4, 5

shown in the main text. However, with these adjusted hyperparameters, ODE Inversion struggles to adhere to text prompts.
RF-Inversion results with η = 1.0 are also illustrated in Fig. S3 and Tab. S6. Again, with this hyperparameter this method
struggles to adhere to text prompts.

Figure S3. Additional quantitative comparisons. In addition to the results shown in Fig. 7 for FLUX, we include additional hyperpa-
rameters: ODE Inversion with nmax = 20 and RF-Inversion with η = 1.0. These configurations also struggle to achieve a good balance
between the CLIP and LPIPS metrics. In contrast, FlowEdit demonstrates the best balance.

0.310.320.330.34CLIP→0.100.150.200.250.300.35←LPIPSODEInv.nmax=24ODEInv.nmax=20SDEditRFInv.η=0.9RFInv.η=1.0RFEditOursB.3. Metrics comparisons

In addition to quantifying the structure preservation using LPIPS, as described in the main text, we now report alternative
metrics. Specifically, we use DreamSim [13] as well as cosine similarity in the CLIP [41] and DINO [7] embedding spaces,
between the source and target images’ embeddings. For DreamSim, a lower score indicates better structure preservation. For
CLIP images and DINO, a higher score (bounded by 1) means higher structure preservation.

Tables S5, S6 illustrate the results of these metrics, alongside LPIPS and CLIP for the hyperparameters described above.
As can be seen, FlowEdit is the only method that is able to both adhere to the text prompt and preserve the structure of the
source image.

Table S5. SD3 metrics. The first , second and third best scores are highlighted for each metric. CLIP-T measures adherence to text,
while the other four scores measure structure preservation.

CLIP-T

CLIP-I

LPIPS

↓

↑

↑

SDEdit 0.2
SDEdit 0.4
ODE Inv.
iRFDS

FlowEdit

0.33
0.34
0.337
0.335

0.344

0.885
0.854
0.813
0.822

0.872

0.251
0.316
0.318
0.376

0.181

DINO

↑
0.634
0.564
0.549
0.534

0.719

DreamSim

↓

0.213
0.273
0.326
0.327

0.253

Table S6. FLUX metrics. The first , second and third best scores are highlighted for each metric. CLIP-T measures adherence to text,
while the other four scores measure structure preservation.

CLIP-T

CLIP-I

LPIPS

↓

↑

↑

SDEdit 0.5
SDEdit 0.75
ODE Inv.
RF Inv.
RF Edit 2
RF Edit 5

FlowEdit

0.316
0.331
0.341
0.334
0.344
0.332

0.337

0.902
0.862
0.822
0.856
0.833
0.876

0.875

0.264
0.348
0.374
0.34
0.335
0.22

0.223

DINO

↑
0.637
0.557
0.505
0.558
0.53
0.65

0.682

DreamSim

↓

0.18
0.26
0.328
0.266
0.32
0.22

0.252

C. Effect of nmax

T .
As described in the main text, we define an integer to determine the starting timestep of the process, where 0
= X src. When nmax = T , the full edit path is traversed and the strongest edit is obtained.
The process is initialized with Z FE
For nmax < T , the first (T
nmax) timesteps are skipped, effectively shortening the edit path. This is equivalent to inversion,
where weaker edits are obtained by inverting up to timestep nmax, and sampling from there. Figure S4 illustrates the effect of
nmax on the results. The CFG and T used for these editing results are the same as mentioned in the main text, except for nmax
whose value is specified in the figure.

nmax

tnmax

≤

≤

−

Figure S4. Effect of nmax.

Clownfish swimming in a coral reef → Sea turtle swimming in a coral reef𝒏𝐦𝐚𝐱=𝟑𝟑Ours𝑛max=30𝑛max=20𝑛max=10Real imageA steak accompanied by leaf salad → A schnitzel accompanied by leaf salad𝑛max=26𝒏𝐦𝐚𝐱=𝟐𝟒Ours𝑛max=19𝑛max=18A glass of milk with a straw → A glass of milkshake with cherry and a strawA coconut shell filled with splashing water → A human head shell filled with splashing water Stable Diffusion 3FLUX𝑛max=40𝑛max=27𝑛max=50𝑛max=28D. Text-based style editing

FlowEdit excels in structure preserving edits. This trait is usually desired in text-based image editing, yet in some cases it
could be too limiting. One such scenario is text-based style editing, where we would like to slightly deviate from the original
structure in order to achieve a stronger stylistic effect. While nmax allows some control over the structure, it might not be
enough by itself to control the finer details required for style changes, i.e. higher frequency textures.

To achieve better control over the finer details, we define a new hyperparameter, nmin, that controls the structure deviation
at lower noise levels, and effectively allows stronger modifications to the higher frequencies. Specifically, when i < nmin
we apply regular sampling with the target text, rather than following FlowEdit as described in the main text. These steps are
further detailed in our full algorithm, Alg. S1.

Figure S5 illustrates the effect of nmin for text-based style editing. For small nmin the edited image preserves the structure
of the original image (especially in the higher frequencies), while for higher nmin values it slightly deviates from it, achieving
a stronger edit. These results were obtained using FLUX with T = 28 steps, nmax = 21 and CFG scales of 2.5 and 6.5 for
the source and target conditionings, respectively. The nmin values are mentioned in the figure.

Figure S5. Effect of nmin. When nmin is small, the edited image remains close to the original image and struggles to align with the text. In
contrast, larger values of nmin result in better adherence to the text but at the cost of greater deviation from the original image.

The table below includes the hyperparameters used for the text-based style editing results in Fig. 8.

Table S7. Hyperparameters used for the results displayed in Fig. 8.

Model nmin

nmax CFG @ source CFG @ target

House by a lake in minecraft style
Lighthouse in watercolor painting style
Kid running in anime style
Dog in Disney style

SD3
SD3
FLUX
FLUX

15
15
14
14

31
31
21
24

3.5
3.5
2.5
1.5

13.5
13.5
6.5
4.5

A bear walking in a river inPixar style𝑛min=0𝑛min=6𝑛min=12𝑛min=18Real imageE. Hyperparmeters used for Fig. 1

The results in Fig. 1 were achieved using the hyperparmeters described in Tab. S8 below.

Table S8. Hyperparameters used for the results displayed in Fig. 1.

this

→

home
Raccoon
FLOW
Bacon
Volcano

→
→
→

Dragon

Cat
→
LOVE
Bread
Mountain
Lizard

→
Man jumping in Pixar style

Bread
White dog w/ cat

Steak
Dalmatian w/o cat

→
→

Model nmin

nmax CFG @ source CFG @ target

FLUX
FLUX
FLUX
FLUX
FLUX
SD3
SD3
SD3
SD3

0
0
0
0
0
0
15
0
0

24
24
24
24
24
33
21
33
33

1.5
1.5
1.5
1.5
1.5
3.5
3.5
3.5
3.5

3.5
4.5
4.5
3.5
5.5
13.5
13.5
13.5
13.5

F. Full Algorithm

Algorithm S1 Full FlowEdit algorithm

Input: real image X src, (cid:8)ti
Output: edited image X tar
Init: Z FE
= X src
tmax
0
for i = nmax to nmin+1 do

(cid:9)T
i=0, nmax, nmin, navg

Optionally
average navg
samples

, ti)

ti)X src + tiNti
+ Z src

X src

(0, 1)

Nti ∼ N
Z src
(1
ti ←
−
Z tar
Z FE
ti −
ti ←
ti
V ∆
V tar(Z tar
, ti)
ti
ti ←
−
Z FE
Z FE
+ (ti−1
ti
ti−1 ←
end for
if nmin = 0 then
Return: Z FE

0 = X tar
0

V src(Z src
ti
ti)V ∆
ti

−

else

(0, 1)

Nnmin ∼ N
Z src
(1
tnmin ←
−
Z FE
Z tar
tnmin
tnmin ←
for i = nmin to 1 do
Z tar
ti−1 ←
end for
Return: Z tar

0 = X tar
0

Z tar
ti

tnmin )X src + tnminNnmin
+ Z src

X src

tnmin −

+ (ti−1

ti)V tar(Z tar
ti

, ti)

−

end if

G. Limitations

FlowEdit excels in structure preserving edits, and is therefore often limited in its ability to make substantial modifications
to large regions of the image. This is illustrated in Fig. S6 for pose and background editing, respectively. In these cases,
FlowEdit does not fully modify the image according to the target prompt and it fails at preserving the source identity. To
obtain a greater deviation from the source image, it is possible to increase nmin, as we illustrate in App. D. This is helpful for
style editing, but is often still not enough for background and pose edits.

Figure S6. Limitations. FlowEdit is often fails at making substantial modifications to large region of the image, as in pose (left) and
background (right) editing.

Real imageEdited imageReal imageEdited imageJumpingSnowStandingSittingGrassSnowGrassSittingH. Effect of random noise on the results

FlowEdit adds random noise to the source image. If the number of samples over which we average is small, then the algorithm
is effectively stochastic. Namely, it produces different editing results with different random seeds. These variations can lead
to diverse edits for the same text-image pair. As shown in Fig. S7, the rocks are transformed into different bonsai trees, and
the tent appears in various locations within the image.

However, these changes can also result in failure cases, as illustrated in Fig. S8. For example, when editing a white horse

into a brown one, the edited results sometimes show the horse with more than four legs or suffer from other artifacts.
The editing results in both figures were obtained using SD3 and the hyperparameter mentioned in the main text.

Figure S7. FlowEdit diverse results due to different added noise.

Figure S8. Failure cases due to different added noise.

Real imageEdited imageRocksBonsai treeTreewith tentReal imageEdited imageBrown bearPolar bearWhite horseBrown horseI. Effect of source prompt on the results

In the experiments detailed in the main text we paired each image with a source prompt, generated by LLaVA-1.5 and
manually refined. However, a source prompt is not required for FlowEdit and in fact has little effect on FlowEdit results,
as detailed in Tab. S9. We first tested FlowEdit’s sensitivity to the source prompt by generating variations on all the source
prompts in the dataset using ChatGPT. We then completely omitted the source prompt and used an empty prompt. Both
changes have little effect on the results. These results were obtained using SD3.

Table S9. Effect of source prompt on the results. CLIP-T measures adherence to text, while the other four scores measure structure
preservation.

original source prompt

different source prompt
w/o source prompt

↑

CLIP-T

0.344

0.343
0.343

↑

CLIP-I

0.872

0.872
0.872

LPIPS

0.181

0.181
0.192

↓

DINO

↑
0.719

0.713
0.709

↓

DreamSim

0.253

0.254
0.254

J. Illustration of the noise-free path between the source and target distributions

As explained in Sec. 4 in the main text, the path defined by (7) is noise-free, and it constitutes an autoregressive coarse-to-fine
evolution from Z src
0 . Figure S9 illustrates this evolution for both synthetic and real images using editing by inversion
0
t (Z src
, Z tar
(top). This path starts from the source image, Z inv
t )
t
to Z inv
t ) image is
the result of the difference between the two images above it.

0 . Moving along this path requires adding the vector V ∆
, Z tar

1 . Illustrations of these vectors along the path are shown beneath the images in Fig. S9. Each V ∆

1 = Z src

t (Z src
t

to Z tar

t (Z src
t

It can be seen that for large t values, V ∆

t ) contains mainly low frequency components. As t decreases, higher-
frequency components become increasingly visible. This stems from the fact that V ∆
t (Z src
t ) corresponds to the difference
t
between V tar(Z tar
, t). At large t, the noise level is substantial and therefore this vector captures mainly low-
frequency components. As t decreases, the vector begins to capture higher-frequency details. This process constitutes an
autoregressive coarse-to-fine evolution that starts from Z src
0 , similarly to the evolution of the diffusion/flow
process itself [10, 42].

0 and ends at Z tar

t , t) and V src(Z src
t

, Z tar

, Z tar

Figure S9 also illustrates the evolution along the FlowEdit path and the V ∆

t (Z src
t

vectors have the same characteristics as in the case of editing by inversion.

, Z tar

t ) along it. These V ∆

t (Z src
t

, Z tar
t )

The autoregressive coarse-to-fine evolution from source to target is also schematically illustrated in Fig. S10 and em-
pirically shown in Fig. S11. This evolution is illustrated in the frequency domain, using the power spectral density (PSD)
transformation, following Rissanen et al. [42].

t

By arranging the images Z inv/FE

along this path in a video, we can animate the interpolation between the source and target
images. Additionally, by using the resulting target image as the input for subsequent editing steps, we can create a smooth
animation that transitions from a source image to multiple edits. This interpolation between the source and target image can
be seen in Fig. S12 for editing by inversion and in Fig. S13 for FlowEdit. This noise-free path reveals, for example, how
gradually a tiger becomes a bear. Furthermore, the interpolation between a cat image and a fox image, going through lion,
tiger and a bear can also be seen at the end of the supplementary video.

Figure S9. Illustration of the noise free path and V ∆.

Tiger →Cat…𝑍1inv𝑍0inv𝑍𝑡inv𝑉𝑡Δ………𝑍1FE𝑍0FE𝑍𝑡FE𝑉𝑡ΔTiger →CatCat →LionEditing by Inversion𝑉𝑡ΔFlowEdit𝑉𝑡ΔCat →Lion……………………………………………………Figure S10. Schematic illustration of the spectral behavior of FlowEdit’s marginals. Green and red markings on the graph depict
the source and target image’s spectral constituents, respectively. The gray markings depict the added white Gaussian noise. The top row
illustrates our direct ODE path (9). The second row illustrates our noisy marginals (Sec. 5). The third row illustrates the result of a flow
step with step-size dt towards the clean distributions. The fourth row illustrates dtV ∆
t captures the differences between
the new source and target frequencies that were “revealed” during the denoising step. This dtV ∆
is used to drive our ODE process to
t
the next timestep. This is in line with the noise-free, coarse-to-fine behavior we observed in our experiments, and as seen with the image
examples in Fig. S9. We also provide an empirical evaluation for the illustration in S11.

t . The vector dtV ∆

𝑍𝑡tar+𝑑𝑡𝑉𝑡tarPSDPSD𝑍𝑡src𝑍𝑡tar𝑍𝑡src+𝑑𝑡𝑉𝑡srcPSDFreq.𝑍𝑡FE𝑑𝑡𝑉𝑡ΔFreq.Freq.Freq.Freq.PSDPSDPSDFreq.𝑍𝑡FE𝑍𝑡src𝑍𝑡tar𝑑𝑡𝑉𝑡Δ𝑍𝑡tarPSDFreq.Freq.Freq.Freq.Freq.PSDPSDPSDPSDPSDFreq.𝑍𝑡src+𝑑𝑡𝑉𝑡src𝑍𝑡tar+𝑑𝑡𝑉𝑡tar𝑍1FE=𝑋src𝑍𝑡src𝑍𝑡tar𝑍𝑡tar𝑑𝑡𝑉𝑡ΔPSDFreq.Freq.Freq.Freq.Freq.PSDPSDPSDPSDPSDFreq.𝑍𝑡src+𝑑𝑡𝑉𝑡src𝑍𝑡tar+𝑑𝑡𝑉𝑡tar𝑍0FE=𝑍0tar…Freq.PSD𝑋srcConstituent𝑋tarConstituentNoise ConstituentFigure S11. Empirical evaluation of the spectral behavior of FlowEdit’s marginals. The PSD transform [42] is shown for example
images along the FlowEdit path (left), the corresponding noisy versions of the source and target images (middle), and the associated velocity
fields (right). The PSDs were averaged over four different edits. The example images are the results of one of these edits, corresponding to
penguins → origami penguins. The first column pair shows the PSD and images of our ODE path Z FE
(9), progressing from top to bottom.
t
It can be seen that the spectra of these clean images is nearly the same across all timesteps. The second and third column pairs show the
noisy marginals, and as can be seen both ˆZ src
t and ˆZ tar
t are masked with the same amount of noise, and are valid inputs to the trained flow
models. Finally, the last column pair represents V ∆
t , which is noise free, and holds more low-frequency edit information in the starting
timesteps, and higher frequencies at the later ones. Importantly, these statistics hold for both (reinterpreted) editing-by-inversion and our
method.

𝑍𝑡FE𝑍𝑡src𝑍𝑡tar𝑉𝑡ΔFigure S12. Results of editing by inversion along the noise-free path. The cat image on the top left is used as the input to editing by
inversion, where the target prompt is a lion. Then, the lion image is used as input and so forth. It can be seen that the edited images do not
fully preserve the structure and fine details of the original image, e.g the grass around the cat.

Cat →LionLion →TigerTiger →BearBear →FoxFigure S13. Editing results of FlowEdit along the noise free path. The cat image on the top left is used as the input to FlowEdit, where
the target prompt is a lion. Then, the lion image is used as input and so forth. It can be seen that the edited images preserve the structure
and the fine details of the original image, e.g the grass around the cat, even after multiple edits.

Cat →LionLion →TigerTiger →BearBear →FoxK. Effect of navg

FlowEdit operates by evaluating V ∆
) is used to drive
t (
·
·
our ODE (9). This becomes impractical in cases where model evaluations are expensive (SD3/FLUX). Fortunately, averaging
also occurs across timesteps when the noises
are chosen to be independent across timesteps. This means that with large
enough T , we can use a smaller navg, reducing expensive model evaluations. Specifically, the default values of T for SD3
and FLUX are high enough for our method to perform well with navg = 1, relying purely on averaging across t.

t at each t. Then, this V ∆
t (

) on multiple realizations of ˆZ src
t

and ˆZ tar

Nt
{

}

Figure S14 illustrates this effect. As the value of navg increases, the LPIPS distance decreases. We used SD3 and navg
values of 1, 3, 5, 10. For a large number of discretization and editing steps, i.e. T = 50, nmax = 33 (orange curve), the
number of averaging steps has little effect on the results, as averaging already occurs between timesteps. Hence, increasing
navg only slightly improves the LPIPS score and has a negligible effect on the CLIP score (note that the horizontal axis ticks
spacing is 0.001). These hyperparameters, T = 50, nmax = 33, with navg = 1, are the hyperparameters used in our method.
However, for a small number of discretization and editing steps, i.e. T = 10, nmax = 7 (purple curve), increasing navg has a
0.3 and increases the CLIP score by 0.035. In both experiments, the
substantial effect. It reduces the LPIPS distance by
CFG scales are the same as those described in the main text.

∼

Figure S14. CLIP vs. LPIPS for different values of navg. From top to bottom, the markers correspond to navg of 1, 3, 5, 10.

0.3390.3400.3410.3420.3430.3440.345CLIP→0.170.180.190.20←LPIPST=50,nmax=33T=10,nmax=7L. Further discussion on the relation to optimization based methods

As detailed in the main text, it is unnatural to view FlowEdit as an optimization based method, like DDS or PDS, because
nmax
(i) it does not choose timesteps t at random but rather following a monotonically decreasing schedule
i=0 , and (ii) it
}
must use a learning rate of exactly dt = ti−1
ti at iteration i. In Sec. L.3 below, we show that even a slight change of the
step size in FlowEdit leads to rapid deterioration of output quality. This suggests that it is more natural to view FlowEdit as
solving an ODE rather than an optimization problem.

−

ti

{

Point (i) above is a major distinction between FlowEdit and DDS/DPS, as it guarantees that the model is always fed with
inputs from the distribution on which it has been trained. When sampling timesteps at random, as in DDS and DPS, there is
a possibility of drawing a small timestep t at the beginning of the process, when the image has not yet been modified. This
lion edit of Fig. S13, if DDS draws a small t at the
leads to out-of-distribution inputs to the model. For example, in the cat
beginning of the process, then the model is fed with a cat image that is only slightly noisy (where the cat is clearly visible),
and is tasked with denoising it conditioned on the text “lion”. Clearly, a slightly noisy cat image is out-of-distribution under
the condition “lion”.

→

However, it turns out that there is an even more fundamental issue with the optimization viewpoint. Specifically, we claim
that the optimization viewpoint is not fully justified even for DDS, as the loss that it attempts to minimize does not actually
decrease throughout the DDS iterations. We thoroughly evaluate this in the next subsection.

L.1. Delta denoising loss

The DDS method was presented as an iterative approach for minimizing the delta denoising (DD) loss. The DD loss for
matched and unmatched image-text embedding pairs z, y, ˆz, ˆy respectively, is defined as

DD(ϕ, z, y, ˆz, ˆy, ϵ) =

L

(cid:90) 1

0 ∥

ϵω(zt, y, t)

ϵω(ˆzt, ˆy, t)

2dt,
∥

−

(S1)

where t is the diffusion timestep and ϵω(
) is the trained (noise-predicting) model with guidance scale ω [18]. The DDS
·
iterations constitute an approximation for a stochastic gradient descent process. However, as we illustrate in Fig. S15, this
approximation is quite poor. Specifically, as can be seen for two editing examples, the DDS iterations do not decrease the
DD loss. They rather tend to increase it. Furthermore, as illustrated in Fig. S15, if the optimization is allowed to continue,
the editing results deteriorate.

Figure S15. DDS optimization process.

Tiger →Lionwhen DDS stopswhen continuing the optimizationMountain →Volcanowhen DDS stopswhen continuing the optimizationThese experiments were carried out using the official DDS implementation1, with SD 1.5 [43]. We allowed the DDS
optimization process to continue beyond the default 200 iterations used in the official implementation by running the opti-
mization process an additional 1800 iteration, to a total of 2000 iterations. Every 100 iterations we calculated the DD loss
((S1)) for 19 timesteps between 50 and 950 with spacing of 50. We then summed the loss for all these timesteps to obtain the
loss vs. iteration graphs in Fig. S15.

We do not compare FlowEdit with DDS results directly, as the comparison will not be fair due to the different backbone

models, but we rather shed light on this strange behavior of the DDS optimization process.

L.2. FlowEdit with different step sizes

When using FlowEdit with a step size that is either smaller or larger than dt = ti−1
ti, the results deteriorate, as illustrated
in Fig. S16, qualitatively and quantitatively. We evaluate FlowEdit using SD3 with step-size, dt, scaled by a factor of c. Only
for c = 1 we get a favorable balance between the CLIP and LPIPS metrics, i.e. a high CLIP score and a low LPIPS score.
Furthermore, we see that even slight deviations from c = 1 lead to a significant drop in performance. This can also be clearly
seen in the qualitative example, where the edited result adheres to the text prompt and is free of artifacts only for c = 1.

−

This behavior indicates that FlowEdit cannot be considered as a gradient descent (GD) optimization over a loss function.
In GD, step sizes with similar values yield similar results, and the optimization dynamics are generally smooth, without
abrupt changes. This is different from FlowEdit results illustrated in Fig. S16, where a big difference in the results occurs
with c values around 1. In fact, as FlowEdit solves an ODE that traverses a path between the source distribution and the target
distribution, the step sizes along this path need to sum to 1. Arbitrarily scaling the step-size by some constant violates this
requirement and therefore leads to deteriorated results.

Figure S16. FlowEdit results with a scaled step size. The scale parameter c that multiplies the step-size is indicated next to each point.

1https://github.com/google/prompt-to-prompt/blob/main/DDS_zeroshot.ipynb

𝑐=1𝑐=1.25𝑐=1.5𝑐=0.75𝑐=0.5Cat↓LionL.3. Mathematical discrepancies between the FlowEdit, DDS, PDS update steps

Regardless of the key differences in the ODE vs. optimization viewpoints, here we focus on the difference between the update
steps themselves, translated to a common diffusion denoising formulation. To do so, we rewrite our ODE step V ∆
in terms
of differences in noise predictions. Specifically, assuming Xt = (1
t)X0 + tϵt, we will express the velocity field, which is
given by V (xt, t) = E[ϵt

Xt = xt] (see [31]) in terms of the noise prediction ˆϵ(xt, t) ≜ E[ϵ

X0

−

t

xt = xt]. We have
|

−

|

V (xt, t) = E[ϵ
1

−

X0

Xt = xt]
|
E[(1

t)ϵ

=

=

=

=

1

1

1

1

t

t

t

t

−
1

−
1

−
1

−

−

(1

t)X0

|

−

Xt = xt]

−

E[ϵ

((1

Xt = xt]
t)X0 + tϵ)
|

−

−

(E[ϵ

Xt = xt]
|

−

xt)

(ˆϵ(xt, t)

xt).

−

Therefore,

t ( ˆZ src
V ∆

t

, ˆZ tar

t ) = V tar( ˆZ tar
t , t)
(cid:16)
1

−
ˆϵ( ˆZ tar
t , t)

V src( ˆZ src
, t)
t
(cid:17)

ˆZ tar
t

−

1

(cid:16)

−
ˆϵ( ˆZ src
t

1

−
(cid:17)

, t)

ˆϵ( ˆZ src
t

ˆϵ( ˆZ src
t

(cid:17)

, t)

(cid:17)

, t)

ˆϵ( ˆZ src
t
(cid:16) ˆZ tar

t −

(cid:0)Z FE

t −

(cid:0)Z FE

t −

t

−

−

−

(cid:16)(cid:16)

(cid:16)(cid:16)

(cid:16)(cid:16)

ˆϵ( ˆZ tar

t , t)

ˆϵ( ˆZ tar

t , t)

ˆϵ( ˆZ tar

t , t)

−

−

−

=

=

=

=

1

1

1

1

t

t

t

t

−
1

−
1

−
1

−

(cid:17)

ˆZ src
t

, t)

−
ˆZ src
t

(cid:17)(cid:17)

(1

t)X src

0 −

−

−

(cid:1)(cid:17)

tϵt

tX src

0 + tϵt
(cid:1)(cid:17)

,

X src
0

(S2)

(S3)

Z src

0 which we

where the fourth transition comes from our construction of ˆZ src
discussed in the main text.

t = (1

−

t)Z src

0 + tϵt and ˆZ tar

t = Z FE

t + ˆZ src

t −

As we discussed earlier, the update step in DDS is η(t)(ˆϵ(Z tar

t , t)

it only relies on the differences between the noise predictions.

ˆϵ(Z src
t

−

, t), and is different from our update step, since

Regarding PDS[25], the proposed update step in Eq. (14) in their paper is of the form

PDS = ψ(t)(Z PDS

t −

X src

0 ) + χ(t)(ˆϵ(Z tar

t , t)

ˆϵ(Z src
t

, t),

−

(S4)

∇L

t

where Z PDS
is the variable that is being optimized, and ψ(t), χ(t) are diffusion-dependent coefficients. Note that their
χ(t), which is not the case in their
update step can only coincide with ours (up to a scalar multiplier) if
paper. Moreover, the authors of PDS state that their optimization scheme works when t is selected at random, and if chosen
sequentially (mimicking FlowEdit) the gradients zero out (see the paragraph after Eq. (29) in PSD supplementary material).
This further exacerbates the difference between the methods.

t : ψ(t) =

−

∀

We conclude that even though DDS and PDS appear similar, when reformulating our update step in diffusion terms, the
mathematical differences become clearer. This is added to the fact that both DDS and PDS attempt to solve an optimization
problem (minimize differences between two vectors), which as we showed earlier is not fully justified.

M. Additional details about the Cats-Dogs experiment

In Sec. 5.3 we described experiments evaluating the reduced transport cost of FlowEdit compared to editing by inversion
starting with generating a synthetic dataset of cat images. To generate the 1000 cat images we used variations of the prompt
“a photo of cat” generated by Llama3 [11] 8B instruction model. Specifically, we requested 1000 source prompts describing
cat images by providing the instruction: “Output 1000 possible prompts to a text-to-image model. These prompts should be
a variation of ‘a photo of a cat.’, by adding descriptions and adjectives.” We used these 1000 prompts as input to SD3 and
generated with them 1000 cats images. Examples of these generations can be seen in the upper part of Fig. S17, covering the
blue shape.

To create corresponding edited dog images, we applied both editing by inversion and FlowEdit using target prompts
identical to the source prompt, except for replacing the word “cat” with “dog”. Examples of these editing results can be
seen in the middle of Fig. S17, covering the orange shape for FlowEdit results and covering the yellow shape for editing
by inversion. Specifically, the four dog images in the middle of each shape are the results of editing the four cat images in
the middle of the blue shape. It can be seen that FlowEdit editing are better when compare to editing by inversion results.
We also calculate the transport cost between the cats distribution and both dogs distributions. We did it by calculating the
average squared distance between SD3 latent representation of the cat images and their paired dog images, for both edits. We
also calculated LPIPS between the original cat images and their paired dog images. As presented in Sec 5.3, in both metrics,
FlowEdit achieved lower transport cost, compared to editing by inversion.

In addition, we generated 1000 dog images using SD3 and the same text prompts used to generate the cat images, but
with “cat” replaced by “dogs”. Examples of these generations can be seen in the bottom part of Fig. S17, covering the green
shape. To asses the alignment between the edited dogs distribution and the generated dogs distributions we used FID and
KID scores. As shown in Sec 5.3, FlowEdit achieved lower FID and lower KID scores, indicating our ability to produce
images from the target distribution.

Figure S17. Illustration of the Cats-Dogs experiment.

FlowEditdogs distributionEditing by inversiondogs distributionGenerated dogs distributionGenerated cats distributionPerceptual similarity