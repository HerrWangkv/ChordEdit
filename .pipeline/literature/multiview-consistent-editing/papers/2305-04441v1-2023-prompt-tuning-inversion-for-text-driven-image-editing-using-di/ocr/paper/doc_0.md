Prompt Tuning Inversion for Text-Driven Image Editing Using Diffusion Models

Wenkai Dong1 Song Xue1 Xiaoyue Duan1, 2

Shumin Han1

1Baidu VIS
2Beihang University
{dongwenkai, xuesong06, duanxiaoyue, hanshumin}@baidu.com

3
2
0
2

y
a
M
8

]

V
C
.
s
c
[

1
v
1
4
4
4
0
.
5
0
3
2
:
v
i
X
r
a

Abstract

Recently large-scale language-image models (e.g., text-
guided diffusion models) have considerably improved the
image generation capabilities to generate photorealistic im-
ages in various domains. Based on this success, current
image editing methods use texts to achieve intuitive and
versatile modiﬁcation of images. To edit a real image us-
ing diffusion models, one must ﬁrst invert the image to a
noisy latent from which an edited image is sampled with
a target text prompt. However, most methods lack one of
the following: user-friendliness (e.g., additional masks or
precise descriptions of the input image are required), gen-
eralization to larger domains, or high ﬁdelity to the input
image. In this paper, we design an accurate and quick in-
version technique, Prompt Tuning Inversion, for text-driven
image editing. Speciﬁcally, our proposed editing method
consists of a reconstruction stage and an editing stage. In
the ﬁrst stage, we encode the information of the input image
into a learnable conditional embedding via Prompt Tun-
ing Inversion. In the second stage, we apply classiﬁer-free
guidance to sample the edited image, where the conditional
embedding is calculated by linearly interpolating between
the target embedding and the optimized one obtained in the
ﬁrst stage. This technique ensures a superior trade-off be-
tween editability and high ﬁdelity to the input image of our
method. For example, we can change the color of a speciﬁc
object while preserving its original shape and background
under the guidance of only a target text prompt. Extensive
experiments on ImageNet demonstrate the superior editing
performance of our method compared to the state-of-the-art
baselines.

1. Introduction

Text-based image editing, a long-standing problem in
image processing, aims to modify an input image to align
It has
its visual content with the target text prompts.
drawn increasing attention in recent years and many meth-
ods built upon text-to-image generation have been devel-

Figure 1.
Illustration of different methods in editing the color
of the car. Methods based on the original DDIM inversion (i.e.,
DDIM-Edit, DiffEdit and DiffEdit w/o src) cannot preserve the
shape of the car. In contrast, our method successfully changes the
color while preserving the structural information. The target text
is “a yellow car”. The source text is “a red car” for DiffEdit.

In past years, GAN-based image editing meth-
oped.
ods [30, 31, 52, 53] achieve impressive results due to the
powerful generation abilities of GANs [37, 23, 33, 60].
However, these methods only work well in domains where
the models are trained. More recently, diffusion models
such as DDPM [18] and score-based generative models [48]
have demonstrated competitive or even better capability of
generating images compared to VAE-, GAN-, ﬂow- and
autoregressive-based models [36, 14, 38, 12]. Especially,
large-scale language-image models (LLIMs), such as Im-
agen [43], DALL-E2 [35] and Stable Diffusion [41], have
attracted unprecedented attention from the research com-
munity and public society. With the help of large-scale pre-
trained language models [34, 10], LLIMs can generate high-
ﬁdelity images well aligned with the provided text prompts
without further ﬁne-tuning. To fully leverage the generation
and generalization capabilities of LLIMs, we aim to develop
a text-driven image editing method based on open-sourced
LLIMs, e.g., Stable Diffusion [41].

Editability and ﬁdelity are two essential requirements

InputimageOursDDIMInversionDDIM-EditDiffEditDiffEditw/osrc 
 
 
 
 
 
of image editing tasks. The former requires that the edited
images are supposed to contain visual contents well aligned
with the corresponding textual contents provided in the tar-
get prompts, while the latter expects that areas other than the
edited parts should stay as close to those of the input image
as possible. For example, when modifying the color of a
speciﬁc object, its other attributes (e.g., size and shape) are
expected to be preserved. As shown in Fig. 1, given an im-
age of a red car and the target text prompt (“a yellow car”),
the desired edited image should contain a yellow car while
keeping the background as well as the car’s size and shape
unchanged. To achieve this editing, the simplest way is to
ﬁrst invert the image to a noisy latent via the reversed deter-
ministic DDIM sampling process [46], and then obtain the
edited image via the deterministic DDIM sampling process
with the guidance of the target prompt embedding. We re-
fer to this approach as “DDIM-Edit” in our paper. Although
this approach successfully turns the color of the car to yel-
low (see “DDIM-Edit” in Fig. 1), the background and the
shape of the car change drastically, which obviously fails
to meet the requirement of high ﬁdelity. The reason lies in
that the deterministic DDIM sampling process cannot be re-
versed perfectly in practice. A slight error is ampliﬁed by
a large classiﬁer-free guidance scale, and is accumulated in
each sampling step, which consequently results in a signiﬁ-
cantly different image.

To improve ﬁdelity, some methods consider the image
editing tasks as inpainting tasks, which require users to
explicitly provide masks of the inpainting regions [3, 25].
With the mask prior, the background can remain the same,
but masking out image contents also removes important
structural information that is helpful in the editing process,
leading to unsatisfactory editing results. Moreover, ask-
ing users to provide masks is cumbersome and not suit-
able for quick and intuitive text-driven image editing. As
a solution, DiffEdit [7] presents an algorithm that can au-
tomatically generate a mask given a target text prompt to
locate the region to be edited. However, the editability of
DiffEdit largely depends on DDIM-Edit, which may fail to
preserve the structural information of the edited object, e.g.,
the shape of the car (see “DiffEdit” in Fig. 1). Moreover, to
generate an accurate mask, DiffEdit requires a precise text
description of the input image (referred to as “source text”),
hampering the editing efﬁciency. Without the source text
(see “DiffEdit w/o src” in Fig. 1), the automatically gen-
erated mask cannot locate the body of the car accurately,
further decreasing editability.

In this work, we aim to propose an image editing method
to mitigate all the above problems, i.e., the method should
be user-friendly, generalizable to various domains, and gen-
erate edited images with high ﬁdelity. Speciﬁcally, for a
quick and intuitive text-based method, users only need to
provide an input image and the corresponding target text

prompts, without the need for a mask or a source text de-
scribing the input image. Secondly, the method should
be able to operate on real images from various domains.
Thirdly, the objects should be precisely edited with the
In some cases, only certain at-
background preserved.
tributes of the objects should be modiﬁed, while other at-
tributes are supposed to be left untouched.

To achieve these merits, we believe that image editing
needs a new inversion method based on diffusion models
to reconstruct the input image. Inspired by the classiﬁer-
free guidance [20] and textual-inversion methods [27], we
propose a Prompt Tuning Inversion method to encode the
information of the input image into a conditional embed-
ding. More speciﬁcally, we ﬁrst apply DDIM inversion to
the input image latent to obtain a sequence of noisy ones.
These noisy latents can be taken as a prior trajectory for
reconstructing the original image. Then, we introduce a
learnable embedding in the sampling process. The diffu-
sion model reconstructs the input image step by step along
the trajectory conditioned on this embedding while optimiz-
ing it at the same time. In this way, the contents of the in-
put image are learned in the embedding. Finally, we obtain
a new conditional embedding by linearly interpolating be-
tween the optimized embedding and the target embedding,
resulting in a representation that combines both the struc-
tural information of the input image and the visual content
of the target text.

Overall, our proposed method consists of two stages. In
the ﬁrst stage, we encode the information of the input image
into a learnable conditional embedding via prompt tuning
in the reconstruction process. In the second stage, a new
conditional embedding is computed by linearly interpolat-
ing between the target embedding and the optimized one
obtained in the ﬁrst stage, which boosts a trade-off between
editability and ﬁdelity. The classiﬁer-free guidance is then
applied to sample the edited image. In sum, our contribu-
tions are as follows:

• We propose a user-friendly text-driven image editing
method which requires only an input image and a tar-
get text for editing, without any need for user-provided
masks or source descriptions of the input images.

• We propose a Prompt Tuning Inversion method for dif-
fusion models which can quickly and accurately recon-
struct the original image, providing a strong basis for
sampling edited images with high ﬁdelity to the inputs.

• We compare against the state-of-the-art methods both
qualitatively and quantitatively, and show that our
method outperforms these works in terms of the trade-
off between editability and ﬁdelity.

2. Related work

Text-to-image synthesis. Text-guided synthesis has been
widely adopted for image generation [12, 54, 4, 41]. Works
based on generative adversarial networks (GANs) [37, 23,
33, 60] have been proposed for text-to-image synthesis.
CLIP-based methods [8, 54] have also been proposed to uti-
lize the language-image priors from a pre-trained CLIP [34]
model to generate images from texts. Recently, works [11,
18, 19, 29] based on the Diffusion Probabilistic Models
(DPM) [45] have achieved state-of-the-art results in text-
to-image synthesis. Among these works, Latent Diffusion
Model (LDM) [41] trains DPM in the latent space using a
powerful pre-trained auto-encoder, and introduces a cross-
attention layer into the model architecture, thus turning the
diffusion model into a powerful and ﬂexible generator with
greatly improved visual ﬁdelity. Our work of image editing
is based on LDM [41] thanks to its powerful image genera-
tion capability.
Image editing.
Image editing with generative adversar-
ial networks (GANs) has been studied extensively [30, 31,
52, 53]. Some other techniques also leverage the image-
text alignment capability of CLIP [34] and transfer it to the
framework of GANs [2, 49, 55]. More recently, the devel-
opment of diffusion models [18, 45, 47] provides a more
ﬂexible design space than GANs for the editing task, while
following a simpler training setup (e.g., SDEdit [26] and
ILVR [6]). Textual Inversion [13] and Dream-Booth [42]
demonstrate the capability to generate diverse images with
unique object characteristics by ﬁne-tuning the diffusion
model with multiple images. Imagic [21] and UniTune [51],
which are based on the powerful Imagen model [43], also
show impressive editing performance. However, the above
methods require restrictive ﬁne-tuning of the pre-trained
model, and thus may not fully leverage the generalization
ability of the pre-trained model due to overﬁtting or lan-
guage drift. Other methods [3, 28] require a user-provided
mask to guide the diffusion process, making it hard for
them to be interactive. To achieve text-only interactive edit-
ing, some optimization-free methods have been proposed
recently (e.g., Prompt-to-Prompt [16] and DiffEdit [7]) to
automatically infers a mask before editing.
Inversion. In the GAN literature, the inversion process re-
quires one to ﬁnd a corresponding latent representation of
the given image [59, 56]. This process has been exten-
sively studied for GANs [1, 61, 15, 39, 32, 50]. For dif-
fusion models, the inversion requires to ﬁnd a noise map
and a conditional vector corresponding to a generated im-
age but simply adding noise and denoising it may arouse
the problem that the image content can be changed drasti-
cally. Works [6, 11, 35] have been proposed to improve the
inversion process. However, it is still challenging for these
methods to generate new instances of a given example while
maintaining ﬁdelity. Textual Inversion [13] and Dream-

Booth [42] propose to learn concepts from images through
textual inversion by either directly optimizing the embed-
ding of the textual concept or ﬁne-tuning the diffusion mod-
els, which can be computationally inefﬁcient. Null-Text In-
version [27] modiﬁes the unconditional textual embedding
that is used for classiﬁer-free guidance instead of the in-
put text embedding, which enables applying prompt-based
editing without the cumbersome tuning of the model pa-
rameters. Different from these methods, our method en-
codes the information of the input image into a learnable
conditional embedding, which provides a helpful prior in
sampling edited image with high ﬁdelity to the input image.

3. Methodology

Given a real or synthesized image I, we aim to edit I
to get an edited image I ∗ with the guidance of text. Dif-
ferent from existing methods which require source prompts
provided by users or produced by an off-the-shelf image
captioning model, our proposed editing process is guided
by only target or edited prompt P ∗. An overview of our
method is provided in Fig. 2, which consists of two stages.
In the ﬁrst stage, we encode the information of the input
image into a learnable conditional embedding via prompt
tuning in the reconstruction process. A new conditional
embedding is then computed in the second stage by lin-
early interpolating between the target embedding and the
optimized one from the ﬁrst stage, thus achieving effec-
tive editing while maintaining high ﬁdelity. Conditioned on
this interpolated embedding, the classiﬁer-free guidance is
adopted to sample the ﬁnal edited image.

3.1. Background and preliminaries

Diffusion models. Diffusion probabilistic models are de-
signed to learn a data distribution by gradually denoising
normally distributed noise, which corresponds to learning
to reverse a ﬁxed forward diffusion process:

q(xt|xt−1) := N (xt;

√

αtxt−1, (1 − αt)I).

(1)

In the forward process, normally distributed noise is
gradually added to the sample xt−1 to obtain a more noisy
variant xt. The noise is dependent on a variance schedule αt
where t ∈ 1, ..., T , with T being the total number of steps,
x0 the original image, and xT approximately the standard
Gaussian noise. The reverse process is deﬁned with param-
eters θ:

pθ(xt−1|xt) := N (xt−1; µθ(xt, t), Σθ).

(2)

Using a ﬁxed variance Σθ, only the mean value µθ(xt, t)
needs to be learned. With the parameterization trick, the
network (cid:15)θ is trained to predict the noise (cid:15), resulting in a
loss, where c represents the conditional embedding:

Et,x0,(cid:15)[||(cid:15) − (cid:15)θ(xt, t, c)||2].

(3)

Figure 2. An overview of our proposed image editing method. Stage 1: we ﬁrst apply DDIM inversion to the input image embedding to
obtain a diffusion trajectory {z∗
t=0. Then we reconstruct the input image along with the reversed trajectory by optimizing the learnable
conditional embedding ct. Stage 2: we perform classiﬁer-free guidance sampling conditioned on a linear interpolation between target
embedding c∗ and ct at each diffusion step. (cid:76) denotes element-wise weighted addition. Red dashes indicate the gradient ﬂow in PTI.

t }T

In this work, we employ the deterministic DDIM sam-

pling [46]:

√

xt−1 =

αt−1fθ(xt, t) + (cid:112)1 − αt−1(cid:15)θ(xt, t),

(4)

where fθ is the prediction of x0 given xt at step t. Given a
noisy image xT , the noise is gradually removed to generate
an image x0 by applying Eq. 4 for T steps.
Latent diffusion. Instead of operating in the image pixel
space, Latent Diffusion Models [41] (LDMs) utilize an
autoencoder to learn a latent space which is perceptually
equivalent to the pixel space. First, an encoder EN C is
adopted to map a given image x0 into a latent embedding
z0. Then a decoder DEC is designed to reconstruct the
input image given z0, i.e., DEC(EN C(x0)) ≈ x0. The en-
coder downsamples the original images by a factor of 4 or 8.
In this way, the diffusion model operates on a much smaller
representation with lower time complexity and memory bur-
den. Thus, for our method, we apply one of the state-of-the-
art LDMs, Stable Diffusion [41]. In the forward and reverse
process described above, we only need to replace the image
xt with its latent embedding zt at each step.
Classiﬁer-free guidance. Our editing method is built upon
text-guided diffusion models. In Stable Diffusion, the text
P is fed into a pre-trained CLIP [34] text encoder τθ to ob-
tain its corresponding embedding and the underlying UNet
model is augmented with the cross attention mechanism,
which is effective for generating visual contents conditioned
on the text P. One of the key challenges in this kind of gen-
eration models is the ampliﬁcation of the effect induced by
the conditional text. To this end, the classiﬁer-free guidance
technique is proposed, where the prediction for each step is

a combination of conditional and unconditional predictions.
Formally, let c = τθ(P) be the conditional embedding vec-
tor and ∅ = τθ(“”) be the unconditional one, the classiﬁer-
free guidance prediction is calculated by:

˜(cid:15)t = (cid:15)θ(zt, t, ∅) + ω · ((cid:15)θ(zt, t, c) − (cid:15)θ(zt, t, ∅)),

(5)

where ω is the guidance scale parameter.

3.2. Problems of DDIM inversion

Given an input image I and a target prompt P ∗, we aim
to edit I to make its visual content consistent with textual
content in P ∗, while preserving a maximal amount of de-
tails from I. The above two aspects are referred to as ed-
itability and input image ﬁdelity, respectively.

To achieve effective editing while maintaining high ﬁ-
delity, we ﬁrst need to inverse the input image into an ap-
propriate noise map, based on which the edited image can
be sampled. Eqs. 1 and 2 show a naive way to add noise
to the input image and then denoise it through the diffusion
network, respectively. However, as the sampling process is
stochastic, the samples generated from the same latent can
be different every time. Even if the sampling process be-
comes deterministic, the random noise in the forward pro-
cess still makes the generated image content change sig-
niﬁcantly. To address this issue, DiffusionCLIP [22] re-
verses the deterministic DDIM sampling process in Eq. 4
based on the assumption that the ordinary differential equa-
tion (ODE) process can be reversed within the limit of small
steps:

√

zt+1 =

αt+1fθ(zt, t) + (cid:112)1 − αt+1(cid:15)θ(zt, t),

(6)

QKVQKVENCQKVQKVQKVQKVQKVQKVQKVQKVDECQKVQKV𝑧!∗𝑧#∗𝑧$∗𝑧#𝑧!𝐿%&'𝐿%&'𝑐#()𝑐)𝑧!*+#𝑧#*+#𝑧$*+#𝑐∗⨁𝑐∗⨁ayellowcarstage1stage2ble 1). The above analysis demonstrates that it is hard for
DDIM inversion to achieve a satisfactory trade-off between
editability (which requires larger ω) and ﬁdelity (which re-
quires smaller ω). To address this issue, we propose a new
inversion technique, i.e., Prompt Tuning Inversion.

3.3. Prompt tuning for inversion

To successfully invert real images into the model’s do-
main, recent works optimize the textual encoding, the net-
work’s parameters, or both. Motivated by Pivotal Inver-
sion [40], we replace the conditional embedding of the text
prompt with an optimized one, referred to as Prompt Tun-
ing in this work. Namely, for each input image, we optimize
only the conditional embedding c so that it encodes impor-
tant information of the input image which helps the recon-
struction. The parameters of the diffusion network and the
text encoder τθ are frozen during prompt tuning.

We ﬁrst initialize z∗

0 = z0 = EN C(x0), and adopt DDIM
inversion with ω = 0 to obtain a trajectory of noisy latent
codes {zt}T
T and perform the
following optimization to the conditional embedding c with
ω > 1 for the timestamps t = T, ..., 1, each for N iterations:

t=1. Then we initialize ˜zT = z∗

ct = arg min

ct

||z∗

t−1 − zt−1(˜zt, t, ct)||2.

(7)

For brevity, zt−1(˜zt, t, ct) denotes applying a DDIM sam-
pling step using ˜zt and the conditional embedding ct at the
timestep t. At the end of each timestep, we update

˜zt−1 = zt−1(˜zt, t, ct).

(8)

Finally, we can reconstruct the input image by using the
noise latent ˜zT = z∗
T and the optimized conditional embed-
dings {ct}T
t=1. In the next subsection, we will introduce the
approach to editing images with the target text prompt and
the conditional embeddings.

3.4. Prompt tuning for editing

Since the sequence of

the conditional embeddings
{ct}T
t=1 is optimized to fully reconstruct the input image,
we believe that these optimized conditional embeddings
have contained the most information of the original image,
and thus ensure high ﬁdelity. To achieve the desired mod-
iﬁcation, these optimized embeddings are adopted to per-
form the editing by advancing in the direction of the tar-
get text embedding c∗ = τθ(P ∗) to ensure good editability
also. More formally, in the second stage, we simply inter-
polate between the target embedding c∗ and the optimized
ct linearly at each timestamp. For a given hyper-parameter
η ∈ (0, 1], we obtain

ct = η · c∗ + (1 − η) · ct,

(9)

where the ﬁrst term ensures the effective editability corre-
sponding to the semantic contents in the target text, while

Figure 3. Reconstruction quality of our Prompt Tuning Inversion,
and DDIM inversion with different classiﬁer-free guidance (CFG)
scales ω in the sampling process. ω = 0 in the forward process for
all methods.

ωdec

0.0

1.0

2.5

5.0

7.5

21.36
17.16
14.51
11.30

19.79
21.94
15.73
11.48

17.04
18.22
18.13
11.70

14.88
15.47
15.74
12.12

13.64
14.02
14.24
12.06

ωenc
0.0
1.0
2.5
5.0

Table 1. Reconstruction quality by measuring the PSNR score of
DDIM inversion with different classiﬁer-guidance scales ω. ωenc
and ωdec denote the guidance scale used in the DDIM forward and
sampling processes, respectively.

where zt is the latent embedding of xt.

To investigate the reconstruction performance of DDIM,
we ﬁrst invert the latent embedding of the input image into
noise maps via Eq. 6, and then use the deterministic DDIM
sampling process in Eq. 4 to reconstruct the input. Note
that both processes are performed with unconditional diffu-
sion models, i.e., the classiﬁer-free guidance scale in Eq. 5
is set to ω = 0 for both forward and reverse sampling pro-
cesses. Although a slight error is incorporated in every step
as ODE process cannot be reversed perfectly in practice, the
accumulated error is negligible, and DDIM inversion can
nearly reconstruct the original image (see “CFG (ω = 0.0)”
in Fig. 3). However, to generate an image well aligned with
the conditional text prompt using Stable Diffusion, a large
guidance scale ω > 1 is necessary for the sampling process
in Eq. 4. This arouses the problem that when enlarging ω,
the generated images are far from the original ones as shown
in Fig. 3. We believe that when ω of the sampling process is
different from that of the forward process, the accumulated
error would be ampliﬁed, leading to unsatisfactory recon-
struction quality. This can be illustrated in Table 1, i.e.,
the best reconstruction quality in each line is obtained when
ω used in the DDIM sampling process is the same as that
used in the forward process. Even if ω used in the forward
and sampling processes are kept the same, PSNR still de-
creases with ω increasing (see the numbers in bold in Ta-

InputimagePTI(ours)CFG(𝜔=0.0)CFG(𝜔=1.0)CFG(𝜔=2.5)CFG(𝜔=5.0)CFG(𝜔=7.5)CFG(𝜔=10.0)the second term guarantees a good reconstruction of the
original image. The algorithm is presented in Lines 14-21
in Algorithm 1. Note that when η = 0 or η = 1, the output of
our editing method is the reconstructed original image, or
the output of the baseline DDIM-Edit, respectively.

Intuitively, our editing method is to ﬁnd an intermediate
representation between the original image and the output of
DDIM-Edit. For a desired modiﬁcation, the intermediate
representation is supposed to contain both the structural in-
formation of the source image and the semantic contents of
the target text prompt. Eq. 9 is only one way to achieve this,
which we refer to as condition interpolation. We also test
a different interpolation method (referred to as latent inter-
polation), where we linearly interpolate between the noisy
latent zt and z∗

t at each timestamp:

t = η · zt + (1 − η) · z∗
zedt
t ,

(10)

where z∗
t is the noisy latent calculated by DDIM inversion
via Eq. 6, and zt is the latent obtained in the vanilla DDIM
sampling process conditioned on the target embedding. Al-
though this approach is more simple since the process of
prompt tuning is no longer needed, we observe that this in-
terpolation method may lead to cluttered images. This is
because the interpolation of latent embeddings mixes the
source object and the edited object spatially, rather than se-
mantically (as condition interpolation does), leading to clut-
tered contents in images.

3.5. Discussion

Our proposed image editing method shares similar mo-
tivations with existing works [21, 51, 27, 16], all of which
aim to modify an image in a text-driven and mask-free man-
ner. However, our approach differs from them signiﬁcantly
in the following aspects:

1) Imagic [21] and UniTune [51] ﬁnetune the diffusion
models for hundreds of steps to maintain high ﬁdelity to the
input image. In contrast, we only need to optimize the con-
ditional embedding, which greatly reduces computational
budgets.

2) Our proposed Prompt Tuning Inversion is inspired by
the Null-Text Inversion method [27]. However, Null-Text
Inversion chooses to optimize the unconditional embedding
while we optimize the conditional one. Moreover, the edit-
ing process of Null-Text Inversion is achieved by the cross-
attention map control in Prompt-to-Prompt [16], which re-
quires an additional description of the input image. Com-
pared to theirs, our method only needs the target text prompt
and is thus more user-friendly.

Algorithm 1: Prompt Tuning Inversion for Editing

Input: An input image I and a target prompt

embedding c∗ = τθ(P ∗)

Output: Edited image I ∗.
1 // DDIM Inversion
2 Set guidance scale ω = 0, z∗
3 Compute the intermediate trajectory {z∗

0 = EN C(I);
t }T

DDIM inversion over I without conditional
guidance via Eq. 6;
4 // Prompt Tuning
5 Set guidance scale ω > 1, η ∈ (0, 1];
6 Initialize ˜zT ← z∗
7 for t = T, T-1, ..., 1 do
8

for j = 0, ..., N-1 do

T , cT ← c∗;

t=0 using

ct ← ct − β∇c||z∗

t−1 − zt−1(˜zt, t, ct)||2
2;

end
˜zt−1 ← zt−1(˜zt, t, ct), ct−1 ← ct

9

10

11
12 end
13 // Editing
T ← z∗
14 Set zedt
T ;
15 for t = T, T-1, ..., 1 do
16

17
18 end
19 I ∗ = DEC(zedt
20 return I ∗

0 );

ct = (1 − η) · ct + η · c∗;
t−1 = zt−1(zedt
zedt
, t, ct);

t

4. Experiments

4.1. Setup

Implementation details. In our experiments, we adopt
the text-conditional Latent Diffusion Model [41] (known
as Stable Diffusion) with 890M parameters trained on
LAION-5B [44] at 512 × 512 resolution. For the DDIM
schedule, we adopt 50 steps and retain the original hyper-
parameter choices of Stable Diffusion. The encoding ratio
parameter is set to 0.8. The number of iterations to optimize
c per diffusion step is set to N = 1. The hyper-parameters β
and η in Algorithm 1 are set to 0.1 and 0.9, respectively, un-
less speciﬁed. These allow editing an image in ∼ 1 minute
on a single Tesla V100 GPU. For better performance, we
adopt attention maps to localize the edited regions (referred
to as local blending), and re-weight the attention maps as
in [16].

Evaluation and datasets. In semantic image editing, the
visual content of the edited image is supposed to align well
with the target text prompt (editability) while staying close
to the input image in terms of the unedited parts (ﬁdelity).
For a given method, better editability usually comes at the
cost of decreased ﬁdelity to the input image, and vice versa.
This forms a trade-off curve between the two objectives.

Figure 4. Comparison with DiffEdit and DDIM-Edit on ImageNet.
For all methods, we set the DDIM encoding ratio to 0.8, and only
vary the mask threshold to draw the trade-off curve.

Following DiffEdit [7], we evaluate different editing meth-
ods by comparing their trade-off curves on ImageNet [9].
Speciﬁcally, given an image of one class from ImageNet,
we aim to edit it to another class of ImageNet as instructed
by the target text prompt. The editability and ﬁdelity are
measured using the LPIPS perceptual distance [58] and CS-
FID, which is a class-conditional FID metric [17], respec-
tively. The former measures the distance with the input im-
age while the latter measures both image realism and con-
sistency w.r.t. the target class. For both metrics, lower val-
ues indicate better editing performance.

4.2. Comparison with other methods on ImageNet

We compare our method with DiffEdit and our base-
line DDIM-Edit, since they both share the same DDIM
forward process and a similar sampling process. Besides,
they load the same publicly available pre-trained weights
for a fair comparison. To leverage the generalization capa-
bility of large-scale language-image models, we adopt the
text-conditional Stable Diffusion model “sd-v1-4” instead
of the class-conditional model trained on ImageNet as the
pre-trained model.

As pointed out by DiffEdit [7], different editing meth-
ods often have hyper-parameters which control editability,
e.g., the mask threshold or the encoding ratio. Lower mask
threshold or higher encoding ratio leads to stronger edit-
ing. In our proposed method, we can also control the edit-
ing strength by varying the conditional interpolation ratio η
introduced in Eq. 9. In our evaluation, we ﬁx the DDIM
encoding ratio, and draw the trade-off curve by varying
the mask threshold for all methods1. The results are pre-
sented in Fig. 4, where “DDIM-Global” denotes that the
images are edited via “DDIM-Edit” but without using any
masks, i.e., the editing is performed globally. This can

1As there was no ofﬁcial implementation of DiffEdit available at the
time of writing, we adopted the unofﬁcial implementation for inferring
editing masks from https://github.com/LuChengTHU/dpm-solver.

Figure 5. Editing examples on ImageNet by our method and
other methods. DDIM-G/DDIM-L indicates the baseline method
DDIM-Edit with/without the local blend trick.

be regarded as a lower bound of ﬁdelity for all methods.
As the mask threshold increases, LPIPS decreases since
fewer parts of the image are edited. Compared to DiffEdit,
our baseline method DDIM-Edit achieves a better trade-off.
Note that the only difference between the two methods is
the approach to generating masks. The comparison shows
that inferring editing masks using cross-attention maps, as
adopted by DDIM-Edit, is more appropriate. Based on
DDIM-Edit, our method can further improve the ﬁdelity
to the input images while maintaining editability. The best
CSFID-LPIPS trade-off of our method demonstrates its su-
periority over DiffEdit and the baseline.

We also present qualitative examples of these methods.
As shown in Fig. 5, without automatically generated masks,
“DDIM-G” tends to modify images globally. For simple
cases (e.g., example (d)), image editing methods with the
original DDIM inversion works well. However, for com-
plex cases, we observe undesired and unreasonable edits to
the objects. In contrast, with the help of the learnable con-
ditional embedding, our method achieves realistic editing
while successfully preserving the original details.

4.3. Ablation study

Comparison to existing inversion methods. We randomly
select 128 images and their corresponding captions from
the COCO validation set [24]. We then apply the follow-
ing reconstruction methods to each image-caption pair: (1)
AE denotes the variational auto-encoder with a slight KL-

50607015253545CSFIDLPIPSDiffEditDDIM-EditOursDDIM-GlobalInputimageDDIM-GDDIM-LDiffEditOurs(a)(b)(c)(d)European gallinuleIrish setterIrish setterbustardQueryAE
Method
PSNR
26.22
SSIM 0.8564

DDIM
13.64
0.4641

NTI
24.45
0.8270

PTI (ours)
25.71
0.8501

Table 2. Reconstruction quality of different methods measured by
PSNR and SSIM. For both metrics, higher values indicate better
quality.

iters

1

2

3

4

5

learning rate β = 0.01

17.05
19.36

20.12
23.20

22.25
24.86

23.61
25.47

24.45
25.71

learning rate β = 0.1

23.08
24.74

24.74
25.23

25.62
25.78

25.82
25.90

25.91
25.97

NTI
PTI

NTI
PTI

Table 3. PSNR scores under different optimizing settings.

penalty used in Stable Diffusion. An image is ﬁrst encoded
by the encoder of AE. Afterwards, the decoder directly re-
constructs the image from the latent. Therefore, we con-
sider AE as an upper bound of reconstruction quality. (2)
DDIM denotes the DDIM inversion method, which is a
baseline inversion method. As analyzed in Sec. 3.2, it usu-
ally outputs a low-quality reconstruction result under a large
classiﬁer-free guidance scale ω. (3) NTI denotes the Null-
Text Inversion method [27], which is our main point of com-
parison. Different from our method, it optimizes the uncon-
ditional embedding. (4) PTI denotes our proposed Prompt
Tuning Inversion method. We introduce a learnable condi-
tional embedding and the optimizing details are presented
in Algorithm 1.

The experimental results are provided in Table 2. For
the diffusion-based inversion methods, we apply the diffu-
sion model in an unconditional manner (i.e., the classiﬁer
guidance scale ω = 0) for the DDIM forward process. For
the sampling process, we set ω = 7.5. As shown in Ta-
ble 2, DDIM inversion fails to reconstruct the original im-
ages since ω in the sampling process is different from that in
the forward process, leading to a low PSNR score (13.64).
For NTI and PTI, we set the number of iterations N to 5 and
the learning rate β to 0.01. We observe that both methods
can reconstruct the images but the reconstruction quality of
our method is better (25.71 vs. 24.45). To further demon-
strate the effectiveness of our method, we vary N from 1 to
5 and increase the learning rate β from 0.01 to 0.1. The ex-
perimental results in Table 3 shows that the reconstruction
quality of PTI is always better than NTI under all settings,
demonstrating that our method converges faster.
Inﬂuence of other hyper-parameters. We also perform
ablation on two core components of our method, i.e., the
interpolation ratio η and the learning rate β in PTI, to mea-
sure their inﬂuence in terms of CSFID-LPIPS on ImageNet.
When η = 1 or β = 0, our method reverts to the base-
line method DDIM-Edit. The left panel of Fig. 6 shows

Figure 6. Left: ablation on the interpolation ratio η. Right: abla-
tion on the learning rate lr (i.e., β) in Prompt Tuning Inversion.

Figure 7. A failure example on ImageNet: when multiple objects
exist, only one of them is editied successfully.

decreasing η from 1.0 to 0.9 leads to a better CSFID-LPIPS
trade-off but lower ratios result in a worse balance between
editability and ﬁdelity. When we ﬁx η as 0.9 and decrease lr
from 0.1 to 0.05 or 0.01, the trade-off also becomes worse.

5. Conclusion and future work

We propose an intuitive and user-friendly text-based im-
age editing method, which beneﬁts from the superior gen-
eration and generalization capacities of large-scale image
language diffusion models (e.g., Stable Diffusion). The key
idea of our method is that important structural information
of the input image can be encoded into conditional embed-
dings, which can guide the diffusion model to reconstruct
the original image via the sampling process. Based on this,
our method consists of two stages. In the ﬁrst reconstruc-
tion stage, we propose a novel Prompt Tuning Inversion
method which encodes image information to learnable con-
ditional embeddings quickly and accurately. In the second
editing stage, we introduce an interpolation which linearly
combines the target text embedding with the optimized em-
In this way, the new
bedding obtained in the ﬁrst stage.
conditional embedding contains both information from the
input image and the target text prompt, resulting in an edited
image with an appropriate trade-off between editability and
ﬁdelity. Quantitative and qualitative experimental results
show that our approach achieves superior editing perfor-
mance of images over previous methods.

While our method works well in most scenarios, it still
faces some limitations. As shown in Fig. 7, there are mul-
tiple objects in the input images. However, neither DiffEdit
nor our method changes all “gooses” to “black storks”. This
limitation can possibly be mitigated by operating the atten-

50607015253545CSFIDLPIPSη=1.0η=0.9η=0.8η=0.750607015253545CSFIDLPIPSlr = 0.1lr = 0.05lr = 0.01lr = 0.2gooseblack storkInputimageDiffEditOurstion maps more precisely [5] or adding different modes of
conditional control [57], providing a research direction for
image editing. We leave these options for future work.

References

[1] Rameen Abdal, Yipeng Qin, and Peter Wonka.

Im-
age2stylegan: How to embed images into the stylegan latent
space? In Proceedings of the IEEE/CVF International Con-
ference on Computer Vision, pages 4432–4441, 2019. 3
[2] Rameen Abdal, Peihao Zhu, John Femiani, Niloy Mitra, and
Peter Wonka. Clip2stylegan: Unsupervised extraction of
stylegan edit directions. In ACM SIGGRAPH 2022 confer-
ence proceedings, pages 1–9, 2022. 3

[3] Omri Avrahami, Dani Lischinski, and Ohad Fried. Blended
diffusion for text-driven editing of natural images. In Pro-
ceedings of the IEEE/CVF Conference on Computer Vision
and Pattern Recognition, pages 18208–18218, 2022. 2, 3
[4] Huiwen Chang, Han Zhang, Lu Jiang, Ce Liu, and William T
Freeman. Maskgit: Masked generative image transformer.
In Proceedings of the IEEE/CVF Conference on Computer
Vision and Pattern Recognition, pages 11315–11325, 2022.
3

[5] Hila Chefer, Yuval Alaluf, Yael Vinker, Lior Wolf, and
Daniel Cohen-Or. Attend-and-excite: Attention-based se-
mantic guidance for text-to-image diffusion models. arXiv
preprint arXiv:2301.13826, 2023. 9

[6] Jooyoung Choi, Sungwon Kim, Yonghyun Jeong, Youngjune
Ilvr: Conditioning method for
arXiv preprint

Gwon, and Sungroh Yoon.
denoising diffusion probabilistic models.
arXiv:2108.02938, 2021. 3

[7] Guillaume Couairon, Jakob Verbeek, Holger Schwenk,
and Matthieu Cord. Diffedit: Diffusion-based seman-
arXiv preprint
tic image editing with mask guidance.
arXiv:2210.11427, 2022. 2, 3, 7

[8] Katherine Crowson, Stella Biderman, Daniel Kornis,
Dashiell Stander, Eric Hallahan, Louis Castricato, and Ed-
ward Raff. Vqgan-clip: Open domain image generation and
editing with natural language guidance. In Computer Vision–
ECCV 2022: 17th European Conference, Tel Aviv, Israel,
October 23–27, 2022, Proceedings, Part XXXVII, pages 88–
105. Springer, 2022. 3

[9] Jia Deng, Wei Dong, Richard Socher, Li-Jia Li, Kai Li,
and Li Fei-Fei. Imagenet: A large-scale hierarchical image
database. In Proc. of CVPR, 2009. 7

[10] Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina
Pre-training of deep bidirectional
arXiv preprint

Toutanova.
transformers for language understanding.
arXiv:1810.04805, 2018. 1

Bert:

[11] Prafulla Dhariwal and Alexander Nichol. Diffusion models
beat gans on image synthesis. Advances in Neural Informa-
tion Processing Systems, 34:8780–8794, 2021. 3

[12] Patrick Esser, Robin Rombach, and Bjorn Ommer. Taming
In Pro-
transformers for high-resolution image synthesis.
ceedings of the IEEE/CVF conference on computer vision
and pattern recognition, pages 12873–12883, 2021. 1, 3

[13] Rinon Gal, Yuval Alaluf, Yuval Atzmon, Or Patash-
nik, Amit H Bermano, Gal Chechik, and Daniel Cohen-
Or. An image is worth one word: Personalizing text-to-
image generation using textual inversion. arXiv preprint
arXiv:2208.01618, 2022. 3

[14] Ian Goodfellow, Jean Pouget-Abadie, Mehdi Mirza, Bing
Xu, David Warde-Farley, Sherjil Ozair, Aaron Courville, and
Yoshua Bengio. Generative adversarial networks. Commu-
nications of the ACM, 63(11):139–144, 2020. 1

[15] Jinjin Gu, Yujun Shen, and Bolei Zhou. Image processing
using multi-code gan prior. In Proceedings of the IEEE/CVF
conference on computer vision and pattern recognition,
pages 3012–3021, 2020. 3

[16] Amir Hertz, Ron Mokady, Jay Tenenbaum, Kﬁr Aberman,
Yael Pritch, and Daniel Cohen-Or. Prompt-to-prompt im-
arXiv preprint
age editing with cross attention control.
arXiv:2208.01626, 2022. 3, 6

[17] Martin Heusel, Hubert Ramsauer, Thomas Unterthiner,
Bernhard Nessler, and Sepp Hochreiter. Gans trained by a
two time-scale update rule converge to a local nash equilib-
rium. Advances in neural information processing systems,
30, 2017. 7

[18] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffu-
sion probabilistic models. Advances in Neural Information
Processing Systems, 33:6840–6851, 2020. 1, 3

[19] Jonathan Ho, Chitwan Saharia, William Chan, David J Fleet,
Mohammad Norouzi, and Tim Salimans. Cascaded diffusion
models for high ﬁdelity image generation. J. Mach. Learn.
Res., 23(47):1–33, 2022. 3

[20] Jonathan Ho and Tim Salimans. Classiﬁer-free diffusion
guidance. arXiv preprint arXiv:2207.12598, 2022. 2
[21] Bahjat Kawar, Shiran Zada, Oran Lang, Omer Tov, Huiwen
Chang, Tali Dekel, Inbar Mosseri, and Michal Irani. Imagic:
Text-based real image editing with diffusion models. arXiv
preprint arXiv:2210.09276, 2022. 3, 6

[22] Gwanghyun Kim, Taesung Kwon, and Jong Chul Ye. Dif-
fusionclip: Text-guided diffusion models for robust image
manipulation. In Proceedings of the IEEE/CVF Conference
on Computer Vision and Pattern Recognition, pages 2426–
2435, 2022. 4

[23] Jiadong Liang, Wenjie Pei, and Feng Lu. Cpgan: Content-
parsing generative adversarial networks for text-to-image
synthesis. In Computer Vision–ECCV 2020: 16th European
Conference, Glasgow, UK, August 23–28, 2020, Proceed-
ings, Part IV 16, pages 491–508. Springer, 2020. 1, 3
[24] Tsung-Yi Lin, Michael Maire, Serge Belongie, James Hays,
Pietro Perona, Deva Ramanan, Piotr Doll´ar, and C Lawrence
Zitnick. Microsoft coco: Common objects in context.
In
Computer Vision–ECCV 2014: 13th European Conference,
Zurich, Switzerland, September 6-12, 2014, Proceedings,
Part V 13, pages 740–755. Springer, 2014. 7

[25] Andreas Lugmayr, Martin Danelljan, Andres Romero, Fisher
Yu, Radu Timofte, and Luc Van Gool. Repaint: Inpainting
using denoising diffusion probabilistic models. In Proceed-
ings of the IEEE/CVF Conference on Computer Vision and
Pattern Recognition, pages 11461–11471, 2022. 2

[26] Chenlin Meng, Yutong He, Yang Song, Jiaming Song, Jia-
jun Wu, Jun-Yan Zhu, and Stefano Ermon. Sdedit: Guided

image synthesis and editing with stochastic differential equa-
tions. In International Conference on Learning Representa-
tions, 2021. 3

[27] Ron Mokady, Amir Hertz, Kﬁr Aberman, Yael Pritch,
and Daniel Cohen-Or. Null-text inversion for editing real
arXiv preprint
images using guided diffusion models.
arXiv:2211.09794, 2022. 2, 3, 6, 8

[28] Alex Nichol, Prafulla Dhariwal, Aditya Ramesh, Pranav
Shyam, Pamela Mishkin, Bob McGrew, Ilya Sutskever, and
Mark Chen. Glide: Towards photorealistic image generation
and editing with text-guided diffusion models. arXiv preprint
arXiv:2112.10741, 2021. 3

[29] Alexander Quinn Nichol and Prafulla Dhariwal. Improved
In International
denoising diffusion probabilistic models.
Conference on Machine Learning, pages 8162–8171. PMLR,
2021. 3

[30] Taesung Park, Ming-Yu Liu, Ting-Chun Wang, and Jun-Yan
Zhu. Semantic image synthesis with spatially-adaptive nor-
malization. In Proceedings of the IEEE/CVF conference on
computer vision and pattern recognition, pages 2337–2346,
2019. 1, 3

[31] Or Patashnik, Zongze Wu, Eli Shechtman, Daniel Cohen-Or,
and Dani Lischinski. Styleclip: Text-driven manipulation of
In Proceedings of the IEEE/CVF Inter-
stylegan imagery.
national Conference on Computer Vision, pages 2085–2094,
2021. 1, 3

[32] Stanislav Pidhorskyi, Donald A Adjeroh, and Gianfranco
Doretto. Adversarial latent autoencoders. In Proceedings of
the IEEE/CVF Conference on Computer Vision and Pattern
Recognition, pages 14104–14113, 2020. 3

[33] Tingting Qiao, Jing Zhang, Duanqing Xu, and Dacheng Tao.
Mirrorgan: Learning text-to-image generation by redescrip-
tion. In Proceedings of the IEEE/CVF Conference on Com-
puter Vision and Pattern Recognition, pages 1505–1514,
2019. 1, 3

[34] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya
Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry,
Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning
transferable visual models from natural language supervi-
sion. In International conference on machine learning, pages
8748–8763. PMLR, 2021. 1, 3, 4

[35] Aditya Ramesh, Prafulla Dhariwal, Alex Nichol, Casey Chu,
and Mark Chen. Hierarchical text-conditional image gen-
eration with clip latents. arXiv preprint arXiv:2204.06125,
2022. 1, 3

[36] Ali Razavi, Aaron Van den Oord, and Oriol Vinyals. Gener-
ating diverse high-ﬁdelity images with vq-vae-2. Advances
in neural information processing systems, 32, 2019. 1
[37] Scott Reed, Zeynep Akata, Xinchen Yan, Lajanugen Lo-
geswaran, Bernt Schiele, and Honglak Lee. Generative ad-
versarial text to image synthesis. In International conference
on machine learning, pages 1060–1069. PMLR, 2016. 1, 3
[38] Danilo Rezende and Shakir Mohamed. Variational inference
with normalizing ﬂows. In International conference on ma-
chine learning, pages 1530–1538. PMLR, 2015. 1

in style: a stylegan encoder for image-to-image translation.
In Proceedings of the IEEE/CVF conference on computer vi-
sion and pattern recognition, pages 2287–2296, 2021. 3
[40] Daniel Roich, Ron Mokady, Amit H Bermano, and Daniel
Cohen-Or. Pivotal tuning for latent-based editing of real im-
ages. ACM Transactions on Graphics (TOG), 42(1):1–13,
2022. 5

[41] Robin Rombach, Andreas Blattmann, Dominik Lorenz,
Patrick Esser, and Bj¨orn Ommer. High-resolution image
In Proceedings of
synthesis with latent diffusion models.
the IEEE/CVF Conference on Computer Vision and Pattern
Recognition, pages 10684–10695, 2022. 1, 3, 4, 6

[42] Nataniel Ruiz, Yuanzhen Li, Varun Jampani, Yael Pritch,
Michael Rubinstein, and Kﬁr Aberman. Dreambooth: Fine
tuning text-to-image diffusion models for subject-driven
generation. arXiv preprint arXiv:2208.12242, 2022. 3
[43] Chitwan Saharia, William Chan, Saurabh Saxena, Lala
Li, Jay Whang, Emily Denton, Seyed Kamyar Seyed
Ghasemipour, Burcu Karagol Ayan, S Sara Mahdavi,
Rapha Gontijo Lopes, et al. Photorealistic text-to-image
diffusion models with deep language understanding. arXiv
preprint arXiv:2205.11487, 2022. 1, 3

[44] Christoph Schuhmann, Romain Beaumont, Richard Vencu,
Cade Gordon, Ross Wightman, Mehdi Cherti, Theo
Coombes, Aarush Katta, Clayton Mullis, Mitchell Worts-
man, et al. Laion-5b: An open large-scale dataset for
training next generation image-text models. arXiv preprint
arXiv:2210.08402, 2022. 6

[45] Jascha Sohl-Dickstein, Eric Weiss, Niru Maheswaranathan,
and Surya Ganguli. Deep unsupervised learning using
In International Confer-
nonequilibrium thermodynamics.
ence on Machine Learning, pages 2256–2265. PMLR, 2015.
3

[46] Jiaming Song, Chenlin Meng,

Denoising diffusion implicit models.
arXiv:2010.02502, 2020. 2, 4

and Stefano Ermon.
arXiv preprint

[47] Yang Song and Stefano Ermon. Generative modeling by esti-
mating gradients of the data distribution. Advances in neural
information processing systems, 32, 2019. 3

[48] Yang Song, Jascha Sohl-Dickstein, Diederik P Kingma, Ab-
hishek Kumar, Stefano Ermon, and Ben Poole. Score-based
generative modeling through stochastic differential equa-
tions. arXiv preprint arXiv:2011.13456, 2020. 1

[49] David Stap, Maurits Bleeker, Sarah Ibrahimi, and Maartje
Ter Hoeve. Conditional image generation and manipulation
for user-speciﬁed content. arXiv preprint arXiv:2005.04909,
2020. 3

[50] Omer Tov, Yuval Alaluf, Yotam Nitzan, Or Patashnik, and
Daniel Cohen-Or. Designing an encoder for stylegan im-
age manipulation. ACM Transactions on Graphics (TOG),
40(4):1–14, 2021. 3

[51] Dani Valevski, Matan Kalman, Yossi Matias, and Yaniv
Leviathan. Unitune: Text-driven image editing by ﬁne tuning
an image generation model on a single image. arXiv preprint
arXiv:2210.09477, 2022. 3, 6

[39] Elad Richardson, Yuval Alaluf, Or Patashnik, Yotam Nitzan,
Yaniv Azar, Stav Shapiro, and Daniel Cohen-Or. Encoding

[52] Yael Vinker, Eliahu Horwitz, Nir Zabari, and Yedid Hoshen.
Image shape manipulation from a single augmented training

sample. In Proceedings of the IEEE/CVF International Con-
ference on Computer Vision, pages 13769–13778, 2021. 1,
3

[53] Ting-Chun Wang, Ming-Yu Liu, Jun-Yan Zhu, Andrew Tao,
Jan Kautz, and Bryan Catanzaro. High-resolution image syn-
thesis and semantic manipulation with conditional gans. In
Proceedings of the IEEE conference on computer vision and
pattern recognition, pages 8798–8807, 2018. 1, 3

[54] Zihao Wang, Wei Liu, Qian He, Xinglong Wu, and Zili Yi.
Clip-gen: Language-free training of a text-to-image genera-
tor with clip. arXiv preprint arXiv:2203.00386, 2022. 3
[55] Weihao Xia, Yujiu Yang, Jing-Hao Xue, and Baoyuan Wu.
Tedigan: Text-guided diverse face image generation and ma-
nipulation. In Proceedings of the IEEE/CVF conference on
computer vision and pattern recognition, pages 2256–2265,
2021. 3

[56] Weihao Xia, Yulun Zhang, Yujiu Yang, Jing-Hao Xue, Bolei
Zhou, and Ming-Hsuan Yang. Gan inversion: A survey.
IEEE Transactions on Pattern Analysis and Machine Intel-
ligence, 2022. 3

[57] Lvmin Zhang and Maneesh Agrawala. Adding conditional
control to text-to-image diffusion models. arXiv preprint
arXiv:2302.05543, 2023. 9

[58] Richard Zhang, Phillip Isola, Alexei A Efros, Eli Shecht-
man, and Oliver Wang. The unreasonable effectiveness of
deep features as a perceptual metric. In Proceedings of the
IEEE conference on computer vision and pattern recogni-
tion, pages 586–595, 2018. 7

[59] Jun-Yan Zhu, Philipp Kr¨ahenb¨uhl, Eli Shechtman, and
Alexei A Efros. Generative visual manipulation on the natu-
ral image manifold. In Computer Vision–ECCV 2016: 14th
European Conference, Amsterdam, The Netherlands, Octo-
ber 11-14, 2016, Proceedings, Part V 14, pages 597–613.
Springer, 2016. 3

[60] Minfeng Zhu, Pingbo Pan, Wei Chen, and Yi Yang. Dm-gan:
Dynamic memory generative adversarial networks for text-
In Proceedings of the IEEE/CVF con-
to-image synthesis.
ference on computer vision and pattern recognition, pages
5802–5810, 2019. 1, 3

[61] Peihao Zhu, Rameen Abdal, Yipeng Qin, John Femiani, and
Peter Wonka. Improved stylegan embedding: Where are the
good latents? arXiv preprint arXiv:2012.09036, 2020. 3

