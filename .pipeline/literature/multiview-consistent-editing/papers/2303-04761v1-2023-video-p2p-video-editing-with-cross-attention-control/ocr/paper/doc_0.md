Video-P2P: Video Editing with Cross-attention Control

Shaoteng Liu1

Yuechen Zhang1

Wenbo Li1

Zhe Lin3

Jiaya Jia1,2

1The Chinese University of Hong Kong 2SmartMore
https://video-p2p.github.io/

3Adobe

3
2
0
2

r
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
6
7
4
0
.
3
0
3
2
:
v
i
X
r
a

Figure 1: Video-P2P generates new characters while optimally maintaining the pose and environment in videos.

Abstract

This paper presents Video-P2P, a novel framework for
real-world video editing with cross-attention control. While
attention control has proven effective for image editing with
pre-trained image generation models, there are currently
no large-scale video generation models publicly available.
Video-P2P addresses this limitation by adapting an image
generation diffusion model to complete various video edit-
ing tasks. Speciﬁcally, we propose to ﬁrst tune a Text-to-Set
(T2S) model to complete an approximate inversion and then
optimize a shared unconditional embedding to achieve ac-
curate video inversion with a small memory cost. For at-
tention control, we introduce a novel decoupled-guidance
strategy, which uses different guidance strategies for the

source and target prompts. The optimized unconditional
embedding for the source prompt improves reconstruction
ability, while an initialized unconditional embedding for the
target prompt enhances editability.
Incorporating the at-
tention maps of these two branches enables detailed edit-
ing. These technical designs enable various text-driven
editing applications, including word swap, prompt reﬁne-
ment, and attention re-weighting. Video-P2P works well
on real-world videos for generating new characters while
optimally preserving their original poses and scenes. It sig-
niﬁcantly outperforms previous approaches.

1. Introduction

Video creation and editing are key tasks [15, 12, 35, 31,
21]. Text-driven editing becomes one promising pipeline.

1

[Input Video] A child is riding a bike on the road.A Lego child is riding a bike on the road.A child is riding a bike on the floodedroad.A childPanda is riding a bike on the road. 
 
 
 
 
 
Several methods have demonstrated the ability to edit gen-
erated or real-world images with text prompts [17, 11, 20].
Till now, it is still challenging to edit only local objects
in a video, such as changing a running “dog” into a “cat”
without inﬂuencing the environment. This paper proposes
a pipeline that can edit a video both locally and globally, as
shown in Figs. 1 and 5.

Text-driven image editing requires a model capable of
generating target content, such as changing the category or
property of an object. Diffusion models have demonstrated
outstanding generation capabilities in this area [17, 11, 4,
33]. Among these methods, attention control emerges as the
most effective pipeline for detailed image editing [11, 20].
In order to edit a real image, this pipeline includes two nec-
essary steps: (1) inverting the image into latent features with
a pre-trained diffusion model, and (2) controlling attention
maps in the denoising process to edit the corresponding
parts of the image. For example, by swapping their attention
maps, we can replace a “child” with a “panda”.

In this paper, we aim to build an attention control-based
pipeline for video editing. Since no large-scale pre-trained
video generation models are publicly available, we propose
a novel framework to show that a pre-trained image diffu-
sion model can be adapted for detailed video editing.

While a pre-trained image diffusion model can be uti-
lized for video editing by processing frames individually
(Image-P2P), it lacks semantic consistency across frames
(the 2nd row of Fig. 2). To maintain semantic consistency,
we propose using a structure on inversion and attention con-
trol for all frames, by transforming the Text-to-image diffu-
sion model (T2I) into a Text-to-set model (T2S). This ap-
proach is effective, as illustrated in the 3rd row, where the
robotic penguin maintains its consistency across frames.

We adopt the method proposed in [39] to convert a T2I
model into a T2S model by altering the convolution ker-
nels and replacing the self-attentions with frame-attentions.
This conversion yields a model that generates a set of se-
mantically consistent images. The generation quality will
be degraded with the inﬂation step but it can be recovered
after tuning on the original video. Although the tuned T2S
model is not an ideal video generation model, it sufﬁces
to create an approximate inversion for a video as shown in
It is just an approximation because errors are
Fig. 3 (c).
accumulated in the denoising pass, consistent with conclu-
sions in [20, 36].

To improve the inversion quality, we propose to optimize
a shared unconditional embedding for all frames to align the
denoising latent features with the diffusion latent features.
Our experiments show that shared embedding is the most
efﬁcient and effective choice for video inversion. Compar-
isons are shown in Fig. 3.

As discussed in [11], successful attention control re-
quires a model to have both reconstruction ability and ed-

Figure 2: Video-P2P vs Image-P2P. Editing a video frame-
by-frame (Image-P2P) cannot guarantee semantic consis-
tency across frames. Video-P2P enables changing the pen-
guin into the same robotic type in every frame.

itability. While image inversion has been argued to possess
both abilities in [20], we ﬁnd that video editing presents dif-
ferent challenges. The T2S model, as an inﬂation model
not trained on any videos, is not robust to the perturba-
tions caused by various unconditional embeddings. Al-
though our optimized embedding can achieve reconstruc-
tion, changing prompts can destabilize the model and result
in a low-quality generation. On the other hand, we ﬁnd that
the approximate inversion with an initialized unconditional
embedding is editable but cannot reconstruct well. To ad-
dress this issue, we propose a decoupled-guidance strategy
in attention control, utilizing different guidance strategies
for the source and target prompts. Speciﬁcally, we use the
optimized unconditional embedding for the source prompt
and the initialized unconditional embedding for the target
prompt. We incorporate the attention maps from these two
branches to generate the target video. These two simple de-
signs prove effective and successfully complete video edit-
ing. Our contributions can be summarized as:

• We propose the ﬁrst framework for video editing with
attention control. A decoupled-guidance strategy is de-
signed to further improve performance.

• We introduce an efﬁcient and effective video inver-
sion method with shared unconditional embedding op-
timization to improve video editing substantially.

• We conduct extensive ablation studies and compar-
isons to show the effectiveness of our video editing
framework.

2

[Input Video] A penguin is running on the ice.[Image-P2P] A Robotic penguin is running on the ice.[Video-P2P] A Robotic penguin is running on the ice.Figure 3: Inversion Comparison. (b) The inﬂated model cannot generate high-quality results. (c) Tuning the model can create
an approximate video inversion. (d) Optimizing a shared unconditional embedding can accurately reconstruct the input video.

2. Related Work

2.2. Text Driven Editing

2.1. Text Driven Generation

DALL-E [28] ﬁrst considers the text-to-image (T2I) gen-
eration task as a sequence-to-sequence translation prob-
lem, with subsequent research improving generation qual-
ity [40, 5, 7]. Denoising Diffusion Probabilistic Mod-
els (DDPMs)[13] have recently gained popularity for T2I.
GLIDE[22] utilizes classiﬁer-free guidance to improve text
conditioning. DALLE-2 [27] leverages CLIP [26] for
Latent Diffusion Models
better text-image alignment.
(LDMs) [29] propose processing in the latent space to en-
hance training efﬁciency. In our work, we employ a pre-
trained image diffusion model based on LDMs.

Text-to-video (T2V) generation is a nascent research
area. GODIVA [38] ﬁrst introduces VQ-VAE [34] to T2V.
CogVideo [16] combines T2V with CogView-2 [5], uti-
lizing pre-trained text-to-image models. Video Diffusion
Models (VDM) [15] propose a space-time U-Net for per-
forming diffusion on pixels.
Imagen Video [12] success-
fully generates high-quality videos with cascaded diffusion
models and v-prediction parameterization. Phenaki [35]
generates videos with time-variable prompts. Make-A-
Video [31] combines the appearance generation of T2I
models with movement information from video data. While
these approaches generate reasonable short videos, they still
contain artifacts and do not support real-world video edit-
ing. Additionally, most of these approaches are not publicly
available at this time.

Several single-video generative models have been pro-
posed. Single-video GANs [1, 10] can generate novel
videos with similar objects and motions, while SinFu-
sion [23] uses diffusion models to improve generalization
but is limited to simple cases. Tune-A-Video [39] inﬂates
an image diffusion model into a video model and tunes it to
reconstruct the input video. It allows for changes in seman-
tic content but with limited temporal consistency. We ﬁnd
that using DDIM inversion results can improve its tempo-
ral consistency. However, it cannot avoid altering unrelated
regions. We adapt some designs of TAV to do our model
initialization.

Generative models have demonstrated impressive per-
formance in image editing, with approaches ranging from
GANs [9, 24, 25, 37]
to diffusion models [2, 17].
SDEdit [19] adds noise to an input image and uses the
diffusion process to recover an edited version. Prompt-to-
Prompt [11] and Plug-and-Play [33] use attention control to
minimize changes to unrelated parts, while Null-Text Inver-
sion [20] improves real image editing. InstructPix2Pix [4]
enables ﬂexible text-driven editing with user-provided in-
structions. Textual Inversion [8], DreamBooth [30], and
Custom-Diffusion [18] learn special tokens for personalized
concepts and generate related images.

Video editing with generative models has seen sev-
eral advances recently. Text2Live [3] employs CLIP to
edit textures in videos but struggles with signiﬁcant se-
mantic changes. Dreamix [21] uses a pre-trained Imagen
Video [12] backbone to perform image-to-video and video-
to-video editing, with the ability to change motion as well.
Gen-1 [6] trains models jointly on images and videos for
tasks such as stylization and customization. While these
methods enable modifying video content, they operate like
guided generation and tend to modify all regions together
when editing an object. Our proposed method allows for
local editing with a diffusion model pre-trained on images.

3. Method

Let V be a real video containing n frames. We adopt the
Prompt-to-Prompt setting by introducing a source prompt P
and an edited prompt P ∗ which together generate an edited
video V ∗ containing n frames. The prompts are provided
by the user.

To achieve cross-attention control in video editing, we
propose Video-P2P, a framework with two key technical
designs: (1) optimizing a shared unconditional embedding
for video inversion, and (2) using different guidance for the
source and edited prompts, and incorporating their attention
maps. The framework is illustrated in Fig. 4.

3.1. Preliminary

Latent Diffusion Models (LDMs). LDMs generate an im-
age latent z0 using a random noise vector zt and a textual

3

(a) Input(b) DDIM(c) Tune+DDIM(d) Ours (Tune+SharedNull)condition P as inputs. As variants of DDPMs, these models
aim to predict artiﬁcial noise by minimizing the following
objective:

Ez0,ε∼N (0,I),t∼ Uniform (1,T ) (cid:107)ε − εθ (zt, t, C)(cid:107)2
2 ,

(1)

min
θ

where C = ψ(P) is the embedding of the text prompt, and
noise ε is added to z0 according to step t to obtain zt. Dur-
ing inference, the model predicts noise εθ(·) for T steps to
generate an image from zT .
DDIM sampling and inversion. Deterministic DDIM
sampling can be used to generate an image from latent fea-
tures in a small number of denoising steps:

zt−1 =

(cid:114) αt−1
αt

zt +

(cid:32)(cid:114) 1
αt−1

− 1 −

(cid:114) 1
αt

(cid:33)

− 1

· εθ (zt, t, C) .

(2)
We use an encoder to encode the real image before the dif-
fusion process and a decoder to decode after the denoising
process. DDIM sampling can be reversed in a few steps
through the equation:

zt+1 =

(cid:114) αt+1
αt

zt +

(cid:32)(cid:114) 1
αt+1

− 1 −

(cid:114) 1
αt

(cid:33)

− 1

· εθ (zt, t, C) ,

(3)
known as DDIM inversion [32]. This can be used to obtain
the corresponding latent features of a real image.

Null-text inversion. To mitigate the ampliﬁcation effect
of text conditioning during image generation, classiﬁer-free
guidance is proposed, which performs unconditional pre-
diction [14]:

˜εθ (zt, t, C, ∅) = w · εθ (zt, t, C) + (1 − w) · εθ (zt, t, ∅) ,
(4)
where ∅ = ψ(””) is the embedding of a null text and w is
the guidance weight. However, the classiﬁer-free guidance
increases errors accumulated in the denoising process, lead-
ing to imperfect image reconstruction using the DDIM in-
version. [20] proposes to align the diffusion latent trajectory
z∗
T , . . . , z∗
0 with the denoising latent trajectory zT , . . . , z0
by optimizing a step-wise unconditional embedding ∅t:

(cid:13)
(cid:13)z∗

t−1 − zt−1

(cid:13)
2
2 .
(cid:13)

min
∅t

(5)

3.2. Video Inversion

We begin by constructing a T2S model that is capable of
performing an approximate inversion. Following the VDM
baselines [12, 15] and TAV [39], we employ 1×3×3 pattern
convolution kernels and temporal attention. Moreover, we
replace the self-attentions with frame-attentions, which take
the ﬁrst frames v0 and the current frame vi as inputs and

Figure 4: Framework. We optimize one shared uncondi-
tional embedding for the reconstruct branch (orange). The
initialized unconditional embedding is utilized for the ed-
itable branch (green). Their attention maps are incorporated
to create the target video.

update features for the frame vi. The formulation of the
frame-attention is as follows:

Q = W Qvi, K = W Kv0, V = W V v0,

(6)

where W are the projection matrices in attention. The
model processes a video pair-by-pair and computes n times
to obtain the prediction for every frame. While the Sparse-
causal attention proposed in TAV [39] outperforms frame-
attention when generating videos from random noise, we
ﬁnd that the simple design sufﬁces for video inversion since
the reversed latent features can capture temporal informa-
tion. Additionally, frame-attention conserves memory and
speeds up the process.

While model inﬂation can aid in preserving semantic
consistency across frames, it adversely impacts the gener-
ation quality of the T2I model. This is because the self-
attention parameters are utilized to compute frame correla-
tions, which have not been pre-trained. Consequently, the
T2S model, generated through inﬂation, is insufﬁcient for
the approximate inversion, as demonstrated in Fig. 2. To ad-
dress this, we ﬁne-tune the query projection matrices W Q
of the frame- and cross-attentions, as well as additional tem-
poral attention, to perform noise prediction based on the in-
put video following [39]. After this initialization, the T2S
model is capable of generating semantically consistent im-
age sets while maintaining the quality of each frame, result-
ing in successful approximate inversion.

Using the ﬁne-tuned T2S model, we perform video in-
version by optimizing a shared unconditional embedding.
During inversion, each latent feature zt contains a channel
for the frames with dimension n, where zt,i denotes the la-
tent feature for the i-th frame. We employ DDIM inversion
to generate latent features z∗
T . The unconditional

0 , . . . , z∗

4

CrossAttentionControlModelInflationT2ImodelT2Vmodel∅"!InputVideo:“Achildisriding a bikeontheroad”“Panda”“child”Frame-AttnCross-AttnTemp-AttnT2Vmodel”APandaisridingabikeontheroad”“Achildisriding a bikeontheroad”∅ReconstructionbranchEditablebranchInitializedunconditionalOptimizedunconditionalDDIMLatentembedding is deﬁned as follows:

min
∅t

n
(cid:88)

i=1

(cid:13)
(cid:13)z∗

t−1,i − zt−1,i (¯zt,i, ¯zt,0, ∅t, C)(cid:13)
2
(cid:13)
2

, where (7)

¯zt−1,i = zt−1,i (¯zt,i, ¯zt,0, ∅t, C)

(8)

is updated at each step. The T2S model’s frame-attentions
use two latent features to calculate the corresponding fea-
ture for the next step. Notice ∅t is shared by all frames (i =
1, . . . , n) which minimizes the memory usage. Besides, us-
ing the same unconditional embedding for all frames avoids
destabilizing the semantic consistency in attention control.

3.3. Decoupled-guidance Attention Control

To perform attention control on real images, existing
works [11, 20] require an inference pipeline with both re-
construction ability and editability. However, achieving
such a pipeline for a T2S model is challenging. Video in-
version allows us to establish an inference pipeline to recon-
struct the original video well. However, the T2S model is
not as robust as T2I models due to a lack of pre-training with
videos. As a result, its editability is compromised with the
optimized unconditional embedding, leading to degraded
generation quality when changing prompts.
In contrast,
we ﬁnd that using an initialized unconditional embedding
makes the model more editable while it cannot reconstruct
perfectly. This inspires us to combine the abilities of two
inference pipelines. For the source prompt, we use the opti-
mized unconditional embedding in the classiﬁer-free guid-
ance. For the target prompt, we choose the initialized un-
conditional embedding. We then incorporate attention maps
from these two branches to obtain the edited video, where
the unchanged parts are inﬂuenced by the source branch and
the edited parts are inﬂuenced by the target branch.

The pseudo algorithm is shown in Alg. 1. We adopt the
attention control methods from Image-P2P to Video-P2P.
For example, to perform word swap, the Edit function can
be represented as:

Edit (Mt, M ∗

t , t) :=

(cid:40)

M ∗
t
Mt

if t < τ
otherwise

,

(9)

Mt and M ∗
t are the cross-attention maps for every frame at
every step, and DM is the tuned T2S model. Changing the
frame-attentions maps has a small inﬂuence on the ﬁnal re-
sults. Attention maps are swapped only for the ﬁrst τ steps
because attentions are formed in the early period. M t,w is
the average attention map of the word w calculated at step
t. It is averaged over steps T, . . . , t independently for every
frame. For the j-th frame, we calculate:

M t,w,j =

1
T − t

T
(cid:88)

i=t

M i,w,j

j = 1, . . . , n.

(10)

Algorithm 1: Prompt-to-Prompt video editing
1 Input: A source prompt P, a target prompt P ∗.
2 Output: Source video Vsrc and edited video Vdst.
3 Latent features from DDIM inversion: zT ;
4 z∗
5 Initialized unconditional embedding ∅∗ and
optimized unconditional embedding ∅;

T ← zT ;

6 for t = T, T − 1, . . . , 1 do
7

zt−1, Mt ← DM (zt, P, t, ∅);
t , P ∗, t, ∅∗);
M ∗
t ← DM (z∗
(cid:99)Mt ← Edit(Mt, M ∗
t , t);
t , P ∗, t, ∅∗){M ∗
z∗
t−1 ← DM (z∗
α ← B(cid:0)M t,w
(cid:1) ∪ B(cid:0)M
∗
t,w∗
t−1 ← (1 − α) (cid:12) zt−1 + α (cid:12) z∗
z∗

(cid:1);

t−1;

8

9

10

11

t ← (cid:99)Mt};

12
13 end
14 Return (z0, z∗
0 )

B (cid:0)M t,w
(cid:1) represents the binary mask obtained from the at-
tention map. A value is set to 1 when larger than a threshold.

4. Experiments

4.1. Implementation Details

We develop our method based on CompVis Stable Dif-
fusion (v1-5). Similar to TAV [39], we ﬁx the image au-
toencoder and sample 8 or 24 frames at the resolution of
512 × 512 from a video. To initialize the model, we ﬁne-
tune the T2S model for 500 steps to reconstruct the original
video. During attention control, we set the cross-attention
replacing ratio to 0.4 and the attention threshold to 0.3. For
prompt reﬁnement, we set the reﬁnement ratio to 0.4. These
parameters can be adjusted to control the editing ﬁdelity
for different examples. All 8-frame experiments are con-
ducted on a single V100 GPU, with 5 minutes for initial-
ization (tuning), 6 minutes for inversion, and 1 minute for
inference.

4.2. Applications

Our Video-P2P method can be utilized for a range of
editing applications, including prompt reﬁnement, attention
re-weighting, and word swapping, similar to the capabilities
of image-P2P. Video-P2P is able to maintain semantic con-
sistency across different frames and preserve the temporal
coherence of the original video during the editing process.
More examples can be found in the appendix.

Word swap. Video-P2P enables the replacement of entities
based on word swapping while maintaining the coherence
of unrelated regions. As illustrated in Fig. 5, Video-P2P
seamlessly replaces the man on the motorbike with Spider-
Man while minimizing the changes to the motorbike’s ap-
pearance (the 4th row). The generated Spider-Man exhibits

5

Figure 5: Videos edited by Video-P2P with text prompts. Video-P2P can do both word swaps and prompt reﬁnement.

a consistent appearance across frames, and the background
remains unchanged. Furthermore, we can replace a dog
with a cat while preserving its gesture and the surrounding
grass (the 5th row).

Prompt reﬁnement. Video-P2P is able to do prompt reﬁne-
ment, such as modifying object properties. For example,
we can transform the running dog into a robotic one (the
6th row in Fig. 5), and convert a motorbike into a Lego toy
with the same motion (the 3rd row). Notice the grass and
sky are almost not inﬂuenced. Additionally, Video-P2P can
perform global editing like changing the weather to sunset
or ﬂooding the road with water (2nd row). Style transfer
can also be accomplished by Video-P2P, as exempliﬁed by

transforming the video into a watercolor painting.

Attention re–weighting. Similar to Image-P2P, Video-P2P
also enables attention re-weighting. By adjusting the cross-
attention of speciﬁc words, we can manipulate the extent of
the corresponding generation. For instance, we can regulate
how ﬂuffy a dog is in the video (the 6th row of Fig. 5).

4.3. Comparison

Comparison with Tune-A-Video. Both TAV+DDIM [39]
and our Video-P2P allow for video editing with text
prompts. However, TAV+DDIM cannot avoid altering the
entire video content when editing speciﬁc objects, while
Video-P2P can edit a local area and minimize the inﬂuence

6

[Input Video] A car is driving on the road.A car is driving on the floodedroad.A car is driving on the road at sunset.A car is driving on the road railway.[Input Video] A man drives a motorbike in the forest.A man drives a Legomotorbike in the forest.A man Bat Mandrives a motorbike in the forest.[Input Video] A dog is running on the grass.A dog catis running on the grass.A roboticdog is running on the grass.A man Spider Mandrives a motorbike in the forest.A fluffy   dog is running on the grass.Figure 6: Video-P2P v.s. Tune-A-Video (TAV). Video-P2P offers the ability to edit content locally, while TAV+DDIM cannot
avoid inﬂuencing unrelated regions.

outperform Dreamix in preserving details and motion con-
sistency. As Dreamix is not open-sourced, we conducted
our evaluation on its released demo. As demonstrated in
Fig. 7, both methods can transform two dogs into two cats,
but our method preserves the details of the drawer in the
background (the 3rd row). Furthermore, Dreamix may af-
fect the time sequence to some extent, as the generated cat
moves more slowly than the original dog in the video. In
contrast, our method completely preserves the motion of the
original video.

Quantitative results. We evaluate our proposed Video-
P2P on 10 YouTube videos and report four metrics for
quantitative analysis. The CLIP Score measures the tex-
tual similarity between the text prompt and video, while
Masked PSNR and LPIPS [41] evaluate the quality of struc-
ture preservation. We also proposed a novel metric, Ob-
ject Semantic Variance (OSV), to measure semantic con-
sistency across frames. For detailed explanations of these
metrics, please refer to the appendix. Our results, as shown
in Table 1, demonstrate that Video-P2P performs well on
all metrics. Compared to TAV+DDIM, Video-P2P achieves
higher Masked PSNR and lower LPIPS, indicating better
preservation of unchanged regions. Compared to the other
two methods, Video-P2P has a much lower OSV, indicating
its superior ability to maintain semantic consistency across
frames. Moreover, in Tab. 3, we report the user study re-
sults, where Video-P2P ranks ﬁrst on average and has a high
preference rate compared to other methods.

4.4. Ablation Study

Model initialization. While the inﬂated image diffusion
model can generate semantically consistent images, the T2S
model’s generation ability is compromised during inﬂation,

Figure 7: Video-P2P v.s. Dreamix. Both methods can
change the objects to new categories. Only Video-P2P can
preserve the details in the background.
on other regions. Fig. 6 (Left) demonstrates that Video-P2P
preserves the complex shape of the cloud when replacing a
lion with King Kong, whereas TAV+DDIM can only main-
tain the color tone of the sky in this case.

Although our model initialization is similar to TAV,
Video-P2P can still generate temporal-consistent results
where TAV+DDIM fails. As demonstrated in Fig. 6 (Right),
TAV struggles to generate a temporally consistent sequence
in the second row, even when the inputs are features from
DDIM inversion. In contrast, our method can produce bet-
ter structure-preserved results, as shown in the third row.

Comparison with Dreamix. In contrast to Dreamix [21],
which uses a pre-trained video diffusion model that is not
publicly available, our method yields superior results for
subject replacement. Although our method cannot perform
video motion editing due to the lack of temporal priors, we

7

[Input Video] A lion is roaring.[TAV+DDIM] King-Kong is roaring.[Video-P2P] King-Kong is roaring.[Input Video] A tiger is walking in the forest.[Video-P2P] A Legotiger is walking in the forest.[TAV+DDIM] A Legotiger is walking in the forest.[Input Video] a brown dog and a white dog on the kitchen floor.[Video-P2P] a brown catand a white caton the kitchen floor.[Dreamix] a brown catand a white caton the kitchen floor.TAV+DDIM
Image-P2P
Ours (w/o DG)
Ours

CLIP ↑
0.3322
0.3269
0.3224
0.3361

M.PSNR ↑
17.32
22.99
18.96
20.54

LPIPS ↓
0.4625
0.3065
0.3864
0.3297

OSV ↓
55.12
76.50
68.76
47.57

Table 1: Quantitative evaluation. We evaluate editing tex-
tual similarity (CLIP Score), region preservation (Masked
PSNR, LPIPS), and Object Semantic Variance (OSV) for
semantic consistency. DG refers to Decoupled-Guidance.

VQVAE

PSNR(dB) ↑
#Param. ↓

24.73
/

TAV
+DDIM
15.43
0.13M

Multi-
uncond
22.97
22.68M

Shared-
uncond
22.75
2.94M

Table 2: Reconstruction quality on video inversion. A
shared unconditional embedding can reconstruct a high-
quality video with a small size.

Structure
Preserving
Text
Alignment
Realism &
Quality

Image-P2P
2.67
13.59%
3.40
3.80%
3.38
4.35%

TAV
3.33
6.52%
2.78
14.13%
2.98
7.61%

TAV+DDIM Video-P2P

2.61
10.87%
2.28
19.57%
2.21
19.02%

1.39
69.02%
1.54
62.50%
1.43
69.02%

Table 3: User study result of average ranking ↓ and prefer-
ence rate ↑.

prompt during the prompt-to-prompt process. Using the
optimized embedding for the target prompt may negatively
impact the quality of the generated results, as shown in
Fig. 9 (1st row). Instead, we utilize the initialized uncondi-
tional embedding for the target prompt and incorporate at-
tention maps from two branches. The decoupled-guidance
attention control approach signiﬁcantly improves the edit-
ing quality, as shown in Fig.9 (the 2nd row). Quantitative
ablations can be found in Tab. 1 (the 3rd row and 4th row).

5. Conclusion

Our proposed approach, Video-P2P, provides a simple
yet effective solution for video editing with cross-attention
control. By leveraging a pre-trained image diffusion model,
we demonstrate that editing a video locally and globally is
possible. Speciﬁcally, we optimize a shared unconditional
embedding based on a well-initialized T2S model for video
inversion. We also propose using different unconditional
embeddings for source and target prompts, and integrating
attention maps from two branches for improved attention
control. These techniques enable Video-P2P to perform var-
ious applications, such as word swap, prompt reﬁnement,
and attention re-weighting. In future work, we will enhance
its capability to handle more complex editing tasks like in-
jecting extra objects.

Figure 8: Ablation on model initialization. Though Video-
P2P can still generate consistent content without model ini-
tialization, the generation quality is degraded. With the
model initialization, the generation quality is recovered.

Figure 9: Ablation on decoupled-guidance attention con-
trol. Using decoupled-guidance improves the generation
quality.

making it inadequate for video inversion even with an opti-
mized unconditional embedding. As seen in Fig.8 (the 3rd
column), directly using the inﬂated T2S model produces un-
realistic results with an inaccurate background. To mitigate
this, we initialize the T2S mode by ﬁne-tuning the given
video. This is evident in Fig.8 (4th column), where the cat’s
appearance improves, and the grass reconstruction becomes
more accurate.

Shared unconditional embedding. Table 2 presents the
quantitative results for video inversion. We observe that
optimizing a shared unconditional embedding can signiﬁ-
cantly improve the PSNR compared to TAV+DDIM. How-
ever, using multiple unconditional embeddings for each
frame only increases the PSNR by 0.2 but results in a
higher parameters usage (n times). Besides, we ﬁnd that
using multiple unconditional embeddings leads to a lower
Masked PSNR of 20.51 after attention control compared to
the shared unconditional embedding. Thus, we conclude
that shared unconditional embedding is the most effective
and efﬁcient method for video inversion.

Decoupled-guidance attention control. To obtain the la-
tent features of the input video, we optimize an uncondi-
tional embedding using the source prompt. It is important
to note that this embedding is only suitable for the source

8

A dog catis running on the grass.Inputw/o model initw/ model initImage-P2PA Lego child is driving a bike on the road.w/ Decoupledw/o DecoupledReferences

[1] Rajat Arora and Yong Jae Lee. Singan-gif: Learning a gen-
erative video model from a single gif. In Proceedings of the
IEEE/CVF Winter Conference on Applications of Computer
Vision, pages 1310–1319, 2021. 3

[2] Omri Avrahami, Ohad Fried, and Dani Lischinski. Blended

latent diffusion. arXiv preprint arXiv:2206.02779, 2022. 3

[3] Omer Bar-Tal, Dolev Ofri-Amar, Rafail Fridman, Yoni Kas-
ten, and Tali Dekel. Text2live: Text-driven layered image
In Computer Vision–ECCV 2022: 17th
and video editing.
European Conference, Tel Aviv, Israel, October 23–27, 2022,
Proceedings, Part XV, pages 707–723, 2022. 3

[4] Tim Brooks, Aleksander Holynski, and Alexei A Efros. In-
structpix2pix: Learning to follow image editing instructions.
arXiv preprint arXiv:2211.09800, 2022. 2, 3

[5] Ming Ding, Wendi Zheng, Wenyi Hong, and Jie Tang.
Cogview2: Faster and better text-to-image generation via hi-
erarchical transformers. arXiv preprint arXiv:2204.14217,
2022. 3

[6] Patrick Esser,

Johnathan Chiu, Parmida Atighehchian,
Jonathan Granskog, and Anastasis Germanidis. Structure
and content-guided video synthesis with diffusion models.
arXiv preprint arXiv:2302.03011, 2023. 3

[7] Oran Gafni, Adam Polyak, Oron Ashual, Shelly Sheynin,
Devi Parikh, and Yaniv Taigman. Make-a-scene: Scene-
based text-to-image generation with human priors. In Com-
puter Vision–ECCV 2022: 17th European Conference, Tel
Aviv, Israel, October 23–27, 2022, Proceedings, Part XV,
pages 89–106, 2022. 3

[8] Rinon Gal, Yuval Alaluf, Yuval Atzmon, Or Patash-
nik, Amit H Bermano, Gal Chechik, and Daniel Cohen-
Or. An image is worth one word: Personalizing text-to-
image generation using textual inversion. arXiv preprint
arXiv:2208.01618, 2022. 3

[9] Rinon Gal, Or Patashnik, Haggai Maron, Amit H Bermano,
Gal Chechik, and Daniel Cohen-Or. Stylegan-nada: Clip-
guided domain adaptation of image generators. ACM Trans-
actions on Graphics (TOG), pages 1–13, 2022. 3

[10] Shir Gur, Sagie Benaim, and Lior Wolf. Hierarchical patch
vae-gan: Generating diverse videos from a single sample.
Advances in Neural Information Processing Systems, pages
16761–16772, 2020. 3

[11] Amir Hertz, Ron Mokady, Jay Tenenbaum, Kﬁr Aberman,
Yael Pritch, and Daniel Cohen-Or. Prompt-to-prompt im-
arXiv preprint
age editing with cross attention control.
arXiv:2208.01626, 2022. 2, 3, 5

[12] Jonathan Ho, William Chan, Chitwan Saharia, Jay Whang,
Ruiqi Gao, Alexey Gritsenko, Diederik P Kingma, Ben
Imagen
Poole, Mohammad Norouzi, David J Fleet, et al.
video: High deﬁnition video generation with diffusion mod-
els. arXiv preprint arXiv:2210.02303, 2022. 1, 3, 4

[13] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffu-
sion probabilistic models. Advances in Neural Information
Processing Systems, pages 6840–6851, 2020. 3

[15] Jonathan Ho, Tim Salimans, Alexey Gritsenko, William
Chan, Mohammad Norouzi, and David J Fleet. Video dif-
fusion models. arXiv preprint arXiv:2204.03458, 2022. 1, 3,
4

[16] Wenyi Hong, Ming Ding, Wendi Zheng, Xinghan Liu,
Cogvideo: Large-scale pretraining for
and Jie Tang.
text-to-video generation via transformers. arXiv preprint
arXiv:2205.15868, 2022. 3

[17] Bahjat Kawar, Shiran Zada, Oran Lang, Omer Tov, Huiwen
Chang, Tali Dekel, Inbar Mosseri, and Michal Irani. Imagic:
Text-based real image editing with diffusion models. arXiv
preprint arXiv:2210.09276, 2022. 2, 3

[18] Nupur Kumari, Bingliang Zhang, Richard Zhang, Eli
Shechtman, and Jun-Yan Zhu. Multi-concept customization
of text-to-image diffusion. arXiv preprint arXiv:2212.04488,
2022. 3

[19] Chenlin Meng, Yang Song, Jiaming Song, Jiajun Wu, Jun-
Yan Zhu, and Stefano Ermon. Sdedit: Image synthesis and
editing with stochastic differential equations. arXiv preprint
arXiv:2108.01073, 2021. 3

[20] Ron Mokady, Amir Hertz, Kﬁr Aberman, Yael Pritch,
and Daniel Cohen-Or. Null-text inversion for editing real
arXiv preprint
images using guided diffusion models.
arXiv:2211.09794, 2022. 2, 3, 4, 5

[21] Eyal Molad, Eliahu Horwitz, Dani Valevski, Alex Rav
Acha, Yossi Matias, Yael Pritch, Yaniv Leviathan, and Yedid
Hoshen. Dreamix: Video diffusion models are general video
editors. arXiv preprint arXiv:2302.01329, 2023. 1, 3, 7
[22] Alex Nichol, Prafulla Dhariwal, Aditya Ramesh, Pranav
Shyam, Pamela Mishkin, Bob McGrew, Ilya Sutskever, and
Mark Chen. Glide: Towards photorealistic image generation
and editing with text-guided diffusion models. arXiv preprint
arXiv:2112.10741, 2021. 3

[23] Yaniv Nikankin, Niv Haim, and Michal Irani. Sinfusion:
Training diffusion models on a single image or video. arXiv
preprint arXiv:2211.11743, 2022. 3

[24] Taesung Park, Ming-Yu Liu, Ting-Chun Wang, and Jun-Yan
Zhu. Semantic image synthesis with spatially-adaptive nor-
malization. In Proceedings of the IEEE/CVF conference on
computer vision and pattern recognition, pages 2337–2346,
2019. 3

[25] Or Patashnik, Zongze Wu, Eli Shechtman, Daniel Cohen-Or,
and Dani Lischinski. Styleclip: Text-driven manipulation of
In Proceedings of the IEEE/CVF Inter-
stylegan imagery.
national Conference on Computer Vision, pages 2085–2094,
2021. 3

[26] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya
Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry,
Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning
transferable visual models from natural language supervi-
sion. In International conference on machine learning, pages
8748–8763, 2021. 3

[27] Aditya Ramesh, Prafulla Dhariwal, Alex Nichol, Casey Chu,
and Mark Chen. Hierarchical text-conditional image gen-
eration with clip latents. arXiv preprint arXiv:2204.06125,
2022. 3

[14] Jonathan Ho and Tim Salimans. Classiﬁer-free diffusion
guidance. arXiv preprint arXiv:2207.12598, 2022. 4

[28] Aditya Ramesh, Mikhail Pavlov, Gabriel Goh, Scott Gray,
Chelsea Voss, Alec Radford, Mark Chen, and Ilya Sutskever.

9

Zero-shot text-to-image generation. In International Confer-
ence on Machine Learning, pages 8821–8831, 2021. 3
[29] Robin Rombach, Andreas Blattmann, Dominik Lorenz,
Patrick Esser, and Bj¨orn Ommer. High-resolution image
In Proceedings of
synthesis with latent diffusion models.
the IEEE/CVF Conference on Computer Vision and Pattern
Recognition, pages 10684–10695, 2022. 3

[30] Nataniel Ruiz, Yuanzhen Li, Varun Jampani, Yael Pritch,
Michael Rubinstein, and Kﬁr Aberman. Dreambooth: Fine
tuning text-to-image diffusion models for subject-driven
generation. arXiv preprint arXiv:2208.12242, 2022. 3
[31] Uriel Singer, Adam Polyak, Thomas Hayes, Xi Yin, Jie An,
Songyang Zhang, Qiyuan Hu, Harry Yang, Oron Ashual,
Oran Gafni, et al. Make-a-video: Text-to-video generation
without text-video data. arXiv preprint arXiv:2209.14792,
2022. 1, 3

[32] Jiaming Song, Chenlin Meng,

Denoising diffusion implicit models.
arXiv:2010.02502, 2020. 4

and Stefano Ermon.
arXiv preprint

[33] Narek Tumanyan, Michal Geyer, Shai Bagon,

and
Plug-and-play diffusion features for text-
arXiv preprint

translation.

Tali Dekel.
driven image-to-image
arXiv:2211.12572, 2022. 2, 3

[34] Aaron Van Den Oord, Oriol Vinyals, et al. Neural discrete
representation learning. Advances in neural information pro-
cessing systems, 2017. 3

[35] Ruben Villegas, Mohammad Babaeizadeh, Pieter-Jan Kin-
dermans, Hernan Moraldo, Han Zhang, Mohammad Taghi
Saffar, Santiago Castro, Julius Kunze, and Dumitru Erhan.
Phenaki: Variable length video generation from open domain
textual description. arXiv preprint arXiv:2210.02399, 2022.
1, 3

[36] Bram Wallace, Akash Gokul, and Nikhil Naik. Edict: Ex-
act diffusion inversion via coupled transformations. arXiv
preprint arXiv:2211.12446, 2022. 2

[37] Ting-Chun Wang, Ming-Yu Liu, Jun-Yan Zhu, Andrew Tao,
Jan Kautz, and Bryan Catanzaro. High-resolution image syn-
thesis and semantic manipulation with conditional gans. In
Proceedings of the IEEE conference on computer vision and
pattern recognition, pages 8798–8807, 2018. 3

[38] Chenfei Wu, Lun Huang, Qianxi Zhang, Binyang Li, Lei Ji,
Fan Yang, Guillermo Sapiro, and Nan Duan. Godiva: Gen-
erating open-domain videos from natural descriptions. arXiv
preprint arXiv:2104.14806, 2021. 3

[39] Jay Zhangjie Wu, Yixiao Ge, Xintao Wang, Weixian Lei,
Yuchao Gu, Wynne Hsu, Ying Shan, Xiaohu Qie, and
Mike Zheng Shou. Tune-a-video: One-shot tuning of image
diffusion models for text-to-video generation. arXiv preprint
arXiv:2212.11565, 2022. 2, 3, 4, 5, 6

[40] Jiahui Yu, Yuanzhong Xu, Jing Yu Koh, Thang Luong, Gun-
jan Baid, Zirui Wang, Vijay Vasudevan, Alexander Ku, Yin-
fei Yang, Burcu Karagol Ayan, et al. Scaling autoregres-
sive models for content-rich text-to-image generation. arXiv
preprint arXiv:2206.10789, 2022. 3

[41] Richard Zhang, Phillip Isola, Alexei A Efros, Eli Shechtman,
and Oliver Wang. The unreasonable effectiveness of deep
features as a perceptual metric. In CVPR, 2018. 7

10

