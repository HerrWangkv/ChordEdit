3
2
0
2

g
u
A
0
1

]

V
C
.
s
c
[

3
v
5
3
1
0
0
.
8
0
3
2
:
v
i
X
r
a

INFUSION: Inject and Attention Fusion for Multi Concept Zero-Shot Text-based
Video Editing

Anant Khandelwal
Glance AI
anant.iitd.2085@gmail.com

Source Prompt: A silver jeep driving down a curvy road in the countryside.

Zero Shot Multi Concept Editing with Stable Diffusion v1.5 Silver Jeep → Porsche car, countryside → Landmark of autumn

Zero Shot Multi Concept Editing with Stable Diffusion v1.5 Silver Jeep → Porsche car, countryside → snowy winter

Abstract
Large text-to-image diffusion models have achieved
remarkable success in generating diverse, high-quality
images. Additionally, these models have been successfully
leveraged to edit input images by just changing the text
prompt. But when these models are applied to videos,
the main challenge is to ensure temporal consistency and
In this paper, we propose
coherence across frames.
InFusion, a framework for zero-shot text-based video editing
leveraging large pre-trained image diffusion models. Our
framework specifically supports editing of multiple concepts
with pixel-level control over diverse concepts mentioned in
the editing prompt. Specifically, we inject the difference
in features obtained with source and edit prompts from

U-Net residual blocks of decoder layers. When these
are combined with injected attention features, it becomes
feasible to query the source contents and scale edited
concepts along with the injection of unedited parts. The
editing is further controlled in a fine-grained manner with
mask extraction and attention fusion, which cut the edited
part from the source and paste it into the denoising pipeline
for the editing prompt. Our framework is a low-cost
alternative to one-shot tuned models for editing since it does
not require training. We demonstrated complex concept
editing with a generalised image model (Stable Diffusion
v1.5) using LoRA. Adaptation is compatible with all the
existing image diffusion techniques. Extensive experimental
results demonstrate the effectiveness of existing methods in
rendering high-quality and temporally consistent videos.

 
 
 
 
 
 
1. Introduction

With the rise in the creation and consumption of video
content on social media platforms,
there is a need for
generalised video creation and editing tools. Despite the
recent success of text-to-image diffusion models,
their
applicability to video is limited since per-frame editing does
not produce consistent editing across all the frames. To
overcome this limitation, recent research introduced three
types of text-to-video diffusion: a) first solution is to train
the model on large-scale video data [8] which require lot
of computing resources b) second solution is to fine-tune
the image models on single video [31] c) third solution is
the zero-shot method [11, 19], which requires no training,
is compatible with pre-trained image diffusion models, and
requires fewer computing resources.
In this paper, we
employ the zero-shot strategy for text-based video editing.
However, the challenges associated with zero-shot methods
are: 1) Temporal Consistency: Cross-Frame Continuity 2)
Zero-Shot: no training or fine-tuning required 3) Flexible:
compatible with off-the-shelf, pre-trained image models.
In this paper, we demonstrated the use of a large-scale
pre-trained text-to-image model (i.e., Stable diffusion v1.5
[22]), which contains almost all the concepts, hence can be
used for any customised generation as opposed to the zero-
shot method Fatezero [19], which requires a one-shot tuned
model for customised generation.
In this paper, we introduce a novel zero-shot framework
for text guided video editing with fine grained control over
multiple concepts. Our framework, INFUSION, consists of
two parts INJECT and ATTENTION FUSION. In the first part,
we inject features from residual block in decoder layers and
attention features (obtained from source prompt Ps) into the
denoising pipeline for editing prompt Pe. This injection
step highlights the target concepts since we injected the
difference between residual block features for (Ps, Pe) and
combined them with attention injection (keys and values) to
query the source contents, keeping the unedited concepts as
they are and scaling up the edit concepts in the edit pipeline
while scaling down the removed concepts from the source
pipeline. In the second part, we fuse the attention for edited
and unedited concepts using the mask extraction obtained
from cross-attention maps for Pe and Ps, respectively. The
fused attention preserves the source content with editing
concepts. Additionally, we mix the cross-attention from
the source and edited prompts to contain the unedited and
edited concepts, respectively. To summarize, our main
contributions are as follows:

• A novel zero-shot

framework capable of editing
multiple concepts with finer details with a single
editing pipeline.
temporal
consistency and generates coherent edited videos, with
no training involved either for the generalised image
diffusion model or for edited video generation.

It achieves the best

• INJECT for fine-grained control over editing concepts
and ATTENTION FUSION to cut the edited part and
paste the unedited part from source attention.

• Experimental results demonstrate the flexible structure,
shape, colour, and style of editing with a temporally
coherent generation of edited videos.

2. Related Work

in videos as well.

Large-scale zero-shot methods for text-based image
Recent
editing triggered interest
developments introduced video editing methods, namely,
Tune-A-Video [31] is a one-shot method that inflates an
image diffusion model
into a video model with cross-
attention and generates edited video by fine-tuning on a
single video. Other methods based on the same idea are
Edit-A-Video [25], VideoP2P [14] and vid2vid-zero [30]
which uses Null-text inversion [15]for preserving unedited
regions. However, all these methods require fine-tuning of
the pre-trained model over the input video. Following these
zero-shot methods are introduced, namely, FateZero [19]
proposed attention blending using features before and after
editing, Text2Video-Zero [11] denoise the latent directly to
motions, Pix2Video [4] matches the current frame with the
previous frame in latent space. All the mentioned zero-shot
methods largely rely on manipulation with cross-attention
maps for early-step latent fusion to improve temporal
consistency. However, as we demonstrate, these methods
are effective in editing high-level styles and shapes but less
effective in manipulating concepts at fine-grained levels.
Our method does the editing at finer levels using feature
injection, which acts at pixel level. Over and above, we
apply attention feature injection and fusion to control over
the concepts mentioned for editing.

3. Preliminary

Latent Diffusion Models: Diffusion models [22, 9, 17,
26] are probabilistic generative models that can generate
the desired image from an initialised Gaussian noise image
xT ∼ N (0, I) by progressively removing the noise at step
ranging from T to 0. In general, the foundation of diffusion
models is based on two complementary random processes
forward and backward. During forward process or
i.e.
inversion the noise is added at each step from 0 to T to clean
image x0 defined as:

√

xt =

αt · x0 +

√

1 − αt · z

(1)

where z ∼ N (0, I) and αt are the noise schedule.
The backward process or reconstruction is aimed at
progressively denoising the image xT , where at each step
t the cleaner version of image is obtained than the previous
step t + 1, and finally to cleaned image at 0. This is achieved
by a neural network ϵθ(xt, t), which predicts the added noise

z at each step. Once trained, this is applied at each backward
step which consists of applying ϵθ to the current xt, and
adding a Gaussian noise perturbation to obtain a cleaner
xt−1, defined as:

pθ(xt−1|xt) = N (xt−1; µθ(xt, t), σt),

µθ(xt, t) =

1
√
αt

(xt − ϵ

1 − αt
1 − ¯αt

),

√
√

(2)

(3)

where ¯αt = (cid:81)t
i αt, and ϵ is the predicted noise. Neural
network ϵθ is trained using the mean squared error given as:
L = Ex0,ϵ,t(||ϵ − ϵθ(xt, t)||)

(4)

another image [24],

Diffusion models are evolving very fast and have been
integrated and trained to generate images conditioned on
multiple types of guiding signals, denoted as y in ϵθ(xt, y, t)
i.e.
text [12, 16, 21, 22] or class
label [10]. In this work, we leveraged the pre-trained text-
conditioned Latent Diffusion Model (LDM), a.k.a. Stable
Diffusion [22], which performs the diffusion-denoising
process in the latent space of the pre-trained image auto-
encoder network. The structure of the denoising backbone
ϵθ is realized as a time-conditional U-Net [23] conditioned
on the guiding text prompt P .
Self-Attention and Cross-Attention: Layers of denoising
U-Net consists of a residual block [6], a self-attention block
and a cross-attention block [29]. At the denoising step t, the
residual block convolves features from previous layer ϕl−1
to produce the intermediate features f l
t at the layer l. In self-
attention block these intermediate features are projected to
produce the queries ql
t. The output
feature of self-attention is then given as:

t and values vl

t, keys kl

t

ˆf l
t = Al

tvl

t, where A = Sof tmax(ql

tkl
t

T

)

(5)

Finally, the textual prompt P features are projected into
keys and values, which are queried by self-attended spatial
features, which when plugged into the attention equation
5 will compute the features at the output of the cross-
attention block. These attention maps in the stable diffusion
collectively contain the rich information of structure, shape,
and layout present in the spatial features obtained from
residual blocks. Cross-attention maps the spatial pixels
to the input text prompt and allows the editing [7] of
multiple granular objects that are present in the source
video. Meanwhile, the features in self-attention layers are
employed in a plug-and-play manner [28] to retain the
structure/ layout/ shape of un-edited objects and facilitate
style editing over them with the edited prompt. Collectively,
in this work, we leveraged the combination of cross-
attention and self-attention maps to perform consistent video
synthesis with delicate handling of multi-concept editing in
a zero-shot manner that can preserve and retain the layout
and structure of edited and un-edited parts in a prompt,
respectively.

4. InFusion

In this section we present

InFusion, a framework
designed to do zero shot text based video editing of multiple
concepts and ensuring temporal consistency between frames
of the edited video. Formally, given the source input video
X0 = {x0}N
i=1 with N frames, source prompt Ps and the
target prompt Pe, the goal of text driven video editing is to
generate a video Y0 = {y0}N
i=1 which aligns with prompt
Pe, faithfully preserves the unedited content of source video
X0 and maintains the temporal consistency between frames.
Our framework is built upon Stable Diffusion v1.5 [22] a
pre-trained and fixed text-to-image LDM model denoted by
ϵθ(xt, P, t) where P is the given prompt. This model is
based on the U-Net architecture with T time-steps denoising
as shown in Figure 1 and discussed in Section 3. However,
this model can generate the frames as per the given prompt
but to ensure temporal consistency between frames and
retaining the unedited contents of source video we made
several modifications to the pipeline.
Our key finding is that the fine grained control over the
generated structure is achieved by highlighting each concept
using the a) edit directions obtained from difference of
spatial features from source and edit prompts b) accurate
mask extraction from source and edited cross-attention maps
for fine grained control over the structure of edited shape c)
retain the unedited structure by combining cross-attention
maps from source and edit prompts for source and edited
parts respectively.

4.1. INJECT

Spatial Features: Spatial features in text-to-image
generation methods govern the basic part of specifying
the structure/shape/pose/scene layout. Even if the prompt
is descriptive, like "a Porsche car driving down a curvy
road in the countryside" or "a cat jumping over the bed"
the model can generate different images under different
initial noise xT . We hypothesise that in text-based editing,
the structure/pose can be controlled in a fine-grained
manner using the spatial features, and this hypothesis is
motivated by the analysis in [2, 28], which demonstrated
the semantic segments obtained from spatial features. To
further investigate this fact, we did a PCA analysis, as
shown in Figure 2. Specifically, for each input image,
we extract the features f l
t from each layer in decoder of
ϵθ at each time-step and compute the first three principal
components as displayed in Figure 2 for layers 4,7 and 11.
As seen, in the coarsest layer (layer 4), a crude blob of
Jeep structure is visible, but in layers 7 and 11, the Jeep
structure is clearly visible. Interestingly, the colour of the
similar object (irrespective of its pose) is same across all the
frames at each layer. In text-based video editing, we have to
retain the source layout, and hence we choose to inject the
source features while editing with the prompt Pe, but while

Figure 1: INFUSION: Leveraging a pre-trained text-to-image model for video editing ensures temporal consistency and editing accuracy
with Inject and Attention Fusion. The denoising pipeline for source prompt PS generates the decoder latent from U-Net and attention
features from source video, which are injected into the denoising pipeline (initialised with inverted source latent zT ) for edit prompt Pe.

injecting, we have to edit the structure of some objects, so
we choose to inject the source features in coarse layers only,
since features at higher layers gradually capture more fine-
grained information based on the features at coarse layers,
and since these features eventually contribute to the error
predicted by the U-Net, the tendency will be more towards
decreasing the error at finer levels.
Feature Injection and Edit Direction: We now discuss
the translation of the given source (x0, Ps) to edited video
y0 from the edited prompt Pe. First, the source video is
inverted using DDIM[26] to noise denoted as zT . Given
the target prompt Pe, the generation of edited video y0
is performed using the same initial noise zT as shown in
Figure 1. At each step t of the backward process from
initial noise zT for source prompt, the guidance features
{f l
t } are collected at each layer from the denoising step
zt−1 = ϵθ(xt, Ps, t). We then inject these source guidance
features {f l
t } during the denoising steps of yt from the target
prompt Pe. Specifically, we replace the resulting features
{f ∗
t

l} given as follows:

t−1 = ϵθ(yt, Pe, t; {f l
z∗

t − f ∗
t

l}) where yT = zT

(6)

The edited prompt "a Porsche car driving down a curvy
road in a landmark of autumn" contains the following edited
concepts: a) "silver jeep → Porsche car" b) "countryside
→ landmark of autumn". As shown in Figure 2 the spatial
l} at layer 4, the jeep structure which was
t − f ∗
features {f l
t
visible in f l
t for source prompt Ps is now not clearly visible
(looks moving towards car structure in some frames), and
the colour of the "countryside" is also changed, depicting
that it is moving from source concepts to edited concepts.
l} features since
Hence, we instead injected the {f l
we want to move from source concepts to edited concepts as
mentioned in a) and b) rather than retaining them. However,
to reflect the complete structure change for edited concepts,

t − f ∗
t

t − f ∗
t

feature injection is not enough since it can only give the
edit directions (after a few steps S1 as shown in Figure 1),
these are leveraged in controlling the self-attention to cut
the edited concepts from the source structure and paste the
remaining part without any modification.
Self-Attention Control: Figure 3a depicts the mechanism
l and values
of self-attention control, where the keys K s
t
sl from source (collected during denoising step of xt)
Vt
are injected during denoising step of yt. Specifically, as
shown in Figure 3a the queries Q obtained from the injected
l} downscale the affinities for the
spatial features {f l
edited concepts (a and b as discussed in feature injection)
due to the structure changed for those concepts in feature
injection and hence less similarity for those concepts with
l, less probability for the edited concepts, which
keys K s
t
sl. This ensures the
scale down the edited concepts in Vt
self-attention needed to control the propagation of edited
parts. However, the cross-attention maps, which correlate
to the target prompt using keys and values, make the edit
concepts slowly integrate into the source layout. Once the
source layout with edited concepts is brewed in the diffusion
process (after S2 steps as shown in Figure 1) we perform
the mask-guided mixing of self-attention and cross-attention
from source and target prompt. The INJECT operation is
defined as follows:

z∗
t−1 :=

(cid:26)ϵθ(yt, Pe, t; {f l

t − f ∗
t
l, Vt
ϵθ(yt, Pe, t; {K s
t

l}), t ∈ [0, S1), l < L
sl}), t ∈ [S1, S2], ∀l

(7)

4.2. ATTENTION FUSION

Cut and Paste Self-Attention: We observed that
synthesised videos using the INJECT operation faithfully
generate the source layout with noise in the edited concepts
like overlapping parts of "jeep" and "Porsche car". Hence,
we propose the use of mask-guided editing of self-attention
maps for faithful reconstruction of edited concepts without

t
u
p
n
I

4

r
e
y
a
l

7

r
e
y
a
l

1
1

r
e
y
a
l

4
∗

t
f
−
4t
f

Figure 2: Visualising Top-3 principal components of diffusion features (spatial features) obtained from the decoder of U-Net at different
layers.

any overlapping parts from the source for those edited
concepts.
Inspired by the previous works [7, 27, 3], it
is revealed that cross-attention maps correlate to the target
prompt and hence can be used to inject the edited concepts
from the attention maps obtained from the edit prompt while
keeping the source layout. Specifically, at step t, we store
all the self-attention and cross-attention maps from source
prompt Ps and edit prompt Pe during denoising steps using
fixed backbone U-Net with INJECT in place for the edit
prompt Pe. Then we average the source and edit cross-
attention maps for edited words in Pe across all the heads
and layers with spatial resolution 16×16, the resulting maps
src ∈ R16×16×N (N is the number of
are denoted as At
c
tokens edited) and similarly in target attention for edited
edit ∈ R16×16×N . We then calculate
words denoted as At
c

the masks (shown in Fig. 3b) by thresholding the max
edit denoted as Ms and
src and At
pooled maps of both At
c
c
Me respectively. This captures only the foreground edited
objects in the binary mask. The resulting mask-guided self-
attention is given as:

sf used
t
sf used
t

= Me ∗ sedit
= f ill(equal(sf used

t + (1 − Ms) ∗ ssrc
)

t
, 0), sedit
t

t

(8)

(9)

which denotes that we take the foreground edited objects
from target attention maps only, which is "cut" and "paste"
the remaining background from source using 1 − Ms.
Cross-Attention Fusion: Similarly, the final fused cross-
attention is obtained by taking the target cross-attention
maps cedit
for all heads and all layers for the edited words
and taking the source attention csrc
for unedited words.

t

t

(a) Self-Attention Control

(b) Mask Extraction from cross-attention maps

(a) Input

(b) Ours

(c) FateZero

(d) T2V-Zero

Figure 4: Qualitative comparison of our method with FateZero
and Text2Video-Zero (T2V-Zero). Best viewed with zoom-in

any of the above choices, and hence, for ease, we choose to
take k=i-1 as the key frame. The resulting spatio-temporal
attention map is represented as st ∈ Rhw×2hw where 2
denotes the spatio-temporal correspondence considered in
calculating attention at a given time step. Overall, this
concludes the end-to-end zero shot editing with the general-
purpose diffusion model, which requires no fine tuning for
editing the concepts that are already present in the trained
model.

Figure 3: a) Self-attention control to query contents from source
image in decoder part of U-Net b) Mask extraction strategy

Mathematically, the fused cross-attention is given as:

5. Experimental Results

5.1. Implementation Details

cf used
t

= αw ∗ cedit

t + (1 − αw) ∗ csrc

t

(10)

where αw is the 1/0 array indicating 1’s where the word
index is edited and 0 for source words in the edit prompt Pe
as compared to source prompt Ps.

4.3. SPATIO-TEMPORAL ATTENTION

Inspired by the previous works [31, 19, 33] we also
leveraged the spatio-temporal attention for consistent video
synthesis for the edit prompt. Since it has been observed
that spatial features are the basic foundation of structure
in the synthesised video, we initialised the weights of
temporal attention with weights of spatial self-attention.
Specifically, we integrated the key frame attention into the
spatial self-attention to align all the frames with the key
frame. Formally, let zi and zk denote the embedding of the
i-th frame and key frame, respectively. The modified spatial
attention is given as:

Q = W Qzi, K = W K[zi; zk], V = W V [zi; zk]

(11)

where [;] denotes concatenation, W Q, W K, W V are the
projection matrices of the pre-trained model. Among the
possible key-frame choices: a) k = round( NF
2 where NF is
the total number of frames) b) k = i − 1 c) k = i + 1.
We find that there are no significant differences in using

All the experiments are conducted on one NVIDIA Tesla
A100 40GB GPU. For zero-shot text-based video editing,
we use the trained Stable Diffusion 1.5 [22] as the base
text-to-image model, which has been converted to a video
editing model by incorporating spatio-temporal attention
along with INJECT and ATTENTION FUSION as shown in
Figure 1. Throughout all experiments, the DDIM sampler
was used with T = 50 steps and 7.5 as the classifier
guidance for the video editing pipeline. Out of 50 steps, the
total number of steps for INJECT operation is 12, of which 6
are for feature injection and the rest 6 are for self-attention
injection, denoted as S1 and S2 in Figure 1 respectively. We
explained above the choice of feature injection for coarse
layers only, hence L = 6 in our case. The mask threshold
is set to 0.3 for the case of editing "Porsche car", but it is
subject to change from case to case. Rest of the steps are
consumed by ATTENTION FUSION operation. Following
existing works [19, 33, 1, 5], we evaluated our method on
videos from DAVIS[18] dataset. The source prompt Ps for
these videos is obtained using the caption model [13]. We
develop the edit prompt Pe by adding or replacing some
words.

5.2. Comparison with State-of-the-Art Methods

We compare our approach with four

recent zero-
shot methods, namely: FateZero [19], vid2vid-zero [30],

(a) Source Prompt: Blooming field of red poppy flowers. Target
Prompt: Blooming field of white poppy flowers

(a) Input

(b) Ours
Figure 5: Qualitative comparison of our method with vid2vid-
zero. Best viewed with zoom-in

(c) vid2vid-zero

(b) Source Prompt: White Snowball Flowers. Target Prompt:
Cherry Blossom Flowers

(a) Input

(b) CG Style

(c) Ghibli Cartoon (d) Ink Painting

Figure 6: More Results: Demonstration of editing for cartoon and
painting styles

Pix2Video [4], and Text2Video-Zero [11], where the code
for all the baselines is publicly available, but they generate
plausible results only for editing templates mentioned in
their code base. In particular, vid2vid-zero generated frames
totally different from the input. For the sake of comparison,
we have taken most of the videos that are common among
these baselines. As shown in Figure 4, the case of editing
"swan" to "yellow terosaur", this is mentioned by Fatezero
as their limitation in their paper. As shown, we are able
to successfully replace the "swan" to "yellow terosaur".
Additionally, we compared this with Text2Video-Zero as
well since this uses the ControlNet, hence, it has added
information to edit the videos, but it generates frames
that are not even close to the target prompt, instead, it
changes the colour of the wall to yellow. Similarly, in
Figure 5, we have compared our method against vid2vid-
zero for the input video and target prompt mentioned in
their zero shot results. The generated frames, as per their
code base, show the backside of the "Porsche car" while
moving forward, whereas in the input video, the Jeep is
moving forward and is front-facing. We showed that our
results are much better in terms of resemblance to input

(c) Source Prompt: Morning view over a farm. Target Prompt:
Sunset view over a farm
Figure 7: More Results: Demonstration of editing over fine-
grained structure, shape and color

and target prompts. Following [19, 33, 5, 31] we also
conducted the quantitative evaluation using the trained CLIP
[20] model. Specifically, we show the "Temporal" [5]
to measure the temporal consistency between consecutive
frames by measuring cosine similarity between all pairs of
consecutive frames. Another measure, "Edit Acc" [20, 31]
to measure the editing accuracy in the generated frames,
is calculated as the percentage of generated frames having
a higher similarity for the target prompt than the source
prompt. Additionally, we evaluated our method on two
user studies metrics (’Edit’ and ’Temporal’) are measured
to measure the editing quality of our system from the
perspective of the applicability of our method in terms of
usage in a real environment. Specifically, we measured

Method

CLIP Metrics ↑

User Study ↓

Temporal

Edit Acc

Temporal

Edit

Tune-A-Video
vid2vid-zero
FateZero
Pix2Video
Text2Video-Zero

Ours

0.934
0.951
0.954
0.912
0.959

0.971

0.738
0.696
0.894
0.701
0.902

0.915

2.79
2.71
1.89
2.60
1.81

1.78

2.73
2.69
2.52
1.98
1.77

1.31

Table 1: Quantitative evaluation: For both user study and
CLIP metrics INFUSION outperforms all the baselines in terms of
temporal consistency and per frame editing accuracy

Input

Ours

w/o f l

t -inject w/o att-inject w/o FUSION

Figure 8: Ablation Study of Feature Injection, Attention Injection
and Attention Fusion. Prompts used are Ps: "A silver jeep driving
down a curvy road in the countryside", Pe: "A Porsche car driving
down a curvy road in the countryside". Without any of these
components the foreground or background or both details are
missing from the edited video.

the rank of our proposed method for temporal consistency
(’Temporal’) across the frames in edited video and overall
frame-wise editing (’Edit’) for a given target prompt. We
asked 20 subjects to rank the editing method, with nine sets
of comparisons in each study. As shown in Table 1, our
proposed method INFUSION outperforms for all the CLIP
metrics, hence achieving the best temporal consistence and
better per-frame editing accuracy. Moreover, our method is
truly zero shot since we have not used any other pre-trained
diffusion other than Stable Diffusion v1.5[22] as opposed
to Fatezero, which uses the one-shot trained model for the
target prompt "A Porsche car driving down a curvy road in
the countryside". Apart from CLIP metrics, our method is
more reliable to put into real world editing since it earns
user preferences the best among all methods in both (Edit
and Temporal) aspects.

5.3. Ablation Study

Despite proving the effectiveness of INFUSION, in this
section we will present the ablation study (shown in Figure
8) of various components in our editing method to discuss
the importance of each and their contribution towards the

edited video.
INJECTION is studied in Figure 8 as shown in the third and
fourth columns. The column named "w/o f l
t -inject" is the
ablation study of feature injection, it depicts the complete
change in frames including both foreground (Porsche car)
and background (curvy road and countryside as in source
frames). Though, we wanted to change the structure of "jeep
→ Porsche car", but without feature injection it changes the
complete source layout/background as well, which is not a
desirable change. The column named "w/o att-inject" is the
ablation for attention injection. As shown, without attention
injection, the rest of the background is faded, however,
due to feature injection, the source layout/background are
retained ("curvy road and countryside"). Additionally,
due to feature injection, the target concept is highlighted
("Porsche car") but the remaining source layout is faded,
and hence it
the source
concepts on the highlighted target concepts, which is
proposed to be done with self-attention injection since it
can inject the source concepts while keeping the importance
of highlighted target concepts injected using differential
features.
ATTENTION FUSION is also studied in Figure 8, where
we have removed self attention fusion (shown in the fifth
column) as discussed in equation 9 but cross attention
mixing is present. The resulting frames show little or no
change, with some shape distortion in the front part of the
Jeep, as if the diffusion is trying to align the Jeep structure
with that of the car. As expected, the change injected using
differential feature and attention until S2 steps is wiped,
and the concepts that are highlighted also get wiped due to
continued diffusion steps without masking, and hence it will
generate a structure similar to the source.

is very much required to fill

5.4. MORE RESULTS: FLEXIBLE STRUCTURE, COLOR

AND STYLE

Our proposed method has shown decent results in editing
the structure, colour, and shape at finer details (Figures
7 and 6) with source content preserved. Specifically, as
shown in Figure 7a the source content contains lot of
cluttered red flowers, which are edited to white flowers (fine-
grained colour editing) with decent temporal consistency
and accuracy over the frames. Similarly, Figure 7b contains
a lot of snowball flowers, which are edited to "cherry
blossom" flowers (fine-grained structure and shape editing)
at all viewing angles demonstrated over frames. Figure 7c
demonstrated fine-grained structure editing from "morning"
view to "sunset" view with just deleting the sun and
associated rays over the farm and remaining everything
intact. Other results include style editing ranging from
cartoon to painting styles, as shown in Figure 6. Here, as
we see, the details like nails, pose, etc. of the woman are
preserved. More results will be added to the github page:
https://infusion-zero-edit.github.io/

Conclusion

In this work, we have presented the generalised zero-
shot text-based video editing framework with no additional
models like ControlNet[32] and with no training or fine-
tuning of the pre-trained image diffusion model. Only pre-
trained Stable Diffusion v1.5[22] is used for all the edited
videos without the need for any customised image diffusion.

References

[1] Omer Bar-Tal, Dolev Ofri-Amar, Rafail Fridman, Yoni
Kasten, and Tali Dekel. Text2live: Text-driven layered image
In European conference on computer
and video editing.
vision, pages 707–723. Springer, 2022.

[2] Dmitry Baranchuk, Ivan Rubachev, Andrey Voynov, Valentin
Khrulkov, and Artem Babenko. Label-efficient semantic
arXiv preprint
segmentation with diffusion models.
arXiv:2112.03126, 2021.

[3] Mingdeng Cao, Xintao Wang, Zhongang Qi, Ying Shan,
Xiaohu Qie, and Yinqiang Zheng. Masactrl: Tuning-free
mutual self-attention control for consistent image synthesis
and editing. arXiv preprint arXiv:2304.08465, 2023.

[4] Duygu Ceylan, Chun-Hao Paul Huang, and Niloy J Mitra.
arXiv

Pix2video: Video editing using image diffusion.
preprint arXiv:2303.12688, 2023.

[5] Patrick Esser,

Johnathan Chiu, Parmida Atighehchian,
Jonathan Granskog, and Anastasis Germanidis. Structure and
content-guided video synthesis with diffusion models. arXiv
preprint arXiv:2302.03011, 2023.

[6] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun.
Deep residual learning for image recognition. In Proceedings
of the IEEE conference on computer vision and pattern
recognition, pages 770–778, 2016.

[7] Amir Hertz, Ron Mokady, Jay Tenenbaum, Kfir Aberman,
Yael Pritch, and Daniel Cohen-Or.
Prompt-to-prompt
image editing with cross attention control. arXiv preprint
arXiv:2208.01626, 2022.

[8] Jonathan Ho, William Chan, Chitwan Saharia, Jay Whang,
Ruiqi Gao, Alexey Gritsenko, Diederik P Kingma, Ben
Poole, Mohammad Norouzi, David J Fleet, et al.
Imagen
video: High definition video generation with diffusion
models. arXiv preprint arXiv:2210.02303, 2022.

Advances

[9] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising
in neural

diffusion probabilistic models.
information processing systems, 33:6840–6851, 2020.
[10] Jonathan Ho, Chitwan Saharia, William Chan, David J Fleet,
Mohammad Norouzi, and Tim Salimans. Cascaded diffusion
models for high fidelity image generation. The Journal of
Machine Learning Research, 23(1):2249–2281, 2022.
[11] Levon Khachatryan, Andranik Movsisyan, Vahram
Tadevosyan, Roberto Henschel, Zhangyang Wang, Shant
Navasardyan, and Humphrey Shi. Text2video-zero: Text-
to-image diffusion models are zero-shot video generators.
arXiv preprint arXiv:2303.13439, 2023.

[12] Gwanghyun Kim, Taesung Kwon, and Jong Chul Ye.
Diffusionclip: Text-guided diffusion models for robust image
manipulation. In Proceedings of the IEEE/CVF Conference

on Computer Vision and Pattern Recognition, pages 2426–
2435, 2022.

[13] Junnan Li, Dongxu Li, Caiming Xiong, and Steven
Hoi.
Blip: Bootstrapping language-image pre-training
for unified vision-language understanding and generation.
In International Conference on Machine Learning, pages
12888–12900. PMLR, 2022.

[14] Shaoteng Liu, Yuechen Zhang, Wenbo Li, Zhe Lin, and Jiaya
Jia. Video-p2p: Video editing with cross-attention control.
arXiv preprint arXiv:2303.04761, 2023.

[15] Ron Mokady, Amir Hertz, Kfir Aberman, Yael Pritch,
and Daniel Cohen-Or. Null-text inversion for editing real
In Proceedings of
images using guided diffusion models.
the IEEE/CVF Conference on Computer Vision and Pattern
Recognition, pages 6038–6047, 2023.

[16] Alex Nichol, Prafulla Dhariwal, Aditya Ramesh, Pranav
Shyam, Pamela Mishkin, Bob McGrew, Ilya Sutskever, and
Mark Chen. Glide: Towards photorealistic image generation
and editing with text-guided diffusion models. arXiv preprint
arXiv:2112.10741, 2021.

Improved
[17] Alexander Quinn Nichol and Prafulla Dhariwal.
In International
denoising diffusion probabilistic models.
Conference on Machine Learning, pages 8162–8171. PMLR,
2021.

[18] Jordi Pont-Tuset, Federico Perazzi, Sergi Caelles, Pablo
Arbeláez, Alex Sorkine-Hornung, and Luc Van Gool. The
2017 davis challenge on video object segmentation. arXiv
preprint arXiv:1704.00675, 2017.

[19] Chenyang Qi, Xiaodong Cun, Yong Zhang, Chenyang Lei,
Xintao Wang, Ying Shan, and Qifeng Chen. Fatezero: Fusing
arXiv
attentions for zero-shot text-based video editing.
preprint arXiv:2303.09535, 2023.

[20] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya
Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry,
Amanda Askell, Pamela Mishkin,
Jack Clark, et al.
Learning transferable visual models from natural language
In International conference on machine
supervision.
learning, pages 8748–8763. PMLR, 2021.

[21] Aditya Ramesh, Prafulla Dhariwal, Alex Nichol, Casey
text-conditional
arXiv preprint

Chu,
image generation with clip latents.
arXiv:2204.06125, 2022.

and Mark Chen.

Hierarchical

[22] Robin Rombach, Andreas Blattmann, Dominik Lorenz,
Patrick Esser, and Björn Ommer. High-resolution image
In Proceedings of
synthesis with latent diffusion models.
the IEEE/CVF conference on computer vision and pattern
recognition, pages 10684–10695, 2022.

[23] Olaf Ronneberger, Philipp Fischer, and Thomas Brox. U-net:
Convolutional networks for biomedical image segmentation.
In Medical
Image Computing and Computer-Assisted
Intervention–MICCAI 2015: 18th International Conference,
Munich, Germany, October 5-9, 2015, Proceedings, Part III
18, pages 234–241. Springer, 2015.

[24] Chitwan Saharia, William Chan, Huiwen Chang, Chris Lee,
Jonathan Ho, Tim Salimans, David Fleet, and Mohammad
In
Norouzi. Palette:
ACM SIGGRAPH 2022 Conference Proceedings, pages 1–
10, 2022.

Image-to-image diffusion models.

[25] Chaehun Shin, Heeseung Kim, Che Hyun Lee, Sang-gil Lee,
and Sungroh Yoon. Edit-a-video: Single video editing with
object-aware consistency. arXiv preprint arXiv:2303.07945,
2023.

[26] Jiaming Song, Chenlin Meng, and Stefano Ermon. Denoising
diffusion implicit models. arXiv preprint arXiv:2010.02502,
2020.

[27] Raphael Tang, Akshat Pandey, Zhiying Jiang, Gefei Yang,
Karun Kumar, Jimmy Lin, and Ferhan Ture. What the daam:
arXiv
Interpreting stable diffusion using cross attention.
preprint arXiv:2210.04885, 2022.

[28] Narek Tumanyan, Michal Geyer, Shai Bagon, and Tali
Dekel.
Plug-and-play diffusion features for text-driven
image-to-image translation. In Proceedings of the IEEE/CVF
Conference on Computer Vision and Pattern Recognition,
pages 1921–1930, 2023.

[29] Ashish Vaswani, Noam Shazeer, Niki Parmar,

Jakob
Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and
Illia Polosukhin. Attention is all you need. Advances in
neural information processing systems, 30, 2017.

[30] Wen Wang, Kangyang Xie, Zide Liu, Hao Chen, Yue Cao,
Xinlong Wang, and Chunhua Shen. Zero-shot video editing
using off-the-shelf image diffusion models. arXiv preprint
arXiv:2303.17599, 2023.

[31] Jay Zhangjie Wu, Yixiao Ge, Xintao Wang, Weixian Lei,
Yuchao Gu, Wynne Hsu, Ying Shan, Xiaohu Qie, and
Mike Zheng Shou. Tune-a-video: One-shot tuning of image
diffusion models for text-to-video generation. arXiv preprint
arXiv:2212.11565, 2022.

[32] Lvmin Zhang and Maneesh Agrawala. Adding conditional
control to text-to-image diffusion models. arXiv preprint
arXiv:2302.05543, 2023.

[33] Min Zhao, Rongzhen Wang, Fan Bao, Chongxuan Li, and
Jun Zhu. Controlvideo: Adding conditional control for one
shot text-to-video editing. arXiv preprint arXiv:2305.17098,
2023.

