4
2
0
2

n
a
J

4

]

V
C
.
s
c
[

3
v
9
9
5
7
1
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

IEEE TRANS. ON MULTIMEDIA, VOL. XX, NO. XX, MARCH 2023

1

Zero-Shot Video Editing Using Off-The-Shelf
Image Diffusion Models

Wen Wang, Yan Jiang, Kangyang Xie, Zide Liu, Hao Chen, Yue Cao, Xinlong Wang, and Chunhua Shen

[Frame-wise Image Editing Result] A dog is walking on the ground, Van Gogh style

[Input Video] A dog is walking on the ground.

[Our Editing Result] A dog is walking on the ground, Van Gogh style

Fig. 1: Video editing using an off-the-shelf image diffusion model. The straightforward frame-wise image editing results in
severe flickering effects (first row). In contrast, our method achieves temporally-consistent editing results (third row).

Abstract—Large-scale text-to-image diffusion models achieve
unprecedented success in image generation and editing. However,
how to extend such success to video editing is unclear. Recent
initial attempts at video editing require significant text-to-video
data and computation resources for training, which is often
not accessible. In this work, we propose vid2vid-zero, a simple
yet effective method for zero-shot video editing. Our vid2vid-
zero leverages off-the-shelf image diffusion models, and doesn’t
require training on any video. At the core of our method is a
null-text inversion module for text-to-video alignment, a cross-
frame modeling module for temporal consistency, and a spatial
regularization module for fidelity to the original video. Without
any training, we leverage the dynamic nature of the attention
mechanism to enable bi-directional temporal modeling at test
time. Experiments and analyses show promising results in editing
attributes, subjects, places, etc., in real-world videos. Code is
made available at https://github.com/baaivision/vid2vid-zero.

Index Terms—Diffusion models, video editing, zero-shot, and

vision-language models.

Wen Wang, Kangyang Xie, Zide Liu, Hao Chen, and Chunhua
Shen are with Zhejiang University, China (e-mail: wwenxzy@zju.edu.cn
haochen.cad@zju.edu.cn).

Yan Jiang is with Harbin Engineering University, China (e-mail:

y.jiang@hrbeu.edu.cn).

Xinlong Wang is with Beijing Academy of Artificial Intelligence, Beijing
100085, China (e-mail: wangxinlong@baai.ac.cn). Yue Cao is an independent
researcher (e-mail: caoyue10@gmail.com).

Hao Chen is the corresponding author. First two authors contributed equally.
This work is supported by National Key R&D Program of China (No.

2022ZD0118700).

I. INTRODUCTION

T EXT-to-image diffusion models such as DALL·E 2 [1],

Imagen [2], and Stable Diffusion [3] are capable of
generating unprecedented diverse and realistic images with
complex objects and scenes, opening a new era of image
generation. As an important application, image editing built on
top of pre-trained diffusion models has also made significant
progress [4]–[8]. These methods allow users to edit the input
images through simple text prompts, and can achieve satisfying
alignment with the target prompt and fidelity to the original
image.

However, it is still unclear how to extend such success to the
video editing realm. Given the input video and text prompts,
the text-driven video editing algorithm is required to output
an edited video that satisfies (1) text-to-video alignment: the
generated edited video should be aligned to the description of
the text prompt; (2) fidelity to the original video: each frame
of the edited video should be consistent in content with the
corresponding frame of the original video; and (3) Quality:
the generated video should be temporal consistent and in high
quality.

Drawing on the success of the text-to-image diffusion
model, one way is to build video editing algorithms on top
of video diffusion models pre-trained on large-scale video
datasets [9], [10]. However, the training requires both sig-

 
 
 
 
 
 
IEEE TRANS. ON MULTIMEDIA, VOL. XX, NO. XX, MARCH 2023

2

nificant amounts of paired text-video data and computational
resources, which is often inaccessible. Instead, a recent work
Tune-A-Video [11] fine-tunes the pre-trained text-to-image
diffusion model on a single video for video synthesis. While
efficient in training, it still requires more than 70M parameters
per video for fine-tuning. In addition, few-shot training updates
the pre-trained weights and could lead to degradation in
generation quality.

Different from these methods, we aim at performing zero-
shot video editing using off-the-shelf image diffusion models,
without training on any video. While it may appear easy to
achieve video editing via frame-wise image editing techniques,
severe flickering occurs even with the content-preserving
DDIM inversion [12] and cross-attention guidance [4], as
shown in the first row in Fig. 1. The frame-wise image editing
produces temporal inconsistent results when alternating the
video style, due to the lack of temporal modeling.

To tackle this problem, we propose a simple yet effective
pipeline, termed vid2vid-zero, for zero-shot video editing. Our
method directly uses the pre-trained image diffusion models
and is completely training-free. Specifically, it contains three
major components, including a null-text inversion module for
text-to-video alignment, a spatial regularization module for
video-to-video fidelity, and a cross-frame modeling module for
temporal consistency. To achieve the balance between effective
training-free temporal modeling and reducing discrepancy to
the sampling process of the pre-trained text-to-image diffusion
model, a spatial-temporal attention module is proposed to
model bi-directional
time for
video editing. Without bells and whistles, our method shows
promising video editing results on real-world videos, as shown
in the third row in Fig. 1. Moreover, our vid2vid-zero can
be easily combined with the customized image generation
methods [13] to realize customized video editing,
thanks
to the zero-shot nature of our method. To summarize, the
contribution of this paper is listed as follows:

information at

temporal

test

• To our knowledge, we present the first zero-shot video
editing method that directly uses the pre-trained text-to-
image diffusion model, without any further training.
• We leverage the dynamic nature of the attention mecha-
nism and propose a simple yet effective dense spatial-
temporal attention module that achieves bi-directional
temporal modeling for video editing.

• Experiments and analyses show promising results in edit-
ing attributes, subjects, places, etc., in real-world videos.

II. RELATED WORK

A. Diffusion Models for Generation

With the powerful capability of approximating data distri-
bution, diffusion models have achieved unprecedented suc-
cess in the image generation domain [12], [14]–[16]. The
magical generation fidelity and diversity outperform previous
state-of-the-art generative models like Generative Adversarial
Networks (GANs)
[17]–[20]. Driven by pre-trained large
language models [21], [22], text-to-image diffusion models can
generate high fidelity images that are consistent with the text
description [1]–[3], [23].

Compared to image generation, video generation is a more
challenging problem due to its higher-dimensional complexity
and the lack of high-quality datasets [24]–[27]. Encouraged
by diffusion models’ superiority in modeling complex higher-
dimensional data and their success in image generation, recent
literature attempts to extend diffusion models to the video
generation task [2], [10], [11], [28]. As one of the pioneers,
Video Diffusion Models [28] design a new architecture using
3D U-Net [29] with factorized space-time attention [30]–[32]
for generating temporally-coherent results. Imagen Video [2]
further scales up the Video Diffusion Model to achieve photo-
realistic video generation. However, the difficulty of collecting
large-scale text-video datasets and the expensive computa-
tional overheads are not feasible for most researchers.

To this end, MagicVideo [33] optimizes the efficiency by
performing the diffusion process in the latent space. Lever-
aging a pre-trained text-to-image diffusion model, Make-
A-Video [34] performs video generation through a spatial-
temporal decoder trained only on unlabeled video data. Re-
cently, Tune-A-Video [11] proposes a one-shot fine-tuning
strategy on text-to-image pre-trained diffusion models for text-
to-video generation.

B. Diffusion Models for Editing

layout

Besides the great success made in image generation, text-
to-image diffusion models have also broken the dominance of
the previous state-of-the-art models [35]–[38] in text-driven
image editing [39]–[41]. Building on top of a pre-trained
text-to-image diffusion model, recent works [4]–[8] achieve
impressive performance in text-driven image editing. Based
on the key observation that the spatial layout and geometry
information of generated images are retained in the text-
image cross-attention map, Prompt-to-Prompt [7] achieves
a fine-grained control of the spatial
in the edited
image by directly manipulating the cross-attention maps in
the generating process. However, directly replacing the cross-
attention maps may limit the editing scope of various motion
changes. To tackle this problem, pix2pix-zero [8] applies
cross-attention guidance in generating process to ensure the
structural information stays close to the input image but still
has the flexibility to be changed under the guidance of the
input prompt. Furthermore, they propose to compute the edit
direction based on multiple sentences in the text embedding
space which allows for more robust and better performance in
text-driven image editing. With similar motivation, Plug-and-
Play [7] achieves the state-of-the-art text-driven image editing
performance with satisfying semantic and spatial correspon-
dence by replacing spatial features in generating process with
extracted corresponding counterparts of the input image.

While text-to-image diffusion models have made great suc-
cess in image editing, few explorations have been made for
extending them to the video editing realm. Dreamix [9] pio-
neers the application of a diffusion-based model for text-driven
video editing. They fine-tune the video diffusion model [28]
on both original videos and unordered frames set with a mixed
objective to improve the performance of motion edits and
temporal modeling. GEN-1 [10] achieves impressive video-
editing performance under the guidance of the input prompt

IEEE TRANS. ON MULTIMEDIA, VOL. XX, NO. XX, MARCH 2023

3

Fig. 2: Illustration of the proposed vid2vid-zero for zero-shot video editing. (a) Our framework first inverses the input video to
obtain the latent noise and null-text embedding, then use the inversion results to generate the edited video, under cross-attention
guidance. Temporal modeling is achieved by replacing self-attention in the original U-Net block (b) with the cross-frame
attention in (c) that shares the same model weights.

without fine-tuning on individual input videos. However, it
requires training a latent video diffusion model conditioned
on depth maps and input prompts to maintain the structure
consistency. Different from these methods that are built on top
of large-scale trained video diffusion models, we completely
bypass the requirements of expensive computational resources
and the significant amount of text-video training data, and
instead achieve zero-shot video editing using the off-the-shelf
image diffusion models.

Several concurrent works [42]–[45] also make attempts to
tackle the video editing problem. However, they either require
fine-tuning the image diffusion model on the input video [42],
[43] or rely on a video diffusion model to perform zero-shot
video editing [44]. Probably the most similar work to our
vid2vid-zero is Pix2Video [45], which relies on a pre-trained
structure-guided (e.g., depth) diffusion model and utilizes
features from the previous and the first edited frames to edit
the current frame. Differently, we do not assume the image
diffusion model is structure-guided and can take advantage of
the bi-directional temporal modeling for temporal consistency.

III. METHOD

In text-driven video editing, the user provides an input video
0 | i ∈ [1, F ](cid:9) with F frames, with the corresponding
X0 = (cid:8)xi
text description (source prompt) c, and then queries the video
editing algorithm with a target prompt ˆc to produce the
edited video. To tackle this problem, we propose a simple yet
effective method vid2vid-zero, that edits video in a zero-shot
manner using the publicly available text-to-image diffusion
model, as shown in Figure 2. Specifically, our method contains
three major components, a video inversion module for text-to-
video alignment (Sec. III-A), a spatial regularization module
for video-to-video fidelity (Sec. III-C), and a cross-frame
modeling module for temporal consistency (Sec. III-B).

Algorithm 1 vid2vid-zero algorithm

Input: X0: input video
c: source prompt
ˆc: target prompt
τnull, τM :

injection thresholds

▷ Real Video Inversion
(cid:8)X inv
t
{∅t}T

(cid:9)T
= DDIM-INV(X0)
t=1 = NULL-OPT((cid:8)X inv

t=1

t

(cid:9)T

t=1

, c)

▷ Computing reference cross-attention maps
XT ← X inv
T
for t = T...1 do

▷ null-text embedding is injected
zt, Mt ← ˆϵθ (Xt, t, c; ∅t)
Xt−1 = DDIM-SAMP(Xt, zt, t)

end for

▷ Editing with guidance
ˆXT ← X inv
T
for t = T...1 do

if t < τM then Mt ← ∅ ▷ without injection
if t < τnull then ∅t ← ∅
(cid:16) ˆXt, t, ˆc; ∅t, Mt
ˆzt, ← ˆϵθ
ˆXt−1 = DDIM-SAMP( ˆXt, ˆzt, t)

(cid:17)

end for
Output: ˆX0: edited video

A. Real Video Inversion

a) DDIM Inversion.: A common practice in image edit-
ing is to find the variables in the latent space that corresponds
to the image. Afterward, image editing can be achieved by
finding editing directions in the latent space. Motivated by
their success in image editing [8], [8], [46], we first inverse
each frame in the input video to the noise space, through
the commonly used deterministic inversion method, DDIM
inversion [12]. The inversion trajectory over T timesteps can
be denoted as (cid:8)X inv

(cid:9)T
t=1.

t

IEEE TRANS. ON MULTIMEDIA, VOL. XX, NO. XX, MARCH 2023

4

Fig. 3: Illustration of different attention mechanisms. The
query and keys are highlighted in red and blue, respectively.
H, W , and F represent
the height, width, and temporal
dimension of the input video.

b) Null-text Optimization.: Although using DDIM inver-
sion preserves the information of each frame in the video, the
obtained latent noise may not be aligned to the user-provided
text description c. In other words, when sampling with the
latent X inv
T and the source prompt, the reconstructed video may
be significantly different from the original video. To solve the
above problem, we resort to prompt-tuning [47] to learn a soft
text embedding that aligns with the video content. Although
more sophisticated methods in prompt-tuning can be used, we
find that optimizing the null-text embedding [46] can achieve
promising text-to-video alignment. Taking the DDIM inversion
trajectory (cid:8)X inv
(cid:9)T
t=1 and the source prompt c as input, the
optimized null-text embedding trajectory can be written as
{∅t}T
t=1. Specifically, the null-text embedding ∅t is updated
according to the following equation:
(cid:13)
(cid:13)X inv

(cid:0)X t, t, c; ∅t

t−1 − fθ

(1)

t

(cid:1)(cid:13)
2
2 ,
(cid:13)

min
∅t

where fθ denotes applying DDIM sampling on top of the noise
predicted by pre-trained image diffusion model ϵθ, X t is the
sampled latent code during null-text inversion. In practice,
we share the same null-text embedding for different video
frames,
information across
video frames.

in order to preserve consistent

B. Temporal Modeling

Temporal modeling is essential for video editing. The dy-
namic computation nature makes the attention mechanism a
suitable choice for temporal modeling at test time. To this end,
Sparse-Causal Attention [11] (SC-Attn) is recently proposed
to replace self-attention in pre-trained diffusion models, to
capture the causal temporal information required for video
generation. As shown in Fig. 3(b), it queries tokens in both
the previous and the first frames for temporal modeling.
is not optimal for the
While effective for generation,
video editing task, as bi-directional
temporal modeling is
necessary to ensure temporally-coherent video editing results.
An alternative choice for bi-directional temporal modeling is
the temporal-only attention [34], [48], as shown in Fig. 3(c).
However, it completely abandons spatial modeling, leading
to a significant discrepancy with the self-attention in pre-
trained image diffusion models (Fig. 3(a)). Our experiments
in Sec. IV-C indicate that this discrepancy leads to severe
degradation in editing performance.

it

To reach a trade-off between bi-directional temporal mod-
eling and alignment to the sampling process of the pre-trained

image diffusion model, we propose spatial-temporal attention
(ST-Attn) for video editing. As shown in Fig. 3(d), each
frame xi attends to all frames in the video. Specifically, query
features are computed from all spatial features in the query
frame xi while key and value features are computed from all
spatial features across all frames x1:T .

Mathematically, the query, key, and value in the proposed
ST-Attn can be written as: Q = W Qxi, K = W Kx1:T , and
V = W V x1:T , respectively. Here, W Q, W K, and W V are
the pre-trained projection weights in the self-attention layers,
and are shared by all tokens in different spatial and temporal
locations.

Attending both previous frames and future frames with
the proposed spatial-temporal attention provides bi-directional
temporal modeling capability, while querying with spatial
features across locations alleviates the discrepancy to the
sampling process of pre-trained image diffusion models.

As shown in Fig. 2(c), we replace the pre-trained self-
attention modules with cross-frame attention that shares ex-
actly the same weights. In practice, We find that using ST-
Attn at the beginning of the down-sampling, middle, and up-
sampling block, and replacing the other self-attention layers
with SC-Attn already works well for bi-directional temporal
modeling. Besides, the original 2D residual block is inflated
to 3D by copying the weights to each frame, to enable the
inference on video inputs. We denote the model with updated
U-Net blocks as ˆϵθ.

C. Spatial Regularization

Maintaining fidelity to the original input video is an impor-
tant aspect of the video editing task. To this end, we introduce
spatial regularization to the editing process. The video inver-
sion in Sec. III-A can largely ensure the reconstruction of the
original video when sampling with the inversion results and
the source prompt. And the cross-attn maps generated during
reconstruction contain the spatial information of the original
video [4]. For this reason, we can use the cross-attention maps
as a spatial regularization and force the model to focus on the
prompt-related areas via attention map injection. Formally, the
noise prediction process can be written as:
(cid:17)
(cid:16) ˆXt, t, ˆc; ∅t, Mt

ˆzt = ˆϵθ

(2)

,

where Mt is the attention mask produced during the recon-
struction of the input video. Here, we use ϵθ (· ; ∅t, Mt) to
denote the denoising steps with injected cross-attention map
Mt and null-text embedding ∅t. Thanks to our zero-shot
temporal modeling methods in Sec. III-B, the guidance cross-
thus preventing sudden
attention mask is temporal-aware,
changes in cross-attention maps over different frames.

IV. EXPERIMENTS

A. Implementation Details

In experiments, we implement our method on top of the
latent diffusion models [3] and use the publicly available
Stable Diffusion model weights1 by default. More results with

1https://huggingface.co/CompVis/stable-diffusion-v1-4

(c) Temporal-Only(a) Spatial-Only(b) Sparse-Causal (d) Spatial-TemporalWWHFHFHFWWHFIEEE TRANS. ON MULTIMEDIA, VOL. XX, NO. XX, MARCH 2023

5

[Input Video] A man is running.

A man is running, anime style.

An old man is running on the beach.

Stephen Curry is running in Time Square.

[Input Video] A car is moving on the road.

A car is moving on the snow .

A jeep car is moving on the road.

A jeep car is moving in the desert .

Fig. 4: Videos editing results from various input videos and prompts. Our vid2vid-zero generates temporal consistent videos
that align with the semantics of text prompts and faithfully to the original video.

IEEE TRANS. ON MULTIMEDIA, VOL. XX, NO. XX, MARCH 2023

6

different text-to-image diffusion model weights are presented
in the Appendix. Following Tune-A-Video [11], each video
contains 8 frames in 512×512 resolution by default. During
inference, we use DDIM sampler [12] with 50 steps and
classifier-free guidance [49] with a guidance scale of 7.5. For
null-text inversion, we follow the hyper-parameters in [46],
except that we set the inner step as 1, which we found already
works well. The cross-attention injection threshold and the
null-text embedding injection threshold are set as 0.8 and 0.5,
respectively.

B. Main Results

We showcase the effectiveness of our zero-shot video
editing method in Fig. 4. Specifically,
two sets of video
examples are included, whose text descriptions are “a man
is running” and “A car is moving on the road”, respectively.
More demonstrations are provided in the Appendix.

a) Editing Style.: The style of a video is reflected by the
global spatial and temporal characteristics of the video. In the
2nd row in Fig. 4, we add “anime style” to the input video.
As can be seen, our method is capable of transforming all
frames in the video to the target style, without alternating the
semantics of the original video.

b) Editing Attributes.: In the 3rd and 7th rows in Fig. 4,
we demonstrate the ability of vid2vid-zero to edit attributes.
For example,
turning a young man into an old man and
changing the model of the car. As can be seen, the edits are
highly consistent with the target prompt. What’s more, they
also maintain the other attributes of the original video, like the
color and the pose of the car in the 7th row.

c) Editing Background.: Rows 3, 4, 6, and 7 of Fig. 4
show the results of vid2vid-zero on editing background. As
can be seen, it successfully turns the backgrounds to beach,
complex urban street scenes, and the desert. These results
demonstrate the ability of vid2vid-zero to retain the generative
power of the pre-trained Stable-Diffusion, enabling creative
video editing creations in a zero-shot manner. we found that
when editing the background, the model will also change
accordingly to make the overall effect more realistic. As row
6 in Fig. 4, when changing the prompt to “A car is moving
on the snow”, the model also adds snow on the top of the car
according to the scene.

d) Replacing Subjects.: To demonstrate the effectiveness
of our method on editing subjects, we turn the man into
Stephen Curry in the 4th row of Fig. 4, and replace the horse
with the dog in the 4th row of Fig. 6. As can be seen, our
editing results not only align well with the text description
but also maintain fidelity to the original videos. What’s more,
our method can edit multiple properties at the same time, for
example, replacing subjects (replacing the man with Curry)
and editing background (changing the background to Time
Square) at the same time.

C. Analysis

a) Ablations on Each Module.: We conduct ablation
studies by isolating each component in vid2vid-zero, as shown
in the 2nd to 4th row in Fig. 5. We have the following

A jeep car is moving on the road.

A Porsche car is moving in the desert .

[Same prompt. Ablations on temporal modeling]

t
u
p
n
I

o
e
d
i
V

o
/
w

o
/
w

l
a
r
o
p
m
e
t

g
e
r

l
a
i
t
a
p
s

o
/
w

v
n
i
-
l
l
u
n

s
r
u
o

l
e
d
o
m

l
l
u
f

o
/
w

n
t
t
a
-
t
s

y
l
n
o
-
p
m
e
t

n
t
t
a

Fig. 5: Ablations on the effectiveness of each component in
vid2vid-zero (2nd ∼ 5th row), and the temporal modeling
design (6th ∼ 7th row).

observation. Firstly, without the proposed temporal modeling,
both the foreground car and the background mountain become
inconsistent over time. Secondly, without spatial attention
guidance, the edited video became less faithful to the input
video. For example, the color of the car changes, and the
background trees are missing. Thirdly, without null-text in-
version, the background mountain and trees become blurry,
since the optimized null-text embedding contains fine-grained
details that align with the input video. Lastly, the above three
components are complementary to each other, and combining
them together gives rise to the best video editing result.

b) Ablations on Temporal Attention Modeling.: Effective
temporal modeling is the key to achieving zero-shot video
editing. To this end, we perform further ablation experiments
on the temporal modeling design. First, we consider removing
the dense spatial-temporal attention that enables bidirectional
temporal modeling and replacing it with Sparse-Causal Atten-
tion. As shown in the 6th row of Fig. 5, the car in the first few
frames of the video is deformed. This is mainly because SC-

IEEE TRANS. ON MULTIMEDIA, VOL. XX, NO. XX, MARCH 2023

7

A horse is running on the beach.

A dog is running on the beach.

t
u
p
n
I

P
n
P

V
A
T

s
r
u
O

Fig. 6: Comparison to other methods. Our vid2vid-zero
achieves both temporal consistency and fidelity to the input
video.

Fig. 7: Visualization of the spatial-temporal attention. See
Fig. 4 for the input and edited videos. The query is located
near the right car light area in the third frame, highlighted by
a white box.

Attention over-emphasizes the previous frames of the video,
and the editing errors in the first few video frames propagate to
the subsequent frames, leading to serious artifacts. Besides, we
also present the results of replacing Dense-attn with Temporal-
only Attention, which only focuses on temporal modeling
while ignoring other spatial locations. As can be seen in the
last row of Fig. 5, Temporal-only Attention can also alleviate
the error propagation caused by the first few frames. However,
it has a large gap compared with the pre-training self-attn,
which on contrary only focuses on spatial location. As a result,
there is a large distribution gap between the edited video
frames and the output space of the pre-training text-to-image
diffusion model, as indicated by the blurry video frames.

c) Spatial-Temporal Attention Visualization.: To gain a
better understanding of the behavior of the proposed dense
spatial-temporal attention, we visualize the attention maps in

Fig. 8: Quantitative results. User preference studies compared
to TAV and PnP are shown in the first and second columns,
respectively. CLIP score and frame consistency are presented
in the third column.

Fig. 7. The target prompt is “A jeep car is moving in the
desert”, and the corresponding input video and edited video
are shown in Fig. 4. The query is located at the right car
light region in the third frame, highlighted by the white box.
As can be seen, it successfully attends the car light areas
in both previous and future frames, which demonstrates the
effectiveness of our method in capturing bidirectional temporal
and spatial information.

D. Comparison

a) Compared Methods.: Tune-A-Video (TAV) [11] real-
izes video generation via fine-tuning a pre-trained text-to-
image diffusion model on a single video, and has shown
potential applications in subject
replacement, background
change, attribute modification, and style transfer. Plug-and-
Play (PnP) [7] is a state-of-the-art image editing method,
which achieves high-quality image editing via feature replace-
ment. We use PnP to edit the input video frame-by-frame and
concatenate them to obtain the edited video.

b) Qualitative Comparison.: The results of different
methods on editing subjects are shown in Fig 6. As can be
seen, each frame produced by PnP shares similar poses to the
corresponding input frame. However, it suffers from flickering
effects like the sudden appearance of white bands in the first
column and the deformation and repeated tails in the 2nd and
3rd columns. On the contrary, TAV is able to achieve relatively
better temporal consistency, thanks to its temporal modeling
and one-shot tuning. However, the pose and the motion in the
edited video are not faithful to the original video. Our method
can take the best of both worlds, and successfully turn the
horse into a dog while maintaining both temporal consistency
and faithfulness to the input video.

c) Quantitative Comparison.: (a) User Preference. Fol-
lowing [11], [34], we conduct user preference studies on 32
videos to compare our method with TAV and PnP, respectively.
The users are asked to select editing better results based on
(1) quality, (2) text-to-video alignment, and (3) fidelity to
the original video. The results are shown in the first two
columns in Fig. 8. As can be seen, we achieve higher scores

IEEE TRANS. ON MULTIMEDIA, VOL. XX, NO. XX, MARCH 2023

8

Fig. 9: Applications on customized video editing. The images of customized characters are shown on the left, while the input
and edited videos and shown on the right.

in all three indicators when compared to PnP and TAV. (b)
CLIP score [10], [50] measures text-to-video alignment by
computing the similarity between the target prompt and the
edited videos. As can be seen in the third column in Fig. 8, our
method obtains an on-par CLIP score to that of TAV finetuned
on the input video. We should note that the automatic evalu-
ation metrics like CLIP score are not always consistent with
human perception [9], and should only be used as an imperfect
score for reference. (c) Frame consistency [10] measures the
consistency of the generated video. We follow [10] to calculate
the cosine feature similarity of consecutive frame pairs, based
on their CLIP embedding, and take the average result as the
score. As can be seen in the third column of Fig. 8, our
method obtains the best score in these three methods, which
demonstrates the superiority of our method in maintaining
temporal consistency.

E. Applications on Customized Video Editing

In this section, we extend vid2vid-zero to the task of
customized video editing. Customized video editing aims to
replace objects in a video with objects of specific identity that

are of interest to the user. Benefiting from our use of existing
image diffusion models for video editing, we can directly
realize customized video editing using customized image
generation models. Specifically, we use DreamBooth [13] to
fine-tune the input customized character images and use the
resulting model for video customization editing. For compar-
ison, we extend the same approach to TAV [11], i.e., we use
the same customized image generation model to fine-tune the
single input video and perform customized video editing with
the trained model.

The results are shown in Fig. 9. It can be seen that vid2vid-
zero can replace the foreground object with a customized
object of interest, e.g., replacing a cow with an orange cat
shown on the left side, or replacing a rabbit with a dog shown
on the left side. While TAV is also able to preserve the identity
of the customized objects to some extent, it faces several
artifacts, such as the cat’s tail repeating itself and the dog’s
color changing (from yellow to black). We speculate that this is
because TAV fine-tunes the customized image model, resulting
in the loss of the identity information. In contrast, our vid2vid-
zero avoids the above problems and achieves better customized

IEEE TRANS. ON MULTIMEDIA, VOL. XX, NO. XX, MARCH 2023

9

editing results.

V. CONCLUSION AND DISCUSSION
In this paper, we propose vid2vid-zero, a method that
achieves zero-shot video editing using off-the-shelf image
diffusion models, without training on any video data. We
leverage the dynamic nature of the attention mechanism to
enable effective test-time temporal modeling. Experiments
show that vid2vid-zero preserves the creativity of the image
diffusion model and can obtain high-quality, text-aligned, and
faithful video editing results. With the rapid development of
generative models, we hope to bring novel insights into the
applications of these models.

it may inherit

Limitations. Since our method directly uses the pre-trained
the
weights of the image diffusion model,
limitations of the off-the-shelf image generation model. For
example, our method lacks temporal and motion priors, be-
cause the off-the-shelf image diffusion model is not trained on
any video data. As a result, it cannot be directly used to edit
actions in videos, as reflected by our inability to effectively
edit verbs in the source prompts.

REFERENCES

[1] A. Ramesh, P. Dhariwal, A. Nichol, C. Chu, and M. Chen, “Hierarchical
text-conditional image generation with clip latents,” 2022. [Online].
Available: https://arxiv.org/abs/2204.06125

[2] C. Saharia, W. Chan, S. Saxena, L. Li, J. Whang, E. Denton, S. K. S.
Ghasemipour, B. K. Ayan, S. S. Mahdavi, R. G. Lopes, T. Salimans,
J. Ho, D. J. Fleet, and M. Norouzi, “Photorealistic text-to-image
diffusion models with deep language understanding,” 2022. [Online].
Available: https://arxiv.org/abs/2205.11487

[3] R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer, “High-
resolution image synthesis with latent diffusion models,” in CVPR, 2022,
pp. 10 684–10 695.

[4] A. Hertz, R. Mokady, J. Tenenbaum, K. Aberman, Y. Pritch, and
D. Cohen-Or, “Prompt-to-prompt image editing with cross attention
control,” arXiv preprint arXiv:2208.01626, 2022.

[5] G. Couairon, J. Verbeek, H. Schwenk, and M. Cord, “Diffedit: Diffusion-
based semantic image editing with mask guidance,” arXiv preprint
arXiv:2210.11427, 2022.

[6] B. Kawar, S. Zada, O. Lang, O. Tov, H. Chang, T. Dekel, I. Mosseri, and
M. Irani, “Imagic: Text-based real image editing with diffusion models,”
arXiv preprint arXiv:2210.09276, 2022.

[7] N. Tumanyan, M. Geyer, S. Bagon, and T. Dekel, “Plug-and-play
diffusion features for text-driven image-to-image translation,” arXiv
preprint arXiv:2211.12572, 2022.

[8] G. Parmar, K. K. Singh, R. Zhang, Y. Li, J. Lu, and J.-Y. Zhu, “Zero-shot
image-to-image translation,” arXiv preprint arXiv:2302.03027, 2023.
[9] E. Molad, E. Horwitz, D. Valevski, A. R. Acha, Y. Matias, Y. Pritch,
Y. Leviathan, and Y. Hoshen, “Dreamix: Video diffusion models are
general video editors,” arXiv preprint arXiv:2302.01329, 2023.

[10] P. Esser, J. Chiu, P. Atighehchian, J. Granskog, and A. Germanidis,
“Structure and content-guided video synthesis with diffusion models,”
arXiv preprint arXiv:2302.03011, 2023.

[11] J. Z. Wu, Y. Ge, X. Wang, W. Lei, Y. Gu, W. Hsu, Y. Shan, X. Qie, and
M. Z. Shou, “Tune-a-video: One-shot tuning of image diffusion models
for text-to-video generation,” arXiv preprint arXiv:2212.11565, 2022.

[12] J. Song, C. Meng, and S. Ermon, “Denoising diffusion implicit models,”

arXiv preprint arXiv:2010.02502, 2020.

[13] N. Ruiz, Y. Li, V. Jampani, Y. Pritch, M. Rubinstein, and K. Aberman,
“Dreambooth: Fine tuning text-to-image diffusion models for subject-
driven generation,” arXiv preprint arXiv:2208.12242, 2022.

[14] J. Ho, A. Jain, and P. Abbeel, “Denoising diffusion probabilistic
models,” 2020. [Online]. Available: https://arxiv.org/abs/2006.11239
[15] Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon,
and B. Poole, “Score-based generative modeling through stochastic
differential equations,” in International Conference on Learning
Representations, 2021.
[Online]. Available: https://openreview.net/
forum?id=PxTIG12RRHS

[16] Y. Song and S. Ermon, “Improved techniques for training score-based
generative models,” in Advances in Neural Information Processing Sys-
tems 33: Annual Conference on Neural Information Processing Systems
2020, NeurIPS 2020, December 6-12, 2020, virtual, H. Larochelle,
M. Ranzato, R. Hadsell, M. Balcan, and H. Lin, Eds., 2020.

[17] T. Karras, S. Laine, M. Aittala, J. Hellsten, J. Lehtinen, and T. Aila,
“Analyzing and improving the image quality of StyleGAN,” in Proc.
CVPR, 2020.

[18] P. Dhariwal and A. Nichol, “Diffusion models beat gans on image
synthesis,” Advances in Neural Information Processing Systems, vol. 34,
pp. 8780–8794, 2021.

[19] C. Saharia, W. Chan, H. Chang, C. Lee, J. Ho, T. Salimans, D. Fleet,
and M. Norouzi, “Palette: Image-to-image diffusion models,” in ACM
SIGGRAPH 2022 Conference Proceedings, 2022, pp. 1–10.

[20] D. Kingma, T. Salimans, B. Poole, and J. Ho, “Variational diffusion
models,” Advances in neural information processing systems, vol. 34,
pp. 21 696–21 707, 2021.

[21] A. Radford,

J. W. Kim, C. Hallacy, A. Ramesh, G. Goh,
S. Agarwal, G. Sastry, A. Askell, P. Mishkin, J. Clark, G. Krueger, and
I. Sutskever, “Learning transferable visual models from natural language
supervision,” 2021. [Online]. Available: https://arxiv.org/abs/2103.00020
[22] C. Raffel, N. Shazeer, A. Roberts, K. Lee, S. Narang, M. Matena,
Y. Zhou, W. Li, and P. J. Liu, “Exploring the limits of transfer
learning with a unified text-to-text transformer,” The Journal of Machine
Learning Research, vol. 21, no. 1, pp. 5485–5551, 2020.

[23] A. Ramesh, M. Pavlov, G. Goh, S. Gray, C. Voss, A. Radford,
M. Chen, and I. Sutskever, “Zero-shot text-to-image generation,” in
ICML. PMLR, 2021, pp. 8821–8831.

[24] R. Villegas, M. Babaeizadeh, P.-J. Kindermans, H. Moraldo, H. Zhang,
M. T. Saffar, S. Castro, J. Kunze, and D. Erhan, “Phenaki: Variable
length video generation from open domain textual description,” arXiv
preprint arXiv:2210.02399, 2022.

[25] W. Hong, M. Ding, W. Zheng, X. Liu, and J. Tang, “Cogvideo: Large-
scale pretraining for text-to-video generation via transformers,” arXiv
preprint arXiv:2205.15868, 2022.

[26] C. Wu, L. Huang, Q. Zhang, B. Li, L. Ji, F. Yang, G. Sapiro, and
N. Duan, “Godiva: Generating open-domain videos from natural de-
scriptions,” arXiv preprint arXiv:2104.14806, 2021.

[27] C. Wu, J. Liang, L. Ji, F. Yang, Y. Fang, D. Jiang, and N. Duan,
“N ¨Uwa: Visual synthesis pre-training for neural visual world creation,”
2021. [Online]. Available: https://arxiv.org/abs/2111.12417

[28] J. Ho, T. Salimans, A. Gritsenko, W. Chan, M. Norouzi, and D. J. Fleet,

[29]

“Video diffusion models,” arXiv:2204.03458, 2022.
¨O. C¸ ic¸ek, A. Abdulkadir, S. S. Lienkamp, T. Brox, and O. Ron-
neberger, “3d u-net:
learning dense volumetric segmentation from
sparse annotation,” in Medical Image Computing and Computer-Assisted
Intervention–MICCAI 2016: 19th International Conference, Athens,
Greece, October 17-21, 2016, Proceedings, Part II 19. Springer, 2016,
pp. 424–432.

[30] A. Arnab, M. Dehghani, G. Heigold, C. Sun, M. Luˇci´c, and C. Schmid,
“Vivit: A video vision transformer,” in Proceedings of the IEEE/CVF
international conference on computer vision, 2021, pp. 6836–6846.
[31] J. Ho, N. Kalchbrenner, D. Weissenborn, and T. Salimans, “Ax-
transformers,” arXiv preprint

attention in multidimensional

ial
arXiv:1912.12180, 2019.

[32] G. Bertasius, H. Wang, and L. Torresani, “Is space-time attention all
you need for video understanding?” in ICML, vol. 2, no. 3, 2021, p. 4.
[33] D. Zhou, W. Wang, H. Yan, W. Lv, Y. Zhu, and J. Feng, “Magicvideo:
Efficient video generation with latent diffusion models,” arXiv preprint
arXiv:2211.11018, 2022.

[34] U. Singer, A. Polyak, T. Hayes, X. Yin, J. An, S. Zhang, Q. Hu, H. Yang,
O. Ashual, O. Gafni et al., “Make-a-video: Text-to-video generation
without text-video data,” arXiv preprint arXiv:2209.14792, 2022.
[35] H. Ling, K. Kreis, D. Li, S. W. Kim, A. Torralba, and S. Fidler, “Editgan:
High-precision semantic image editing,” Advances in Neural Information
Processing Systems, vol. 34, pp. 16 331–16 345, 2021.

[36] Y. Jing, Y. Liu, Y. Yang, Z. Feng, Y. Yu, D. Tao, and M. Song,
“Stroke controllable fast style transfer with adaptive receptive fields,” in
Proceedings of the European Conference on Computer Vision (ECCV),
2018, pp. 238–254.

[37] Y. Jing, X. Liu, Y. Ding, X. Wang, E. Ding, M. Song, and S. Wen, “Dy-
namic instance normalization for arbitrary style transfer,” in Proceedings
of the AAAI Conference on Artificial Intelligence, vol. 34, no. 04, 2020,
pp. 4369–4376.

[38] Y. Jing, Y. Mao, Y. Yang, Y. Zhan, M. Song, X. Wang, and D. Tao,
“Learning graph neural networks for image style transfer,” in Computer

IEEE TRANS. ON MULTIMEDIA, VOL. XX, NO. XX, MARCH 2023

10

Vision–ECCV 2022: 17th European Conference, Tel Aviv, Israel, October
23–27, 2022, Proceedings, Part VII. Springer, 2022, pp. 111–128.
[39] Y. Alaluf, O. Patashnik, and D. Cohen-Or, “Restyle: A residual-
based stylegan encoder via iterative refinement,” in Proceedings of the
IEEE/CVF International Conference on Computer Vision, 2021, pp.
6711–6720.

[40] O. Tov, Y. Alaluf, Y. Nitzan, O. Patashnik, and D. Cohen-Or, “Designing
an encoder for stylegan image manipulation,” ACM Transactions on
Graphics (TOG), vol. 40, no. 4, pp. 1–14, 2021.

[41] E. Richardson, Y. Alaluf, O. Patashnik, Y. Nitzan, Y. Azar, S. Shapiro,
and D. Cohen-Or, “Encoding in style: a stylegan encoder for image-
to-image translation,” in Proceedings of the IEEE/CVF conference on
computer vision and pattern recognition, 2021, pp. 2287–2296.
[42] S. Liu, Y. Zhang, W. Li, Z. Lin, and J. Jia, “Video-p2p: Video editing

with cross-attention control,” arXiv preprint arXiv:2303.04761, 2023.

[43] C. Shin, H. Kim, C. H. Lee, S.-g. Lee, and S. Yoon, “Edit-a-video:
Single video editing with object-aware consistency,” arXiv preprint
arXiv:2303.07945, 2023.

[44] C. Qi, X. Cun, Y. Zhang, C. Lei, X. Wang, Y. Shan, and Q. Chen,
“Fatezero: Fusing attentions for zero-shot text-based video editing,”
arXiv preprint arXiv:2303.09535, 2023.

[45] D. Ceylan, C.-H. P. Huang, and N. J. Mitra, “Pix2video: Video editing
using image diffusion,” arXiv preprint arXiv:2303.12688, 2023.
[46] R. Mokady, A. Hertz, K. Aberman, Y. Pritch, and D. Cohen-Or, “Null-
text inversion for editing real images using guided diffusion models,”
arXiv preprint arXiv:2211.09794, 2022.

[47] P. Liu, W. Yuan, J. Fu, Z. Jiang, H. Hayashi, and G. Neubig, “Pre-
train, prompt, and predict: A systematic survey of prompting methods
in natural language processing,” ACM Computing Surveys, vol. 55, no. 9,
pp. 1–35, 2023.

[48] W. Hong, M. Ding, W. Zheng, X. Liu, and J. Tang, “Cogvideo:
Large-scale pretraining for text-to-video generation via transformers,”
2022. [Online]. Available: https://arxiv.org/abs/2205.15868

[49] J. Ho and T. Salimans, “Classifier-free diffusion guidance,” arXiv

preprint arXiv:2207.12598, 2022.

[50] J. Hessel, A. Holtzman, M. Forbes, R. L. Bras, and Y. Choi, “Clipscore:
A reference-free evaluation metric for image captioning,” arXiv preprint
arXiv:2104.08718, 2021.

