FED-NeRF: Achieve High 3D Consistency and Temporal Coherence for
F ace Video E diting on D ynamic NeRF

Hao Zhang
HKUST
hzhangcc@connect.ust.hk

Yu-Wing Tai
Dartmouth College
yu-wing.tai@dartmouth.edu

Chi-Keung Tang
HKUST
cktang@cs.ust.hk

4
2
0
2

n
a
J

5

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
1
6
2
0
.
1
0
4
2
:
v
i
X
r
a

Figure 1. Face video Editing results. Editing prompts are “Wear a pair of glasses” and “Curly hair”. Every frame within the output
sequence is rendered via the dynamic NeRF, which is precisely controlled by the estimated 3D facial geometry. Furthermore, the other 3D
views effectively showcase the consistency of the dynamic NeRF.

Abstract

The success of the GAN-NeRF structure has enabled face
editing on NeRF to maintain 3D view consistency. How-
ever, achieving simultaneously multi-view consistency and
temporal coherence while editing video sequences remains
a formidable challenge. This paper proposes a novel face
video editing architecture built upon the dynamic face GAN-
NeRF structure, which effectively utilizes video sequences
to restore the latent code and 3D face geometry. By edit-
ing the latent code, multi-view consistent editing on the face
can be ensured, as validated by multiview stereo reconstruc-
tion on the resulting edited images in our dynamic NeRF.
As the estimation of face geometries occurs on a frame-

by-frame basis, this may introduce a jittering issue. We
propose a stabilizer that maintains temporal coherence by
preserving smooth changes of face expressions in consec-
utive frames. Quantitative and qualitative analyses reveal
that our method, as the pioneering 4D face video editor,
achieves state-of-the-art performance in comparison to ex-
isting 2D or 3D-based approaches independently address-
ing identity and motion. Codes will be released.

1. Introduction

Realistic human face synthesis and editing have constituted
a prominent research area with their vast range of applica-

 
 
 
 
 
 
tions. Previous research employed subspace deformation or
face morphing techniques [6, 41, 51] to achieve expression
transfer and reenactment with impressive results. However,
these methods were limited to blending existing faces and
were unable to add substantially new or alter facial features
realistically while preserving identity. With the debut of
Generative Adversarial Networks (GANs) [10], the latent
space of GANs, which possesses desirable properties such
as perceptual path length and linear separability as elab-
orated in [13], have been employed to make face editing
more flexible and versatile. Several recent studies, includ-
ing [26, 37, 46], have demonstrated how to edit a face im-
age in GAN’s latent space.

When editing a face in a video, possibly captured in the
wild, it is crucial to ensure temporal coherence and 3D view
consistency. To achieve temporal coherence, researchers
in [1, 12, 43, 49, 52] have extended image editing to video
editing by adding constraints between consecutive frames.
Meanwhile, to ensure 3D view consistency while editing
face features, researchers in [38, 39, 54] have leveraged the
GAN-NeRF structure [4, 23, 33]. However, these meth-
ods are unable to simultaneously and robustly guarantee 3D
view consistency and temporal coherence.

Thus it is quite imperative to elevate the editing process
to a 4D space to achieve spatio-temporal coherence. Dy-
namic NeRF encompasses two desirable mechanisms in this
regard: the first consists of a canonical space and a defor-
mation space as outlined in various studies [24, 25, 27, 28],
while the second involves conditioning the original neural
radiance fields on time-related variables [44, 47, 56]. To
attain better disentanglement of shape and motion, the first
mechanism is adopted into our dynamic NeRF representa-
tion. In order to leverage the inherent editability within the
latent space, the GAN-NeRF model incorporating the first
mechanism [45, 48] emerges as a better option. Notably,
the study by [48] uses the FLAME model [20] to represent
the geometry of the deformation field, which offers higher
expressiveness compared to 3DMM [2] used in [45].

The studies in [45, 48] proposed a structure for animating
a talking head using a given latent code and a sequence of
continuous expression codes. However, in video cases, ob-
taining the ground truth latent and expression codes remains
challenging. Although GAN-inversion methods can gener-
ate the latent code given the estimated expression codes pro-
vided by off-the-shelf expression estimators [7, 9, 42], the
resulting edited video may not achieve satisfactory perfor-
mance due to inaccuracies accumulated during the estima-
tion process.

To address editable dynamic face NeRF with the above
issues, we introduce FED-NeRF, a novel face video editing
architecture that thoroughly utilizes the information embed-
ded in video sequences to restore the latent code of GAN-
NeRF space, and the sequences of expression codes for each

frame as well. To accurately restore the latent code, we
first extract w+ features using an encoder based on [53] as
the backbone for different frames. Next, we apply a cross-
attention layer to these w+ features to aggregate them into a
single w+ output. To predict sequences of expression codes,
we modify the FLAME encoder of EMOCA [7] and incor-
porate it into the Omniavatar backbone [48] as the FLAME
estimator during the training process. Since FLAME con-
trols are estimated on a frame-by-frame basis, we introduce
an algorithm that leverages the differentiability of the Cat-
mull–Rom spline to stabilize the sequence of FLAME con-
trols. Together with the edited w+ by our modified Latent
mapper, the edited video sequences can be produced.
In
summary, our main technical contributions are:
• We propose a latent code estimator that utilizes multi-
frames as input and predicts accurate w+ values that are
applicable across a wide range of 3D views and face ex-
pressions.

• We propose a 3D face geometry estimator that accurately
extracts face shape, expressions, and neck rotations from
video sequences.

• We propose an algorithm that can effectively stabilize the
transition of face geometry between consecutive frames.
• We modify the Latent mapper introduced by StyleClip
[26] to enable its seamless integration with the Omnia-
vatar backbone. [48].

Consequently, with our new technical contributions, casual
users can easily edit facial features and expressions within
a large range using simple prompts, while preserving the
face’s identity and the rest of the given video, producing
natural video results using the proposed editable 4D face
NeRF. Moreover, as 3D consistency is naturally guaranteed,
where the edited images can be immediately in used multi-
view stereo for 3D face reconstruction. See Figure 1.

2. Related Work

Video Editing in 2D space Generative Adversarial Net-
works (GANs) [10] contribute to arguably the first break-
through in contemporary 2D image generative methods,
among which StyleGAN [13] and its variants [15, 17] stand
out due to their expressive and well-disentangled latent
spaces. Editing a single image via the latent space has been
analyzed and shown to be successful in [26] and [46]. The
straightforward approach [43] for editing a video is frame-
by-frame processing in the same editing direction in the la-
tent space. However, the same editing step cannot guaran-
tee coherence among frames across all the given features,
especially for high-frequency facial textures such as beard,
mustache, hair, etc. To enhance the temporal coherence and
avoid shape distortions between frames, in [12] the Style-
GAN2 [15] latent vectors of human face video frames are
disentangled to decouple the appearance, shape, expression,
In [50] learning a temporally
and motion from identity.

compensated latent code was proposed, which found inco-
herent noises lie in the high-frequency domain can be disen-
tangled from the latent space. To remove the inconsistency
after attribute manipulation, an in-between frame composi-
tion constraint was adopted. In addition to GAN models,
diffusion models have also be employed for face editing in
video sequences. In [18] the authors proposed a video edit-
ing framework based on diffusion autoencoders, which can
effectively decompose identity and motion features from a
given video. Nonetheless, the fundamental limitation of 2D
video editing lies in its disregard of 3D geometry informa-
tion during the editing process. This neglect results in shape
distortion and feature alteration in side views, as depicted in
Fig. 6. Furthermore, achieving multi-view consistency can-
not be achieved, as illustrated in Fig. 7 and Tab. 1.

Video Editing in NeRF space
The Neural Radiance
Field (NeRF) [22], an implicit neural representation, has
become the predominant approach in 3D generation. This
method offers several advantages,
including continuity,
differentiability, compactness, and exceptional novel-view
synthesis quality, distinguishing itself from conventional,
explicit and discrete mesh and point cloud techniques.

GRAF [32] combines implicit neural rendering with
GAN to create a generalizable NeRF. PiGAN [3] employs
SiREN [36] to condition the implicit neural radiance field
on the latent space. While 3D consistency is assured, volu-
metric rendering necessitates substantial computation. With
limited computation, the image quality of these methods re-
mains inferior to that of state-of-the-art 2D GANs. Con-
sequently, numerous recent approaches adopt hybrid struc-
tures. StyleNeRF [11] applies volume rendering in the early
feature maps in low resolution, followed by upsampling
blocks to generate high-resolution images.
In contrast to
employing volume rendering in early layers, EG3D [5] per-
forms the operation on a relatively high-resolution feature
map using a hybrid representation for 3D features generated
by StyleGAN2 [15] backbone, named tri-plane, which can
incorporate more information than an explicit structure such
as voxel. Given these advancements, 3D human face recon-
struction achieves multi-view consistency and high-quality
3D generation.

Utilizing high-quality GAN-NeRF generation models,
editing 3D facial structures has become increasingly feasi-
ble and promising. In [38, 39] an interactive approach was
adopted for editing 3D faces, allowing users to draw directly
on 2D images. In [54] a method was introduced on diffu-
sion models for semantically editing facial NeRFs based on
a target text prompt. Although editing faces on NeRF en-
sures multi-view 3D consistency, temporal or 4D coherence
remains an issue.

Figure 2. The Overview of our model. Given a video sequence,
Our model will estimate a latent code w+ and FLAME controls.
The editor will subsequently modify the w+ as ¯w+ in accordance
with a given text prompt. The Stabilizer then ensures the tempo-
ral consistency of the FLAME controls. Finally, the edited video
sequence can be produced under the guidance of the stabilized
FLAME controls and ¯w+

3. Method

Figure 2 shows the overall framework. Given an input
video, the Latent Code Estimator encodes the detailed face
information embedded in the multiple frames into the la-
tent code w+ (Sec. 3.3). The Face Geometry Estimator
extracts the shapes, expressions, and rotations of the jaw
and neck from each frame (Sec 3.4). Since the face geom-
etry is estimated individually on each frame, the Stabilizer
is proposed to ensure coherence across frames (Sec. 3.5).
In order to perform semantic editing of the facial features,
we modify the Latent Code w+ using the Semantic Editor
(Sec. 3.6). Subsequently, with the integration of coherent
facial geometries and a refined latent code, a photo-realistic
edited video of exceptional fidelity can be produced. We
use the Omniavatar [48], a dynamic GAN-NeRF structure,
as our Generator (Sec. 3.1). Our training and test data sets
are described in Sec. 3.2.

3.1. Preliminaries

The Omniavatar
[48] utilizes a 3D-aware generator,
EG3D [5], as the canonical space representation to achieve
photo-realistic and multiview consistent image synthesis.
Notably, Omniavatar can disentangle control of face ge-
ometric attributes from image generation by employing
a 3D statistical head model, FLAME [20]. Essentially,
the pertinent deformation from the canonical space to
the desired shapes and expressions is encapsulated by a
trained deformable semantic SDF around the FLAME ge-
ometry. Specifically, a photo-realistic human face image
IRGB(w+|c, p) can be generated by a given latent code w+,
a camera pose c, and a FLAME control p = (α, β, θ), which
consists of shape code α, expression code β, jaw and neck
pose θ.

Figure 3. The structure of Latent Code Estimator. Given a video sequence, the Image encoder will extract features for each individual
frame, which are then aggregated via the Cross Attention layer to produce a singular latent code output denoted as w+
f . The Losses LR
and LID are computed across multiple pairs of rendered images by utilizing the estimated w+

f and ground truth w+ respectively.

3.2. Training data

Our objective is to reconstruct the w+ and facial geome-
try from a video sequence. The majority of existing talking
face datasets do not provide ground-truth facial geometry
for each frame within the sequences. Thus, we utilize the
Omniavatar [48] to synthesize multi-view images with var-
ious expressions for each subject. By randomly sampling
n points from the Gaussian distribution and then transform-
ing them through the mapping function, we obtain n latent
codes w+
i , 60 FLAME controls
P 0
i , .., P 59
are randomly sampled from a large collection of
i
3D deformed FLAME datasets. Our training dataset D is
thus obtained, where we sample n = 30, 000 as the training
set, and n = 300 as the test set. As the FLAME control
includes head rotation, we set all camera poses correspond
to the frontal view:

i , i ∈ [0, n − 1]. For each w+

0 , IRGB(w+

0 |c, p0

D = {(w+
(w+

n−1, IRGB(w+

n−1|c, p0

0), · · · , IRGB(w+
n−1), · · · , IRGB(w+

0 |c, p59
n−1|c, p59

0 )), · · · ,
n−1))}

3.3. Latent Code Estimator

To aggregate the identity information from the video se-
quence, we propose the Latent Code Estimator shown in
Figure 3.
Inspired by [53], for each frame, we extract
the tuple (Q, K, w+′) according to the backbone’s pyra-
mid features progressively. Here, we also choose Swin-
transformer [21] as the backbone, and further add atten-
tion modules at different scale feature layers for different
level latent codes, which are concatenated together as the
w+ output. The Q, K are extracted from the last layer of
the pyramid features by MLP layers, since the Q, K con-
tain the information of how to merge multiple w+′’s, which
is high-level information and thus should be extracted from
the latter layers of the pyramid features. After obtaining
the tuples (Qi, Ki, w+′
i ), i ∈ [0, m], m is the number of the
input frames, the Qi, i ∈ [0, m] are averaged to Q, a Multi-

Head Cross Attention layer is applied on the tuples to get
the final w+
f

w+
where K = [k0, .., km]⊺, w+ = [w+′

f = MultiHead(Q, K, w+)
m ]⊺

0 , .., w+′

To fully disentangle the w+ estimation with the facial
geometry sample, t FLAME controls p0, ..., pt−1 are ran-
domly sampled from the large collection of 3D deformed
FLAME datasets, when calculating the following Loss
function. As shown in Figure 3, the Reconstruction Loss
LR and ID Loss LID are used to measure the differences
between the rendered images using w+
f and the rendered
images using ground truth w+:

(cid:88)

LR =

(cid:16)
||V (IRGB(w+, pi)) − V (IRGB(w+

f , pi))||2

2

(cid:17)

LID =

i
(cid:88)

(cid:16)

i

1 − ⟨R(IRGB(w+, pi)), R(IRGB(w+

(cid:17)
f , pi))⟩

where V (·) is VGG16 image encoder [35], R is the pre-
trained ArcFace network [8]. The total loss function is thus
L = LR + LID . During training, the Omniavatar Genera-
tor IRGB is fixed and the image encoder and Cross Atten-
tion layer will be updated. Since the camera poses c remain
fixed towards the frontal view, it is omitted from the above
equations.

3.4. Face Geometry Estimator

Since current facial geometry predictors [7, 9] are not de-
signed to deform the canonical space of a given dynamic
NeRF, the results of directly applying these methods are dis-
torted. To tackle this problem, we propose the framework
depicted in Figure 4: the image encoder is modified based
on [7], which first factorizes the input images into facial ge-
ometry (represented by FLAME controls), albedo, lighting,
additional expression codes, etc. Given these factors, one

(1)

(2)

ery m consecutive FLAME controls. P0, · · · Pm−1 ∈
R⌊n/m⌋×106:

P0 = [ˆp0, ˆpm, ˆp2m, · · · , ˆpn−m]
P1 = [ˆp1, ˆpm+1, ˆp2m+1, · · · , ˆpn−m+1]
...
Pm−1 = [ˆpm−1, ˆp2m−1, ˆp3m−1, · · · , ˆpn−1]

(3)

1, · · · , f i

We use the Catmull–Rom spline to form m functions
0, f i
f i
m−1 using the above m subsequences respec-
tively for the dimension i ∈ [0, 106 − 1]. Thus, for di-
mension i, we obtain m estimations from the corresponding
m functions at every timestamp. We calculate the distance
Di
j (t), j ∈ [0, m − 1] with the
rest of the estimations at timestamp t ∈ [0, n − 1].

j(t) between an estimation f i

Di

j(t) =

(cid:88)

j′=0,··· ,m−1

(cid:12)
(cid:12)f i

j (t) − f i

j′(t)(cid:12)
(cid:12)

(4)

The function f i

j whose distance is ranked within the top
two-thirds of Di
j(t), j ∈ [0, m − 1] in ascending order will
be averaged as the value of ˆpi
t which denotes the value of
the ith dimension of ˆpt. The last one-third is regarded as
outliers and will be discarded. After calculating ˆpi
t for all
of the dimensions and all of the timestamps, ˆP is com-
puted. Algorithm 1 provides the detailed procedure. The
hyperparameter m governs the degree of smoothness in the
model. An increased value of m yields a more seamless
transition, albeit at the expense of reduced fidelity, and vice
versa. (Please note that the argmin operator will return a
list of the indices in ascending order based on the value of
Di

j(t).)

Algorithm 1 Stabilizer
Require: P and a hyperparameter m

Initialize ˆP
Split P into P0, .., Pm−1 according to (3).
for i = 0,..,106-1 do

0, f i
0, · · · , P i

Form f i
P i
for t = 0, · · · , n − 1 do

1, · · · , f i
m−1 using Catmull–Rom spline.

m−1 by interpolating

for j = 0, · · · , m − 1 do

Compute Di

j(t) according to (4).

end for
l = arg minj∈[0,··· ,m−a] Di
l = l (cid:2): ⌊ 2m
3 ⌋(cid:3)
(cid:80)
t = 1
ˆpi
⌊ 2m
end for

v=l[0],··· ,l[−1] f i

3 ⌋

j(t).

v(t)

end for

3.6. Semantic Editor

We perform semantic editing in the w+ space, where sev-
eral off-the-shelf methods already exist [26, 34, 39, 46, 54].

Figure 4. The structure of the Face Geometry Estimator. An es-
timation of the FLAME control p′ can be obtained from an input
image. Subsequently, pairs of images can be rendered with ran-
domly sampled camera poses, and these losses can be computed
based on these pairs.

can differentiably render an output image that should look
similar to the input. As albedo, lighting, and detailed face
texture are embedded in the latent code w+, only the at-
tributes related to predicting facial geometry are kept while
the rest of the EMOCA are discarded. After obtaining the
FLAME controls, together with the latent code w+, an out-
put image can be rendered by the Omniavatar Generator.
To disentangle the facial geometry with the view direction
of the input image, random camera poses ci are used when
rendering the output images. Here, w+, p′, and p denote the
ground truth latent code, the estimated FLAME control, and
the ground truth FLAME control.

LR =

LID =

(cid:88)

i
(cid:88)

i

(cid:0)||V (IRGB(w+|ci, p′)) − V (IRGB(w+|ci, p′))||2

2

(cid:1)

(cid:0)1 − ⟨R(IRGB(w+|ci, p′)), R(IRGB(w+|ci, p′))⟩(cid:1)

Similarly, the total loss function is L = LR + LID . During
the training process, the Face Geometry Estimator will be
updated, and the Omniavatar Generator IRGB is fixed.

3.5. Stabilizer

Facial geometries are predicted individually on each frame
in Sec. 3.4. Thus continuity among consecutive frames can-
not be guaranteed. As human motions are largely continu-
ous (second-order differentiable by Newton’s Law), we pro-
pose to use the Catmull–Rom spline to enforce smooth mo-
tion across the video sequence.

Denote P = [p0, p1, · · · , pn−1]⊺ as the FLAME con-
trols estimated by Sec. 3.3 at the n timestamps in a video
sequences. We aim to estimate a smooth motion sequence
ˆP = [ˆp0, ˆp1, · · · , ˆpn−1]⊺ from P. Note that pi, ˆpi ∈ R106
(100 dimensions for expression control and 6 dimensions
for rotation control) and P, ˆP ∈ Rn×106. We split the
sequence P into m sub-sequences P0, · · · Pm−1 with the
length ⌊n/m⌋ by selecting one FLAME control from ev-

In this study, we employ the Latent Mapper introduced in
StyleClip [26], as it offers a short inference time of 75ms
when pre-trained for a particular text prompt. The backbone
of the StyleClip is the 2D StyleGAN [16]. In our work, the
StyleGAN backbone is replaced by the Omiavatar Genera-
tor. Since all expressions are deformed with respect to the
canonical space, which means once the canonical space is
edited, all expressions of this person will be edited accord-
ingly. Thanks to this property, our editing is 3D-view con-
sistent and temporally coherent. Thus, the facial geometry
control p can be set as zero which corresponds to the canon-
ical space. The latent code w+ is split into three groups
(coarse, medium, and fine), or w+ = (wc, wm, wf ). We
adopt the same structure of the Latent Mapper as StyleCLIP.
LCLIP is modified as the following:

ˆw+ = w+ + Mt(w+)
LCLIP = DCLIP (IRGB( ˆw+|c0, p0), t)

(5)

(6)

where the camera pose c0 is towards the frontal face, p0 is
0 , Mt(·) is the Latent Mapper, and DCLIP (·, ·) is the cosine
distance between the CLIP embeddings of the input image
[29]. The LID is modified as the
and input text prompt
following:

LID = 1−⟨R(IRGB( ˆw+|c0, p0)), R(IRGB(w+, |c0, p0))⟩
(7)

The total Loss function is analogous to that utilized in
StyleCLIP. For a comprehensive elucidation, please refer to
the supplementary materials.

4. Experiments

4.1. Editing in-the-wild video sequences

Our method is capable of achieving good editing results for
real-world cases, as demonstrated in Figure 5. This is due
to the fact that Omniavatar [48] is trained on FFHQ [14],
a human face dataset containing 70,000 in-the-wild images.
The synthesized images generated by Omniavatar exhibit a
distribution that is similar to that of real-world cases. Our
approach provides greater flexibility in video editing com-
pared to other methods [18, 43, 49, 52] due to the complete
disentanglement between facial geometry and face semantic
features. This allows us to explicitly edit facial expressions
in a video by modifying the FLAME controls, whereas
other methods are limited to semantic editing. Additional
examples can be found in the supplementary materials.

4.2. Comparison

We conducted a comparative analysis between our proposed
method and other existing techniques that aim to facilitate
video editing. For ease of reference, we abbreviated the
works [43], [49], and [18] as STIT, VideoEditGAN, and

DVA, respectively. To evaluate the performance of each
method, we randomly selected a talking head video se-
quence from YouTube. As depicted in Fig. 6, the individual
in the input sequence turns her face to the side, posing a
challenge for all methods to generate a consistent editing
outcome in response to the prompt “Wear a pair of glasses”.
Notably, both STIT and VideoEditGAN, being 2D GAN-
based methods that operate solely in the 2D GAN space
and lack awareness of 3D information, fail to ensure the 3D
consistency of the human face. As a result, they both pro-
duce frames in which the subject is not wearing glasses, or
the eyeglasses deform unnaturally across different frames.
In contrast, our proposed method exhibits superior perfor-
mance in this scenario. To further investigate, we conduct
Sec. 4.2.1 and Sec. 4.2.2 with respect to the 3D view consis-
tency and temporal coherence. In addition to our superior
performance, our method also boasts a significantly shorter
inference time compared to others. This is due to our uti-
lization of an encoder to locate the latent space, which al-
lows for processing a video in just the time of one forward
pass. In contrast, other methods require iterative algorithms
such as GAN-inversion for STIT and VideoEditGAN, or
diffusion iteration [30] for DVA. For a video sequence con-
taining 100 frames, our processing time is approximately 3
minutes, whereas STIT and VideoEditGAN require around
3 hours, and DVA requires around 4 hours. All experiments
were conducted using an RTX3090.

4.2.1

3D View Consistency

To examine the 3D consistency of edited views in an inde-
pendent manner, a video capturing a static human face from
continuously changing camera poses was selected for anal-
ysis.
In Fig. 7, the left, frontal, and right views selected
from such video are shown in the left column. After editing
the video sequence respectively by VideoEditGAN, STIT,
and our method, the 3D reconstruction error from the edited
video sequence can be utilized as a metric for assessing
the preservation of 3D consistency. To perform the multi-
view stereo reconstruction, we employ COLMAP [31]. The
quantitative outcomes are presented in Table 1. Our method
yields the lowest mean reprojection error, a finding that is in
line with the visualization results demonstrated in Figure 7.
All the experiments are done on an RTX3090.

Table 1. Quantitative comparison on 3D consistency. Mean
reprojection error of the COLMAP reconstruction.

Mean Reproj. Error ↓

STIT
1.1881

VideoEditorGAN
0.8488

Ours
0.7434

Figure 5. More in-the-wild editing results. These examples show that our model can achieve 3D consistency even when performing
certain edits that alter the facial geometry, such as “Wear a pair of glasses”, “Short curly hair”, and so on.

4.2.2 Temporal Coherence

To quantitatively and qualitatively measure the temporal co-
herence, we select the video sequences from the CelebV-
HQ dataset [55]. Raft [40] is used to estimate the optical
flow between two consecutive frames, which serves as a
metric for Please refer to the supplementary materials for
visualization results and the statistics.

We choose the L2 distance between the feature encoded by
VGG16 image encoder [35]. denoted as Lv. The quantita-
tive comparison is shown in Tab. 2.

Table 2. Quantitative comparison of reconstruction. All the
values in the table are multiplied by 100.

STIT
0.47±0.21

DVA
0.36± 0.07

VideoEditorGAN
0.68±0.45

Ours
0.31 ± 0.21

Lv ↓

4.3. Reconstruction

4.4. Ablation Study

As a sanity check, it is essential to reconstruct the origi-
nal video from its encoded version. Failure to do so would
result in losing the inherent identity of the original video
before any editing can even be performed. Thus, we con-
ducted this experiment on 5 randomly selected videos from
the CelebV-HQ dataset [55]. The comparison is consid-
ered to be relatively fair, as none of the methods used in
comparison have been trained on the CelebV-HQ dataset.

We conducted an ablation study on the Latent Encoder Es-
timator. Specifically, we explored the following alternative
setups: (a) employing a single frame as the input image dur-
ing the training process, (b) selecting only one FLAME con-
trol to calculate the total loss L during training, and (c) our
full pipeline implementation, which uses five frames as the
input images and five random FLAME controls to calculate
the total loss L. In this ablation, we randomly selected 100

Figure 6. Qualitative comparison. The editing prompt is “wear a pair of glasses”. Note that our method achieves the highest level of 3D
view consistency on the edited feature compared to other state-of-the-art methods. STIT, VideoEditGAN, and DVA are the abbreviation
for [43], [49], and [18]

and achieves the best results.
Table 3. Ablation study. The mean value of LR and LID are
multiplied by 10. The standard deviation values of LR and LID in
the table are multiplied by 100.

(a)
1.42±3.41
0.28± 1.14

(b)
1.40±3.04
0.22±0.92

(c)
1.19 ± 3.10
0.16 ± 0.82

LR ↓
LID ↓

5. Conclusion and Discussion

Our proposed FED-NeRF elevates the face video editing
process to operate in a 4D space, thereby ensuring both
3D view consistency and temporal coherence. To the best
of our knowledge, this is the first work to tackle the video
editing problem by utilizing Dynamic NeRF. Our novel la-
tent Code Estimator utilizes a cross-attention mechanism to
aggregate information embedded in multiple frames. The
re-engineered Face Geometry Estimator and Stabilizer ex-
tract a sequence of facial geometries with good temporal
coherence. Working together with our Semantic Editor, our
approach presents a significant improvement compared to
other video editors which may fall short in preserving ge-
ometry consistency across edited frames. We hope our work
will inspire further research on solving the 2D video edit-
ing problem by incorporating the 4D world representation,
which is more aligned with the spatio-temporal reality in

Figure 7. Qualitative comparison of 3D consistency. As indi-
cated by the red box and arrow, it is evident that both STIT and
VideoEditGan models are unable to generate 3D view consistency
results of comparable quality to ours.

subjects from the test dataset. For each subject five random
images were used as inputs for setups (b) and (c), while one
of the five images is selected as the input for setup (a). Ad-
ditionally, we selected another image distinct from the five
images to calculate the LR and LID . Table 3 tabulates the
resulting statistics of this experiment. As indicated in the ta-
ble, the full pipeline (c) outperforms other alternative setups

which we live.

References

[1] Yuval Alaluf, Or Patashnik, Zongze Wu, Asif Zamir, Eli
Shechtman, Dani Lischinski, and Daniel Cohen-Or. Third
time’s the charm? image and video editing with stylegan3.
arXiv preprint https://arxiv.org/abs/2201.13433, 2022. 2
[2] Volker Blanz and Thomas Vetter. A morphable model for
the synthesis of 3d faces. In Proceedings of the 26th Annual
Conference on Computer Graphics and Interactive Tech-
niques, SIGGRAPH, pages 187–194, 1999. 2

[3] Eric Chan, Marco Monteiro, Petr Kellnhofer, Jiajun Wu, and
Gordon Wetzstein. pi-gan: Periodic implicit generative ad-
In Pro-
versarial networks for 3d-aware image synthesis.
ceedings of the IEEE/CVF Conference on Computer Vision
and Pattern Recognition (CVPR), 2021. 3

[4] Eric Chan, Marco Monteiro, Petr Kellnhofer, Jiajun Wu, and
Gordon Wetzstein. pi-gan: Periodic implicit generative ad-
In Proc.
versarial networks for 3d-aware image synthesis.
CVPR, 2021. 2

[5] Eric R. Chan, Connor Z. Lin, Matthew A. Chan,
Koki Nagano, Boxiao Pan, Shalini De Mello, Orazio
Gallo, Leonidas J. Guibas, Jonathan Tremblay, Sameh
Khamis, Tero Karras, and Gordon Wetzstein. Efficient
geometry-aware 3d generative adversarial networks. CoRR,
abs/2112.07945, 2021. 3

[6] Kevin Dale, Kalyan Sunkavalli, Micah K Johnson, Daniel
Vlasic, Wojciech Matusik, and Hanspeter Pfister. Video face
replacement. In Proceedings of the 2011 SIGGRAPH Asia
conference, pages 1–10, 2011. 2

[7] Radek Danecek, Michael J. Black, and Timo Bolkart.
EMOCA: Emotion driven monocular face capture and an-
In Conference on Computer Vision and Pattern
imation.
Recognition (CVPR), pages 20311–20322, 2022. 2, 4

[8] Jiankang Deng, Jia Guo, Niannan Xue, and Stefanos
Zafeiriou. Arcface: Additive angular margin loss for deep
face recognition. In Proceedings of the IEEE/CVF Confer-
ence on Computer Vision and Pattern Recognition (CVPR),
2019. 4

[9] Yao Feng, Haiwen Feng, Michael J. Black, and Timo
Bolkart. Learning an animatable detailed 3D face model
from in-the-wild images. ACM Transactions on Graphics,
(Proc. SIGGRAPH), 40(8), 2021. 2, 4

[10] Ian J. Goodfellow, Jean Pouget-Abadie, Mehdi Mirza, Bing
Xu, David Warde-Farley, Sherjil Ozair, Aaron Courville, and
Yoshua Bengio. Generative adversarial networks, 2014. 2

[11] Jiatao Gu, Lingjie Liu, Peng Wang, and Christian Theobalt.
Stylenerf: A style-based 3d-aware generator for high-
resolution image synthesis. CoRR, abs/2110.08985, 2021.
3

[12] Yue-Ren Jiang, Shu-Yu Chen, Hongbo Fu, and Lin Gao.
Identity-aware and shape-aware propagation of face editing
in videos. IEEE Transactions on Visualization and Computer
Graphics, pages 1–12, 2023. 2

[13] Tero Karras, Samuli Laine, and Timo Aila. A style-based
generator architecture for generative adversarial networks.
CoRR, abs/1812.04948, 2018. 2, 12

[14] Tero Karras, Samuli Laine, and Timo Aila. A style-based
generator architecture for generative adversarial networks.
In Proceedings of the IEEE/CVF conference on computer vi-
sion and pattern recognition, pages 4401–4410, 2019. 6
[15] Tero Karras, Samuli Laine, Miika Aittala, Janne Hellsten,
Jaakko Lehtinen, and Timo Aila. Analyzing and improving
the image quality of stylegan. CoRR, abs/1912.04958, 2019.
2, 3

[16] Tero Karras, Samuli Laine, Miika Aittala, Janne Hellsten,
Jaakko Lehtinen, and Timo Aila. Analyzing and improv-
In Proceedings of
ing the image quality of StyleGAN.
the IEEE/CVF Conference on Computer Vision and Pattern
Recognition (CVPR), 2020. 6

[17] Tero Karras, Miika Aittala, Samuli Laine, Erik H¨ark¨onen,
Janne Hellsten, Jaakko Lehtinen, and Timo Aila. Alias-free
generative adversarial networks. CoRR, abs/2106.12423,
2021. 2

[18] Gyeongman Kim, Hajin Shim, Hyunsu Kim, Yunjey Choi,
Junho Kim, and Eunho Yang. Diffusion video autoencoders:
Toward temporally consistent face video editing via disen-
In Proceedings of the IEEE/CVF
tangled video encoding.
Conference on Computer Vision and Pattern Recognition
(CVPR), pages 6091–6100, 2023. 3, 6, 8, 12, 13

[19] Diederik P. Kingma and Jimmy Ba. Adam: A method for

stochastic optimization, 2017. 14

[20] Tianye Li, Timo Bolkart, Michael. J. Black, Hao Li, and
Javier Romero. Learning a model of facial shape and ex-
pression from 4D scans. ACM Transactions on Graphics,
(Proc. SIGGRAPH Asia), 36(6):194:1–194:17, 2017. 2, 3

[21] Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng
Zhang, Stephen Lin, and Baining Guo. Swin transformer:
Hierarchical vision transformer using shifted windows.
In
Proceedings of the IEEE/CVF International Conference on
Computer Vision (ICCV), 2021. 4, 14

[22] Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik,
Jonathan T. Barron, Ravi Ramamoorthi, and Ren Ng. Nerf:
Representing scenes as neural radiance fields for view syn-
thesis. In ECCV, 2020. 3

[23] Michael Niemeyer and Andreas Geiger. Giraffe: Represent-
ing scenes as compositional generative neural feature fields.
In Proc. IEEE Conf. on Computer Vision and Pattern Recog-
nition (CVPR), 2021. 2

[24] Keunhong Park, Utkarsh Sinha, Jonathan T. Barron, Sofien
Bouaziz, Dan B Goldman, Steven M. Seitz, and Ricardo
Martin-Brualla. Nerfies: Deformable neural radiance fields.
ICCV, 2021. 2

[25] Keunhong Park, Utkarsh Sinha, Peter Hedman, Jonathan T.
Barron, Sofien Bouaziz, Dan B Goldman, Ricardo Martin-
Brualla, and Steven M. Seitz. Hypernerf: A higher-
dimensional representation for topologically varying neural
radiance fields. ACM Trans. Graph., 40(6), 2021. 2

[26] Or Patashnik, Zongze Wu, Eli Shechtman, Daniel Cohen-Or,
and Dani Lischinski. Styleclip: Text-driven manipulation
In Proceedings of the IEEE/CVF In-
of stylegan imagery.
ternational Conference on Computer Vision (ICCV), pages
2085–2094, 2021. 2, 5, 6, 12

[27] Yicong Peng, Yichao Yan, Shengqi Liu, Yuhao Cheng,
Shanyan Guan, Bowen Pan, Guangtao Zhai, and Xiaokang

Yang. Cagenerf: Cage-based neural radiance field for gener-
alized 3d deformation and animation. In Advances in Neural
Information Processing Systems, pages 31402–31415. Cur-
ran Associates, Inc., 2022. 2

[28] Albert Pumarola, Enric Corona, Gerard Pons-Moll, and
Francesc Moreno-Noguer. D-nerf: Neural radiance fields for
dynamic scenes. arXiv preprint arXiv:2011.13961, 2020. 2
[29] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya
Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry,
Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen
Krueger, and Ilya Sutskever. Learning transferable visual
models from natural language supervision. In ICML, 2021.
6

[30] Robin Rombach, Andreas Blattmann, Dominik Lorenz,
Patrick Esser, and Bj¨orn Ommer. High-resolution image syn-
thesis with latent diffusion models, 2021. 6

[31] Johannes Lutz Sch¨onberger and Jan-Michael Frahm.
In Conference on Com-

Structure-from-Motion Revisited.
puter Vision and Pattern Recognition (CVPR), 2016. 6
[32] Katja Schwarz, Yiyi Liao, Michael Niemeyer, and Andreas
Geiger. GRAF: generative radiance fields for 3d-aware im-
age synthesis. CoRR, abs/2007.02442, 2020. 3

[33] Katja Schwarz, Yiyi Liao, Michael Niemeyer, and Andreas
Geiger. Graf: Generative radiance fields for 3d-aware image
In Advances in Neural Information Processing
synthesis.
Systems (NeurIPS), 2020. 2

[34] Yujun Shen, Ceyuan Yang, Xiaoou Tang, and Bolei Zhou. In-
terfacegan: Interpreting the disentangled face representation
learned by gans, 2020. 5

[35] Karen Simonyan and Andrew Zisserman. Very deep convo-
lutional networks for large-scale image recognition, 2015. 4,
7

[36] Vincent Sitzmann, Julien N. P. Martel, Alexander W.
Bergman, David B. Lindell, and Gordon Wetzstein.
Im-
plicit neural representations with periodic activation func-
tions. CoRR, abs/2006.09661, 2020. 3

[37] Kunpeng Song, Ligong Han, Bingchen Liu, Dimitris
Metaxas, and Ahmed Elgammal. Diffusion guided do-
arXiv preprint
main adaptation of image generators.
https://arxiv.org/abs/2212.04473, 2022. 2

[38] Jingxiang Sun, Xuan Wang, Yichun Shi, Lizhen Wang, Jue
Wang, and Yebin Liu. Ide-3d: Interactive disentangled edit-
ing for high-resolution 3d-aware portrait synthesis. ACM
Transactions on Graphics (TOG), 41(6):1–10, 2022. 2, 3
[39] Jingxiang Sun, Xuan Wang, Yong Zhang, Xiaoyu Li, Qi
Zhang, Yebin Liu, and Jue Wang. Fenerf: Face editing in
neural radiance fields. In Proceedings of the IEEE/CVF Con-
ference on Computer Vision and Pattern Recognition, pages
7672–7682, 2022. 2, 3, 5

[40] Zachary Teed and Jia Deng. Raft: Recurrent all-pairs field
In Computer Vision–ECCV
transforms for optical flow.
2020: 16th European Conference, Glasgow, UK, August 23–
28, 2020, Proceedings, Part II 16, pages 402–419. Springer,
2020. 7, 13

[41] Justus Thies, Michael Zollhofer, Marc Stamminger, Chris-
tian Theobalt, and Matthias Niessner. Face2face: Real-time

In Proceed-
face capture and reenactment of rgb videos.
ings of the IEEE Conference on Computer Vision and Pattern
Recognition (CVPR), 2016. 2

[42] Anh Tuan Tran, Tal Hassner, Iacopo Masi, and Gerard
Medioni. Regressing robust and discriminative 3d mor-
phable models with a very deep neural network, 2016. 2
[43] Rotem Tzaban, Ron Mokady, Rinon Gal, Amit H. Bermano,
and Daniel Cohen-Or. Stitch it in time: Gan-based facial
editing of real videos, 2022. 2, 6, 8, 12, 13

[44] Chaoyang Wang, Ben Eckart, Simon Lucey, and Orazio
Gallo. Neural trajectory fields for dynamic novel view syn-
thesis, 2021. 2

[45] Yue Wu, Yu Deng, Jiaolong Yang, Fangyun Wei, Chen
Qifeng, and Xin Tong. Anifacegan: Animatable 3d-aware
face image generation for video avatars. In Advances in Neu-
ral Information Processing Systems, 2022. 2

[46] Zongze Wu, Dani Lischinski, and Eli Shechtman. Stylespace
analysis: Disentangled controls for stylegan image genera-
tion. In Proceedings of the IEEE/CVF Conference on Com-
puter Vision and Pattern Recognition, pages 12863–12872,
2021. 2, 5

[47] Wenqi Xian, Jia-Bin Huang, Johannes Kopf, and Changil
Kim. Space-time neural irradiance fields for free-viewpoint
video, 2021. 2

[48] Hongyi Xu, Guoxian Song, Zihang Jiang, Jianfeng Zhang,
Yichun Shi, Jing Liu, Wanchun Ma, Jiashi Feng, and Lin-
jie Luo. Omniavatar: Geometry-guided controllable 3d head
synthesis. In Proceedings of the IEEE/CVF Conference on
Computer Vision and Pattern Recognition (CVPR), pages
12814–12824, 2023. 2, 3, 4, 6

[49] Yiran Xu, Badour AlBahar, and Jia-Bin Huang. Tempo-
rally consistent semantic video editing. arXiv preprint arXiv:
2206.10590, 2022. 2, 6, 8, 12, 13

[50] Yangyang Xu, Shengfeng He, Kwan-Yee K. Wong, and Ping
Luo. Rigid: Recurrent gan inversion and editing of real face
videos, 2023. 2

[51] Fei Yang, Eli Shechtman, Jue Wang, Lubomir D Bourdev,
and Dimitris N Metaxas. Face morphing using 3d-aware ap-
pearance optimization. In Graphics Interface, pages 93–99.
Citeseer, 2012. 2

[52] Xu Yao, Alasdair Newson, Yann Gousseau, and Pierre Hel-
lier. A latent transformer for disentangled face editing in
images and videos. 2021 International Conference on Com-
puter Vision, 2021. 2, 6, 12, 13

[53] Ziyang Yuan, Yiming Zhu, Yu Li, Hongyu Liu, and Chun
Yuan. Make encoder great again in 3d gan inversion through
arXiv preprint
geometry and occlusion-aware encoding.
arXiv:2303.12326, 2023. 2, 4, 14

[54] Hao Zhang, Yanbo Xu, Tianyuan Dai, Yu-Wing Tai, and Chi-
Keung Tang. Facednerf: Semantics-driven face reconstruc-
tion, prompt editing and relighting with diffusion models,
2023. 2, 3, 5

[55] Hao Zhu, Wayne Wu, Wentao Zhu, Liming Jiang, Siwei
Tang, Li Zhang, Ziwei Liu, and Chen Change Loy. CelebV-
HQ: A large-scale video facial attributes dataset. In ECCV,
2022. 7, 13

[56] Yiyu Zhuang, Hao Zhu, Xusen Sun, and Xun Cao. Mofanerf:
Morphable facial neural radiance field. In European Confer-
ence on Computer Vision, 2022. 2

Figure 8. More in-the-wild editing results. These examples show that our model can achieve 3D consistency even when performing
certain edits that alter the facial geometry, such as “Wear a hat”, “Short curly hair”, and so on.

A. Discussion

B. More Details on Semantic Editor

To facilitate the process of face video editing in a 4D space,
it is imperative to achieve complete disentanglement be-
tween facial geometry and face semantic features. This
disentanglement enables seamless semantic editing of the
face and explicit control over facial expressions simulta-
neously. In comparison to other video editing techniques
such as [18, 43, 49, 52], our approach offers significantly
more flexible control over the editing process, albeit at the
cost of introducing some distortion to the identity. To the
best of our knowledge, our method is the first to tackle the
video editing problem using Dynamic NeRF, and it still can
achieve comparable semantic editing results while also en-
suring 3D consistency in realistic expression editing shown
in Fig. 8, Fig. 9 and the Demo Video.

Analogous to the Latent Mapper architecture presented in
StyleCLIP [26], distinct layers of the latent code w+ con-
tribute to varying degrees of detail in the generated im-
age [13]. As a result, it is customary to categorize the layers
into three distinct groups (coarse, medium, and fine):w+ =
(wc, wm, wf )), and assign each group a specific portion of
the (extended) latent vector. The corresponding mapper
function can be expressed as follows:

Mt(w+) = (M c

t (wc), M m

t (wm), M f

t (wt)).

(8)

The L2 norm of Mt(w+) is used to maintain the visual
characteristics of the input image. In conjunction with the
loss functions LCLIP and LID introduced in the main paper,
the total loss functions can be formulated as follows:

Figure 9. The Demonstration of the ability to edit the facial expressions explicitly. The leftmost displays the FLAME mesh, defined
by the flame control with a revised value indicated on the left. The other parameters of the flame control maintain consistency with those
estimated by our Face Geometry Estimator.

L(w) = LCLIP + λIDLID + λL2∥Mt(w+))∥

(9)

f lv(1, 40) =

1
40 − 1

(cid:88)

i=1,2,..,39

f l(i, i + 1)

(10)

where λID and the λL2 are the hyperparameters that regu-
late the strength of ID preservation and editability, respec-
tively.

C. More Details on Temporal Coherence

In order to quantitatively assess the temporal coherence of
the proposed method, the Raft algorithm [40] is employed
to estimate a dense displacement field between two suc-
cessive frames I1, I2. The dense displacement field de-
noted by (f 1, f 2) maps each pixel (u, v) in I1 to its corre-
sponding coordinates (u′, v′) = (u + f 1(u), v + f 2(v)) in
I2. We compute the Euclidean displacement for each pixel
D(u, v) = (cid:112)(f 1(u))2 + (f 2(v))2. The mean Euclidean
displacements among all pixels are denoted as f l(1, 2),
where the 1 and 2 indicate that the mean Euclidean dis-
placement is computed on the first and second frames. To
evaluate a video sequence, the initial 40 frames are utilized
to compute the mean Euclidean displacements for the se-
quence, denoted as f lv(1, 40):

We compared our method with STIT [43] and
VideoEditGAN[49] by calculating the metric f lv(1, 40) on
5 randomly selected video sequences from the CelebV-HQ
dataset [55]. The editing prompt is “Wear a pair of glasses”.
The results are shown in Tab. 4

Table 4. Quantitative comparison on Temporal Coherence.
STIT and VideoEditGAN are the abbreviations for [43] and [49].

f lv(1, 40) ↓

STIT
0.5687

VideoEditorGAN
0.3890

Ours
0.3249

D. Explicit Editing of Facial Expressions

Our approach provides greater flexibility in video editing
compared to other methods [18, 43, 49, 52] due to the
clean disentanglement between facial geometry and face
semantic features. This allows us to explicitly edit fa-
cial expressions in a video by modifying the FLAME con-

Figure 10. The structure of the Image Encoder of Face Geometry Estimator.

F. Demo Video

As the focus of our method is video editing, a demonstration
video is a more effective means for evaluating the perfor-
mance. Our demo video accompanying the supplementary
material contains 1) comparisons with other methods, 2)
explicit facial expression editing, and 3) in-the-wild video
editing.

trols, whereas other methods are limited to semantic edit-
ing. Fig. 9 demonstrates that changing a value of the flame
control can directly edit the facial expression.

E. Implementation Details

Latent Code Estimator To balance the overall perfor-
mance and the GPU memory usage, 5 frames are randomly
selected from training datasets and 5 different FLAME con-
trols are used during calculating the loss. The structure of
the image encoder is shown in Fig. 10. Inspired by [53],
the intermediate output of the Swin-transformer [21] is split
into four levels “query, coarse, mid, and fine”. “query”
is used to get w0, qfine, qmid, and qcoarse. “coarse”, “mid”,
“fine” layers are used to obtain keys and values (k, v)coarse,
(k, v)mid, and (k, v)fine. Then these level queries with their
corresponding keys and values are sent into cross-attention
layers to produce different wi. The Q, K are extracted from
the “query” layer by MLP layers, since the Q, K contains
the information on how to merge multiple w+′’s, which is
high-level information and thus should be extracted from
the latter layers of the pyramid features. We trained the La-
tent Code Estimator on 2 V100 GPUs for nearly 2 weeks
with batch size 2. The Adam optimizer [19] is used with an
initial learning rate of 7 × 10−5.

Face Geometry Estimator The learning rate is 5 × 10−5
which is decayed by for each epoch. We trained the Face
Geometry Estimator on 4 RTX3090s for 2 days with batch
size 4.

Semantic Editor We trained the mapper with the fol-
lowing settings: λL2 = 0.7, λID = 0.1, maximum
steps = 50000, batch size = 4, and learning rate ∈
[1.0, 1.5, 2.0, 2.5, 3.0, 3.5]. The learning rate depends on on
the editing test prompt. A large change in facial expressions
usually needs a larger learning rate.

