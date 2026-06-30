DUSt3R: Geometric 3D Vision Made Easy

Shuzhe Wang∗, Vincent Leroy†, Yohann Cabon†, Boris Chidlovskii† and Jerome Revaud†

∗Aalto University
shuzhe.wang@aalto.fi

†Naver Labs Europe
firstname.lastname@naverlabs.com

4
2
0
2

c
e
D
2

]

V
C
.
s
c
[

3
v
2
3
1
4
1
.
2
1
3
2
:
v
i
X
r
a

Figure 1. Overview: Given an unconstrained image collection, i.e. a set of photographs with unknown camera poses and intrinsics, our
proposed method DUSt3R outputs a set of corresponding pointmaps, from which we can straightforwardly recover a variety of geometric
quantities normally difficult to estimate all at once, such as the camera parameters, pixel correspondences, depthmaps, and fully-consistent
3D reconstruction. Note that DUSt3R also works for a single input image (e.g. achieving in this case monocular reconstruction). We also
show qualitative examples on the DTU, Tanks and Temples and ETH-3D datasets [1, 51, 108] obtained without known camera parameters.
For each sample, from left to right: input image, colored point cloud, and rendered with shading for a better view of the underlying geometry.

Abstract

Multi-view stereo reconstruction (MVS) in the wild re-
quires to first estimate the camera parameters e.g. intrinsic
and extrinsic parameters. These are usually tedious and
cumbersome to obtain, yet they are mandatory to triangu-
late corresponding pixels in 3D space, which is the core
of all best performing MVS algorithms. In this work, we
take an opposite stance and introduce DUSt3R1, a radi-
cally novel paradigm for Dense and Unconstrained Stereo
3D Reconstruction of arbitrary image collections, i.e. oper-
ating without prior information about camera calibration
nor viewpoint poses. We cast the pairwise reconstruction
problem as a regression of pointmaps, relaxing the hard
constraints of usual projective camera models. We show

1https://dust3r.europe.naverlabs.com

that this formulation smoothly unifies the monocular and
binocular reconstruction cases. In the case where more than
two images are provided, we further propose a simple yet
effective global alignment strategy that expresses all pair-
wise pointmaps in a common reference frame. We base our
network architecture on standard Transformer encoders and
decoders, allowing us to leverage powerful pretrained mod-
els. Our formulation directly provides a 3D model of the
scene as well as depth information, but interestingly, we
can seamlessly recover from it, pixel matches, relative and
absolute cameras. Exhaustive experiments on all these tasks
showcase that the proposed DUSt3R can unify various 3D vi-
sion tasks and set new SoTAs on monocular/multi-view depth
estimation as well as relative pose estimation. In summary,
DUSt3R makes many geometric 3D vision tasks easy.

1

 
 
 
 
 
 
1. Introduction

Unconstrained image-based dense 3D reconstruction from
multiple views is one of a few long-researched end-goals of
computer vision [24, 72, 90]. In a nutshell, the task aims at
estimating the 3D geometry and camera parameters of a par-
ticular scene, given a set of photographs of this scene. Not
only does it have numerous applications like mapping [13,
73] , navigation [15], archaeology [87, 133], cultural her-
itage preservation [38], robotics [79], but perhaps more im-
portantly, it holds a fundamentally special place among all
3D vision tasks. Indeed, it subsumes nearly all of the other
geometric 3D vision tasks. Thus, modern approaches for 3D
reconstruction consists in assembling the fruits of decades
of advances in various sub-fields such as keypoint detec-
tion [26, 28, 63, 97] and matching [10, 60, 100, 120], robust
estimation [3, 10, 181], Structure-from-Motion (SfM) and
Bundle Adjustment (BA) [20, 59, 106], dense Multi-View
Stereo (MVS) [40, 107, 139, 158, 176], etc.

In the end, modern SfM and MVS pipelines boil down
to solving a series of minimal problems: matching points,
finding essential matrices, triangulating points, sparsely re-
constructing the scene, estimating cameras and finally per-
forming dense reconstruction. Considering recent advances,
this rather complex chain is of course a viable solution in
some settings [31, 71, 77, 143, 146, 148, 163], yet we argue
it is quite unsatisfactory: each sub-problem is not solved
perfectly and adds noise to the next step, increasing the com-
plexity and the engineering effort required for the pipeline
to work as a whole. In this regard, the absence of communi-
cation between each sub-problem is quite telling: it would
seem more reasonable if they helped each other, i.e. dense
reconstruction should naturally benefit from the sparse scene
that was built to recover camera poses, and vice-versa. On
top of that, key steps in this pipeline are brittle and prone to
break in many cases [59]. For instance, the crucial stage of
SfM that serves to estimate all camera parameters, is typi-
cally known to fail in many common situations, e.g. when
the number of scene views is low [109], for objects with
non-Lambertian surfaces [16], in case of insufficient camera
motion [13], etc. This is concerning, because in the end, “an
MVS algorithm is only as good as the quality of the input
images and camera parameters” [32].

In this paper, we present DUSt3R, a radically novel ap-
proach for Dense Unconstrained Stereo 3D Reconstruction
from un-calibrated and un-posed cameras. The main com-
ponent is a network that can regress a dense and accurate
scene representation solely from a pair of images, without
prior information regarding the scene nor the cameras (not
even the intrinsic parameters). The resulting scene represen-
tation is based on 3D pointmaps with rich properties: they
simultaneously encapsulate (a) the scene geometry, (b) the
relation between pixels and scene points and (c) the rela-
tion between the two viewpoints. From this output alone,

practically all scene parameters (i.e. cameras and scene ge-
ometry) can be straightforwardly extracted. This is possible
because our network jointly processes the input images and
the resulting 3D pointmaps, thus learning to associate 2D
structures with 3D shapes, and having the opportunities of
solving multiple minimal problems simultaneously, enabling
internal ‘collaboration’ between them.

Our model is trained in a fully-supervised manner using
a simple regression loss, leveraging large public datasets for
which ground-truth annotations are either synthetically gen-
erated [69, 104], reconstructed from SfM softwares [56, 162]
or captured using dedicated sensors [25, 94, 122, 166]. We
drift away from the trend of integrating task-specific mod-
ules [165], and instead adopt a fully data-driven strategy
based on a generic transformer architecture, not enforcing
any geometric constraints at inference, but being able to ben-
efit from powerful pretraining schemes. The network learns
strong geometric and shape priors, which are reminiscent of
those commonly leveraged in MVS, like shape from texture,
shading or contours [111].

To fuse predictions from multiple images pairs, we revisit
bundle adjustment (BA) for the case of pointmaps, hereby
achieving full-scale MVS. We introduce a global alignment
procedure that, contrary to BA, does not involve minimiz-
ing reprojection errors. Instead, we optimize the camera
pose and geometry alignment directly in 3D space, which
is fast and shows excellent convergence in practice. Our
experiments show that the reconstructions are accurate and
consistent between views in real-life scenarios with various
unknown sensors. We further demonstrate that the same
architecture can handle real-life monocular and multi-view
reconstruction scenarios seamlessly. Examples of reconstruc-
tions are shown in Fig. 1 and in the accompanying video.

In summary, our contributions are fourfold.

First,
we present the first holistic end-to-end 3D reconstruction
pipeline from un-calibrated and un-posed images, that uni-
fies monocular and binocular 3D reconstruction. Second, we
introduce the pointmap representation for MVS applications,
that enables the network to predict the 3D shape in a canoni-
cal frame, while preserving the implicit relationship between
pixels and the scene. This effectively drops many constraints
of the usual perspective camera formulation. Third, we intro-
duce an optimization procedure to globally align pointmaps
in the context of multi-view 3D reconstruction. Our proce-
dure can extract effortlessly all usual intermediary outputs
of the classical SfM and MVS pipelines. In a sense, our ap-
proach unifies all 3D vision tasks and considerably simplifies
over the traditional reconstruction pipeline, making DUSt3R
seem simple and easy in comparison. Fourth, we demon-
strate promising performance on a range of 3D vision tasks
In particular, our all-in-one model achieves state-of-the-art
results on monocular and multi-view depth benchmarks, as
well as multi-view camera pose estimation.

2

2. Related Work

For the sake of space, we summarize here the most related
works in 3D vision, and refer the reader to the appendix in
Sec. C for a more comprehensive review.
Structure-from-Motion (SfM) [20, 21, 45, 48, 106] aims
at reconstructing sparse 3D maps while jointly determin-
ing camera parameters from a set of images. The tradi-
tional pipeline starts from pixel correspondences obtained
from keypoint matching [4, 5, 43, 63, 99] between multiple
images to determine geometric relationships, followed by
bundle adjustment to optimize 3D coordinates and camera
parameters jointly. Recently, the SfM pipeline has under-
gone substantial enhancements, particularly with the incor-
poration of learning-based techniques into its subprocesses.
These improvements encompass advanced feature descrip-
tion [26, 28, 97, 135, 167], more accurate image match-
ing [3, 17, 60, 82, 100, 120, 126, 145], featuremetric refine-
ment [59], and neural bundle adjustment [58, 153]. Despite
these advancements, the sequential structure of the SfM
pipeline persists, making it vulnerable to noise and errors in
each individual component.
MultiView Stereo (MVS) is the task of densely recon-
structing visible surfaces, which is achieved via triangu-
lation between multiple viewpoints.
In the classical for-
mulation of MVS, all camera parameters are supposed
to be provided as inputs. The fully handcrafted [32,
34, 107, 147, 175], the more recent scene optimization
based [31, 71, 76, 77, 143, 146, 148, 163], or learning
based [40, 53, 65, 86, 161, 164, 180] approaches all de-
pend on camera parameter estimates obtained via com-
plex calibration procedures, either during the data acqui-
sition [1, 23, 109, 166] or using Structure-from-Motion ap-
proaches [48, 106] for in-the-wild reconstructions. Yet, in
real-life scenarios, the inaccuracy of pre-estimated camera
parameters can be detrimental for these algorithms to work
properly. In this work, we propose instead to directly pre-
dict the geometry of visible surfaces without any explicit
knowledge of the camera parameters.
Direct RGB-to-3D. Recently, some approaches aiming at
directly predicting 3D geometry from a single RGB image
have been proposed. Since the problem is by nature ill-posed
without introducing additional assumptions, these methods
leverage neural networks that learn strong 3D priors from
large datasets to solve ambiguities. These methods can be
classified into two groups. The first group leverages class-
level object priors. For instance, Pavllo et al. [83–85] pro-
pose to learn a model that can fully recover shape, pose, and
appearance from a single image, given a large collection of
2D images. While this type of approach is powerful, it does
not allow to infer shape on objects from unseen categories. A
second group of work, closest to our method, focuses instead
on general scenes. These methods systematically build on
or re-use existing monocular depth estimation (MDE) net-

works [6, 91, 169, 171]. Depth maps indeed encode a form
of 3D information and, combined with camera intrinsics,
can straightforwardly yield pixel-aligned 3D point-clouds.
SynSin [151], for example, performs new viewpoint syn-
thesis from a single image by rendering feature-augmented
depthmaps knowing all camera parameters. Without cam-
era intrinsics, one solution is to infer them by exploiting
temporal consistency in video frames, either by enforcing a
global alignment et al. [156] or by leveraging differentiable
rendering with a photometric reconstruction loss [36, 117].
Another way is to explicitly learn to predict camera intrin-
sics, which enables to perform metric 3D reconstruction
from a single image when combined with MDE [168, 170].
All these methods are, however, intrinsically limited by the
quality of depth estimates, which arguably is ill-posed for
monocular settings.

In contrast, our network processes two viewpoints simul-
taneously in order to output depthmaps, or rather, pointmaps.
In theory, at least, this makes triangulation between rays
from different viewpoint possible. Multi-view networks for
3D reconstruction have been proposed in the past. They are
essentially based on the idea of building a differentiable SfM
pipeline, replicating the traditional pipeline but training it
end-to-end [131, 136, 184]. For that, however, ground-truth
camera intrinsics are required as input, and the output is gen-
erally a depthmap and a relative camera pose [136, 184]. In
contrast, our network has a generic architecture and outputs
pointmaps, i.e. dense 2D field of 3D points, which handle
camera poses implicitly and makes the regression problem
much better posed.
Pointmaps. Using a collection of pointmaps as shape rep-
resentation is quite counter-intuitive for MVS, but its us-
age is widespread for Visual Localization tasks, either in
scene-dependent optimization approaches [8, 9, 11] or scene-
agnostic inference methods [96, 124, 159]. Similarly, view-
wise modeling is a common theme in monocular 3D recon-
struction works [57, 113, 127, 141] and in view synthesis
works [151]. The idea being to store the canonical 3D shape
in multiple canonical views to work in image space. These
approaches usually leverage explicit perspective camera ge-
ometry, via rendering of the canonical representation.

3. Method

Before delving into the details of our method, we introduce
below the essential concept of pointmaps.
Pointmap. In the following, we denote a dense 2D field
of 3D points as a pointmap X ∈ RW ×H×3. In association
with its corresponding RGB image I of resolution W × H,
X forms a one-to-one mapping between image pixels and
3D scene points, i.e. Ii,j ↔ Xi,j, for all pixel coordinates
(i, j) ∈ {1 . . . W } × {1 . . . H}. We assume here that each
camera ray hits a single 3D point, i.e. ignoring the case of
translucent surfaces.

3

Figure 2. Architecture of the network F. Two views of a scene (I 1, I 2) are first encoded in a Siamese manner with a shared ViT encoder.
The resulting token representations F 1 and F 2 are then passed to two transformer decoders that constantly exchange information via
cross-attention. Finally, two regression heads output the two corresponding pointmaps and associated confidence maps. Importantly, the two
pointmaps are expressed in the same coordinate frame of the first image I 1. The network F is trained using a simple regression loss (Eq. (4))

Cameras and scene. Given the camera intrinsics K ∈ R3×3,
the pointmap X of the observed scene can be straight-
forwardly obtained from the ground-truth depthmap D ∈
RW ×H as Xi,j = K −1 [iDi,j, jDi,j, Di,j]⊤. Here, X is ex-
pressed in the camera coordinate frame. In the following, we
denote as X n,m the pointmap X n from camera n expressed
in camera m’s coordinate frame:

X n,m = PmP −1

(1)
with Pm, Pn ∈ R3×4 the world-to-camera poses for images
n and m, and h : (x, y, z) → (x, y, z, 1) the homogeneous
mapping.

n h (X n)

3.1. Overview

We wish to build a network that solves the 3D reconstruction
task for the generalized stereo case through direct regression.
To that aim, we train a network F that takes as input 2 RGB
images I 1, I 2 ∈ RW ×H×3 and outputs 2 corresponding
pointmaps X 1,1, X 2,1 ∈ RW ×H×3 with associated confi-
dence maps C 1,1, C 2,1 ∈ RW ×H . Note that both pointmaps
are expressed in the same coordinate frame of I 1, which
radically differs from existing approaches but offers key
advantages (see Secs. 1, 2, 3.3 and 3.4). For the sake of
clarity and without loss of generalization, we assume that
both images have the same resolution W × H, but naturally
in practice their resolution can differ.
Network architecture. The architecture of our network F
is inspired by CroCo [150], making it straightforward to
heavily benefit from CroCo pretraining [149]. As shown in
Fig. 2, it is composed of two identical branches (one for each
image) comprising each an image encoder, a decoder and
a regression head. The two input images are first encoded
in a Siamese manner by the same weight-sharing ViT en-
coder [27], yielding two token representations F 1 and F 2:

F 1 = Encoder(I 1), F 2 = Encoder(I 2).
The network then reasons over both of them jointly in the
decoder. Similarly to CroCo [150], the decoder is a generic
transformer network equipped with cross attention. Each

decoder block thus sequentially performs self-attention (each
token of a view attends to tokens of the same view), then
cross-attention (each token of a view attends to all other
tokens of the other view), and finally feeds tokens to a MLP.
Importantly, information is constantly shared between the
two branches during the decoder pass. This is crucial in
order to output properly aligned pointmaps. Namely, each
decoder block attends to tokens from the other branch:

i = DecoderBlock1
G1
i
i = DecoderBlock2
G2
i

(cid:0)G1
(cid:0)G2

i−1, G2
i−1, G1

i−1

i−1

(cid:1) ,
(cid:1) ,

for i = 1, . . . , B for a decoder with B blocks and initial-
ized with encoder tokens G1
0 := F 2. Here,
0 := F 1 and G2
DecoderBlockv
i (G1, G2) denotes the i-th block in branch
v ∈ {1, 2}, G1 and G2 are the input tokens, with G2 the
tokens from the other branch. Finally, in each branch a sep-
arate regression head takes the set of decoder tokens and
outputs a pointmap and an associated confidence map:

X 1,1, C 1,1 = Head1 (cid:0)G1
X 2,1, C 2,1 = Head2 (cid:0)G2

0, . . . , G1
B
0, . . . , G2
B

(cid:1) ,
(cid:1) .

Discussion. The output pointmaps X 1,1 and X 2,1 are re-
gressed up to an unknown scale factor. Also, it should be
noted that our generic architecture never explicitly enforces
any geometrical constraints. Hence, pointmaps do not neces-
sarily correspond to any physically plausible camera model.
Rather, we let the network learn all relevant priors present
from the train set, which only contains geometrically con-
sistent pointmaps. Using a generic architecture allows to
leverage strong pretraining technique, ultimately surpassing
what existing task-specific architectures can achieve. We
detail the learning process in the next section.

3.2. Training Objective

3D Regression loss. Our sole training objective is based
on regression in the 3D space. Let us denote the ground-
truth pointmaps as ¯X 1,1 and ¯X 2,1, obtained from Eq. (1)

4

ViTencoderTransformerDecoder1Head1ViTencoderTransformerDecoder2Head2Shared weightsPatchifyInformation sharingConfidence 𝐶1∈ℝ𝑊×𝐻Pointmap 𝑋1,1∈ℝ𝑊×𝐻×3Confidence 𝐶2∈ℝ𝑊×𝐻Pointmap 𝑋2,1∈ℝ𝑊×𝐻×3Common coordinate frame of camera 1 (image  𝐼1)Image 𝐼2∈ℝ𝑊×𝐻×3Image 𝐼1∈ℝ𝑊×𝐻×3Camera1(at origin)Camera2(unknown position)𝐹1𝐹2along with two corresponding sets of valid pixels D1, D2 ⊆
{1 . . . W } × {1 . . . H} on which the ground-truth is defined.
The regression loss for a valid pixel i ∈ Dv in view v ∈
{1, 2} is simply defined as the Euclidean distance:
(cid:13)
(cid:13)
(cid:13)
(cid:13)

ℓregr(v, i) =

¯X v,1
i

i −

X v,1

(cid:13)
(cid:13)
(cid:13)
(cid:13)

1
¯z

1
z

(2)

.

To handle the scale ambiguity between prediction and
ground-truth, we normalize the predicted and ground-truth
pointmaps by scaling factors z = norm(X 1,1, X 2,1) and
¯z = norm( ¯X 1,1, ¯X 2,1), respectively, which simply repre-
sent the average distance of all valid points to the origin:

norm(X 1, X 2) =

1
|D1| + |D2|

(cid:88)

(cid:88)

v∈{1,2}

i∈Dv

∥X v

i ∥ .

(3)

Confidence-aware loss. In reality, and contrary to our as-
sumption, there are ill-defined 3D points, e.g. in the sky or
on translucent objects. More generally, some parts in the
image are typically harder to predict that others. We thus
jointly learn to predict a score for each pixel which repre-
sents the confidence that the network has about this particular
pixel. The final training objective is the confidence-weighted
regression loss from Eq. (2) over all valid pixels:

Lconf =

(cid:88)

(cid:88)

v∈{1,2}

i∈Dv

C v,1
i

ℓregr(v, i) − α log C v,1

i

,

(4)

i

where C v,1
is the confidence score for pixel i, and α is a
hyper-parameter controlling the regularization term [137].
To ensure a strictly positive confidence, we typically define
C v,1
i = 1 + exp (cid:103)C v,1
i > 1. This has the effect of forcing
the network to extrapolate in harder areas, e.g. like those
ones covered by a single view. Training network F with
this objective allows to estimate confidence scores without
an explicit supervision. Examples of input image pairs with
their corresponding outputs are shown in Fig. 3 and in the
appendix in Figs. 4, 5 and 8.

3.3. Downstream Applications

The rich properties of the output pointmaps allows us to
perform various convenient operations with relative ease.
Point matching. Establishing correspondences between pix-
els of two images can be trivially achieved by nearest neigh-
bor (NN) search in the 3D pointmap space. To minimize
errors, we typically retain reciprocal (mutual) correspon-
dences M1,2 between images I 1 and I 2, i.e. we have:

M1,2 = {(i, j) | i = NN1,2
with NNn,m

(i) = arg min

1 (j) and j = NN2,1
(cid:13)
j − X m,k
(cid:13)X n,k
(cid:13)

1 (i)}
(cid:13)
(cid:13)
(cid:13) .

k

i

j∈{0,...,W H}

Recovering intrinsics. By definition, the pointmap X 1,1 is
expressed in I 1’s coordinate frame. It is therefore possible
to estimate the camera intrinsic parameters by solving a
simple optimization problem. In this work, we assume that

5

the principal point is approximately centered and pixel are
squares, hence only the focal f ∗

f ∗
1 = arg min

f1

W
(cid:88)

H
(cid:88)

i=0

j=0

C 1,1
i,j

1 remains to be estimated:
(cid:13)
(cid:13)
(cid:13)
(cid:13)
(cid:13)

i,j,0, X 1,1
X 1,1
i,j,2

(cid:13)
(cid:13)
(i′, j′) − f1
(cid:13)
(cid:13)
(cid:13)

(X 1,1

i,j,1)

,

2 and j′ = j − H

with i′ = i − W
2 . Fast iterative solvers, e.g.
based on the Weiszfeld algorithm [88], can find the optimal
1 in a few iterations. For the focal f ∗
f ∗
2 of the second camera,
the simplest option is to perform the inference for the pair
(I 2, I 1) and use above formula with X 2,2 instead of X 1,1.
Relative pose estimation can be achieved in several fashions.
One way is to perform 2D matching and recover intrinsics
as described above, then estimate the Epipolar matrix and
recover the relative pose [45]. Another, more direct, way is
to compare the pointmaps X 1,1 ↔ X 1,2 (or, equivalently,
X 2,2 ↔ X 1,2) using Procrustes alignment [64] to get the
relative pose P ∗ = [R∗|t∗]:

R∗, t∗ = arg min

σ,R,t

i C 1,2
C 1,1

i

(cid:88)

i

(cid:13)
(cid:13)σ(RX 1,1
(cid:13)

i + t) − X 1,2

i

(cid:13)
2
(cid:13)
(cid:13)

,

which can be achieved in closed-form. Procrustes align-
ment is, unfortunately, sensitive to noise and outliers. A
more robust solution is finally to rely on RANSAC [30] with
PnP [45, 52].
Absolute pose estimation, also termed visual localization,
can likewise be achieved in several different ways. Let I Q de-
note the query image and I B the reference image for which
2D-3D correspondences are available. First, intrinsics for
I Q can be estimated from X Q,Q. One possibility consists of
obtaining 2D correspondences between I Q and I B, which
in turn yields 2D-3D correspondences for I Q, and then run-
ning PnP-RANSAC [30, 52]. Another solution is to get the
relative pose between I Q and I B as described previously.
Then, we convert this pose to world coordinate by scaling it
appropriately, according to the scale between X B,B and the
ground-truth pointmap for I B.

3.4. Global Alignment

The network F presented so far can only handle a pair of
images. We now present a fast and simple post-processing
optimization for entire scenes that enables the alignment
of pointmaps predicted from multiple images into a joint
3D space. This is possible thanks to the rich content of
our pointmaps, which encompasses by design two aligned
point-clouds and their corresponding pixel-to-3D mapping.
Pairwise graph. Given a set of images {I 1, I 2, . . . , I N }
for a given scene, we first construct a connectivity graph
G(V, E) where N images form vertices V and each edge
e = (n, m) ∈ E indicates that images I n and I m shares
some visual content. To that aim, we either use existing
off-the-shelf image retrieval methods, or we pass all pairs
through network F (inference takes ≈40ms on a H100 GPU)

Figure 3. Reconstruction examples on two scenes never seen during training. From left to right: RGB, depth map, confidence map,
reconstruction. The left scene shows the raw result output from F(I 1, I 2). The right scene shows the outcome of global alignment (Sec. 3.4).

and measure their overlap based on the average confidence
in both pairs, then we filter out low-confidence pairs.
Global optimization. We use the connectivity graph G
to recover globally aligned pointmaps {χn ∈ RW ×H×3}
for all cameras n = 1 . . . N . To that aim, we first pre-
dict, for each image pair e = (n, m) ∈ E, the pair-
wise pointmaps X n,n, X m,n and their associated confidence
maps C n,n, C m,n. For the sake of clarity, let us define
X n,e := X n,n and X m,e := X m,n. Since our goal involves
to rotate all pairwise predictions in a common coordinate
frame, we introduce a pairwise pose Pe ∈ R3×4 and scaling
σe > 0 associated to each pair e ∈ E. We then formulate the
following optimization problem:

χ∗ = arg min

(cid:88)

(cid:88)

HW
(cid:88)

χ,P,σ

e∈E

v∈e

i=1

C v,e
i

∥χv

i − σePeX v,e

i ∥ .

(5)

e σe = 1.

Here, we abuse notation and write v ∈ e for v ∈ {n, m} if
e = (n, m). The idea is that, for a given pair e, the same
rigid transformation Pe should align both pointmaps X n,e
and X m,e with the world-coordinate pointmaps χn and χm,
since X n,e and X m,e are by definition both expressed in the
same coordinate frame. To avoid the trivial optimum where
σe = 0, ∀e ∈ E, we enforce that (cid:81)
Recovering camera parameters. A straightforward
extension to this framework enables to recover all
:=
cameras parameters.
n h(K −1
P −1
i,j]) (i.e. enforcing a standard
camera pinhole model as in Eq. (1)), we can thus esti-
mate all camera poses {Pn}, associated intrinsics {Kn}
and depthmaps {Dn} for n = 1 . . . N .
Discussion. We point out that, contrary to traditional bundle
adjustment, this global optimization is fast and simple to
Indeed, we are not minimizing 2D
perform in practice.
reprojection errors, as bundle adjustment normally does, but
3D projection errors. The optimization is carried out using
standard gradient descent and typically converges after a few
hundred steps, requiring mere seconds on a standard GPU.

By simply replacing χn
i,j

i,j; jDn

n [iDn

i,j; Dn

4. Experiments with DUSt3R

Training data. We train our network with a mixture
of eight datasets: Habitat [104], MegaDepth [56], ARK-
itScenes [25], MegaDepth [56], Static Scenes 3D [110],
Blended MVS [162], ScanNet++ [166], CO3D-v2 [94] and

6

Waymo [122]. These datasets feature diverse scenes types:
indoor, outdoor, synthetic, real-world, object-centric, etc.
When image pairs are not directly provided with the dataset,
we extract them based on the method described in [149].
Specifically, we utilize off-the-shelf image retrieval and point
matching algorithms to match and verify image pairs. All in
all, we extract 8.5M pairs in total.

Training details. During each epoch, we randomly sam-
ple an equal number of pairs from each dataset to equal-
ize disparities in dataset sizes. We wish to feed relatively
high-resolution images to our network, say 512 pixels in
the largest dimension. To mitigate the high cost associated
with such input, we train our network sequentially, first on
224×224 images and then on larger 512-pixel images. We
randomly select the image aspect ratios for each batch (e.g.
16/9, 4/3, etc), so that at test time our network is familiar
with different image shapes. We simply crop images to the
desired aspect-ratio, and resize so that the largest dimension
is 512 pixels.

We use standard data augmentation techniques and train-
ing set-up overall. Our network architecture comprises a
Vit-Large for the encoder [27], a ViT-Base for the decoder
and a DPT head [91]. We refer to the appendix in Sec. F
for more details on the training and architecture. Before
training, we initialize our network with the weights of an off-
the-shelf CroCo pretrained model [149]. Cross-View com-
pletion (CroCo) is a recently proposed pretraining paradigm
inspired by MAE [46] that has been shown to excel on var-
ious downstream 3D vision tasks, and is thus particularly
suited to our framework. We ablate in Sec. 4.6 the impact of
CroCo pretraining and increase in image resolution.

Evaluation. In the remainder of this section, we benchmark
DUSt3R on a representative set of classical 3D vision tasks,
each time specifying datasets, metrics and comparing per-
formance with existing state-of-the-art approaches. We em-
phasize that all results are obtained with the same DUSt3R
model (our default model is denoted as ‘DUSt3R 512’, other
DUSt3R models serves for the ablations in Section Sec. 4.6),
i.e. we never finetune our model on a particular downstream
task. During test, all test images are rescaled to 512px while
preserving their aspect ratio. Since there may exist different
‘routes’ to extract task-specific outputs from DUSt3R, as
described in Sec. 3.3 and Sec. 3.4, we precise each time the

employed method.
Qualitative results. DUSt3R yields high-quality dense 3D
reconstructions even in challenging situations. We refer
the reader to the appendix in Sec. B for non-cherrypicked
visualizations of pairwise and multi-view reconstructions.

4.1. Visual Localization

Datasets and metrics. We first evaluate DUSt3R for the
task of absolute pose estimation on the 7Scenes [114] and
Cambridge Landmarks datasets [49]. 7Scenes contains 7
indoor scenes with RGB-D images from videos and their
6-DOF camera poses. Cambridge-Landmarks contains 6 out-
door scenes with RGB images and their associated camera
poses, which are obtained via SfM. We report the median
translation and rotation errors in (cm/◦), respectively.
Protocol and results. To compute camera poses in world
coordinates, we use DUSt3R as a 2D-2D pixel matcher (see
Section 3.3) between a query and the most relevant database
images obtained using off-the-shelf image retrieval AP-
GeM [95]. In other words, we simply use the raw pointmaps
output from F(I Q, I B) without any refinement, where I Q is
the query image and I B is a database image. We use the top
20 retrieved images for Cambridge-Landmarks and top 1 for
7Scenes and leverage the known query intrinsics. For results
obtained without using ground-truth intrinsics parameters,
refer to the appendix in Sec. E.

We compare our results against the state of the art in Ta-
ble 1 for each scene of the two datasets. Our method obtains
comparable accuracy compared to existing approaches, be-
ing feature-matching ones [101, 103] or end-to-end learning-
based methods [11, 55, 102, 125, 152], even managing to out-
perform strong baselines like HLoc [101] in some cases. We
believe this to be significant for two reasons. First, DUSt3R
was never trained for visual localisation in any way. Second,
neither query image nor database images were seen during
DUSt3R’s training.

4.2. Multi-view Pose Estimation

We now evaluate DUSt3R on multi-view relative pose esti-
mation after the global alignment from Sec. 3.4.
Datasets. Following [140], we use two multi-view datasets,
CO3Dv2 [94] and RealEstate10k [186] for the evaluation.
CO3Dv2 contains 6 million frames extracted from approxi-
mately 37k videos, covering 51 MS-COCO categories. The
ground-truth camera poses are annotated using COLMAP
from 200 frames in each video. RealEstate10k is an in-
door/outdoor dataset with 10 million frames from about 80K
video clips on YouTube, the camera poses being obtained
by SLAM with bundle adjustment. We follow the protocol
introduced in [140] to evaluate DUSt3R on 41 categories
from CO3Dv2 and 1.8K video clips from the test set of
RealEstate10k. For each sequence, we random select 10
frames and feed all possible 45 pairs to DUSt3R.

Baselines and metrics. We compare DUSt3R pose es-
timation results, obtained either from PnP-RANSAC or
global alignment, against the learning-based RelPose [177],
PoseReg [140] and PoseDiffusion [140], and structure-based
PixSFM [59], COLMAP+SPSG (COLMAP [107] extended
with SuperPoint [26] and SuperGlue [100]). Similar to [140],
we report the Relative Rotation Accuracy (RRA) and Rel-
ative Translation Accuracy (RTA) for each image pair to
evaluate the relative pose error and select a threshold τ = 15
to report RTA@15 and RRA@15. Additionally, we calcu-
late the mean Average Accuracy (mAA)@30, defined as the
area under the curve accuracy of the angular differences at
min(RRA@30, RTA@30).

Results. As shown in Table 2, DUSt3R with global
alignment achieves the best overall performance on the
two datasets and significantly surpasses the state-of-the-art
PoseDiffusion [140]. Moreover, DUSt3R with PnP also
demonstrates superior performance over both learning and
structure-based existing methods. It is worth noting that
RealEstate10K results reported for PoseDiffusion are from
the model trained on CO3Dv2. Nevertheless, we assert that
our comparison is justified considering that RealEstate10K
is not used either during DUSt3R’s training. We also report
performance with less input views (between 3 and 10) in
the appendix (Sec. D), in which case DUSt3R also yields
excellent performance on both benchmarks.

4.3. Monocular Depth

For this monocular task, we simply feed the same input im-
age I to the network as F(I, I). By design, depth prediction
is simply the z coordinate in the predicted 3D pointmap.

Datasets and metrics. We benchmark DUSt3R on
two outdoor (DDAD [41], KITTI [35]) and three indoor
(NYUv2 [115], BONN [80], TUM [119]) datasets. We com-
pare DUSt3R ’s performance to state-in-the-art methods
categorized in supervised, self-supervised and zero-shot set-
tings, this last category corresponding to DUSt3R. We use
two metrics commonly used in the monocular depth evalua-
tions [6, 117]: the absolute relative error AbsRel between
target y and prediction ˆy, AbsRel = |y − ˆy|/y, and the pre-
diction threshold accuracy, δ1.25 = max(ˆy/y, y/ˆy) < 1.25.

Results.
In zero-shot setting, the state of the art is rep-
resented by the recent SlowTv [117]. This approach col-
lected a large mixture of curated datasets with urban, natu-
ral, synthetic and indoor scenes, and trained one common
model. For every dataset in the mixture, camera parameters
are known or estimated with COLMAP. As Table 2 shows,
DUSt3R adapts well to outdoor and indoor environments.
It outperforms the self-supervised baselines [6, 37, 121]
and performs on-par with state-of-the-art supervised base-
lines [91, 174].

7

Methods

M AS [103]

F

HLoc [101]

7Scenes (Indoor) [114]
Chess Fire Heads Office Pumpkin Kitchen Stairs

Cambridge (Outdoor) [49]
S. Facade O. Hospital K. College St.Mary’s G. Court

4/1.96 3/1.53 2/1.45 9/3.61 8/3.10
2/0.79 2/0.87 2/0.92 3/0.91 5/1.12

7/3.37
4/1.25

3/2.22
6/1.62

E
2
E

2/1.10 2/1.24 1/1.82 3/1.15 4/1.34
DSAC* [11]
4/1.0
2/0.7 2/0.9 1/0.9 3/0.8
HSCNet [55]
2/0/80 2/0.73 1/0.82 3/0.82 4/1.21
PixLoc [102]
3/0.76 5/1.09 3/1.92 6/0.86 8/1.27
SC-wLS [152]
2/0.81 3/1.11 2/1.17 3/0.98 4/1.11
NeuMaps [125]
DUSt3R 224-NoCroCo 5/1.76 6/2.02 3/1.75 5/1.54 9/2.35
3/0.96 3/1.02 1/1.00 4/1.04 5/1.26
DUSt3R 224
3/0.97 3/0.95 2/1.37 3/1.01 4/1.14
DUSt3R 512

3/1.16
4/1.68
3/0.8
4/1.2
3/1.20
5/1.30
9/1.43 12/2.80
4/1.33
4/1.12
6/1.82 34/7.81
4/1.36 21/4.08
4/1.34 11/2.84

4/0.21
4/0.2

5/0.3
6/0.3
5/0.23
11/0.7
6/0.25
24/1.33
9/0.38
6/0.26

20/0.36
15/0.3

15/0.3
19/0.3
16/0.32
42/1.7
19/0.36
79/1.17
26/0.46
17/0.33

13/0.22
12/0.20

15/0.3
18/0.3
14/0.24
14/0.6
14/0.19
69/1.15
20/0.32
11/0.20

8/0.25
7/0.21

24/0.13
11/0.16

49/0.3
13/0.4
28/0.2
9/0.3
30/0.14
10/0.34
164/0.9
39/1.3
6/ 0.10
17/0.53
46/1.51 143/1.32
36/0.24
11/0.38
7/0.24
38/0.16

Table 1. Absolute camera pose on 7Scenes [114] and Cambridge-Landmarks [49] datasets. We report the median translation and rotation
errors (cm/◦) to feature matching (FM) based and end-to-end (E2E) learning-base methods. The best results at each category are in bold.
RealEstate10K
mAA(30)

Co3Dv2 [94]
RRA@15 RTA@15 mAA(30)

Indoor
NYUD-v2 [115]
Rel↓

δ1.25 ↑ Rel ↓

Methods

BONN [80]

TUM [119]

KITTI [35]

DDAD[41]

Outdoor

δ1.25 ↑

δ1.25 ↑

δ1.25 ↑

δ1.25 ↑

Train

Rel↓

Rel↓

Rel↓

Methods

DPT-BEiT[91]
NeWCRFs[174]
Monodepth2 [37]
SC-SfM-Learners [6]
SC-DepthV3 [121]
MonoViT[182]
RobustMIX [92]
SlowTv [117]
DUSt3R 224-NoCroCo
DUSt3R 224
DUSt3R 512

D
D
SS
SS
SS
SS
T
T
T
T
T

10.70
9.59
23.91
16.92
14.20
-
-
12.63
19.63
16.32
13.88

84.63
82.92
75.22
77.28
81.27
-
-
79.34
70.03
77.58
81.17

9.45
5.43
11.42
11.83
11.79
09.92
18.25
(6.84)
20.10
16.97
10.74

89.27
91.54
86.90
86.61
86.39
90.01
76.95
(56.17)
71.21
77.89
86.60

-
-
56.49
21.11
12.58
-
-
-
14.44
11.05
8.08

-
-
35.18
71.40
88.92
-
-
-
86.00
89.95
93.56

5.40
6.22
16.19
13.79
12.34
-
11.77
11.59
14.51
10.28
6.50

96.54
95.58
74.50
79.57
84.80
-
90.45
87.23
81.06
88.92
94.09

10.45
14.63
31.20
22.29
16.28
-
15.65
15.02
22.14
17.61
14.17

89.68
82.95
47.42
64.30
79.67

86.59
80.86
66.26
75.44
79.89

RelPose [177]
Colmap+SPSG [26, 100]
PixSfM [59]
PosReg [140]
PoseDiffusion [140]

DUSt3R 512 (w/ PnP)
DUSt3R 512 (w/ GA)

57.1
36.1
33.7
53.2
80.5

94.3
96.2

-
27.3
32.9
49.1
79.8

88.4
86.8

-
25.3
30.1
45.0
66.5

77.2
76.7

-
45.2
49.4
-
48.0

61.2
67.7

Table 2. Left: Monocular depth estimation on multiple benchmarks. D-Supervised, SS-Self-supervised, T-transfer (zero-shot). (Parentheses)
refers to training on the same set. Right: Multi-view pose regression on the CO3Dv2 [94] and RealEst10K [186] with 10 random frames.

4.4. Multi-view Depth

We evaluate DUSt3R for the task of multi-view stereo
depth estimation. Likewise, we extract depthmaps as the
z-coordinate of predicted pointmaps. In the case where mul-
tiple depthmaps are available for the same image, we rescale
all predictions to align them together and aggregate all pre-
dictions via a simple averaging weighted by the confidence.
Datasets and metrics. Following [110], we evaluate it on
the DTU [1], ETH3D [109], Tanks and Temples [50], and
ScanNet [23] datasets. We report the Absolute Relative Error
(rel) and Inlier Ratio (τ ) with a threshold of 1.03 on each
test set and the averages across all test sets. Note that we
do not leverage the ground-truth camera parameters and
poses nor the ground-truth depth ranges, so our predictions
are only valid up to a scale factor.
In order to perform
quantitative measurements, we thus normalize predictions
using the medians of the predicted depths and the ground-
truth ones, as advocated in [110].
Results. We observe in Table 3 that DUSt3R achieves state-
of-the-art accuracy on ETH-3D and outperforms most recent
state-of-the-art methods overall, even those using ground-
truth camera poses. Timewise, our approach is also much
faster than the traditional COLMAP pipeline [106, 107].
This showcases the applicability of our method on a large
variety of domains, either indoors, outdoors, small scale or
large scale scenes, while not having been trained on the test
domains, except for the ScanNet test set, since the train split

is part of the Habitat dataset.

4.5. 3D Reconstruction

Finally, we measure the quality of our full reconstructions
obtained after the global alignment procedure described
in Sec. 3.4. We again emphasize that our method is the
first one to enable global unconstrained MVS, in the sense
that we have no prior knowledge regarding the camera intrin-
sic and extrinsic parameters. In order to quantify the quality
of our reconstructions, we simply align the predictions to the
ground-truth coordinate system. This is done by fixing the
parameters as constants in Sec. 3.4. This leads to consistent
3D reconstructions expressed in the coordinate system of the
ground-truth.
Datasets and metrics. We evaluate our predictions on the
DTU [1] dataset. We apply our network in a zero-shot setting,
i.e. we do not finetune on the DTU train set and apply our
model as is.
In Tab. 4 we report the averaged accuracy,
averaged completeness and overall averaged error metrics as
provided by the authors of the benchmarks. The accuracy for
a point of the reconstructed shape is defined as the smallest
Euclidean distance to the ground-truth, and the completeness
of a point of the ground-truth as the smallest Euclidean
distance to the reconstructed shape. The overall is simply
the mean of both previous metrics.
Results. Our method does not reach the accuracy levels of
the best methods. In our defense, these methods all lever-

8

Methods

✓
✓

✓
✓
✓
✓
✓

GT GT
Pose Range Intrinsics
✓ ×
COLMAP [106, 107]
COLMAP Dense [106, 107] ✓ ×
✓ ✓
MVSNet [161]
✓ ✓
MVSNet Inv. Depth [161]
✓ ✓
Vis-MVSSNet [176]
✓ ✓
MVS2D ScanNet [160]
✓ ✓
MVS2D DTU [160]
✓ ×
DeMon [136]
✓ ×
DeepV2D KITTI [131]
✓ ×
DeepV2D ScanNet [131]
✓ ×
MVSNet [161]
✓ ×
MVSNet Inv. Depth [161]
✓ ×
Vis-MVSNet [176]
✓ ×
MVS2D ScanNet [160]
✓ ×
MVS2D DTU [160]
Robust MVD Baseline [110] ✓ ×
×
DeMoN [136]
×
DeepV2D KITTI [131]
×
DeepV2D ScanNet [131]
×
DUSt3R 224-NoCroCo
×
DUSt3R 224
×
DUSt3R 512

✓
✓
✓
✓
✓
✓
✓
✓
✓

×
×
×
×
×
×

✓
✓
✓

×
×
×

(a)

(b)

(c)

(d)

GT Align

KITTI

rel ↓

τ ↑

ScanNet
rel ↓

ETH3D

τ ↑ rel ↓

τ ↑

DTU
rel ↓

T&T

Average

τ ↑ rel↓

τ ↑

rel↓

τ ↑ time (s)↓

9.3 67.8 ≈ 3 min
40.2 48.8 ≈ 3 min

×
×

12.0 58.2
26.9 52.7

14.6
38.0

34.2 16.4 55.1
22.5 89.8 23.2

24.6
22.7
8.9
8.7 (27.2)
32.3
0.7

×
22.7 36.1
×
18.6 30.7
×
9.5 55.4
×
21.2
× 226.6
×
75.0
16.7 13.4
× (20.4) (16.3)
25.8
×
61.9
(3.8)
5.2
×
14.0 35.8 1568.0
×
65.2
8.1
29.6
×
10.3 54.4
84.9
×
(4.5)
0.0
73.4
×
51.5
93.3
0.0
×
7.4
7.1 41.9

20.4 35.4 31.4
20.9 21.6 35.6
33.5 10.8 43.3
(5.3) 27.4
4.8
11.1 99.0 11.6

0.0 19.0 16.2
9.4
8.1 30.1
(60.2) 18.7 28.7

23.7
24.6
9.2
8.3 (4429.1)
5.8

5.7 507.7
28.5 60.3
15.6 51.5 17.4 (374.2)
5.0

(54.1) 30.7 14.4
0.0
9.0 42.6

1.6 78.0

38.4

96.5
2.7 95.0
69.3 25.7 76.4

0.7
20.8
(1.8) (86.0)
8.3 73.0
(1.8) (86.7)
6.5 74.6
4.1 87.2
(1.8) (87.4)
17.2
4.4
(3.6) (64.2) 25.8 28.0

9.8 29.2

18.6 49.4
14.2 49.7
7.0 61.4
24.4
6.6
77.5 23.1

(28.7) (48.9) 51.4 14.6

30.4 11.9
11.5 17.6 18.3
27.9 10.3
8.2 38.5
9.6
27.4 33.5 38.0
25.4 31.9
(0.1) 118.2 50.7 1327.4 20.1
47.0 21.2
(1.7) 21.1 65.6 108.4 31.0
34.0 27.5
57.9 56.4 11.1
62.4 18.8
0.0
6.3 56.0
5.0 75.1

(1.6) (92.3) 87.5
82.0

2.7

∥t∥
21.0 17.4 15.4
12.0
15.5 15.2
11.1 27.1 10.1
23.7
(3.1) (74.9)
med
(4.4)
(54.8) 11.8 29.3
med
10.0 36.2
7.54 40.00 9.51 40.07
med 15.14 21.16
med 15.39 26.69 (5.86) (50.84) 4.71 61.74
9.11 39.49 (4.93) (60.20) 2.91 76.91
med

33.0

16.6 13.0 23.2
21.8
9.1
8.1 34.1
24.8
7.7
8.9 46.4
3.56 62.83 11.12 37.90
2.76 77.32 5.54 56.38
3.52 69.33 3.17 76.68

16.0 18.3
22.6 22.7
8.6 39.9
9.37 40.39
6.85 54.59
4.73 64.52

0.07
0.32
0.70
0.04
0.05

0.08
1.43
2.15
0.15
0.28
0.82
0.05
0.06
0.06

0.08
2.07
3.57
0.05
0.05
0.13

Table 3. Multi-view depth evaluation with different settings: a) Classical approaches; b) with poses and depth range, without alignment; c)
absolute scale evaluation with poses, without depth range and alignment; d) without poses and depth range, but with alignment. (Parentheses)
denote training on data from the same domain. The best results for each setting are in bold.

age GT poses and train specifically on the DTU train set
whenever applicable. Furthermore, best results on this task
are usually obtained via sub-pixel accurate triangulation, re-
quiring the use of explicit camera parameters, whereas our
approach relies on regression, which is known to be less ac-
curate. Yet, without prior knowledge about the cameras, we
reach an average accuracy of 2.7mm, with a completeness
of 0.8mm, for an overall average distance of 1.7mm. We
believe this level of accuracy to be of great use in practice,
considering the plug-and-play nature of our approach.

4.6. Ablations

We ablate the impact of the CroCo pretraining and image
resolution on DUSt3R’s performance. We report results in
tables Tab. 1, Tab. 2, Tab. 3 for the tasks mentioned above.
Overall, the observed consistent improvements suggest the
crucial role of pretraining and high resolution in modern
data-driven approaches, as also noted by [78, 149].

5. Conclusion

We presented a novel paradigm to solve not only 3D recon-
struction in-the-wild without prior information about scene
nor cameras, but a whole variety of 3D vision tasks as well.

9

(a)

(b)

Methods
Camp [12]
Furu [33]
Tola [134]
Gipuma [34]

MVSNet [161]
CVP-MVSNet [158]
UCS-Net [18]
CER-MVS [65]
CIDER [157]
CasMVSNet [40]
PatchmatchNet [139]
GeoMVSNet [180]

DUSt3R 512

GT cams Acc.↓ Comp.↓ Overall↓

✓
✓
✓
✓

✓
✓
✓
✓
✓
✓
✓
✓

×

0.835
0.613
0.342
0.283

0.396
0.296
0.338
0.359
0.417
0.325
0.427
0.331

0.554
0.941
1.190
0.873

0.527
0.406
0.349
0.305
0.437
0.385
0.277
0.259

2.677

0.805

0.695
0.777
0.766
0.578

0.462
0.351
0.344
0.332
0.427
0.355
0.352
0.295

1.741

Table 4. MVS results on the DTU dataset, in mm. Traditional
handcrafted methods (a) have been overcome by learning-based
approaches (b) that train on this specific domain.

Figure 4. Example of 3D reconstruction of an unseen MegaDepth
scene from two images (top-left). Note this is the raw output of
the network, i.e. we show the output depthmaps (top-center, see
Eq. (8)) and confidence maps (top-right), as well as two different
viewpoints on the colored pointcloud (middle and bottom). Camera
parameters are recovered from the raw pointmaps, see Sec. 3.3
in the main paper. DUSt3R handles strong viewpoint and focal
changes without apparent problems

Example of 3D reconstruction of an unseen
Figure 5.
MegaDepth [56] scene from two images only. Note this is the
raw output of the network, i.e. we show the output depthmaps
(top-center) and confidence maps (top-right), as well as different
viewpoints on the colored pointcloud (middle and bottom). Camera
parameters are recovered from the raw pointmaps, see Sec. 3.3
in the main paper. DUSt3R handles strong viewpoint and focal
changes without apparent problems

10

Figure 6. Example of 3D reconstruction from two images only of unseen scenes, namely KingsCollege(Top-Left), OldHospital (Top-
Middle), StMarysChurch(Top-Right), ShopFacade(Bottom-Left), GreatCourt(Bottom-Right). Note this is the raw output of the network, i.e.
we show new viewpoints on the colored pointclouds. Camera parameters are recovered from the raw pointmaps, see Sec. 3.3 in the main
paper.

Figure 7. Example of 3D reconstruction from two images only of unseen scenes, namely Chess, Fire, Heads, Office (Top-Row), Pumpkin,
Kitchen, Stairs (Bottom-Row). Note this is the raw output of the network, i.e. we show new viewpoints on the colored pointclouds. Camera
parameters are recovered from the raw pointmaps, see Sec. 3.3 in the main paper.

11

Figure 8. Examples of 3D reconstructions from nearly opposite viewpoints. For each of the 4 cases (motorcycle, toaster, bench, stop
sign), we show the two input images (top-left) and the raw output of the network: output depthmaps (top-center) and confidence maps
(top-right), as well as two different views on the colored point-clouds (middle and bottom). Camera parameters are recovered from the raw
pointmaps, see Sec. 3.3 in the main paper. DUSt3R handles drastic viewpoint changes without apparent issues, even when there is almost no
overlapping visual content between images, e.g. for the stop sign and motorcycle. Note that these example cases are not cherry-picked; they
are randomly chosen from the set of unseen CO3D v2 sequences. Please refer to the video for animated visualizations.

12

Figure 9. Reconstruction example from 4 random frames of a RealEstate10K indoor sequence, after global alignment. On the left-hand side,
we show the 4 input frames, and on the right-hand side the resulting point-cloud and the recovered camera intrinsics and poses.

13

Appendix

This appendix provides additional details and qualitative
results of DUSt3R. We first present in Sec. B qualitative pair-
wise predictions of the presented architecture on challenging
real-life datasets. This section also contains the description
of the video accompanying this material. We then propose
an extended related works in Sec. C, encompassing a wider
range of methodological families and geometric vision tasks.
Sec. D provides auxiliary ablative results on multi-view pose
estimation, that did not fit in the main paper. We then report
in Sec. E results on an experimental visual localization task,
where the camera intrinsics are unknown. Finally, we details
the training and data augmentation procedures in Sec. F.

B. Qualitative results

Point-cloud visualizations. We present some visualiza-
tion of DUSt3R’s pairwise results in Figs. 4 to 8. Note
these scenes were never seen during training and were not
cherry-picked. Also, we did not post-process these results,
except for filtering out low-confidence points (based on the
output confidence) and removing sky regions for the sake of
visualization, i.e. these figures accurately represent the raw
output of DUSt3R. Overall, the proposed network is able
to perform highly accurate 3D reconstruction from just two
images. In Fig. 9, we show the output of DUSt3R after the
global alignment stage. In this case, the network has pro-
cessed all pairs of the 4 input images, and outputs 4 spatially
consistent pointmaps along with the corresponding camera
parameters.

Note that, for the case of image sequences captured with
the same camera, we never enforce the fact that camera
intrinsics must be identical for every frame, i.e. all intrinsic
parameters are optimized independently. This remains true
for all results reported in this appendix and in the main paper,
e.g. on multi-view pose estimation with the CO3Dv2 [94]
and RealEstate10K [186] datasets.
Supplementary Video. We attach to this appendix a video
showcasing the different steps of DUSt3R. In the video, we
demonstrate dense 3D reconstruction from a small set of
raw RGB images, without using any ground-truth camera
parameters (i.e. unknown intrinsic and extrinsic parameters).
We show that our method can seamlessly handle monocular
predictions, and is able to perform reconstruction and cam-
era pose estimation in extreme binocular cases, where the
cameras are facing each other. In addition, we show some
qualitative reconstructions of rather large scale scenes from
the ETH3D dataset [109].

C. Extended Related Work

For the sake of exposition, Section 2 of the main paper
covered only some (but not all) of the most related works.
Because this work covers a large variety of geometric tasks,

we complete it in this section with a few equally important
topics.
Implicit Camera Models. In our work, we do not explicitly
output camera parameters. Likewise, there are several works
aiming to express 3D shapes in a canonical space that is
not directly related to the input viewpoint. Shapes can be
stored as occupancy in regular grids [19, 98, 112, 118, 138,
154, 155], octree structures [128], collections of parametric
surface elements [39], point clouds encoders [29, 66, 67],
free-form deformation of template meshes [89] or per-view
depthmaps [54]. While these approaches arguably perform
classification and not actual 3D reconstruction [129], all-
in-all, they work only in very constrained setups, usually
on ShapeNet [14] and have trouble generalizing to natural
scenes with non object-centric views [187]. The question
of how to express a complex scene with several object in-
stances in a single canonical frame had yet to be answered:
in this work, we also express the reconstruction in a canoni-
cal reference frame, but thanks to our scene representation
(pointmaps), we still preserve a relationship between image
pixels and the 3D space, and we are thus able to perform 3D
reconstruction consistently.
Dense Visual SLAM. In visual SLAM, early works on
dense 3D reconstruction and ego-motion estimation uti-
lized active depth sensors [74, 136, 184]. Recent works
on dense visual SLAM from RGB video stream are able
to produce high-quality depth maps and camera trajectories
[7, 22, 116, 122, 130, 132], but they inherit the traditional
limitations of SLAM, e.g. noisy predictions, drifts and out-
liers in the pixel correspondences. To make the 3D recon-
struction more robust, R3D3 [105] jointly leverages jointly
multi-camera constraints and monocular depth cues. Most
recently, GO-SLAM [179] proposed real-time global pose
optimization by considering the complete history of input
frames and continuously aligning all poses that enables in-
stantaneous loop closures and correction of global structure.
Still, all SLAM methods assume that the input consists of
a sequence of closely related images, e.g. with identical
intrinsics, nearby camera poses and small illumination vari-
ations. In comparison, our approach handles completely
unconstrained image collections.
3D reconstruction from implicit models has undergone
significant advancements, largely fueled by the integra-
tion of neural networks [61, 72, 81, 148, 173]. Earlier ap-
proaches [61, 75, 81] utilize Multi-Layer Perceptron (MLP)
to generate continuous surface outputs with only posed
Innovations like Nerf [72] and its follow-
RGB images.
ups [47, 68, 70, 94, 144, 178] have pioneered density-based
volume rendering to represent scenes as continuous 5D func-
tions for both occupancy and color, showing exceptional abil-
ity in synthesizing novel views of complex scenes. To handle
large-scale scenes, recent approaches [42, 173, 188, 189]
introduce geometry priors to the implicit model, leading to

14

much more detailed reconstructions. In contrast to the im-
plicit 3D reconstruction, our work focuses on the explicit 3D
reconstruction and showcases that the proposed DUSt3R can
not only have detailed 3D reconstruction but also provide
rich geometry for multiple downstream 3D tasks.
RGB-pairs-to-3D takes its roots in two-view geometry [44]
and is considered as a stand-alone task or an intermediate
step towards the multi-view reconstruction. This process typ-
ically involves estimating a dense depth map and determining
the relative camera pose from two different views. Recent
learning-based approaches formulate this problem either as
pose and monocular depth regression [93, 172, 185] or pose
and stereo matching [123, 131, 136, 142, 183]. The ultimate
goal is to achieve 3D reconstruction from the predicted ge-
ometry [2]. In addition to reconstruction tasks, learning from
two views also gives an advance in unsupervised pretraining;
the recently proposed CroCo [149, 150] introduces a pre-
text task of cross-view completion from a large set of image
pair to learn 3D geometry from unlabeled data and to apply
this learned implicit representation to various downstream
3D vision tasks. Our method draws inspiration from the
CroCo pipeline, but diverges in its application. Instead of
focusing on model pretraining, our approach leverages this
pipeline to directly generate 3D pointmaps from the image
pair. In this context, the depth map and camera poses are
only by-products in our pipeline.

D. Multi-view Pose Estimation

We include additional results for the multi-view pose estima-
tion task from the main paper (in Sec. 4.2). Namely, we com-
pute the pose accuracy for a smaller number of input images
(they are randomly selected from the entire test sequences).
Tab. 5 reports our performance and compares with the state of
the art. Numbers for state-of-the-art methods are borrowed
from the recent PoseDiffusion [140] paper’s tables and plots,
hence some numbers are only approximate. Our method
consistently outperforms all other methods on the CO3Dv2
dataset by a large margin, even for small number of frames.
As can be observed in Fig. 8 and in the attached video,
DUSt3R handles opposite viewpoints (i.e. nearly 180◦ apart)
seemingly without much troubles. In the end, DUSt3R ob-
tains relatively stable performance, regardless of the number
of input views. When comparing with PoseDiffusion [140]
on RealEstate10K, we report performances with and without
training on the same dataset. Note that DUSt3R’s train-
ing data include a small subset of CO3Dv2 (we used 50
sequences for each category, i.e. less than 7% of the full
training set) but no data from RealEstate10K whatsoever.

An example of reconstruction on RealEstate10K is shown
in Fig. 9. Our network outputs a consistent pointcloud de-
spite wide baseline viewpoint changes between the first and
last pairs of frames.

Methods

N Frames

COLMAP+SPSG
PixSfM
Relpose
PoseDiffusion
DUSt3R 512

COLMAP+SPSG
PixSfM
Relpose
PoseDiffusion
DUSt3R 512

COLMAP+SPSG
PixSfM
Relpose
PoseDiffusion
DUSt3R 512

3
3
3
3
3

5
5
5
5
5

10
10
10
10
10

Co3Dv2 [94]
RRA@15 RTA@15 mAA(30)
∼14
∼8
-
∼75
88.3
∼17
∼16
-
∼76
86.7

∼22
∼18
∼56
∼75
95.3
∼21
∼21
∼56
∼77
95.5

∼15
∼10
-
∼61
77.5
∼17
∼15
-
∼63
76.5

RealEstate10K [186]
mAA(30)
∼23
∼17
-
- (∼77)
69.5
∼34
∼30
-
- (∼78)
67.4

31.6
33.7
57.1
80.5
96.2

27.3
32.9
-
79.8
86.8

25.3
30.1
-
66.5
76.7

45.2
49.4
-
48.0 (∼80)
67.7

Table 5. Comparison with the state of the art for multi-view pose
regression on the CO3Dv2 [94] and RealEstate10K [186] with 3,
5 and 10 random frames. (Parentheses) indicates results obtained
after training on RealEstate10K. In contrast, we report results for
DUSt3R after global alignment without training on RealEstate10K.

E. Visual localization

We include additional results of visual localization on the
7-scenes and Cambridge-Landmarks datasets [49, 114].
Namely, we experiment with a scenario where the focal
parameter of the querying camera is unknown. In this case,
we feed the query image and a database image into DUSt3R,
and get an un-scaled 3D reconstruction. We then scale the
resulting pointmap according to the ground-truth pointmap
of the database image, and extract the pose as described
in Sec. 3.3 of the main paper. Tab. 6 shows that this method
performs reasonably well on the 7-scenes dataset, where the
median translation error is on the order of a few centime-
ters. On the Cambridge-Landmarks dataset, however, we
obtain considerably larger errors. After inspection, we find
that the ground-truth database pointmaps are sparse, which
prevents any reliable scaling of our reconstruction. On the
contrary, 7-scenes provides dense ground-truth pointmaps.
We conclude that further work is necessary for ”in-the-wild”
visual-localization with unknown intrinsics.

F. Training details

F.1. Training data

Ground-truth pointmaps. Ground-truth pointmaps ¯X 1,1
and ¯X 2,1 for images I 1 and I 2, respectively, from Eq. (2) in
the main paper are obtained from the ground-truth camera
intrinsics K1, K2 ∈ R3×3, camera poses P1, P2 ∈ R3×4
and depthmaps D1, D2 ∈ RW ×H . Specifically, we simply

15

Methods

GT

7Scenes (Indoor) [114]

Focals Chess Fire Heads Office Pumpkin Kitchen Stairs

Cambridge (Outdoor) [49]
S. Facade O. Hospital K. College St.Mary’s G. Court

✓ 3/0.97 3/0.95 2/1.37 3/1.01 4/1.14
DUSt3R 512 from 2D-matching
DUSt3R 512 from scaled rel-pose × 5/1.08 5/1.18 4/1.33 6/1.05 7/1.25

4/1.34 11/2.84

6/0.26

17/0.33

11/0.20

7/0.24

38/0.16

6/1.37 26/3.56

64/0.97

151/0.88

102/0.88

79/1.46 245/1.08

Table 6. Absolute camera pose on 7Scenes [114] (top 1 image) and Cambridge-Landmarks [49] (top 20 images) datasets. We report the
median translation and rotation errors (cm/◦).

project both pointmaps in the reference frame of P1:

References

¯X 1,1 = K −1
¯X 2,1 = P1P −1
= P1P −1

1 ([U ; V ; 1] · D1)
2 h (cid:0) ¯X 2,2(cid:1)
2 h (cid:0)K −1

2 ([U ; V ; 1] · D2)(cid:1) ,

(6)

(7)

where X · Y denotes element-wise multiplication, U, V ∈
RW ×H are the x, y pixel coordinate grids and h is the map-
ping to homogeneous coordinates, see Eq. (1) of the main
paper.
Relation between depthmaps and pointmaps. As a re-
i,j at pixel (i, j) in image I 1 can be
sult, the depth value D1
recovered as

D1

i,j = ¯X 1,1
i,j,2.

(8)

:,:,2 and X 2,2

Therefore, all depthmaps displayed in the main paper and
this appendix are straightforwardly extracted from DUSt3R’s
output as X 1,1
:,:,2 for images I 1 and I 2, respectively.
Dataset mixture. DUSt3R is trained with a mixture of eight
datasets: Habitat [104], ARKitScenes [25], MegaDepth [56],
Static Scenes 3D [110], Blended MVS [162], Scan-
Net++ [166], CO3Dv2 [94] and Waymo [122]. These
datasets feature diverse scene types: indoor, outdoor, syn-
thetic, real-world, object-centric, etc. Table 8 shows the
number of extracted pairs in each datasets, which amounts
to 8.5M in total.
Data augmentation. We use standard data augmentation
techniques, namely random color jittering and random center
crops, the latter being a form of focal augmentation. Indeed,
some datasets are captured using a single or a small number
of camera devices, hence many images have practically the
same intrinsic parameters. Centered random cropping thus
helps in generating more focals. Crops are centered so that
the principal point is always centered in the training pairs.
At test time, we observe little impact on the results when the
principal point is not exactly centered. During training, we
also systematically feed each training pair (I 1, I 2) as well
as its inversion (I 2, I 1) to help generalization. Naturally,
tokens from these two pairs do not interact.

F.2. Training hyperparameters

We report the detailed hyperparameter settings we use for
training DUSt3R in Table 7.

16

[1] Henrik Aanæs, Rasmus Ramsbøl Jensen, George Vogiatzis,
Engin Tola, and Anders Bjorholm Dahl. Large-scale data
for multiple-view stereopsis. IJCV, 2016. 1, 3, 8

[2] Samir Agarwala, Linyi Jin, Chris Rockwell, and David F.
Fouhey. Planeformers: From sparse view planes to 3d re-
construction. In ECCV, volume 13663 of Lecture Notes in
Computer Science, pages 192–209, 2022. 15

[3] Daniel Barath, Dmytro Mishkin, Luca Cavalli, Paul-Edouard
Sarlin, Petr Hruby, and Marc Pollefeys. Affineglue: Joint
matching and robust estimation, 2023. 2, 3

[4] Axel Barroso-Laguna, Edgar Riba, Daniel Ponsa, and Krys-
tian Mikolajczyk. Key. net: Keypoint detection by hand-
crafted and learned cnn filters. In ICCV, pages 5836–5844,
2019. 3

[5] Herbert Bay, Tinne Tuytelaars, and Luc Van Gool. Surf:
In ECCV, pages 404–417.

Speeded up robust features.
Springer, 2006. 3

[6] Jia-Wang Bian, Huangying Zhan, Naiyan Wang, Tat-Jun
Chin, Chunhua Shen, and Ian D. Reid. Auto-rectify net-
work for unsupervised indoor depth estimation. IEEE Trans.
Pattern Anal. Mach. Intell., 44(12):9802–9813, 2022. 3, 7, 8
[7] Michael Bloesch, Jan Czarnowski, Ronald Clark, Stefan
Leutenegger, and Andrew J. Davison. CodeSLAM - learn-
ing a compact, optimisable representation for dense visual
SLAM. In CVPR, 2018. 14

[8] Eric Brachmann, Alexander Krull, Sebastian Nowozin,
Jamie Shotton, Frank Michel, Stefan Gumhold, and Carsten
Rother. DSAC - differentiable RANSAC for camera local-
ization. In CVPR, 2017. 3

[9] Eric Brachmann and Carsten Rother. Learning less is more -
6d camera localization via 3d surface regression. In CVPR,
2018. 3

[10] Eric Brachmann and Carsten Rother. Neural-guided
RANSAC: learning where to sample model hypotheses. In
ICCV, pages 4321–4330. IEEE, 2019. 2

[11] Eric Brachmann and Carsten Rother. Visual camera re-
localization from RGB and RGB-D images using DSAC.
PAMI, 2022. 3, 7, 8

[12] Neill D. F. Campbell, George Vogiatzis, Carlos Hern´andez,
and Roberto Cipolla. Using multiple hypotheses to improve
depth-maps for multi-view stereo. In ECCV, 2008. 9
[13] Carlos Campos, Richard Elvira, Juan J. G´omez Rodr´ıguez,
Jos´e M. M. Montiel, and Juan D. Tard´os. Orb-slam3: An
accurate open-source library for visual, visual–inertial, and
multimap slam. IEEE Transactions on Robotics, 2021. 2

[14] Angel X. Chang, Thomas Funkhouser, Leonidas Guibas,
Pat Hanrahan, Qixing Huang, Zimo Li, Silvio Savarese,

Hyperparameters

Prediction Head

Optimizer
Base learning rate
Weight decay
Adam β
Pairs per Epoch
Batch size
Epochs
Warmup epochs
Learning rate scheduler

Input resolutions

low-resolution training

high-resolution training

Linear

AdamW [62]
1e-4
0.05
(0.9, 0.95)
700k
128
50
10
Cosine decay
224×224

Linear

AdamW [62]
1e-4
0.05
(0.9, 0.95)
70k
64
100
20
Cosine decay
512×384, 512×336
512×288, 512×256
512×160

DPT training

DPT[91]

AdamW [62]
1e-4
0.05
(0.9, 0.95)
70k
64
90
15
Cosine decay
512×384, 512×336
512×288, 512×256
512×160

Image Augmentations

Random centered crop, color jitter

Random centered crop, color jitter

Random centered crop, color jitter

Initialization

CroCo v2[149]

low-resolution training

high-resolution training

Table 7. Detailed hyper-parameters for the training, with first a low-resolution training with a linear head followed by a higher-resolution
training still with a linear head and a final step of higher-resolution training with a DPT head, in order to save training time

Type
Indoor / Synthetic
Object-centric
Indoor / Real
Indoor / Real

N Pairs
Datasets
1000k
Habitat [104]
941k
CO3Dv2 [94]
224k
ScanNet++ [166]
2040k
ArkitScenes [25]
337k
Static Thing 3D [110] Object / Synthetic
MegaDepth [56]
1761k
BlendedMVS [162] Outdoor / Synthetic 1062k
1100k
Waymo [122]

Outdoor / Real

Outdoor / Real

Table 8. Dataset mixture and sample sizes for DUSt3R training.

Manolis Savva, Shuran Song, Hao Su, Jianxiong Xiao, Li Yi,
and Fisher Yu. ShapeNet: An Information-Rich 3D Model
Repository. Technical Report arXiv:1512.03012 [cs.GR],
2015. 14

[15] Devendra Singh Chaplot, Dhiraj Gandhi, Saurabh Gupta, Ab-
hinav Gupta, and Ruslan Salakhutdinov. Learning to explore
using active neural slam. arXiv preprint arXiv:2004.05155,
2020. 2

[16] Guanying Chen, Kai Han, Boxin Shi, Yasuyuki Matsushita,
and Kwan-Yee K. Wong. Deep photometric stereo for non-
lambertian surfaces. PAMI, 2022. 2

[17] Hongkai Chen, Zixin Luo, Lei Zhou, Yurun Tian, Mingmin
Zhen, Tian Fang, David McKinnon, Yanghai Tsin, and Long
Quan. Aspanformer: Detector-free image matching with
adaptive span transformer. ECCV, 2022. 3

[18] Shuo Cheng, Zexiang Xu, Shilin Zhu, Zhuwen Li, Li Erran
Li, Ravi Ramamoorthi, and Hao Su. Deep stereo using adap-
tive thin volume representation with uncertainty awareness.
In CVPR, 2020. 9

[19] Christopher B Choy, Danfei Xu, JunYoung Gwak, Kevin
Chen, and Silvio Savarese. 3D-R2N2: A unified approach
for single and multi-view 3d object reconstruction. In ECCV,
2016. 14

[20] David Crandall, Andrew Owens, Noah Snavely, and Daniel
Huttenlocher. SfM with MRFs: Discrete-continuous opti-

17

mization for large-scale structure from motion. PAMI, 2013.
2, 3

[21] Hainan Cui, Xiang Gao, Shuhan Shen, and Zhanyi Hu.
Hsfm: Hybrid structure-from-motion. In Proceedings of
the IEEE conference on computer vision and pattern recog-
nition, 2017. 3

[22] Jan Czarnowski, Tristan Laidlow, Ronald Clark, and An-
drew J. Davison. DeepFactors: Real-time probabilistic dense
monocular SLAM. IEEE Robotics Autom. Lett., 5(2):721–
728, 2020. 14

[23] Angela Dai, Angel X. Chang, Manolis Savva, Maciej Halber,
Thomas Funkhouser, and Matthias Nießner. Scannet: Richly-
annotated 3d reconstructions of indoor scenes. In CVPR,
2017. 3, 8

[24] Amaury Dame, Victor A Prisacariu, Carl Y Ren, and Ian
Reid. Dense reconstruction using 3d object shape priors. In
CVPR, pages 1288–1295, 2013. 2

[25] Afshin Dehghan, Gilad Baruch, Zhuoyuan Chen, Yuri Fei-
gin, Peter Fu, Thomas Gebauer, Daniel Kurz, Tal Dimry,
Brandon Joffe, Arik Schwartz, and Elad Shulman. ARK-
itScenes: A diverse real-world dataset for 3d indoor scene
In NeurIPS
understanding using mobile RGB-D data.
Datasets and Benchmarks, 2021. 2, 6, 16, 17

[26] Daniel DeTone, Tomasz Malisiewicz, and Andrew Rabi-
novich. Superpoint: Self-supervised interest point detection
and description. In CVPR Workshops, pages 224–236, 2018.
2, 3, 7, 8

[27] Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov,
Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner,
Mostafa Dehghani, Matthias Minderer, Georg Heigold, Syl-
vain Gelly, Jakob Uszkoreit, and Neil Houlsby. An image is
worth 16x16 words: Transformers for image recognition at
scale. ICLR, 2021. 4, 6

[28] Mihai Dusmanu, Ignacio Rocco, Tom´as Pajdla, Marc Polle-
feys, Josef Sivic, Akihiko Torii, and Torsten Sattler. D2-net:
A trainable CNN for joint description and detection of local
features. In CVPR, pages 8092–8101, 2019. 2, 3

[29] Haoqiang Fan, Hao Su, and Leonidas J. Guibas. A point

set generation network for 3d object reconstruction from a
single image. In CVPR, 2017. 14

[30] Martin A. Fischler and Robert C. Bolles. Random sample
consensus: a paradigm for model fitting with applications to
image analysis and automated cartography. Communications
of the ACM, 1981. 5

[31] Qiancheng Fu, Qingshan Xu, Yew Soon Ong, and Wenbing
Tao. Geo-neus: Geometry-consistent neural implicit sur-
faces learning for multi-view reconstruction. In NeurIPS,
2022. 2, 3

[32] Yasutaka Furukawa and Carlos Hern´andez. Multi-view
stereo: A tutorial. Found. Trends Comput. Graph. Vis., 2015.
2, 3

[33] Yasutaka Furukawa and Jean Ponce. Accurate, dense, and

robust multiview stereopsis. PAMI, 2010. 9

[34] Silvano Galliani, Katrin Lasinger, and Konrad Schindler.
Massively parallel multiview stereopsis by surface normal
diffusion. In ICCV, June 2015. 3, 9

[35] Andreas Geiger, Philip Lenz, Christoph Stiller, and Raquel
Urtasun. Vision meets robotics: The KITTI dataset. Int. J.
Robotics Res., 32(11):1231–1237, 2013. 7, 8

[36] Cl´ement Godard, Oisin Mac Aodha, and Gabriel J. Brostow.
Unsupervised monocular depth estimation with left-right
consistency. In CVPR, 2017. 3

[37] Cl´ement Godard, Oisin Mac Aodha, Michael Firman, and
Gabriel J. Brostow. Digging into self-supervised monocular
depth estimation. In ICCV, pages 3827–3837. IEEE, 2019.
7, 8

[38] Leonardo Gomes, Olga Regina Pereira Bellon, and Luciano
Silva. 3d reconstruction methods for digital preservation of
cultural heritage: A survey. Pattern Recognit. Lett., 2014. 2
[39] Thibault Groueix, Matthew Fisher, Vladimir G. Kim,
Bryan C. Russell, and Mathieu Aubry. Atlasnet: A papier-
mˆach´e approach to learning 3d surface generation. CVPR,
2018. 14

[40] Xiaodong Gu*, Zhiwen Fan*, Siyu Zhu, Zuozhuo Dai,
Feitong Tan, and Ping Tan. Cascade Cost Volume for High-
resolution Multi-view Stereo and Stereo Matching. CVPR,
2020. 2, 3, 9

[41] Vitor Guizilini, Rares Ambrus, Sudeep Pillai, Allan Raven-
tos, and Adrien Gaidon. 3d packing for self-supervised
monocular depth estimation. In CVPR, pages 2482–2491,
2020. 7, 8

[42] Haoyu Guo, Sida Peng, Haotong Lin, Qianqian Wang,
Guofeng Zhang, Hujun Bao, and Xiaowei Zhou. Neural 3d
scene reconstruction with the manhattan-world assumption.
In Proceedings of the IEEE/CVF Conference on Computer
Vision and Pattern Recognition, pages 5511–5520, 2022. 14
[43] Chris Harris, Mike Stephens, et al. A combined corner and
edge detector. In Alvey vision conference, volume 15, pages
10–5244. Citeseer, 1988. 3

[44] Richard Hartley and Andrew Zisserman. Multiple view
geometry in computer vision. Cambridge university press,
2003. 15

[45] Richard Hartley and Andrew Zisserman. Multiple View
Geometry in Computer Vision. Cambridge University Press,
2004. 3, 5

[46] Kaiming He, Xinlei Chen, Saining Xie, Yanghao Li, Piotr
Doll´ar, and Ross B. Girshick. Masked autoencoders are

scalable vision learners. In CVPR, 2022. 6

[47] Muhammad Zubair Irshad, Sergey Zakharov, Katherine Liu,
Vitor Guizilini, Thomas Kollar, Adrien Gaidon, Zsolt Kira,
and Rares Ambrus. Neo 360: Neural fields for sparse
view synthesis of outdoor scenes. In Proceedings of the
IEEE/CVF International Conference on Computer Vision,
pages 9187–9198, 2023. 14

[48] Nianjuan Jiang, Zhaopeng Cui, and Ping Tan. A global
linear method for camera pose registration. In ICCV, 2013.
3

[49] Alex Kendall, Matthew Grimes, and Roberto Cipolla.
PoseNet: a Convolutional Network for Real-Time 6-DOF
Camera Relocalization. In ICCV, 2015. 7, 8, 15, 16
[50] Arno Knapitsch, Jaesik Park, Qian-Yi Zhou, and Vladlen
Koltun. Tanks and temples: Benchmarking large-scale scene
reconstruction. ACM Transactions on Graphics, 36(4), 2017.
8

[51] Arno Knapitsch, Jaesik Park, Qian-Yi Zhou, and Vladlen
Koltun. Tanks and Temples Online Benchmark. https:
//www.tanksandtemples.org/leaderboard/,
2017. [Online; accessed 19-October-2023]. 1

[52] Vincent Lepetit, Francesc Moreno-Noguer, and Pascal Fua.
Epnp: An accurate O(n) solution to the pnp problem. IJCV,
2009. 5

[53] Vincent Leroy, Jean-S´ebastien Franco, and Edmond Boyer.
Volume sweeping: Learning photoconsistency for multi-
view shape reconstruction. IJCV, 2021. 3

[54] Kejie Li, Trung Pham, Huangying Zhan, and Ian D. Reid.
Efficient dense point cloud object reconstruction using de-
formation vector fields. In ECCV, 2018. 14

[55] Xiaotian Li, Shuzhe Wang, Yi Zhao, Jakob Verbeek, and
Juho Kannala. Hierarchical scene coordinate classification
and regression for visual localization. In CVPR, 2020. 7, 8
[56] Zhengqi Li and Noah Snavely. Megadepth: Learning single-
view depth prediction from internet photos. In CVPR, pages
2041–2050, 2018. 2, 6, 10, 16, 17

[57] Chen-Hsuan Lin, Chen Kong, and Simon Lucey. Learning
efficient point cloud generation for dense 3d object recon-
struction. In AAAI, 2018. 3

[58] Chen-Hsuan Lin, Wei-Chiu Ma, Antonio Torralba, and Si-
mon Lucey. BARF: bundle-adjusting neural radiance fields.
In ICCV, 2021. 3

[59] Philipp Lindenberger, Paul-Edouard Sarlin, Viktor Larsson,
and Marc Pollefeys. Pixel-perfect structure-from-motion
with featuremetric refinement. In ICCV, 2021. 2, 3, 7, 8
[60] Philipp Lindenberger, Paul-Edouard Sarlin, and Marc Polle-
feys. Lightglue: Local feature matching at light speed. In
ICCV, 2023. 2, 3

[61] Shaohui Liu, Yinda Zhang, Songyou Peng, Boxin Shi, Marc
Pollefeys, and Zhaopeng Cui. Dist: Rendering deep implicit
signed distance function with differentiable sphere tracing.
In Proceedings of the IEEE/CVF Conference on Computer
Vision and Pattern Recognition, pages 2019–2028, 2020. 14
[62] Ilya Loshchilov and Frank Hutter. Decoupled weight decay

regularization. In ICLR, 2019. 17

[63] David G. Lowe. Distinctive image features from scale-

invariant keypoints. IJCV, 2004. 2, 3

[64] Bin Luo and Edwin R. Hancock. Procrustes alignment with
the EM algorithm. In Computer Analysis of Images and
Patterns, CAIP, volume 1689 of Lecture Notes in Computer

18

Science, pages 623–631. Springer, 1999. 5

[65] Zeyu Ma, Zachary Teed, and Jia Deng. Multiview stereo

with cascaded epipolar raft. In ECCV, 2022. 3, 9

[66] Priyanka Mandikal, Navaneet K. L., Mayank Agarwal, and
Venkatesh Babu Radhakrishnan. 3d-lmnet: Latent embed-
ding matching for accurate and diverse 3d point cloud recon-
struction from a single image. In BMVC, 2018. 14

[67] Priyanka Mandikal and Venkatesh Babu Radhakrishnan.
Dense 3d point cloud reconstruction using a deep pyramid
network. In WACV, 2019. 14

[68] Ricardo Martin-Brualla, Noha Radwan, Mehdi SM Sajjadi,
Jonathan T Barron, Alexey Dosovitskiy, and Daniel Duck-
worth. Nerf in the wild: Neural radiance fields for uncon-
strained photo collections. In Proceedings of the IEEE/CVF
Conference on Computer Vision and Pattern Recognition,
pages 7210–7219, 2021. 14

[69] N. Mayer, E. Ilg, P. H¨ausser, P. Fischer, D. Cremers, A.
Dosovitskiy, and T. Brox. A large dataset to train convolu-
tional networks for disparity, optical flow, and scene flow
estimation. In CVPR, 2016. 2

[70] Quan Meng, Anpei Chen, Haimin Luo, Minye Wu, Hao
Su, Lan Xu, Xuming He, and Jingyi Yu. Gnerf: Gan-based
neural radiance field without posed camera. In ICCV, 2021.
14

[71] Xiaoxu Meng, Weikai Chen, and Bo Yang. Neat: Learning
neural implicit surfaces with arbitrary topologies from multi-
view images. In CVPR, 2023. 2, 3

[72] Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik,
Jonathan T. Barron, Ravi Ramamoorthi, and Ren Ng. Nerf:
Representing scenes as neural radiance fields for view syn-
thesis. In ECCV, 2020. 2, 14

[73] Raul Mur-Artal, Jose Maria Martinez Montiel, and Juan D
Tardos. Orb-slam: a versatile and accurate monocular slam
system. IEEE transactions on robotics, 2015. 2

[74] Richard A. Newcombe, Steven Lovegrove, and Andrew J.
Davison. DTAM: dense tracking and mapping in real-time.
In ICCV, pages 2320–2327, 2011. 14

[75] Michael Niemeyer, Lars Mescheder, Michael Oechsle, and
Andreas Geiger. Differentiable volumetric rendering: Learn-
ing implicit 3d representations without 3d supervision. In
Proceedings of the IEEE/CVF Conference on Computer Vi-
sion and Pattern Recognition, pages 3504–3515, 2020. 14
[76] Michael Niemeyer, Lars M. Mescheder, Michael Oechsle,
and Andreas Geiger. Differentiable volumetric rendering:
Learning implicit 3d representations without 3d supervision.
In CVPR, 2020. 3

[77] Michael Oechsle, Songyou Peng, and Andreas Geiger.
UNISURF: unifying neural implicit surfaces and radiance
fields for multi-view reconstruction. In ICCV, 2021. 2, 3

[78] Maxime Oquab, Timoth´ee Darcet, Th´eo Moutakanni, Huy
Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez,
Daniel Haziza, Francisco Massa, Alaaeldin El-Nouby, Mah-
moud Assran, Nicolas Ballas, Wojciech Galuba, Rus-
sell Howes, Po-Yao Huang, Shang-Wen Li, Ishan Misra,
Michael G. Rabbat, Vasu Sharma, Gabriel Synnaeve, Hu Xu,
Herv´e J´egou, Julien Mairal, Patrick Labatut, Armand Joulin,
and Piotr Bojanowski. Dinov2: Learning robust visual fea-
tures without supervision. arXiv preprint arXiv:2304.07193,
2023. 9

[79] Onur ¨Ozyes¸il, Vladislav Voroninski, Ronen Basri, and Amit
Singer. A survey of structure from motion*. Acta Numerica,
26:305–364, 2017. 2

[80] Emanuele Palazzolo, Jens Behley, Philipp Lottes, Philippe
Gigu`ere, and Cyrill Stachniss. Refusion: 3d reconstruction
in dynamic environments for RGB-D cameras exploiting
residuals. In 2IEEE/RSJ International Conference on Intelli-
gent Robots and Systems (IROS), pages 7855–7862, 2019.
7, 8

[81] Jeong Joon Park, Peter Florence, Julian Straub, Richard
Newcombe, and Steven Lovegrove. Deepsdf: Learning con-
tinuous signed distance functions for shape representation.
In The IEEE Conference on Computer Vision and Pattern
Recognition (CVPR), June 2019. 14

[82] R´emi Pautrat, Iago Su´arez, Yifan Yu, Marc Pollefeys, and
Viktor Larsson. GlueStick: Robust image matching by stick-
ing points and lines together. In ICCV, 2023. 3

[83] Dario Pavllo, Jonas Kohler, Thomas Hofmann, and Aur´elien
Lucchi. Learning generative models of textured 3d meshes
from real-world images. In ICCV, 2021. 3

[84] Dario Pavllo, Graham Spinks, Thomas Hofmann, Marie-
Francine Moens, and Aur´elien Lucchi. Convolutional gener-
ation of textured 3d meshes. In NeurIPS, 2020.

[85] Dario Pavllo, David Joseph Tan, Marie-Julie Rakotosaona,
and Federico Tombari. Shape, pose, and appearance from a
single image via bootstrapped radiance field inversion. In
CVPR, 2023. 3

[86] Rui Peng, Rongjie Wang, Zhenyu Wang, Yawen Lai, and
Ronggang Wang. Rethinking depth estimation for multi-
view stereo: A unified representation. In CVPR, 2022. 3

[87] MV Peppa, JP Mills, KD Fieber, I Haynes, S Turner, A
Turner, M Douglas, and PG Bryan. Archaeological feature
detection from archive aerial photography with a sfm-mvs
and image enhancement pipeline. The International Archives
of the Photogrammetry, Remote Sensing and Spatial Infor-
mation Sciences, 42:869–875, 2018. 2

[88] Frank Plastria. The Weiszfeld Algorithm: Proof, Amend-
ments, and Extensions, pages 357–389. Springer US, 2011.
5

[89] Jhony K. Pontes, Chen Kong, Sridha Sridharan, Simon
Lucey, Anders P. Eriksson, and Clinton Fookes.
Im-
age2mesh: A learning framework for single image 3d recon-
struction. In ACCV, 2018. 14

[90] Charles Ruizhongtai Qi, Hao Su, Kaichun Mo, and
Leonidas J. Guibas. Pointnet: Deep learning on point sets for
3d classification and segmentation. In CVPR, pages 77–85,
2017. 2

[91] Ren´e Ranftl, Alexey Bochkovskiy, and Vladlen Koltun. Vi-
sion transformers for dense prediction. In ICCV, 2021. 3, 6,
7, 8, 17

[92] Ren´e Ranftl, Katrin Lasinger, David Hafner, Konrad
Schindler, and Vladlen Koltun. Towards robust monocular
depth estimation: Mixing datasets for zero-shot cross-dataset
transfer. CoRR, 1907.01341/abs, 2020. 8

[93] Anurag Ranjan, Varun Jampani, Lukas Balles, Kihwan Kim,
Deqing Sun, Jonas Wulff, and Michael J Black. Competitive
collaboration: Joint unsupervised learning of depth, camera
motion, optical flow and motion segmentation. In Proceed-
ings of the IEEE/CVF conference on computer vision and

19

pattern recognition, pages 12240–12249, 2019. 15

[94] Jeremy Reizenstein, Roman Shapovalov, Philipp Henzler,
Luca Sbordone, Patrick Labatut, and David Novotn´y. Com-
mon objects in 3d: Large-scale learning and evaluation of
real-life 3d category reconstruction. In ICCV, pages 10881–
10891, 2021. 2, 6, 7, 8, 14, 15, 16, 17

[95] Jerome Revaud, Jon Almaz´an, Rafael S Rezende, and Ce-
sar Roberto de Souza. Learning with average precision:
Training image retrieval with a listwise loss. In ICCV, 2019.
7

[96] Jerome Revaud, Yohann Cabon, Romain Br´egier, Jong-
Min Lee, and Philippe Weinzaepfel. SACReg: Scene-
agnostic coordinate regression for visual localization. CoRR,
abs/2307.11702, 2023. 3

[97] J´erˆome Revaud, C´esar Roberto de Souza, Martin Humen-
berger, and Philippe Weinzaepfel. R2D2: reliable and repeat-
able detector and descriptor. In Neurips, pages 12405–12415,
2019. 2, 3

[98] Stephan R. Richter and Stefan Roth. Matryoshka networks:
Predicting 3d geometry via nested shape layers. In CVPR,
2018. 14

[99] Edward Rosten and Tom Drummond. Machine learning for

high-speed corner detection. In ECCV. Springer, 2006. 3

[100] Paul-Edouard Sarlin, Daniel DeTone, Tomasz Malisiewicz,
and Andrew Rabinovich. Superglue: Learning feature match-
ing with graph neural networks. In CVPR, pages 4937–4946,
2020. 2, 3, 7, 8

[101] Paul-Edouard Sarlin, Cesar Cadena, Roland Siegwart, and
Marcin Dymczyk. From coarse to fine: Robust hierarchical
localization at large scale. In CVPR, 2019. 7, 8

[102] Paul-Edouard Sarlin, Ajaykumar Unagar, M˚ans Larsson,
Hugo Germain, Carl Toft, Victor Larsson, Marc Pollefeys,
Vincent Lepetit, Lars Hammarstrand, Fredrik Kahl, and
Torsten Sattler. Back to the Feature: Learning Robust Cam-
era Localization from Pixels to Pose. In CVPR, 2021. 7,
8

[103] Torsten Sattler, Bastian Leibe, and Leif Kobbelt. Efficient &
effective prioritized matching for large-scale image-based
localization. IEEE trans. PAMI, 2017. 7, 8

[104] Manolis Savva, Abhishek Kadian, Oleksandr Maksymets,
Yili Zhao, Erik Wijmans, Bhavana Jain, Julian Straub, Jia
Liu, Vladlen Koltun, Jitendra Malik, Devi Parikh, and Dhruv
Batra. Habitat: A platform for embodied ai research. In
ICCV, 2019. 2, 6, 16, 17

[105] Aron Schmied, Tobias Fischer, Martin Danelljan, Marc
Pollefeys, and Fisher Yu. R3D3: dense 3d reconstruc-
tion of dynamic scenes from multiple cameras. CoRR,
abs/2308.14713, 2023. 14

[106] Johannes Lutz Sch¨onberger and Jan-Michael Frahm.
Structure-from-motion revisited. In Conference on Com-
puter Vision and Pattern Recognition (CVPR), 2016. 2, 3, 8,
9

[107] Johannes Lutz Sch¨onberger, Enliang Zheng, Marc Pollefeys,
and Jan-Michael Frahm. Pixelwise view selection for un-
structured multi-view stereo. In ECCV, 2016. 2, 3, 7, 8,
9

[108] Thomas Sch¨ops, Johannes L. Sch¨onberger, Silvano Gal-
liani, Torsten Sattler, Konrad Schindler, Marc Pollefeys,
and Andreas Geiger. ETH3D Online Benchmark. https:

//www.eth3d.net/high_res_multi_view, 2017.
[Online; accessed 19-October-2023]. 1

[109] Thomas Sch¨ops, Johannes L. Sch¨onberger, Silvano Gal-
liani, Torsten Sattler, Konrad Schindler, Marc Pollefeys, and
Andreas Geiger. A multi-view stereo benchmark with high-
resolution images and multi-camera videos. In CVPR, 2017.
2, 3, 8, 14

[110] Philipp Schr¨oppel, Jan Bechtold, Artemij Amiranashvili,
and Thomas Brox. A benchmark and a baseline for robust
multi-view depth estimation. In 3DV, pages 637–645, 2022.
6, 8, 9, 16, 17

[111] Qi Shan, Brian Curless, Yasutaka Furukawa, Carlos Hernan-
dez, and Steven M Seitz. Occluding contours for multi-view
stereo. In CVPR, pages 4002–4009, 2014. 2

[112] Zai Shi, Zhao Meng, Yiran Xing, Yunpu Ma, and Roger
Wattenhofer. 3d-retr: End-to-end single and multi-view 3d
reconstruction with transformers. In BMVC, page 405, 2021.
14

[113] Daeyun Shin, Charless C. Fowlkes, and Derek Hoiem. Pix-
els, voxels, and views: A study of shape representations for
single view 3d object shape prediction. In CVPR, 2018. 3
[114] Jamie Shotton, Ben Glocker, Christopher Zach, Shahram
Izadi, Antonio Criminisi, and Andrew W. Fitzgibbon. Scene
coordinate regression forests for camera relocalization in
RGB-D images. In CVPR, pages 2930–2937, 2013. 7, 8, 15,
16

[115] Nathan Silberman, Derek Hoiem, Pushmeet Kohli, and Rob
Fergus. Indoor segmentation and support inference from
RGBD images. In ECCV, pages 746–760, 2012. 7, 8
[116] Cameron Smith, Yilun Du, Ayush Tewari, and Vincent Sitz-
mann. Flowcam: Training generalizable 3d radiance fields
without camera poses via pixel-aligned scene flow, 2023. 14
[117] Jaime Spencer, Chris Russell, Simon Hadfield, and Richard
Bowden. Kick back & relax: Learning to reconstruct the
world by watching slowtv. In ICCV, 2023. 3, 7, 8

[118] Riccardo Spezialetti, David Joseph Tan, Alessio Tonioni,
Keisuke Tateno, and Federico Tombari. A divide et impera
approach for 3d shape reconstruction from multiple views.
In 3DV, 2020. 14

[119] J¨urgen Sturm, Nikolas Engelhard, Felix Endres, Wolfram
Burgard, and Daniel Cremers. A benchmark for the evalua-
tion of RGB-D SLAM systems. In IEEE/RSJ International
Conference on Intelligent Robots and Systems (IROS), pages
573–580. IEEE, 2012. 7, 8

[120] Jiaming Sun, Zehong Shen, Yuang Wang, Hujun Bao, and
Xiaowei Zhou. LoFTR: Detector-free local feature matching
with transformers. CVPR, 2021. 2, 3

[121] Libo Sun, Jia-Wang Bian, Huangying Zhan, Wei Yin,
Ian Reid, and Chunhua Shen. Sc-depthv3: Robust self-
supervised monocular depth estimation for dynamic scenes.
CoRR, 2211.03660, 2022. 7, 8

[122] Pei Sun, Henrik Kretzschmar, Xerxes Dotiwalla, Aurelien
Chouard, Vijaysai Patnaik, Paul Tsui, James Guo, Yin Zhou,
Yuning Chai, Benjamin Caine, Vijay Vasudevan, Wei Han,
Jiquan Ngiam, Hang Zhao, Aleksei Timofeev, Scott Et-
tinger, Maxim Krivokon, Amy Gao, Aditya Joshi, Yu Zhang,
Jonathon Shlens, Zhifeng Chen, and Dragomir Anguelov.
Scalability in perception for autonomous driving: Waymo
open dataset. In CVPR, June 2020. 2, 6, 14, 16, 17

20

[123] Chengzhou Tang and Ping Tan. Ba-net: Dense bundle adjust-
ment network. Proceedings of the International Conference
on Learning Representations, 2018. 15

[124] Shitao Tang, Chengzhou Tang, Rui Huang, Siyu Zhu, and
Ping Tan. Learning camera localization via dense scene
matching. In CVPR, 2021. 3

[125] Shitao Tang, Sicong Tang, Andrea Tagliasacchi, Ping Tan,
and Yasutaka Furukawa. Neumap: Neural coordinate map-
ping by auto-transdecoder for camera localization. In CVPR,
2023. 7, 8

[126] Shitao Tang, Jiahui Zhang, Siyu Zhu, and Ping Tan.
ICLR, 2022.

Quadtree attention for vision transformers.
3

[127] Maxim Tatarchenko, Alexey Dosovitskiy, and Thomas Brox.
Multi-view 3d models from single images with a convolu-
tional network. In ECCV, 2016. 3

[128] Maxim Tatarchenko, Alexey Dosovitskiy, and Thomas Brox.
Octree generating networks: Efficient convolutional archi-
tectures for high-resolution 3d outputs. In ICCV, 2017. 14
[129] Maxim Tatarchenko, Stephan R. Richter, Ren´e Ranftl,
Zhuwen Li, Vladlen Koltun, and Thomas Brox. What do
single-view 3d reconstruction networks learn? In CVPR,
2019. 14

[130] Keisuke Tateno, Federico Tombari, Iro Laina, and Nassir
Navab. CNN-SLAM: real-time dense monocular SLAM
with learned depth prediction. In CVPR, 2017. 14
[131] Zachary Teed and Jia Deng. Deepv2d: Video to depth with
differentiable structure from motion. In ICLR, 2020. 3, 9,
15

[132] Zachary Teed and Jia Deng. DROID-SLAM: deep visual
In

SLAM for monocular, stereo, and RGB-D cameras.
NeurIPS, pages 16558–16569, 2021. 14

[133] Sebastian Thrun. Probabilistic robotics. Communications of

the ACM, 45(3):52–57, 2002. 2

[134] Engin Tola, Christoph Strecha, and Pascal Fua. Efficient
large-scale multi-view stereo for ultra high-resolution image
sets. Mach. Vis. Appl., 2012. 9

[135] Michał Tyszkiewicz, Pascal Fua, and Eduard Trulls. Disk:
Learning local features with policy gradient. Advances in
Neural Information Processing Systems, 33:14254–14265,
2020. 3

[136] Benjamin Ummenhofer, Huizhong Zhou, Jonas Uhrig, Niko-
laus Mayer, Eddy Ilg, Alexey Dosovitskiy, and Thomas Brox.
DeMoN: Depth and motion network for learning monocular
stereo. In CVPR, pages 5622–5631, 2017. 3, 9, 14, 15
[137] Sheng Wan, Tung-Yu Wu, Wing H. Wong, and Chen-Yi Lee.
Confnet: Predict with confidence. In IEEE Intern. Conf.on
Acoustics, Speech and Signal Processing (ICASSP), pages
2921–2925, 2018. 5

[138] Dan Wang, Xinrui Cui, Xun Chen, Zhengxia Zou, Tianyang
Shi, Septimiu Salcudean, Z. Jane Wang, and Rabab Ward.
Multi-view 3d reconstruction with transformers. In ICCV,
pages 5702–5711, 2021. 14

[139] Fangjinhua Wang, Silvano Galliani, Christoph Vogel, Pablo
Speciale, and Marc Pollefeys. Patchmatchnet: Learned
In CVPR, pages 14194–
multi-view patchmatch stereo.
14203, 2021. 2, 9

[140] Jianyuan Wang, Christian Rupprecht, and David Novotn´y.
Posediffusion: Solving pose estimation via diffusion-aided

bundle adjustment. In ICCV, 2023. 7, 8, 15

[141] Jinglu Wang, Bo Sun, and Yan Lu. Mvpnet: Multi-view
point regression networks for 3d object reconstruction from
A single image. In AAAI, 2019. 3

[142] Jianyuan Wang, Yiran Zhong, Yuchao Dai, Stan Birchfield,
Kaihao Zhang, Nikolai Smolyanskiy, and Hongdong Li.
In Pro-
Deep two-view structure-from-motion revisited.
ceedings of the IEEE/CVF conference on Computer Vision
and Pattern Recognition, pages 8953–8962, 2021. 15
[143] Peng Wang, Lingjie Liu, Yuan Liu, Christian Theobalt, Taku
Komura, and Wenping Wang. Neus: Learning neural im-
plicit surfaces by volume rendering for multi-view recon-
struction. In NeurIPS, 2021. 2, 3

[144] Peng Wang, Lingjie Liu, Yuan Liu, Christian Theobalt, Taku
Komura, and Wenping Wang. Neus: Learning neural im-
plicit surfaces by volume rendering for multi-view recon-
struction. NeurIPS, 2021. 14

[145] Shuzhe Wang, Juho Kannala, Marc Pollefeys, and Daniel
Barath. Guiding local feature matching with surface curva-
ture. In Proceedings of the IEEE/CVF International Con-
ference on Computer Vision (ICCV), pages 17981–17991,
October 2023. 3

[146] Yiqun Wang, Ivan Skorokhodov, and Peter Wonka. Hf-
neus: Improved surface reconstruction using high-frequency
details. In NeurIPS, 2022. 2, 3

[147] Yuesong Wang, Zhaojie Zeng, Tao Guan, Wei Yang, Zhuo
Chen, Wenkai Liu, Luoyuan Xu, and Yawei Luo. Adaptive
patch deformation for textureless-resilient multi-view stereo.
In CVPR, 2023. 3

[148] Yi Wei, Shaohui Liu, Yongming Rao, Wang Zhao, Jiwen Lu,
and Jie Zhou. Nerfingmvs: Guided optimization of neural
radiance fields for indoor multi-view stereo. In ICCV, 2021.
2, 3, 14

[149] Philippe Weinzaepfel, Thomas Lucas, Vincent Leroy,
Yohann Cabon, Vaibhav Arora, Romain Br´egier, Gabriela
Csurka, Leonid Antsfeld, Boris Chidlovskii, and J´erˆome
Revaud. CroCo v2: Improved Cross-view Completion Pre-
training for Stereo Matching and Optical Flow. In ICCV,
2023. 4, 6, 9, 15, 17

[150] Weinzaepfel, Philippe and Leroy, Vincent and Lucas,
Thomas and Br´egier, Romain and Cabon, Yohann and
Arora, Vaibhav and Antsfeld, Leonid and Chidlovskii, Boris
and Csurka, Gabriela and Revaud J´erˆome. CroCo: Self-
Supervised Pre-training for 3D Vision Tasks by Cross-View
Completion. In NeurIPS, 2022. 4, 15

[151] Olivia Wiles, Georgia Gkioxari, Richard Szeliski, and Justin
Johnson. Synsin: End-to-end view synthesis from a single
image. In CVPR, 2020. 3

[152] Xin Wu, Hao Zhao, Shunkai Li, Yingdian Cao, and Hongbin
Zha. Sc-wls: Towards interpretable feed-forward camera
re-localization. In ECCV, 2022. 7, 8

[153] Yuxi Xiao, Nan Xue, Tianfu Wu, and Gui-Song Xia. Level-
S2fM: Structure From Motion on Neural Level Set of Im-
plicit Surfaces. In Proceedings of the IEEE/CVF Conference
on Computer Vision and Pattern Recognition, 2023. 3
[154] Haozhe Xie, Hongxun Yao, Xiaoshuai Sun, Shangchen
Zhou, and Shengping Zhang. Pix2vox: Context-aware 3d
reconstruction from single and multi-view images. In ICCV,
2019. 14

21

[155] Haozhe Xie, Hongxun Yao, Shengping Zhang, Shangchen
Zhou, and Wenxiu Sun. Pix2vox++: Multi-scale context-
aware 3d object reconstruction from single and multiple
images. IJCV, 2020. 14

[156] Guangkai Xu, Wei Yin, Hao Chen, Chunhua Shen, Kai
Cheng, and Feng Zhao. Frozenrecon: Pose-free 3d scene
reconstruction with frozen depth models. In ICCV, 2023. 3
[157] Qingshan Xu and Wenbing Tao. Learning inverse depth re-
gression for multi-view stereo with correlation cost volume.
In AAAI, 2020. 9

[158] Jiayu Yang, Wei Mao, Jos´e M. ´Alvarez, and Miaomiao Liu.
Cost volume pyramid based depth inference for multi-view
stereo. In CVPR, pages 4876–4885, 2020. 2, 9

[159] Luwei Yang, Ziqian Bai, Chengzhou Tang, Honghua Li,
Yasutaka Furukawa, and Ping Tan. Sanet: Scene agnostic
network for camera localization. In ICCV, 2019. 3
[160] Zhenpei Yang, Zhile Ren, Qi Shan, and Qixing Huang.
MVS2D: efficient multiview stereo via attention-driven 2d
convolutions. In CVPR, pages 8564–8574, 2022. 9
[161] Yao Yao, Zixin Luo, Shiwei Li, Tian Fang, and Long Quan.
Mvsnet: Depth inference for unstructured multi-view stereo.
In ECCV, 2018. 3, 9

[162] Yao Yao, Zixin Luo, Shiwei Li, Jingyang Zhang, Yufan Ren,
Lei Zhou, Tian Fang, and Long Quan. Blendedmvs: A large-
scale dataset for generalized multi-view stereo networks. In
CVPR, pages 1787–1796, 2020. 2, 6, 16, 17

[163] Lior Yariv, Yoni Kasten, Dror Moran, Meirav Galun, Matan
Atzmon, Ronen Basri, and Yaron Lipman. Multiview neu-
ral surface reconstruction by disentangling geometry and
appearance. In NeurIPS, 2020. 2, 3

[164] Xinyi Ye, Weiyue Zhao, Tianqi Liu, Zihao Huang, Zhiguo
Cao, and Xin Li. Constraining depth map geometry for multi-
view stereo: A dual-depth approach with saddle-shaped
depth cells. ICCV, 2023. 3

[165] Zhichao Ye, Chong Bao, Xin Zhou, Haomin Liu, Hujun Bao,
and Guofeng Zhang. Ec-sfm: Efficient covisibility-based
structure-from-motion for both sequential and unordered
images. CoRR, abs/2302.10544, 2023. 2

[166] Chandan Yeshwanth, Yueh-Cheng Liu, Matthias Nießner,
and Angela Dai. Scannet++: A high-fidelity dataset of 3d in-
door scenes. In Proceedings of the International Conference
on Computer Vision (ICCV), 2023. 2, 3, 6, 16, 17

[167] Kwang Moo Yi, Eduard Trulls, Vincent Lepetit, and Pascal
Fua. Lift: Learned invariant feature transform. In Computer
Vision–ECCV 2016: 14th European Conference, Amsterdam,
The Netherlands, October 11-14, 2016, Proceedings, Part
VI 14, pages 467–483. Springer, 2016. 3

[168] Wei Yin, Chi Zhang, Hao Chen, Zhipeng Cai, Gang Yu,
Kaixuan Wang, Xiaozhi Chen, and Chunhua Shen. Metric3d:
Towards zero-shot metric 3d prediction from a single image.
In ICCV, 2023. 3

[169] Wei Yin, Jianming Zhang, Oliver Wang, Simon Niklaus, Si-
mon Chen, Yifan Liu, and Chunhua Shen. Towards accurate
reconstruction of 3d scene shape from a single monocular
image, 2022. 3

[170] Wei Yin, Jianming Zhang, Oliver Wang, Simon Niklaus, Si-
mon Chen, Yifan Liu, and Chunhua Shen. Towards accurate
reconstruction of 3d scene shape from a single monocular
image. IEEE Transactions on Pattern Analysis and Machine

Intelligence (TPAMI), 2022. 3

[171] Wei Yin, Jianming Zhang, Oliver Wang, Simon Niklaus,
Long Mai, Simon Chen, and Chunhua Shen. Learning to
recover 3d scene shape from a single image. In CVPR, 2020.
3

[172] Zhichao Yin and Jianping Shi. Geonet: Unsupervised learn-
ing of dense depth, optical flow and camera pose. In Pro-
ceedings of the IEEE conference on computer vision and
pattern recognition, pages 1983–1992, 2018. 15

[173] Zehao Yu, Songyou Peng, Michael Niemeyer, Torsten Sat-
tler, and Andreas Geiger. Monosdf: Exploring monocular
geometric cues for neural implicit surface reconstruction. Ad-
vances in neural information processing systems, 35:25018–
25032, 2022. 14

[174] Weihao Yuan, Xiaodong Gu, Zuozhuo Dai, Siyu Zhu, and
Ping Tan. Neural window fully-connected crfs for monocular
depth estimation. In CVPR, pages 3906–3915, 2022. 7, 8

[175] Zhaojie Zeng. OpenMVS. https://github.com/
[Online; accessed 19-

cdcseacave/openMVS, 2015.
October-2023]. 3

[176] Jingyang Zhang, Shiwei Li, Zixin Luo, Tian Fang, and Yao
Yao. Vis-mvsnet: Visibility-aware multi-view stereo net-
work. Int. J. Comput. Vis., 131(1):199–214, 2023. 2, 9
[177] Jason Y. Zhang, Deva Ramanan, and Shubham Tulsiani.
Relpose: Predicting probabilistic relative rotation for single
objects in the wild.
In Shai Avidan, Gabriel J. Brostow,
Moustapha Ciss´e, Giovanni Maria Farinella, and Tal Hassner,
editors, ECCV, pages 592–611, 2022. 7, 8

[178] Kai Zhang, Gernot Riegler, Noah Snavely, and Vladlen
Koltun. Nerf++: Analyzing and improving neural radiance
fields. arXiv preprint arXiv:2010.07492, 2020. 14
[179] Youmin Zhang, Fabio Tosi, Stefano Mattoccia, and Matteo
Poggi. GO-SLAM: Global optimization for consistent 3d
instant reconstruction. In ICCV, pages 3727–3737, October
2023. 14

[180] Zhe Zhang, Rui Peng, Yuxi Hu, and Ronggang Wang. Ge-
omvsnet: Learning multi-view stereo with geometry percep-
tion. In CVPR, 2023. 3, 9

[181] Chen Zhao, Yixiao Ge, Feng Zhu, Rui Zhao, Hongsheng Li,
and Mathieu Salzmann. Progressive correspondence pruning
by consensus learning. In ICCV, 2021. 2

[182] Chaoqiang Zhao, Youmin Zhang, Matteo Poggi, Fabio Tosi,
Xianda Guo, Zheng Zhu, Guan Huang, Yang Tang, and
Stefano Mattoccia. MonoViT: Self-supervised monocular
depth estimation with a vision transformer. In International
Conference on 3D Vision (3DV), sep 2022. 8

[183] Yunhan Zhao, Connelly Barnes, Yuqian Zhou, Eli Shecht-
man, Sohrab Amirghodsi, and Charless C. Fowlkes. Geofill:
Reference-based image inpainting with better geometric un-
derstanding. In WACV, pages 1776–1786, 2023. 15
[184] Huizhong Zhou, Benjamin Ummenhofer, and Thomas Brox.
DeepTAM: Deep tracking and mapping with convolutional
neural networks. Int. J. Comput. Vis., 128(3):756–769, 2020.
3, 14

[185] Tinghui Zhou, Matthew Brown, Noah Snavely, and David G
Lowe. Unsupervised learning of depth and ego-motion from
video. In Proceedings of the IEEE conference on computer
vision and pattern recognition, pages 1851–1858, 2017. 15
[186] Tinghui Zhou, Richard Tucker, John Flynn, Graham Fyffe,

22

and Noah Snavely. Stereo magnification: Learning view
synthesis using multiplane images. ACM Trans. Graph.
(Proc. SIGGRAPH), 37, 2018. 7, 8, 14, 15

[187] Rui Zhu, Chaoyang Wang, Chen-Hsuan Lin, Ziyan Wang,
and Simon Lucey. Semantic photometric bundle adjustment
on natural sequences. CoRR, 2017. 14

[188] Zihan Zhu, Songyou Peng, Viktor Larsson, Zhaopeng Cui,
Martin R Oswald, Andreas Geiger, and Marc Pollefeys.
Nicer-slam: Neural implicit scene encoding for rgb slam.
arXiv preprint arXiv:2302.03594, 2023. 14

[189] Zihan Zhu, Songyou Peng, Viktor Larsson, Weiwei Xu,
Hujun Bao, Zhaopeng Cui, Martin R Oswald, and Marc
Pollefeys. Nice-slam: Neural implicit scalable encoding
for slam. In Proceedings of the IEEE/CVF Conference on
Computer Vision and Pattern Recognition, pages 12786–
12796, 2022. 14

23

