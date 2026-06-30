ProteusNeRF: Fast Lightweight NeRF Editing
using 3D-Aware Image Context

Binglun Wang

Niladri Shekhar Dutt

Niloy J. Mitra

{binglun.wang.22, niladri.dutt.22}@ucl.ac.uk

University College London

https://proteusnerf.github.io

4
2
0
2

r
p
A
3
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
5
6
9
9
0
.
0
1
3
2
:
v
i
X
r
a

Figure 1: We present ProteusNeRF, a fast and lightweight framework for editing NeRF assets via existing image manipulation
tools, traditional or generative. We enable this by a novel 3D-aware image context that allows linking edits across multiple
views. Here, we show Nerf edits (original and novel views) using text-guided edits. These edits take 10-70 seconds.

Abstract

Neural Radiance Fields (NeRFs) have recently emerged as a popular option for photo-realistic object capture due
to their ability to faithfully capture high-fidelity volumetric content even from handheld video input. Although
much research has been devoted to efficient optimization leading to real-time training and rendering, options for
interactive editing NeRFs remain limited. We present a very simple but effective neural network architecture that
is fast and efficient while maintaining a low memory footprint. This architecture can be incrementally guided
through user-friendly image-based edits. Our representation allows straightforward object selection via semantic
feature distillation at the training stage. More importantly, we propose a local 3D-aware image context to facilitate
view-consistent image editing that can then be distilled into fine-tuned NeRFs, via geometric and appearance
adjustments. We evaluate our setup on a variety of examples to demonstrate appearance and geometric edits and
report 10-30× speedup over concurrent work focusing on text-guided NeRF editing. Video results and code can be
found on our project webpage at https://proteusnerf.github.io.

CCS Concepts
• Computing methodologies → Volumetric models; Graphics systems and interfaces;

1. Introduction

Neural Radiance Fields (NeRFs) [MST∗20] have rapidly
emerged as one of the most popular volumetric represen-

tations for casual capture of 3D objects. Benefiting from a
significant body of improvements to the original formulation,
it is now possible to optimize NeRFs in a matter of min-

1

 
 
 
 
 
 
utes and generate photo-realistic novel views at interactive
framerates.

In this work, we focus on interactively editing such NeRF
assets while preserving their original volumetric representa-
tion (note that we do not focus on approaches where one first
distills NeRFs into textured surface meshes). A good edit-
ing system should be simple to use, expressive, light-weight,
and encourage interactive manipulation. One approach is to
enclose NeRF assets into volumetric cages [XH22] and then
edit the underlying volumes using cage-based deformation se-
tups. NeRFshop [JKK∗23] presents an impressive realization
of this workflow where users select and prescribe (deforma-
tion) handles in 3D. However, unlike cage based methods
which focus on editing the geometry of the NeRFs, we focus
on image-based workflows, primarily targeting appearance
changes.

Inspired by the recent success of large text or image-
conditioned generative models [RBL∗22, RDN∗22] that di-
rectly produce NeRF assets [MRP∗23,PJBM22,JMB∗22], we
investigate the feasibility of an entirely image-based NeRF
editing framework. In our setup, users only interact with
assets using image-based interfaces for selection and editing.
This allows users to benefit from existing image editing tools,
both traditional and recent generative methods, without
having to learn a new editing setup.

However, to realize the above goal, we first need to solve
a few problems: (i) enable object selection, (ii) perform
synchronized multi-view image edits, and (iii) update the
NeRF assets. We demonstrate that achieving all the out-
lined problems is possible with feature distillation, a very
simple adaptation to existing architectures, and a novel 3D-
aware image context, respectively. Technically, once objects
are selected, our method alternates between two phases:
(a) using the pre-trained NeRF to produce 3D-aware image
context that can be edited using existing image manipulation
frameworks – traditional or generative, and (b) interleaving
between geometric and appearance updates to distill the
image edits into an edited NeRF asset. The resultant edits
are lightweight (4-36KB/edit or 32MB/edit) and fast (10
seconds-70 seconds/edit) to realize. We encode the edits as
residual updates, which being localized and lightweight can
be stored as edit tokens. Such edits can be enabled or dis-
abled in a post-edit setup, akin to layered edit updates in
traditional image editing workflows.

In summary, we introduce a simple, fast, and lightweight
NeRF editing setup. We demonstrate the effectiveness of the
proposed framework on a diverse set of edit scenarios. In
our experiments, we achieve 10-30× speedup over concurrent
generative NeRF edit setups [HTE∗23].

2. Related Work

Novel
view synthesis. Neural Radiance Fields
[MST∗20] have been highly successful at
(NeRFs)
generating photo-realistic novel views of a 3D scene
by optimizing an object-specific MLP to simultaneously
model geometry and appearance. However, training a
global MLP as a NeRF representation is a slow process
and therefore several
improvements have been pro-
posed [GKJ∗21, MESK22, HSM∗21, YLT∗21]. For example,

Figure 2: Visual comparison of color editing. CLIP-
NeRF [WCH∗22] sees color bleeding into the global scene,
and DFF [KMS22] shows undesirable color changes in the
pistil and unnatural color gradient. Our approach matches
the impressive results of RecolorNeRF [GWHD23], while
offering a more intuitive and flexible framework and taking
a fraction of time for editing (10 seconds vs 2-3 minutes for
RecolorNeRF).

ReluFields [KRWM22] use a uniform grid, while Plenox-
els [FTC∗22] and DVGO [SSC22] utilize a sparse voxel
grid for 3D scene reconstruction using distributed and
localized representations. More relevant to ours, structured
representation in the form of collection of 2D representations
have been proposed to enable efficient storage. For example,
triplane representations such as K-planes [FKMW∗23],
EG3D [CLC∗22], and TensoRF [CXG∗22], having fewer
variables to optimize (i.e., storage requirement being
quadratic versus cubic in grid resolution), and can achieve
high quality results within minutes.

Image editing. In traditional image manipulation, decades
of mature research exists behind image editing tools (e.g.,
Gimp, Photoshop) that can perform operations such as tone
mapping, color, contrast, hue changes, etc. In contrast, recent
breakthroughs in generative models such as VAEs [KW13,
HGPR20], GANs [GPAM∗20, WSW21], and diffusion models
[HJA20, CHIS23] have led to remarkable results in image
editing by utilizing image priors distilled from large image
collections. For instance, DragGAN [PTL∗23] enables image
deformations by allowing a user to move a set of handle
points towards target points, while InsturctPix2Pix [BHE23]
and ControlNet [ZA23] allow image editing using simple text
prompts.

Editing NeRFs. Recent advances have primarily focused
on text-to-3D conditional generation [MRP∗23, PJBM22,
JMB∗22] or artistic stylization of existing NeRF assets
[NPLX22, CTT∗22, HHY∗22, HTS∗21]. Methods that focus
on directly generating 3D content from text lack fine-grained
control of the generated scene and hence synthesize arbi-
trary scenes, which does not help to make changes to an
existing or captured scene. Stylization methods such as
CLIP-NeRF [WCH∗22], NeRF-Art [WJC∗22], and Blending
NeRF [SCD∗23] edit a scene by optimizing global stylistic
similarity of reconstructed views and an edit text prompt
in the CLIP latent space [RKH∗21a]. These methods focus
on changing global scenes; therefore, local selection methods
such as NVOS [RAR∗22] can be used for 3D segmentation.
To enable local edits, Distilled Feature Fields [KMS22] and
Neural Feature Fusion Fields [TLLV22a] propose to distill fea-
tures from large scale 2D pre-trained models into 3D to per-
form selective editing of regions. NeRF Analogies [FLNP∗24]

2

ClipNeRFDFFoursrecolorutilizes distilled features to transfer the appearance of a
source object to a target object. DreamEditor [ZWL∗23]
first distills the NeRF into a mesh-based field and then
uses score distillation [PJBM22] to optimize any local edit.
PaletteNeRF [KLB∗23], RecolorNeRF [GWHD23], and ICE-
NeRF [LK23] can produce color changes by decomposing a
scene into multiple color palettes but the editing landscape is
very limited. Moreover, the color based selection is not very
robust compared to feature based selection and can hence
produce unwanted recoloring.

More closely related to ours, in order to enable a more intu-
itive interface for editing, are the concurrent works of Inpaint-
NeRF360 [WZAS23] and InstructNeRF2NeRF [HTE∗23].
They propose to use natural language as instruction to guide
the editing process. InpaintNeRF360 [WZAS23] updates the
NeRF scene with inpainted images using segmentation masks
obtained from point-based prompts and accurate bounding
boxes using depth information from the pre-trained NeRF. In-
structNeRF2NeRF [HTE∗23] iteratively updates the dataset
by modifying the rendered images from the pre-trained NeRF
using InstructPix2Pix [BHE23]. To facilitate geometric edit-
ing, Deforming-NeRF [XH22] first encloses the foreground
object in a cage and then deforms it by maneuvering the ver-
tices of the cage. NeRFshop [JKK∗23] improves this paradigm
to enable interactive object selection using scribbles.

Although existing methods produce good edited results,
to maintain multi-view consistency, re-training the NeRF
remains a computationally expensive problem, taking 30
minutes to 2 hours per edit. Taking inspiration from
TextMesh [TMT∗23], which combines renders from four or-
thogonal views to process them using diffusion jointly, we cre-
ate a 3D-aware image-grid context to enable fast re-training
via a novel TriPlaneLite architecture while maintaining view-
consistency. As shown in Table 1, our method can handle
a variety of edits while only taking a fraction of the time
compared to existing methods. Note that many of these are
concurrent/unpublished works and we could not get code
access for comparison.

Table 1: Comparison wrt related/concurrent works.
Limited options are available to explore geometric and ap-
pearance edits of NeRFs interactively (Fast). Ours strikes
a balance between being expressive and lightweight, while
being able to make limited geometric changes (Geo.), add
small geometric details (Add.), delete selected objects (Del.),
or make larger appearance changes (App.).

Method
PaletteNeRF [KLB∗23]
RecolorNeRF [GWHD23]
ICE-NeRF [LK23]
DreamEditor [ZWL∗23]
CLIPNeRF [WCH∗22]
NeRFshop [JKK∗23]
InstructN2N. [HTE∗23]
DFF [KMS22]
InpaintNeRF360 [WZAS23]
ProteusNeRF (Ours)

App. Geo. Del. Add Fast
✘
✔
✘
✔
✘
✔
✘
✔
✘
✔
✔
✘
✘
✔
✔
✔
✔
✔
✔
✔

✘
✔
✔
✘
✘
✔
✘
✘
✘
✔

✘
✘
✘
✔
✘
✔
✔
✔
✘
✔

✘
✘
✘
✔
✔
✔
✔
✔
✘
✔

3. Background

3.1. Neural Radiance Fields Revisited

Neural Radiance Fields (NeRFs) [MST∗20] generate photo-
realistic novel views of a 3D scene by representing it as a
radiance field approximated by a neural network, usually an
MLP. It takes as input a 3D spatial location (p := (x, y, z))
and a view direction (θ, ϕ), and produces as output the
corresponding color, c3D (i.e., R, G, B) and volume density
(σ). To render a pixel in an image, NeRF projects rays from
the camera, and then samples points along the rays in 3D
space. Using classical volumetric rendering [PD84], the colors
and densities are converted into pixel colors by integrating
the sampled color of 3D points i along the ray as,

c2D :=

(cid:88)

i

Tiαici

3D,

(1)

j

Where, α is opacity, αi = 1 − exp(−σiδi); T is the trans-
mittance, Ti = (cid:81)i−1
(1 − αj) is the probability of the ray
passing through the volume up to the sampled 3D point i.
In other words, for each sampled 3D point i along the ray,
Ti simulates the probability that the ray can pass through
sampled points j before the point i in the ray direction; αi
simulates the probability that the ray ’hits’ or cannot pass
through the point i [TMS∗22]; ci
3D denotes the color on the
i-th point on the ray and δi is the distance between sampled
points along the ray.

3.2. Radiance Feature Fields

Radiance Feature Fields [KMS22, TLLV22b] extends NeRFs
to capture semantic features to enable the selection of specific
regions in a scene by distilling features from large scale self-
supervised image models such as DINO [CTM∗21] into 3D
feature fields (fsem). To render the color (c2D) and semantic
features (f2D) of a pixel, it follows volume rendering as,
(cid:88)

c2D :=

Tiαici

3D

f2D :=

i
(cid:88)

i

Tiαif i

sem,

(2)

where we additionally optimize/distill volumetric features
f3D at each location in space.

3.3. Representing NeRFs as Tri-planes

Storing a distributed NeRF in a volume runs into cubic
storage space in the resolution of the underlying grid. We can
significantly reduce the training time and memory footprint
for NeRFs by representing it as a tri-plane [CLC∗22]. This
approach maps a 3D spatial location (p := (x, y, z)) to 3
hidden feature vectors as inputs to the NeRF by interpolating
among three distinct feature planes, Pxy, Pxz, and Pyz, via
orthographically projecting p to the three planes, and adding
(or concatenating) the feature vectors. K-planes [FKMW∗23]
alternately restructures the information by multiplying the
feature vectors instead of adding them.

4. ProteusNeRF

Overview. Starting from a set of posed images (i.e., images
with associated cameras {Ii, Ci}i=1:n), we first optimize a

3

Figure 3: We present ProteusNeRF that takes in a set of posed images and encodes it as feature-distilled NeRF in a
TriplaneLite representation. The user can easily select a part (yellow legos) that gets converted to a 3D mask Msel. We
generate a novel 3D-aware image context that allows editing via imaging tools while still producing view-coherent edits. This
edited context is then converted back to view-consistent NeRFs by fine-tuning the TriplaneLite. The context image is updated
and the process is iterated (2-3 times in our examples). Editing, primarily appearance editing, runs at interactive framerates.

NeRF represented using our TriPlaneLite representation
(Section 4.1). The user then chooses a camera view and
indicates an image patch from the rendered frame to select
any object she wishes to modify. Based on the image selection,
we use the distilled semantic features to automatically select
an object region, denoted by a 3D mask Msel, relying on
similarity in the tri-plane feature field. We then render images
from sampled views in the training dataset to form a 2×2 3D-
aware image context to provide guidance (Section 4.2). The
user then uses image editing tools, either a traditional image
editor (e.g., Gimp, Photoshop) or a text-guided generative
editor (e.g., InstructPix2Pix [BHE23]), to edit the guidance
image. For edits involving only appearance changes, thanks
to our TriPlaneLite architecture, we train a residual MLP
with a minimal memory footprint (4-36KB) to facilitate
rapid changes to the selected object (~10 seconds per edit).
This approach also facilitates progressive edits. For edits
involving geometric modifications, we fine-tune the whole
NeRF (i.e., both geometry and appearance branches) on
the 3D-aware image context, which is iteratively updated to
capture the updated geometry (i.e., NeRF density). In the
generative editing setup, we modify the image context using
Stable Diffusion [RBL∗22] with conditional controls produced
using rendered depth or Canny edge maps via a pre-trained
ControlNet [ZA23]. This allows us to fine-tune on a small set
of images (4 images for a 2×2 image-grid context) for each
iteration, resulting in accelerated re-training of the NeRF
(~70 seconds for each edit). Figure 3 shows an overview of
our algorithm.

4.1. TriPlaneLite: Residual Tri-plane Feature Field

We use a tri-plane [CLC∗22] to represent a NeRF owing to
its efficiency and compactness. We first learn the captured
geometry to the tri-plane using an MLP ϕgeom to map to
density σ and geometric features fgeom. We then map fgeom
to volumetric semantic features, fsem, using an MLP ϕsem
with supervision from a large-scale pre-trained model (we
have used DINO [CTM∗21] features in our experiments).
Based on the intuition that it is possible to learn the color
of a point directly from its semantic features, we distill the
semantic features using another MLP ϕcolor to learn color
(r, g, b). Given a camera, we ‘render’ the final pixel colors and
semantic features using volumetric rendering. See Figure 5.
As a simplification, we ignore view dependent effects by
eliminating the viewing direction as an input to the NeRF,
similar to EG3D [CLC∗22].

We follow Neural Feature Fusion Fields [TLLV22a] to select
the editing region. Once the NeRF is pre-trained on a scene,
the user can select an image patch of the object to indicate
the region of interest. Based on the 2D query patch mask
(Mq
2D), we compute the mean of the 2D feature vectors of
each pixel of the patch, ¯f q
2D. We calculate similarity distance,
fdistance = || ¯f q
2D − fsem||2, for each 3D point in volumetric
rendering processing. A user can select a threshold value thr
in the fdistance range. Based on the user selected threshold
distance, thr, corresponding points are selected as the 3D
mask of the object, Msel. For example, we can get the Msel
with points whose fdistance are lower than the thr. Then
we can set the density σ of unmask/mask points to 0. See
Figure 4.

4.2. 3D-Aware Image Context

To edit the NeRF, we need to optimize it on a new set
of edited images. While it is possible to make simple color
changes while maintaining view consistency, the problem is
non-trivial for making large appearance or geometric modi-
fications. This problem is exacerbated for generative mod-
els such as Stable Diffusion [RBL∗22], which can produce
markedly different images resulting in geometric inconsis-
tencies in the edited NeRF. To address this challenge, we
introduce a simple yet highly effective solution that we term

Figure 4: Once the input posed images {Ii, Ci}i=1:n are
feature-distilled into TriplaneLite, the user can select a re-
gion in any of the images (shown in orange here), which
is then used to extract a 3D mask Msel. Suppressing the
corresponding signal in the mask, reveals the background
across views.

4

input imageselected part maskrevealed backgndc2D :=

(cid:88)

i

Tiαic3D i ⊙ (~Msel)+

(cid:88)

i

Tiαi(c3D i + ϕedit(fsemi)) ⊙ Msel.

(3)

4.3.2. Larger edits

Larger edits, especially involving geometry changes, can
benefit from additional views to denoise the inconsistencies
in edited views using generative methods. Therefore, we fine-
tune the entire NeRF using an iteratively updated 3D-aware
image context. Specifically, we edit the image context using
Stable Diffusion and add conditional control to preserve the
local properties of the object. We utilize image inpainting to
modify the object selectively, i.e., the masked region, along
with ControlNet [ZA23] with depth maps and/or Canny edge
maps for guidance. The depth map is trivial to obtain as,
after pretraining, the NeRF can accurately represent the
scene, and can be obtained by simply volume rendering the
sampled density values. See Figure 7.

Next, we describe how we obtain the iteratively updated
3D-aware image context. Let I j
i ∈ I be the original 3D-aware
image context and Ej
i ∈ E be the edited image context, where
i is a camera position chosen at random and j is the epoch.
c , E0
b , E0
For an edited 2×2 image context, E0 := {E0
d},
after the first epoch, we fix two cells in the grid- E0
a and
E0
b without masking to serve as guidance for the subsequent
iterations of inpainting for E0
d (masked). This simple
adaptation allows the generative method to inpaint the un-
masked cells (new views) using the previously edited views as
references, thereby ensuring coherence in the edited images
across epochs. In our experiments, three iterations resulting
in 8 edited views prove sufficient.

c and E0

a, E0

4.4. Optimization

We re-train the NeRF on the edited 3D-aware image context
(Ej
i ) using MSE with L1 regularization [CXG∗22] and total
variation L2 [FKMW∗23] regularization to encourage sparsity
and smoothness in the tri-plane. L1 and total variation L2
regularization help to reduce the problem of floaters and
artifacts during rendering in the edited NeRF, particularly
for geometric edits. To further suppress floaters and artifacts,
we motivate the rendered depth (Rdepth) in the masked
region to be close to the depth of the edited view (Edepth)
estimated using DPT Large [RBK21]. We also propose an
optional mask loss Msel ⊙ ||σoriginal − σedited||2
2 to penalize
changes in density outside the masked region. The total loss,
L, is the sum of the reconstruction MSE, the L1 penalty,
TV loss (LT V ), and the depth loss.

L :=

1
mn

n
(cid:88)

m
(cid:88)

q=1

p=1

(Rq

p − cq

2Dp)2 + λ1

(cid:88)

|WP | + λ2LT V (WP )

+λ3(Msel ⊙ ||Rdepth − Edepth||2
2

+ (~Msel) ⊙ ||Rdepth − Cdepth||2

2),

(cid:88) (cid:18)(cid:13)
(cid:13)W i,j
(cid:13)

P − W i−1,j

P

(cid:13)
(cid:13)
(cid:13)

2

2

+

LT V (WP ) :=

5

(cid:13)
(cid:13)W i,j
(cid:13)

P − W i,j−1

P

(4)
(cid:19)
(cid:13)
2
(cid:13)
(cid:13)
2
(5)

Figure 5: We encode an object as a NeRF using our
TriplaneLite structure that takes as input a point p :=
(x, y, z) and encodes it as features h(p) by projection
and interpolation of
features from three planar grids
(Pxy, Pyz, Pxz). We then enable learning via four different
MLPs ϕgeom, ϕsem, ϕcolor, and ϕedit, to factorize density, se-
mantic features, color, and residual appearance respectively.
Training is supervised via photometric loss and distillation of
image space semantic features (DINO features). This enables
semantic selection (see Figure 4). Furthermore, the structur-
ing lets us interactively receive appearance updates while
requiring a low memory overhead (36KB/edit).

as 3D-aware image context: merging multiple images into a
single image grid when editing. After sampling views from
the training dataset, we generate a 2 × 2 grid of images.

This allows the generative model to share the same latent
code when modifying the image, resulting in the edited
object’s coherent appearance and geometry. The solution
can be seen as a crude approximation to learning an attention
map by giving local image context. This context also applies
to traditional image editing software as various operations
such as contrast adjustment, can be uniformly applied across
multiple images. Furthermore, it simplifies the editing process
as the user only needs to make a single modification.

4.3. NeRF Editing

We divide the editing process into two separate workflows
depending on the task.

4.3.1. Smaller appearance-only edits

For appearance changes using traditional image processing
such as recoloring, contrast changes, altering the white bal-
ance, etc., there are many mature image editing tools such
as Gimp and Adobe Photoshop. Generative methods such as
InstructPix2Pix [BHE23] enable more creative appearance
changes using natural language as instruction. To edit the
NeRF on the updated images, we propose adding a simple
3-layer residual MLP ϕedit with a minimal footprint of 36KB.
See Figure 5. During re-training on the 2×2 edited 3D-aware
image context, we freeze all layers of the NeRF except ϕedit
to learn the new color. Essentially, this operation learns a
new mapping of the distilled features to the target color
values provided by the guidance context images. Training
such a small network, while keeping geometric encoding fixed,
converges on merely four images after two epochs, resulting
in rapid optimization as,

φgeomσφsemφcolorφeditp:=(x,y,z)fsemc3DPxyPyzPxz}+c2D=iTiαici3Df2D=iTiαifisem[r,g,b][r,g,b]h((x,y,z))=kInterpol(Pk,Projk(x,y,z))interpolated lookup from Triplane gridssupervised byDINO featuressupervised byphotometric losstion, λ3 controls depth loss, λ4 controls mask loss, and WP
are the weights of the tri-plane parameters (Pxy, Pxz, and
Pyz).

5. Results

Dataset. To demonstrate the effectiveness of our method,
we show experiments on scenes from the LLFF [MSOC∗19]
and Blender Synthetic [BMV∗22] datasets. We select three
scenes from the LLFF dataset – flower, horns, and fern – and
choose the Lego sequence from the Blender Synthetic dataset.
To show the efficacy of our method on casually captured
videos, we utilize the face dataset from InstructNeRF2NeRF
[HTE∗23], and capture a video of a bear doll on iPhone12 Pro
using Polycam [Pol23] processed with Nerfstudio [TWN∗23].

Implementation details. The MLPs- ϕgeom, ϕsem, ϕcolor
have 2, 1, 2 layers respectively with ReLU and sigmoid ac-
tivation functions. Our ϕedit MLP consists of 3 layers with
the Leaky ReLU activation function. We follow K-Planes
and TensoRF [FKMW∗23, CXG∗22] for parameter settings;
further details will be found in our code During NeRF pre-
training, we uniformly sample 96 and 192 rays for the LLFF
dataset and Blender Synthetic datasets, respectively. The
architecture is optimized using Adam [KB14] for 40,000 it-
erations on all views. During editing, for small appearance
changes, we train our MLP ϕedit for 500 iterations with a
batch size of 1024 for each edited image. For larger edits in-
volving geometric changes, we re-train the NeRF for 1 epoch
for edited images with a batch size of 512 and a learning rate
of 2 × 10−4; As for the regularisation parameters, higher val-
ues lead to fewer floaters, but also increase sparsity of density.
We provide further parameters details in our code. We test
the official implementation (v0.1.0) of InstructNeRF2NeRF
using the default settings in Nerfstudio [TWN∗23]. For the
bear and face data sets, we used the default settings of Nerf-
studio v0.3.2 for pre-training for 30,000 iterations with a
batch size of 4096. In addition, we extended the 3D-aware
image context to the iterative dataset update method of In-
structNeRF2NeRF to update the image every 100 iterations
using a 2x2 context for comparison.

5.1. Layered Editing

Our lightweight architecture allows a single residual MLP
comprising of ∼4 - 36KB to store each edit. Thus, we can
perform layered editing of NeRFs akin to image editors to
enable more controlled and creative workflows. Each MLP
essentially learns a operation such as hue change, contrast
change, tone mapping, etc. which remaps colors and thus,
these MLPs can be chained to produce layered (combined)
edits as seen in Figure 9.

5.2. Qualitative Evaluation

Our method can handle a wide range of edits, including ap-
pearance changes, small geometry changes, and addition and
deletion of objects, while maintaining a fast and lightweight
framework. We compare our method against related meth-
ods to recolor a flower scene as illustrated in Figure 2. We
encourage the readers to explore our web page for video com-
parisons. CLIP-NeRF [WCH∗22] bleeds the color changes
into the global scene causing unwanted recoloring. While the

Figure 6: Although our 3D-aware image context helps to syn-
chronize edits across nearby views, inconsistencies can still
occur. We iterate between context-guided image edits, distil-
lation into a refined NeRF, and regenerating new guidance
images. Typically, we found that 2-3 iterations was enough
to strike a balance between expressive edits and interactive
performance.

Figure 7: (Top-left) Without any 3D guidance, edits from
nearby (camera) views can be inconsistent, and hence, any
intended edits can get lost during subsequent NeRF refine-
ment. Instead, we advocate using 3D-aware image context,
a simple change that encourages edit consistency among
nearby views. Given the selected object mask, we extract
depth-only rendering on a 2 × 2 grid of nearby cameras to
give guidance to a pre-trained ControlNet [ZA23], optionally
augmented with feature edges and/or text prompts. (Top-
right) These edits generated using 3D-aware image context
are more consistent and preserved during subsequent NeRF
fine-tuning.

where m and n are the height and width of the rendered
image, respectively; p ∈ 1 : m and q ∈ 1 : n are the pixel
locations, λ1 and λ2 are constants to control the regulariza-

6

Figure 8: Results gallery. (Left-to-right) Input scene; selection masks with target edit description; 3D-aware image context
(one iteration shown); final NeRF in source view and a novel view. Please see the supplementary webpage for video results.

7

Table 2: Our method is significantly faster than InstructNeRF2NeRF (IN2N) [HTE∗23] while occupying a fraction of its
memory footprint, particularly when utilizing the residual MLP ϕedit for appearance changes. We measure the time required of
ours for image size (504 × 378) and IN2N for image size (497 × 369). All experiments are run on a single Nvidia A100 GPU.

Method

IN2N

IN2N w/ 2× 2 context
Ours Small appearance-only

Ours Larger edits

Settings
15000 iterations (large edits)
15000 iterations (large edits)
500 iterations (small edits)
∼4500 iterations (large edits)

Time ↓ (minutes)
∼ 50
∼ 18
∼ 0.25
∼ 1.42

Storage↓ (KB)
∼171844
∼171844
36
32917

Figure 10: Geometric edits. Our method is versatile enough
to make large deletions in a scene ("remove T-rex") as well
as generative appearance edits with accompanying geometric
changes ("paper horns").

5.3. Quantitative Evaluation

Our method is significantly faster than existing works, which
can take thirty minutes to an hour for larger appearance
changes or geometric modifications. We compare the time
and storage required by our method to edit a scene against
InstructNeRF2NeRF in Table 2. For smaller appearance
only edits, our method shows ∼ 40x speedup over Instruct-
NeRF2NeRF while occupying a fraction of the memory space
when training is done on MLP ϕedit. The minimal memory
footprint of MLP ϕedit (36KB) paves the way for layered edit-
ing of NeRFs, which would not only help to make fine-grained
changes in the scene but also allow the user to preserve the
editing history. For larger edits, our method is ∼ 35x faster
when using iterative context.

Editing quality is inherently a subjective opinion. However,
we compute CLIP Text-Image Direction Similarity [BHE23]
to show that the edited scene is compatible with the text in-
struction in the CLIP [RKH∗21b] space. When using our 2×2
3D-aware image context with InstructNeRF2NeRF [HTE∗23]
we obtain similar or higher CLIP score than IN2N while re-
quiring significantly lesser editing time and iterations as seen
in Figure 11 and Figure 12.

5.4. Ablation

We probe the effectiveness of the iterative 3D-aware image
context in this section. We compare quantitative and quali-
tative results of our 2×2 iterative 3D-aware image context
against a baseline of editing using a single view (without
using any contextual information). When training is done
on a single view, performance on novel views is significantly
reduced as there is no geometric prior to appropriately map
the edited appearance and geometry from a single edited
2D image to 3D. While a fixed 3D-aware image context can
ease the problem, iteratively updating the context allows

Figure 9: Layered editing. We can chain multiple layers of
residual MLP ϕeditc2c to map colors with a minimal memory
footprint of 4 KB. Here, L1(c) color change and L2(c) tone
mapping are combined to produce the final edit (orange tone
mapped flower).

editing is more localized for DFF [KMS22], we see unnatural
color gradients. We utilize traditional image editors in our
workflow to recolor the 3D-aware image context. Although
RecolorNeRF too shows desirable results, its editing frame-
work is less intuitive and limited to simple color changes
while being an order of magnitude slower. Our approach
demonstrates the efficacy of image processing tools for mak-
ing precise color changes in NeRFs. This is further highlighted
in the accurate contrast tone mapping edits in Figure 8.

To show larger appearance changes, several examples in
Figure 8 show changes in texture, color, and geometry. The
creative edits utilizing our generative workflow show sub-
stantial appearance changes while being local such as edit-
ing the appearance of horns, fern and flower. Our method
demonstrates adaptability by accommodating small geomet-
ric changes, such as adding a vase in the fern sequence or a
cowboy hat in the face scene, or removing the flower (Fig-
ure 4). Additionally, we present challenging geometric edits
in Figure 10. We show qualitative comparison with Instruct-
NeRF2NeRF in Figure 13.

8

Figure 11: Editing time. When using our 2×2 3D-aware
image context with IN2N [HTE∗23], we reduce editing time
by a third.

Figure 13: Qualitative comparison. (Top-to-bottom) Instruct-
NeRF2NeRF [HTE∗23], InstructNeRF2NeRF with 2×2 3D-
aware image context, single view, 2×2 iterative 3D-aware
image context. The edited scene using InstructNeRF2NeRF
has artifacts around the mustache whereas when using 2×2
3D-aware image context, it is able to overcome the issue
with view consistency. When using single view to retrain
the NeRF, the edited scene has a large amount of artifacts
whereas when using 2×2 iterative 3D-aware image context,
the 3D prior helps to maintain view consistency. Please see
the supplementary webpage for additional videos.

Table 3: User study. Majority of the users prefer edits using
our 2×2 Iterative 3D-aware image context as it shows higher
similarity with the edit instruction and is significantly more
view-consistent.

Method

Text-Scene
Similarity

Single view
2×2
3D-
Iterative
aware image context

31.67%
68.33%

View-consistency
(least artifacts &
floaters)

3.33%
96.67%

can then simply be interpreted as a remapping operation from
the selected features to the target colors. This greatly simpli-
fies the selection as well as lightweight storage of appearance
edits via residual MLPs, enabled by our TriPlaneLite archi-
tecture. Further, we introduce editing via a novel 3D-aware
image context that allows users to leverage existing image
editing setups for NeRF editing.

Our approach has several limitations that we plan to

address in future explorations.

(i) Handle larger geometric changes: While we support
only finer geometric changes, we would like to explore how to
enable larger geometric changes at interactive rates, without
having to re-optimize the NeRF from scratch or distill the
NeRF asset into textured meshes.

(ii) Support specular effects: In the future we would like to
extend appearance edits to handle view-dependent specular
effects as seen in Figure 14. One possibility is to create NeRFs

Figure 12: Editing iterations. When using our 2×2 3D-aware
image context with IN2N [HTE∗23], we reduce the number
of editing iterations required by more than a third.

us to provide additional views, enhancing the convergence
of the network as seen in Figure 13. This hypothesis is fur-
ther supported by the results of our user study presented
in Table 3. The study involved 6 edited scenes and 20 par-
ticipants, each tasked with choosing between two options
(single view vs 2×2 iterative 3D-aware image context)- the
video that most accurately matched a provided text prompt
(Text-Scene Similarity) and selecting the video that was the
most view-consistent and had the least artifacts. An over-
whelming 68.33% of the participants found that edits using
3D-aware image context were more similar to the provided
text prompt and 96.67% of the participants found that using
3D-aware image context led to more view-consistent edits.
Utilizing a single view can lead to sufficient alignment of
the edited scene with the text prompt and the stochastic
nature of edits can affect user preferences, therefore we see
a comparatively lower disparity in preference between 3D-
aware image context and single-view. However, a lack of 3D
awareness in the single view leads to artifacts in the edited
scene; hence, we see a larger disparity in user preference for
3D-aware image context.

6. Conclusions

We have presented ProteusNeRF as a fast and lightweight
framework that supports object-centric NeRF edits at inter-
active rates. We observe that existing NeRFs can be restruc-
tured to facilitate semantic selection via a feature distillation
at the training stage, and any subsequent appearance change

9

and hypernetwork.
In Proceedings of the IEEE/CVF Win-
ter Conference on Applications of Computer Vision (2022),
pp. 1475–1484. 2

[CXG∗22] Chen A., Xu Z., Geiger A., Yu J., Su H.: Tensorf:
Tensorial radiance fields. In European Conference on Computer
Vision (ECCV) (2022). 2, 5, 6

[FKMW∗23] Fridovich-Keil S., Meanti G., Warburg
F. R., Recht B., Kanazawa A.: K-planes: Explicit radi-
ance fields in space, time, and appearance. In CVPR (2023). 2,
3, 5, 6

[FLNP∗24] Fischer M., Li Z., Nguyen-Phuoc T., Bozic
A., Dong Z., Marshall C., Ritschel T.: Nerf analogies:
Example-based visual attribute transfer for nerfs. arXiv preprint
arXiv:2402.08622 (2024). 2

[FTC∗22] Fridovich-Keil and Yu, Tancik M., Chen Q.,
Recht B., Kanazawa A.: Plenoxels: Radiance fields without
neural networks. In CVPR (2022). 2

[GKJ∗21] Garbin S. J., Kowalski M., Johnson M., Shot-
ton J., Valentin J.: Fastnerf: High-fidelity neural rendering
at 200fps.
In Proceedings of the IEEE/CVF International
Conference on Computer Vision (2021), pp. 14346–14355. 2
[GPAM∗20] Goodfellow I., Pouget-Abadie J., Mirza M.,
Xu B., Warde-Farley D., Ozair S., Courville A., Bengio
Y.: Generative adversarial networks. Communications of the
ACM 63, 11 (2020), 139–144. 2

[GWHD23] Gong B., Wang Y., Han X., Dou Q.: Recol-
ornerf: Layer decomposed radiance field for efficient color editing
of 3d scenes. arXiv preprint arXiv:2301.07958 (2023). 2, 3
[HGPR20] Harshvardhan G., Gourisaria M. K., Pandey
M., Rautaray S. S.: A comprehensive survey and analysis
of generative models in machine learning. Computer Science
Review 38 (2020), 100285. 2

[HHY∗22] Huang Y.-H., He Y., Yuan Y.-J., Lai Y.-K.,
Gao L.: Stylizednerf: consistent 3d scene stylization as styl-
ized nerf via 2d-3d mutual learning.
In Proceedings of the
IEEE/CVF Conference on Computer Vision and Pattern Recog-
nition (2022), pp. 18342–18352. 2

[HJA20] Ho J., Jain A., Abbeel P.: Denoising diffusion
probabilistic models. Advances in neural information processing
systems 33 (2020), 6840–6851. 2

[HSM∗21] Hedman P., Srinivasan P. P., Mildenhall B.,
Barron J. T., Debevec P.: Baking neural radiance fields
for real-time view synthesis. In Proceedings of the IEEE/CVF
International Conference on Computer Vision (2021), pp. 5875–
5884. 2

[HTE∗23] Haque A., Tancik M., Efros A. A., Holynski
A., Kanazawa A.: Instruct-nerf2nerf: Editing 3d scenes with
instructions. arXiv preprint arXiv:2303.12789 (2023). 2, 3, 6,
8, 9

[HTS∗21] Huang H.-P., Tseng H.-Y., Saini S., Singh M.,
Yang M.-H.: Learning to stylize novel views. In Proceedings of
the IEEE/CVF International Conference on Computer Vision
(2021), pp. 13869–13878. 2

[JKK∗23]

Jambon C., Kerbl B., Kopanas G., Diolatzis S.,
Drettakis G., Leimkühler T.: Nerfshop: Interactive editing
of neural radiance fields. Proceedings of the ACM on Computer
Graphics and Interactive Techniques 6, 1 (2023). 2, 3

[JMB∗22]

Jain A., Mildenhall B., Barron J. T., Abbeel
P., Poole B.: Zero-shot text-guided object generation with
dream fields. In Proceedings of the IEEE/CVF Conference on
Computer Vision and Pattern Recognition (2022), pp. 867–876.
2

[KB14] Kingma D. P., Ba J.: Adam: A method for stochastic

optimization. arXiv preprint arXiv:1412.6980 (2014). 6

[KLB∗23] Kuang Z., Luan F., Bi S., Shu Z., Wetzstein G.,
Sunkavalli K.: Palettenerf: Palette-based appearance editing
of neural radiance fields. In Proceedings of the IEEE/CVF Con-
ference on Computer Vision and Pattern Recognition (2023),
pp. 20691–20700. 3

Figure 14: Our method can produce imperfect mask Msel
when DINO based semantic feature distillation fails to cap-
ture in-class color variations fully. In addition, specularity
contradicts our assumption of a uniform diffuse appearance.
Here, the inferior mask results in changes in the Lego scene
to produce color bleeding (blue into yellow). One possible
solution to address this issue would be to combine feature
and color-based selection.

with a factorized diffuse and specular representation of color,
and then apply appearance edits to only diffuse channels.
However, the challenge is to make such a factorization with-
out sacrificing the simplicity of the NeRF capture process.
Moreover, it is unclear how to create view-dependent edits
using the 3D-aware image context.

(iii) Unifying NeRF editing and generation: Finally, we
would like to link generative image editing and 3D-aware
NeRF guidance more closely to explore direct 3D-aware
latent code blending (i.e.,
for latent diffusion), across
views, towards a synchronized multi-view/image diffusion
model [RBL∗22, BTYLD23] for text-guided editing, while
maintaining interactive framerates.

References
[BHE23] Brooks T., Holynski A., Efros A. A.: Instruct-
pix2pix: Learning to follow image editing instructions. In Pro-
ceedings of the IEEE/CVF Conference on Computer Vision
and Pattern Recognition (2023), pp. 18392–18402. 2, 3, 4, 5, 8
[BMV∗22] Barron J. T., Mildenhall B., Verbin D., Srini-
vasan P. P., Hedman P.: Mip-nerf 360: Unbounded anti-
aliased neural radiance fields. In Proceedings of the IEEE/CVF
Conference on Computer Vision and Pattern Recognition
(2022), pp. 5470–5479. 6

[BTYLD23] Bar-Tal O., Yariv L., Lipman Y., Dekel T.:
Multidiffusion: Fusing diffusion paths for controlled image gen-
eration. arXiv preprint arXiv:2302.08113 (2023). 10

[CHIS23] Croitoru F.-A., Hondru V., Ionescu R. T., Shah
M.: Diffusion models in vision: A survey. IEEE Transactions
on Pattern Analysis and Machine Intelligence (2023). 2

[CLC∗22] Chan E. R., Lin C. Z., Chan M. A., Nagano K.,
Pan B., De Mello S., Gallo O., Guibas L. J., Tremblay
J., Khamis S., et al.: Efficient geometry-aware 3d generative
adversarial networks. In Proceedings of the IEEE/CVF Con-
ference on Computer Vision and Pattern Recognition (2022),
pp. 16123–16133. 2, 3, 4

[CTM∗21] Caron M., Touvron H., Misra I., Jégou H.,
Mairal J., Bojanowski P., Joulin A.: Emerging properties
in self-supervised vision transformers. In Proceedings of the
IEEE/CVF international conference on computer vision (2021),
pp. 9650–9660. 3, 4

[CTT∗22] Chiang P.-Z., Tsai M.-S., Tseng H.-Y., Lai W.-
S., Chiu W.-C.: Stylizing 3d scene via implicit representation

10

imperfect maskedits showing color bleeding[RKH∗21b] Radford A., Kim J. W., Hallacy C., Ramesh
A., Goh G., Agarwal S., Sastry G., Askell A., Mishkin
P., Clark J., et al.: Learning transferable visual models
from natural language supervision. In International conference
on machine learning (2021), PMLR, pp. 8748–8763. 8

[SCD∗23] Song H., Choi S., Do H., Lee C., Kim T.:
Blending-nerf: Text-driven localized editing in neural radiance
fields. In Proceedings of the IEEE/CVF International Confer-
ence on Computer Vision (ICCV) (October 2023), pp. 14383–
14393. 2

[SSC22] Sun C., Sun M., Chen H.: Direct voxel grid optimiza-
tion: Super-fast convergence for radiance fields reconstruction.
In CVPR (2022). 2

[TLLV22a] Tschernezki V., Laina I., Larlus D., Vedaldi
A.: Neural feature fusion fields: 3d distillation of self-supervised
2d image representations. In 2022 International Conference on
3D Vision (3DV) (2022), IEEE, pp. 443–453. 2, 4

[TLLV22b] Tschernezki V., Laina I., Larlus D., Vedaldi
A.: Neural Feature Fusion Fields: 3D distillation of self-
supervised 2D image representations. In Proceedings of the
International Conference on 3D Vision (3DV) (2022). 3

[TMS∗22] Tancik M., Mildenhall B., Srinivasan P.,
Nerf tutorial eccv 2022,
https://sites.google.com/berkeley.edu/

Barron J., Kanazawa A.:
2022.
nerf-tutorial/home. 3

URL:

[TMT∗23] Tsalicoglou C., Manhardt F., Tonioni A.,
Niemeyer M., Tombari F.: Textmesh: Generation of realistic
3d meshes from text prompts. arXiv preprint arXiv:2304.12439
(2023). 3

[TWN∗23] Tancik M., Weber E., Ng E., Li R., Yi B.,
Kerr J., Wang T., Kristoffersen A., Austin J., Salahi
K., Ahuja A., McAllister D., Kanazawa A.: Nerfstudio:
A modular framework for neural radiance field development.
In ACM SIGGRAPH 2023 Conference Proceedings (2023),
SIGGRAPH ’23. 6

[WCH∗22] Wang C., Chai M., He M., Chen D., Liao J.:
Clip-nerf: Text-and-image driven manipulation of neural radi-
ance fields. In Proceedings of the IEEE/CVF Conference on
Computer Vision and Pattern Recognition (2022), pp. 3835–
3844. 2, 3, 6

[WJC∗22] Wang C., Jiang R., Chai M., He M., Chen D.,
Liao J.: Nerf-art: Text-driven neural radiance fields stylization.
arXiv preprint arXiv:2212.08070 (2022). 2

[WSW21] Wang Z., She Q., Ward T. E.: Generative adver-
sarial networks in computer vision: A survey and taxonomy.
ACM Computing Surveys (CSUR) 54, 2 (2021), 1–38. 2

[WZAS23] Wang D., Zhang T., Abboud A., Süsstrunk S.:
Inpaintnerf360: Text-guided 3d inpainting on unbounded neural
radiance fields. arXiv preprint arXiv:2305.15094 (2023). 3
[XH22] Xu T., Harada T.: Deforming radiance fields with
cages. In European Conference on Computer Vision (2022),
Springer, pp. 159–175. 2, 3

[YLT∗21] Yu A., Li R., Tancik M., Li H., Ng R., Kanazawa
A.: Plenoctrees for real-time rendering of neural radiance fields.
In Proceedings of the IEEE/CVF International Conference on
Computer Vision (2021), pp. 5752–5761. 2

[ZA23] Zhang L., Agrawala M.: Adding conditional con-
arXiv preprint

trol to text-to-image diffusion models.
arXiv:2302.05543 (2023). 2, 4, 5, 6

[ZWL∗23] Zhuang J., Wang C., Liu L., Lin L., Li G.:
Dreameditor: Text-driven 3d scene editing with neural fields.
arXiv preprint arXiv:2306.13455 (2023). 3

[KMS22] Kobayashi S., Matsumoto E., Sitzmann V.: De-
composing nerf for editing via feature field distillation. Advances
in Neural Information Processing Systems 35 (2022), 23311–
23330. 2, 3, 8

[KRWM22] Karnewar A., Ritschel T., Wang O., Mitra
N.: Relu fields: The little non-linearity that could. In ACM
SIGGRAPH 2022 Conference Proceedings (New York, NY,
USA, 2022), SIGGRAPH ’22, Association for Computing Ma-
chinery. URL: https://doi.org/10.1145/3528233.3530707,
doi:10.1145/3528233.3530707. 2

[KW13] Kingma D. P., Welling M.: Auto-encoding varia-

tional bayes. arXiv preprint arXiv:1312.6114 (2013). 2

[LK23] Lee J.-H., Kim D.-S.: Ice-nerf: Interactive color edit-
ing of nerfs via decomposition-aware weight optimization. In
Proceedings of the IEEE/CVF International Conference on
Computer Vision (2023), pp. 3491–3501. 3

[MESK22] Müller T., Evans A., Schied C., Keller A.:
Instant neural graphics primitives with a multiresolution hash
encoding. ACM Transactions on Graphics (ToG) 41, 4 (2022),
1–15. 2

[MRP∗23] Metzer G., Richardson E., Patashnik O.,
Giryes R., Cohen-Or D.: Latent-nerf for shape-guided
generation of 3d shapes and textures. In Proceedings of the
IEEE/CVF Conference on Computer Vision and Pattern Recog-
nition (2023), pp. 12663–12673. 2

[MSOC∗19] Mildenhall B., Srinivasan P. P., Ortiz-Cayon
R., Kalantari N. K., Ramamoorthi R., Ng R., Kar A.:
Local light field fusion: Practical view synthesis with prescriptive
sampling guidelines. ACM Transactions on Graphics (TOG)
(2019). 6

[MST∗20] Mildenhall B., Srinivasan P. P., Tancik M.,
Barron J. T., Ramamoorthi R., Ng R.: Nerf: Representing
scenes as neural radiance fields for view synthesis. In ECCV
(2020). 1, 2, 3

[NPLX22] Nguyen-Phuoc T., Liu F., Xiao L.: Snerf: stylized
neural implicit representations for 3d scenes. arXiv preprint
arXiv:2207.02363 (2022). 2

[PD84] Porter T., Duff T.: Compositing digital images.
In Proceedings of the 11th annual conference on Computer
graphics and interactive techniques (1984), pp. 253–259. 3
[PJBM22] Poole B., Jain A., Barron J. T., Mildenhall
B.: Dreamfusion: Text-to-3d using 2d diffusion. arXiv (2022).
2, 3

[Pol23] Polycam: Polycam- lidar and 3d scanner for iphone

and android., 2023. 6

[PTL∗23] Pan X., Tewari A., Leimkühler T., Liu L., Meka
A., Theobalt C.: Drag your gan: Interactive point-based
manipulation on the generative image manifold. In ACM SIG-
GRAPH 2023 Conference Proceedings (2023), pp. 1–11. 2
[RAR∗22] Ren Z., Agarwala A., Russell B., Schwing
A. G., Wang O.: Neural volumetric object selection.
In
Proceedings of the IEEE/CVF Conference on Computer Vision
and Pattern Recognition (2022), pp. 6133–6142. 2

[RBK21] Ranftl R., Bochkovskiy A., Koltun V.: Vi-
sion transformers for dense prediction. In Proceedings of the
IEEE/CVF international conference on computer vision (2021),
pp. 12179–12188. 5

[RBL∗22] Rombach R., Blattmann A., Lorenz D., Esser
P., Ommer B.: High-resolution image synthesis with latent
diffusion models. In Proceedings of the IEEE/CVF conference
on computer vision and pattern recognition (2022), pp. 10684–
10695. 2, 4, 10

[RDN∗22] Ramesh A., Dhariwal P., Nichol A., Chu C.,
Chen M.: Hierarchical text-conditional image generation with
clip latents. arXiv preprint arXiv:2204.06125 1, 2 (2022), 3. 2
[RKH∗21a] Radford A., Kim J. W., Hallacy C., Ramesh
A., Goh G., Agarwal S., Sastry G., Askell A., Mishkin
P., Clark J., et al.: Learning transferable visual models
from natural language supervision. In International conference
on machine learning (2021), PMLR, pp. 8748–8763. 2

11

