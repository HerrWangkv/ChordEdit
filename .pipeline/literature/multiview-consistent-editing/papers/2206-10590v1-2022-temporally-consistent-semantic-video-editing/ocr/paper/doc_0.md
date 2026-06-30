Temporally Consistent Semantic Video Editing

Yiran Xu1, Badour AlBahar2, and Jia-Bin Huang1

1 University of Maryland, College Park
2 Virginia Tech

t
u
p
n
I

”
y
r
g
n
a
“

”
s
e
s
s
a
l
g
e
y
e
“

Fig. 1. Temporally consistent video semantic editing. We present a method
for editing the semantic attributes of a video using a pre-trained StyleGAN model.
Here we showcase free-form text based editing from SytleCLIP [44] to make the person
appear “angry” (2nd row) or wear “eyeglasses” (3rd row).

Abstract. Generative adversarial networks (GANs) have demonstrated
impressive image generation quality and semantic editing capability of
real images, e.g., changing object classes, modifying attributes, or trans-
ferring styles. However, applying these GAN-based editing to a video
independently for each frame inevitably results in temporal flickering
artifacts. We present a simple yet effective method to facilitate tempo-
rally coherent video editing. Our core idea is to minimize the temporal
photometric inconsistency by optimizing both the latent code and the
pre-trained generator. We evaluate the quality of our editing on differ-
ent domains and GAN inversion techniques and show favorable results
against the baselines.

Keywords: Video editing, GAN editing, video consistency

1 Introduction

Generative adversarial models (GANs) [16] have shown remarkable ability to
generate photorealistic images in various domains such as faces and scenes [10,28,29].

2

Yiran Xu, Badour AlBahar, and Jia-Bin Huang

GANs take a latent code (usually sampled from a Gaussian distribution) as in-
put and produce an image as the output. GAN inversion techniques allow us to
project a real image onto the latent space of a pretrained GAN and retrieve its
corresponding latent code. The pretrained GAN generator can then reconstruct
that image using the estimated latent code. Modifying this estimated latent
code opens up exciting new opportunities to perform a wide range of high-level
editing tasks that are traditionally challenging, e.g., changing semantic object
classes, modifying high-level attributes of the object/scene, or even applying 3D
geometric transformations. We refer to the modification of the latent code with
a semantic change in the image as semantic editing, e.g., changing the semantic
attributes of an object.

Semantic editing in images. A recent
line of research work [66,1,2,21,65,6,49] has
shown promising results in reconstructing an
input image by either optimizing the latent
code (or latent variables) or directly predict-
ing the latent code via an image encoder.
These GAN inversion techniques enable in-
teresting semantic photo editing applications.
For image-level editing applications, several
approaches [22,51,52] find specific semantic
directions in the latent space, e.g., changing
poses, colors, or age, while others [15] aim to
change the global style, e.g., photo → sketch,
photo → cartoon. We denote them as In-
domain and Out-of-domain editing, respec-
tively. With these image GAN inversion-based
semantic editing approaches, how can we ex-
tend them to videos?

Input

Inverted

Edited

Fig. 2. Issues with per-frame
editing. While current methods
achieve faithful inversion and pho-
torealistic editing, the results are
inconsistent across frames (eye-
glasses) and may fail to preserve
details of the input video (lips).

Per-frame editing. One straightforward approach is to apply existing GAN
inversion techniques [21,65,6,49] for each frame in a video independently. Figure 2
shows an example of applying a StyleCLIP mapper [44] on two frames. The input
and the independently reconstructed frames look plausible when viewed individ-
ually. However, the two edited frames exhibit inconsistency (e.g., the frame of
the eyeglasses). Very recently, Yao et al. [62] learns to predict per-frame semantic
editing directions for editing face videos. However, the edited videos suffer from
apparent temporal flickering and fail to preserve facial identity.

Our work. In this paper, we present a method for temporally consistent video
semantic editing. We start from the existing GAN inversion approaches [6,49] to
obtain the latent code for each frame. We first modify the latent code to achieve
the initial per-frame editing results. However, such a direct editing approach
results in temporal inconsistencies in the modified video’s appearance or style.
To deal with this challenge, we propose to compute bi-directional optical flow
estimated from a frame pair sampled from the video. We can then adjust the
latent code and the generator to minimize the photometric loss (along with valid

Temporally Consistent Semantic Video Editing

3

flow vectors). We present a two-phase optimization strategy. In the first phase,
we update only the latent codes via an MLP (with generator parameters frozen)
to adjust the consistency of the detailed appearance. In the second phase, we
finetune the generator with a local regularization to maintain the editability of
the latent space. Our two-phase optimization approach helps achieve significantly
improved temporal consistency while preserving the edited contents.
Concurrent work. Two concurrent work [57,7] also apply StyleGAN for video
editing. These methods either use per-frame pivot tuning [49] for maintaining
the similarity between the edited and input frame [57] or apply latent vector
smoothing [7] with StyleGAN3 [27]. Our method differs in 1) the use of explicit
temporal consistency optimization and 2) the applicability of performing both
in-domain and out-of-domain editing.
Our contributions

– We tackle a task on GAN-based semantic editing in videos. We propose a
simple yet effective flow-based approach to mitigate the temporal inconsis-
tency of a directly (frame by frame) edited video.

– We present a two-phase optimization approach for updating the latent code

and generator to preserve the video details.

– Our method is agnostic and can be applied to different GAN inversion and

editing approaches.

2 Related Work

Generative adversarial networks. The quality and resolution of generated
images have been achieved rapidly in recent years [28,29,25,27,10]. These GAN
models can map a random latent code (a noise vector) to a photorealistic im-
age. Many recent efforts have been devoted to improving the generator archi-
tectures [24,28,29,27], training strategies [10], loss function designs [41,18], and
regularization [42]. Our work builds upon existing pretrained StyleGAN models
as they demonstrate disentangled latent space for editing. Instead of generating
synthetic images, our goal is to edit real videos.
GAN inversion. GAN inversion [66,61] allows us to reconstruct real images
by projecting them onto a pretrained GAN’s latent space. These techniques
facilitate interesting photo editing applications. They can be split into encoder-
based [40,55,43,58,48,6,56,11,48,56], optimization-based [45,1,2,21,54,17,13,14],
and hybrid methods [65,8,49]. Our method is agnostic to different GAN inversion
approaches for initializing the latent code. For example, our experiments explore
using PTI inversion [49] for in-domain editing and Restyle encoder [6] for out-
of-domain editing.
Semantic image editing in latent space. Semantic image manipulation
and editing allow us to change the content and style of an image. It can be
grouped into In-Domain editing and Out-of-Domain editing. Targeting at find-
ing semantic directions in the latent space of a pretrained generator, in-domain
editing [51,22,52,60,63,37,44,3,5,59,4,50] manipulates the attributes of the ob-
ject, but keeps the same style. Out-of-domain [33,23,15], however, aims to change

4

Yiran Xu, Badour AlBahar, and Jia-Bin Huang

the style of the image. These techniques usually perform well on a single image
but fail to maintain temporal consistency if applied to a video.
Semantic video editing. Recent and concurrent work [62,57,7] explore video
editing with a pre-trained StyleGAN. The methods in [62,57] apply per-frame
editing and show coherent editing without using any temporal information. How-
ever, these methods support only in-domain editing. For localized editing (e.g.,
adding eyeglasses), we find that the method in [62] produces inconsistency and
fails to preserve identity. The work [7] applies temporal smoothing on the inverted
latent vectors in StyleGAN3 [27]. Our approach, in contrast, directly minimizes
the temporal photometric inconsistency at the synthesized frames.
Video editing and temporal consistency. Temporal consistency is one crit-
ical criterion in video editing. Existing methods achieve temporal consistency
often by enforcing the output videos to satisfy the constraints imposed by 2D
optical flow [12,20]. Alternatively, several methods first estimate an unwarped
2D texture map (either explicitly [46] or implicitly [30]) and then perform edit-
ing, e.g., adding a pattern or changing the style of the 2D unwarped textures.
The editing can then be propagated to the original video via the estimated UV
mapping. Several blind methods enhance the temporal consistency as a post-
processing step [9,34,36]. However, they typically have difficulty handling videos
with significant appearance changes. Our work shares similar ideas with these
methods to enforce temporal consistency, using the optical flow fields estimated
from the initial edited video. Instead of directly optimizing the pixel values, our
core idea is to leverage the pretrained generator, and update the latent code and
generator to achieve temporal consistent and photorealistic results.

3 Method

3.1 Overview

, I inv
2

, · · · , I inv

t = G(W inv

GAN Inversion. Given an input video Vinput = {I1, · · · , IT } of T frames, our
goal is to semantically edit all the video frames while preserving the temporal
coherence of the edited video. To edit the input video Vinput, we first align its
frames by using a facial alignment method [19]. Then we use existing GAN
[49,6]) to invert the frames back to the latent code
inversion techniques (e.g.,
such that the inverted frame I inv
; θinv) is similar to the input frame:
t
I inv
t ≈ It. With the inverted frames, we can edit the inverted video Vinv =
T } by independently editing its frames I inv
{I inv
. We denote this
1
frame-by-frame editing approach as “direct editing”.
In-domain and out-of-domain GAN-based editing. Commonly used image-
based editing techniques via a GAN include (1) in-domain and (2) out-of-domain
editing. We refer to an in-domain editing [51,22,52,60] as the editing that only
manipulates the latent code, given a fixed pretrained generator. That is, the
generator parameters θinv remain frozen (θinv = θedit), and only the latent code
W edit
is updated. The in-domain editing usually changes semantic attributes
t
such as color, age, or facial expressions. On the other hand, out-of-domain edit-
ing may involve updating the pretrained generator to produce an entirely new

t

Temporally Consistent Semantic Video Editing

5

′

i

i

i

1

1

1

T

T

, I edit
2

, W edit
2

, · · · , W edit

anc and ˆI

anc and {W edit

anc and { ˆW edit

Fig. 3. Video editing with flow-based temporal consistency. Given an input
video of T frames Vinput, we first spatially align the video frames using an off-the-
shelf face landmark detector. We then use existing GAN inversion techniques [49,6] to
, · · · , I inv
obtain the inverted frames {I inv
, I inv
T } and their corresponding latent code
2
, · · · , W inv
, W inv
in the W +-space of StyleGAN {W inv
T }. We independently perform
2
semantic editing on these inverted frames to obtain {I edit
, · · · , I edit
} and their
corresponding latent code {W edit
}. To achieve temporal consistency,
1
we choose an anchor frame I edit
anc as the reference frame, and each time sample another
frame I edit
from the edited video. To generate a temporally consistent edited video,
we first refine the latent codes of the directly edited video W edit
}i̸=anc
to ˆW edit
}i̸=anc by optimizing an MLP fθ (phase 1). These refined latent
codes result in the temporally consistent frames ˆI
i . To further improve the
temporal consistency, we keep the refined latent codes ˆW edit
and only update
the generator parameters (phase 2). This will generate ˆI
i with improved
temporal consistency. After our two phase optimization, we finally unalign the frames
to generate our final edited video Vout (phase 3).
style (as shown in [15]). Here, the latent code remains the same W edit
and only the generator θedit changes.
Direct editing on a video. When applying both types of editing tech-
niques to a video independently for each frame, we obtain an edited video
, I edit
Vedit = {I edit
, there is
2
; θedit). Due to the
a corresponding latent code W edit
per-frame, independent process, the edited video Vedit often suffers from tempo-
ral inconsistency. Moreover, due to the poor disentanglement of this per-frame
editing, not only will the edited attributes differ among frames, but other ex-
isting facial attributes also change (see the change in mouth in Fig. 5). Our
goal is to ensure that the edited attributes remain temporally consistent while
preserving the other details from the input video.

}. For each directly edited frame I edit

anc and ˆW edit
anc and ˆI

t = G(W edit

such that I edit

t = W inv

, · · · , I edit

T

1

′′

′′

t

t

t

t

i

′

Overview of our approach. To achieve this goal, we propose a two-phase
optimization approach: phase 1 updates the latent code via an MLP and phase
2 updates the generator. In both phases, we optimize the temporal photometric
loss across frames. With the finetuned latent code and generator, we unalign the

𝑉!"#$%=𝐼&,𝐼',…,𝐼(input video…Face alignment𝑉)*!+",-=𝐼&!",𝐼'!",…,𝐼(!"aligned video𝑉!".=𝐼&!".,𝐼'!".,…,𝐼(!".𝐼%!".=𝐺(𝑊%!".,𝜃!".)inverted videoediting+𝐼)"/0+𝐼!0𝑉,-!%=𝐼&,-!%,𝐼',-!%,…,𝐼(,-!%𝐼%,-!%=G(𝑊%,-!%,𝜃,-!%)edited video𝑊)"/,-!%𝑊!,-!%⨁⨁Phase 1: Latent code update𝐼)"/,-!%𝐼!,-!%frame samplingPhase 2: Generator update-𝑊)"/,-!%-𝑊!,-!%GAN inversion+𝐼)"/00+𝐼!00GG-𝑊)"/,-!%-𝑊!,-!%+𝐼&00,+𝐼'00,…,+𝐼(00𝑉1$%=𝐼&1$%,𝐼'1$%,…,𝐼(1$%output video…Phase 3: Unalign𝑓2𝑓2unalignGG6

Yiran Xu, Badour AlBahar, and Jia-Bin Huang

(a) Lphoto computation

(b) Flow and mask computation

Fig. 4. Photometric loss for temporal consistency. Given a frame pair ˆIi and
ˆIanc (either from phase 1 or phase 2), we compute the forward and backward flows
Fi→anc and Fanc→i using RAFT [53]. We then use these two flow fields to compute
the visibility masks by performing a forward-backward and backward-forward flow
consistency error check. For in-domain editing, we also use LPIPS to obtain a semantic
mask that highlights the difference between the aligned input frames I in
and I in
anc
and our edited frames ˆIi and ˆIanc. We then fuse both the LPIPS semantic masks
and the visibility masks to get our final masks Manc→i and Mi→anc. To compute the
photometric loss (Eqn. 1), we use the flows to warp the directly edited frames and
utilize the fuzed masks as shown in (a).

i

edited frames to produce an edited video. Figure 3 outlines our workflow. Below,
we describe the details and the losses of our approach.

3.2 Flow-based temporal consistency

i

i

We present a flow-based approach to explicitly encourage temporal consistency
in the edited video Vedit.
Frame sampling. As we cannot fit an entire video into the GPU memory, we
choose to perform our optimization from a pair of frames at a time. We choose to
use an anchor frame I edit
anc as one in the pair, which we set as the middle frame of
the video. This is inspired by recent video representation work [47], where a video
is represented by a key frame and a flow network. At each iteration, we sample
a latent code W edit
, corresponding to the frame I edit
and optimize the pair of
frames {I edit
anc , I edit
}. We perform our optimization in two phases (Section 3.3).
i
In phase 1, we generate temporally consistent pairs { ˆI
i }i̸=anc as a result.
In phase 2, we further improve the temporal consistency, recover other affected
attributes brought by the per-frame editing due to the poor disentanglement,
and generate the pairs { ˆI
Flow estimation and warping. We use RAFT [53] to compute the forward
and backward flows Fi→anc and Fanc→i of the pair { ˆIanc, ˆIi}. This pair is either
i } or phase 2 { ˆI
the output of phase 1 { ˆI
i }. We then use these two
flows to warp the pair of frames { ˆIanc, ˆIi}.
Visibility masks. To highlight the non-occluded regions, we compute the vis-
ibility masks M vis
i→anc ∈ [0, 1]. This mask shows lower weights for
occluded pixels and higher weights for the non-occluded pixels (Figure 4). To
compute the visibility masks, we first compute forward-backward and backward-
forward flow consistency error maps ϵanc→i and ϵi→anc and compute the error

anc→i and M vis

i }i̸=anc.

anc, ˆI

anc, ˆI

anc, ˆI

anc, ˆI

′′

′′

′′

′′

′

′

′

′

Warping𝐹!"#→%backward flow𝐹%→!"#forward flowwarp𝑤𝑎𝑟𝑝%𝐼!"#$%&',𝐹&→!"#𝑤𝑎𝑟𝑝%𝐼&$%&',𝐹!"#→&flow cycle consistency error check𝑀𝑎𝑠𝑘𝑀!"#→%&%'𝐹%→!"#Flow Network&𝐼%&𝐼%Flow estimationVisibility masks𝑀𝑎𝑠𝑘𝑀%→!"#&%'warp𝐹!"#→%ℒ!"#"$ℒ!"#"$⨀⨀⨁ℒ()*+*%,!"#Photometric lossFlow NetworkLPIPS masksfuse𝑀!"#→%𝑀%→!"#LPIPS&𝐼-./𝐼!"#%"LPIPS&𝐼%𝐼%%"𝑀𝑎𝑠𝑘𝑀!"#01𝑀𝑎𝑠𝑘𝑀%01fuse𝑀!"#→%𝑀%→!"#&𝐼-./&𝐼!"#&𝐼-./&𝐼%&𝐼%&𝐼-./Temporally Consistent Semantic Video Editing

7

Input

Direct Editing

W updated

W, G updated

Fig. 5. Motivation for two-phase optimization. Updating latent code W brings
in the eyeglasses, and tuning G with the perceptual difference mask recovers the ex-
pression in the input.

map by ϵi→anc(p) = ||p − Fanc→i(p + Fanc→j(p))||2 , where p is a pixel in the
flow field. These resultant error maps are mapped to [0, 1] using an exponential
anc→i = exp(−10ϵanc→i) and M vis
function such that M vis
i→anc = exp(−10ϵi→anc).
Perceptual difference mask. For in-domain editing, because the introduced
editing is temporally inconsistent, we observe that the visibility masks do not
emphasize those edited parts (e.g., eyeglasses). To highlight those edited parts,
we compute the soft semantic perceptual difference masks M P D
be-
tween the pair of frames and their corresponding aligned input frames using
LPIPS [64] (Figure 4). Due to the significant appearance differences, we cannot
use these semantic perceptual difference masks for out-of-domain editing.
Fused masks. For in-domain editing, we fuse the visibility masks and the
semantic perceptual difference masks such that Manc→i = (M vis
anc→i ⊕ M P D
)
and Mi→anc = (M vis
anc ). The masks will also be clamped to [0, 1].
This fusion is shown in Figure 4. On the other hand, for out-of-domain editing,
Manc→i = M vis
i→anc.
Bi-directional photometric loss. We use the warped frames and the final
computed masks to compute the bi-directional photometric loss to achieve a
temporally consistent video. This loss measures the difference between the two
frames to calculate the deviation in the non-occluded parts.

anc→i and Mi→anc = M vis

i→anc ⊕ M P D

anc and M P D

i

i

Lphoto =

(cid:88)

Mi→ancLLP IP S( ˆIanc, warp( ˆIi, Fanc→i))

ˆIi, ˆIanc∈P

+ Manc→iLLP IP S( ˆIi, warp( ˆIanc, Fi→anc)) ,

(1)

where ˆIt is either the output of phase 1 ˆI
t . Intuitively, this bi-
directional photometric loss ensures colors along the valid (forward-backward or
backward-forward consistent) vectors across frames are as similar as possible.

t or phase 2 ˆI

′′

′

3.3 Two-phase optimization strategy

t

We split our optimization into two phases. In the first phase, we refine the latent
codes {W edit
} by only optimizing an MLP fθ. While in the second phase, we
only update the generator weights θedit.
Motivation. We use a two-phase optimization approach for in-domain editing
because we observe that only refining the latent codes (phase 1) sometimes in-

8

Yiran Xu, Badour AlBahar, and Jia-Bin Huang

troduces undesired changes to other facial attributes. We show an example in
Fig. 5. When we only update the latent codes, we achieve temporal consistency
of the introduced glasses; however, the mouth expression of the person changes.
To address this in the case of in-domain editing, we update the generator weights
(phase 2) using the perceptual difference mask to enforce the pixels outside the
mask to be the same as the input. This will maintain the facial expression of the
aligned input frame. The primary source of inconsistency for out-of-domain edit-
ing is the global inconsistency (e.g., background). Hence, updating the generator
(phase 2) introduces this desired global change.
Phase 1: Latent code update. In this phase, we update the latent code W edit
using a Multi-layer Perceptron (MLP) fθ = (w; θf ) implicitly. We use the same
architecture as StyleCLIP mapper [44]. We use this MLP to predict a residual
for the latent codes and update the parameters of the MLP instead of directly
optimizing the latent codes explicitly, such that:

t

ˆW edit

t = W edit

t + αfθ(W edit

t

; θf ) ,

(2)

then for a pair of directly edited frames {I edit
), ˆI
frames ˆI

anc = G( ˆW edit
anc ).

i = G( ˆW edit
Our goal is to minimize:

i

′

′

anc , I edit
i

}, we can get the updated

argmin
θf

LI = argmin

θf

(cid:88)

t̸=anc

Lphoto + λrf Lrf + λϵLϵ ,

(3)

where Lphoto is the photometric loss, and

Lrf = ||fθ(W edit

t

; θf )||1 + ||fθ(W edit

anc ; θf )||1

(4)

is a regularization term to make sure we do not deviate too much from W edit
.
We set λrf = 0.1 for the experiments. Lϵ = ||ϵanc→i||1 + ||ϵi→anc||1 is the norm
of error maps, and we set λϵ = 10.

t

The reason we use an MLP to update the latent code implicitly is that we
observe that explicitly optimizing the latent codes results in an unstable opti-
mization when using a large learning rate. However, the running time becomes
too long when using a small learning rate. To address this, we introduce an
MLP to predict the residual and update the latent codes implicitly. This leads
to a more stable optimization. We show an example of x-t scanline in Fig. 6 to
demonstrate the effectiveness of introducing the MLP.

Phase 2: Generator update. For in-domain editing, in this phase, we use
the updated latent codes { ˆW edit
}T
t=1 from phase 1, and our goal is to finetune
the generator only to minimize:

t

ˆθedit = argmin

ˆθedit

LII = argmin

ˆθedit

(cid:88)

t̸=anc

Lphoto + λϵLϵ + λrLr + λM LM ,

(5)

LM = (1 − M P D

i

)LLP IP S( ˆI

i , I in

i ) + (1 − M P D

anc )LLP IP S( ˆI

anc, I in

anc) .

′′

′′

(6)

Temporally Consistent Semantic Video Editing

9

x-t slice

x-t slice

x-t slice

Input

Explicitly update W

Implicitly update W

Fig. 6. x-t slices between updating latent codes explicitly and implicitly with
an MLP. We visualize the optimized frames and an x-t slice at y = 500. Explicitly
updating latent code W gives us an unstable x-t scanline, while updating W implicitly
with an MLP gives a smooth scanline.
; ˆθedit)
M P D
i
and aligned input I in
, and LLP IP S(·, ·) is the LPIPS distance loss [64]. We ini-
tialize ˆθedit as θedit. The LPIPS term also plays a role to maintain the sharpness
of the edited frames. This is because the consistency can be achieved by pushing
all the frames to become blurry.

is the perceptual difference mask computed between ˆI

i = G( ˆW edit

′′

t

i

Here, Lr is the regularization loss for the generator and λr is the strength
of regularization. We introduce this loss to help prevent the generator G from
losing its latent space editability as we do not wish to ruin its pretrained latent
space. Therefore, similar to [49], we use this local regularization to preserve
the editing ability of our generator. More specifically, we first obtain a latent
code Wr by linearly interpolating between the current latent code ˆW edit
and
a randomly sampled code Wz with an interpolation parameter αinterp: Wr =
ˆW edit
. This gives us a new latent code in a local region
around ˆW edit
. To ensure that we do not lose the editing capability of the original
generator, we add a penalty on the distance between the generated image from
the new generator and the old one such that:

Wz− ˆW edit
||Wz− ˆW edit

t + αinterp

||2

t

t

t

t

Lr = LLP IP S(xr, ˆxr) + λr
ℓ2

Lℓ2 (xr, ˆxr) ,

(7)

where xr = G(Wr; θedit), ˆxr = G(Wr; ˆθedit), λr
is the weight for ℓ2 loss. This
ℓ2
regularization can alleviate the side effects from updating G within a local area.
This is desirable since for a video, the latent codes for the same identity tend to
gather locally.

For out-of-domain editing, unlike in-domain editing, we cannot rely on the

perceptual difference mask, so the optimization goal reduces to:

ˆθedit = argmin

ˆθedit

LII = argmin

ˆθedit

(cid:88)

t̸=anc

Lphoto + λrLr + λϵLϵ .

(8)

To compensate for the regularization effect of the perceptual difference mask, we
freeze the last eight layers of the synthesis network in G to avoid blurry results.
As all the computations, including the GAN generator, flow estimation network,
spatial warping, and photometric losses, are differentiable, we can backpropagate
the errors all the way back. After phase 1 and 2, we will have { ˆW edit
}T
t=1 and
G(·; ˆθedit) as a result.

t

Yiran Xu, Badour AlBahar, and Jia-Bin Huang

“angry”

“beard”

10

t
u
p
n
I

s
r
u
O

t
u
p
n
I

s
r
u
O

“Disney princess”

“Sketch”

Fig. 7. Visual results on RAVDESS dataset [39]. We show both in-domain (“an-
gry” and “eyeglasses”) and out-of-domain (“Disney princess” and “Sketch”) editing
results. Our results maintain consistent changes with time preserving the temporal
coherence.
3.4 Phase 3: Unalign

After our two-phase optimization, we perform our final phase as post-processing.
In this phase, we put the aligned frames back to the original video to generate
our final edited video (see Figure 3). We follow the stitch tuning approach in
[57] by tuning the generator to reduce the edge artifact brought by editing. Note
that this is only feasible for the in-domain editing because the out-of-domain
editing has a global appearance compared to the input video.

4 Experimental Results

4.1 Experimental setup

Implementation details. We use StyleGAN-ADA [26] as our pre-trained gen-
erator. We experiment with in-domain and out-of-domain editing techniques to
validate our approach for different GAN inversion methods. Specifically, for in-
domain editing, we use the PTI inversion [49] (based on e4e [56]) and StyleCLIP
mapper [44]. For out-of-domain editing, we use the Restyle encoder [6] and the
StyleGAN-NADA [15]. In the following, we show sample results from the video
frames. We encourage the readers to view the videos in the supplementary ma-
terial for video results.
Datasets. We conduct our metric evaluation using 20 videos randomly sam-
pled from RAVDESS dataset [39]. We conduct 5 types of in-domain editing for
each video and 5 types of out-of-domain editing. To further demonstrate the

Temporally Consistent Semantic Video Editing

11

E
D

]
6
3
[

P
V
D

s
r
u
O

Fig. 8. Visual comparison with DVP [36]. DVP achieves temporal consistency
by severely smoothing the image and hence losing its sharpness. Our method, however,
can achieve a balance between consistency and sharpness. In “eyeglasses” example
(left), DVP shows a different pair of eyeglasses across the time (zoom-in for better
visualization), while ours remain a good consistency for the eyeglasses; in “Disney
princess” (right), DVP shows a blurry result with an unstable x-t scanline, while ours
is sharper and shows a stable consistency in the scanline.

capabilities of our method to handle real videos, we also apply our approach to
Internet videos and show the visual results.
Metrics. We aim to evaluate the method using two main aspects: 1) temporal
consistency and 2) perceptual similarity with the semantically edited frames. To
evaluate temporal consistency, we measure the Warping Error Ewarp:

Ewarp(It, It+1) =

1
i=1 Mt(pi)

(cid:80)N

·

N
(cid:88)

i=1

Mt(pi)||It(pi) − ˆIt+1(pi)||2
2 ,

(9)

where ˆIt+1 = warp(It+1, Ft→t+1), N is the number of pixels, pi is the i-th pixel,
Mt is a binary non-occlusion mask, which shows non-occluded pixels, we compute
it using the forward-backward consistency error the threshold in [35,38].

We also measure the LPIPS perceptual similarity score [64] (with AlexNet [32])
} and the output
T } by measuring the averaged perceptual similarity

between the directly edited video V edit = {I edit
2 , · · · , ˆI
1 , ˆI
of our phase 2 { ˆI
between the corresponding frames.

, · · · , I edit

, I edit
2

T

1

′′

′′

′′

The purpose of these two metrics is to evaluate whether the method can
achieve a balance between temporal consistency and fidelity degradation. This is
an inherent trade-off. Preserving all the details of per-frame editing inevitably
leads to temporal flickering artifacts. Focusing only on temporal consistency may
easily lead to blurry videos. Our goal is that the final output video is visually
similar to the directly (per-frame) edited video.

4.2 Out-of-domain results

Setup. We first invert the videos frame by frame using the Restyle encoder [6]
(psp-based [48]). We then directly apply five different out-of-domain editing ef-

12

Yiran Xu, Badour AlBahar, and Jia-Bin Huang

t
u
p
n
I

s
r
u
O

t
u
p
n
I

s
r
u
O

Fig. 9. Results on Internet videos. Results on the Internet videos. We change the
first person to “surprised” expression, and change the second person to “angry”.

Input

LT
Fig. 10. Visual comparison with Latent Transformer (LT) [62]. LT cannot
preserve the person’s identity very well. Our method can preserve the identity and
achieves a temporal consistent video.

Ours

fects produced by StyleGAN-NADA [15]. We perform our two-phase optimiza-
tion approach on the directly edited video using Adam optimizer [31]. For phase
1, we set the learning rate to αI = 0.005, and update the latent codes for 5
epochs. In Eqn. 2, we set α = 0.04 for all the editing directions. For phase 2, we
set the learning rate to αII = 8 × 10−4, and finetune G for 5 epochs. We set the
regularization weight λr to 200.
Evaluation. Table 1 shows that our method decreases the temporal error of
the directly edited video. The primary sources of inconsistency in out-of-domain
editing can be seen in the flickering background and the details of the hair.
We show our visual results in Figure 7. Our method preserves the temporal
consistency and maintains the sharpness of the input video.

4.3

In-domain editing results

Setup. We first invert the videos frame by frame by using the PTI method [49].
We then directly apply five different semantic editing directions discovered by
StyleCLIP mapper [44]. Next, we perform our two-phase optimization approach

Temporally Consistent Semantic Video Editing

13

(a) “Zombie”

(b) “Rare pose”

Fig. 11. Limitations. From (a), it can be seen that earrings are added by GAN editing
prior to our flow-based temporal consistency approach. Since our approach builds on
existing GAN inversion and editing techniques, it will be affected by their quality. From
(b), it can be seen that our method fails when there is a rare pose and a large motion.

Table 1. Out-of-domain editing comparison.

Direct editing

Ewarp ↓

0.0098

LPIPS↓

0.0000

Editing categories

DVP [36]

Ours

DVP

Ours

Sketch
Pixar
Disney Princess
Elf
Zombie

0.0036
0.0031
0.0040
0.0042
0.0040

0.0085
0.0025
0.0078
0.0108
0.0085

0.2404
0.1074
0.2062
0.2289
0.2033

0.1314
0.1178
0.1204
0.1310
0.1370

Average perfomance

0.0038

0.0076

0.1972

0.1275

on the directly edited video using Adam optimizer [31]. For phase 1, we set the
learning rate αI = 0.05, and update fθ for 10 epochs. In Eqn. 2, we set α = 0.12
for the “eyeglasses”, and α = 0.04 for the rest of the semantic directions. For
phase 2, we set the learning rate of G to αII = 0.0001, and finetune G for 5
epochs. We set the regularization weight λr to 200.
Evaluation. Table 2 shows that our approach improves the temporal consis-
tency over the directly edited video baseline by a large margin. We also report
two overlapped editing directions of Latent Transformer [62] (LT) in Table 2. LT
processes video editing frame by frame without any temporal constraints, it is
similar to our direct editing, so we skip the LPIPS scores here. Our method also
outperforms LT by a large margin. When dealing with in-domain editing, the
primary source of inconsistency is the details of the newly added attributes, e.g.,
glasses or beard and some background flickering. We show sample visual results
in Figure 7, where the introduced changes are consistent among the different
frames.

4.4 Two-phase optimization strategy ablation study

We demonstrate the effect of our two-phase optimization strategy of updating
the latent codes first and following that with finetuning the generator G. We
compare our two-phase approach to: (1) No optimization (i.e., direct editing),
(2) update latent code only (phase 1), and (3) finetune generator G only. We
show the results in Table 3. When we only update generator G, we can achieve

14

Yiran Xu, Badour AlBahar, and Jia-Bin Huang

Table 2. In-domain editing comparison.

Direct editing

Ewarp ↓

0.0076

LPIPS↓

0.0000

Editing categories

DVP [36]

LT [62]

Ours

DVP

Ours

angry
beard
eyeglasses
Depp
surprised

0.0033
0.0038
0.0039
0.0037
0.0035

-
0.0064
0.0066
-
-

0.0032
0.0030
0.0034
0.0031
0.0028

0.2452
0.2444
0.1226
0.2452
0.1415

0.1100
0.1033
0.1097
0.2024
0.1012

Average perfomance

0.0036

0.0065

0.0031

0.1760

0.1253

Table 3. Two-stage optimization strategy ablation study.

Optimization stage

In-domain editing Out-of-domain editing

Update W edit

t

Update G Ewarp ↓ LPIPS↓ Ewarp ↓

LPIPS↓

-
✓
-
✓

-
-
✓
✓

0.0076
0.0064
0.0027
0.0031

0.0000
0.2108
0.2463
0.1253

0.0098
0.0094
0.0057
0.0076

0.0000
0.1428
0.1375
0.1275

a low warping error Ewarp. However, this is not desirable since finetuning G
pushes the video to be consistent globally without modifying the local details.
Therefore, the output video is different from the directly edited video (i.e., high
LPIPS distance). Thus, we follow our two-phase optimization of a) updating
the latent codes via an MLP fθ (to improve local consistency), b) finetuning the
generator G (to modify the global effect). We also show a qualitative comparison
in Figure 12. We can see our method can maintain eyeglasses consistency and
recover the mouth affected by direct editing.

Input

Direct
editing

Only W

Only G

Ours

Fig. 12. Demonstration of ablation study. Unlike other shown approaches, ours
achieves temporal consistency while preserving the original attributes. Note the “eye-
glasses” and the opening of the “mouth”.

4.5 Comparison with Latent Transformer

We compare our method with Latent Transformer (LT) [62]. We show a qual-
itative comparison in Fig. 10. LT edits the video by updating the projected

Temporally Consistent Semantic Video Editing

15

latent code independently for each frame without using temporal constraints.
Our method, in contrast, uses flow-based loss to improve the temporal consis-
tency, and our second phase uses a perceptual difference mask as a regularization
to preserve the facial details other than the edited parts. As a result, our method
can improve temporal consistency and preserve personal identity.

4.6 Comparison with Deep Video Prior (DVP)

We compare our method with DVP [36], a state-of-the-art blind video consis-
tency approach, using their default setting. We show the in-domain editing com-
parison in Table 2 and the out-of-domain editing comparison in Table 1. For
warping error Ewarp, our method achieves improved results for in-domain editing
and comparable results for out-of-domain editing. However, in terms of LPIPS
distance, our visual results are more similar to the directly edited video for both
in-domain and out-of-domain editing. We show visual comparison in Figure 8.
DVP can achieve temporally consistent results (i.e., low Ewarp). However, this
is at the cost of losing local details in the “eyeglasses” example or excessively
smoothing the results to get a blurry video as in the “Disney Princess” example.

4.7 Limitations

We show several limitations of our approach in Figure 11. First, our approach
relies on plausible results from existing GAN inversion and editing techniques.
We show an example of added earrings in Figure 11(a), and an example of a
rare pose in Figure 11(a). Second, the GANs used in our experiments require
the objects to be spatially aligned and thus may not yet be suitable for inverting
and editing unconstrained videos. Third, our method relies on a high-quality
GAN model that may be computationally expensive to train and often require
diverse training images. Our full method (phases 1, 2, and 3) takes 40 minutes
on a 150-frame video, on a single NVIDIA P6000 GPU.

5 Conclusions

We have presented a novel method for video-based semantic editing by lever-
aging image-based GAN inversion and editing. Our approach starts from direct
per-frame editing, and we refine the editing results by a flow-based method to
minimize the bi-directional photometric loss. Our core approach is two-phase,
by adjusting the latent codes via an MLP and tuning G to achieve temporal
consistency. We show that our method can achieve temporal consistency and
preserve its similarity to the direct editing results. Finally, our model-agnostic
method is applicable to different GAN inversion and manipulation techniques.
Potential negative impacts. Malicious use of our technique may lead to video
manipulation of public figures for spreading misinformation.

16

Yiran Xu, Badour AlBahar, and Jia-Bin Huang

References

1. Abdal, R., Qin, Y., Wonka, P.: Image2stylegan: How to embed images into the

stylegan latent space? In: ICCV (2019) 2, 3

2. Abdal, R., Qin, Y., Wonka, P.: Image2stylegan++: How to edit the embedded

images? In: CVPR (2020) 2, 3

3. Abdal, R., Zhu, P., Mitra, N.J., Wonka, P.: Styleflow: Attribute-conditioned ex-
ploration of stylegan-generated images using conditional continuous normalizing
flows. ACM Transactions on Graphics (TOG) 40(3), 1–21 (2021) 3

4. Afifi, M., Brubaker, M.A., Brown, M.S.: Histogan: Controlling colors of gan-
generated and real images via color histograms. In: Proceedings of the IEEE Con-
ference on Computer Vision and Pattern Recognition (2021) 3

5. Alaluf, Y., Patashnik, O., Cohen-Or, D.: Only a matter of style: Age transformation
using a style-based regression model. arXiv preprint arXiv:2102.02754 (2021) 3
6. Alaluf, Y., Patashnik, O., Cohen-Or, D.: Restyle: A residual-based stylegan en-
coder via iterative refinement. In: Proceedings of the IEEE/CVF International
Conference on Computer Vision (ICCV) (October 2021) 2, 3, 4, 5, 10, 11

7. Alaluf, Y., Patashnik, O., Wu, Z., Zamir, A., Shechtman, E., Lischinski, D., Cohen-
Or, D.: Third time’s the charm? image and video editing with stylegan3. arXiv
preprint arXiv:2201.13433 (2022) 3, 4

8. Bau, D., Strobelt, H., Peebles, W., Zhou, B., Zhu, J.Y., Torralba, A., et al.:
Semantic photo manipulation with a generative image prior. arXiv preprint
arXiv:2005.07727 (2020) 3

9. Bonneel, N., Tompkin, J., Sunkavalli, K., Sun, D., Paris, S., Pfister, H.: Blind video

temporal consistency. ACM TOG 34(6), 1–9 (2015) 4

10. Brock, A., Donahue, J., Simonyan, K.: Large scale gan training for high fidelity

natural image synthesis (2019) 1, 3

11. Chai, L., Wulff, J., Isola, P.: Using latent space regression to analyze and leverage
compositionality in gans. In: International Conference on Learning Representations
(2021) 3

12. Chen, D., Liao, J., Yuan, L., Yu, N., Hua, G.: Coherent online video style transfer.

In: ICCV (2017) 4

13. Collins, E., Bala, R., Price, B., Susstrunk, S.: Editing in style: Uncovering the local
semantics of gans. In: Proceedings of the IEEE/CVF Conference on Computer
Vision and Pattern Recognition. pp. 5771–5780 (2020) 3

14. Daras, G., Odena, A., Zhang, H., Dimakis, A.G.: Your local gan: Designing two
dimensional local attention mechanisms for generative models. In: Proceedings
of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp.
14531–14539 (2020) 3

15. Gal, R., Patashnik, O., Maron, H., Chechik, G., Cohen-Or, D.: Stylegan-nada:

Clip-guided domain adaptation of image generators (2021) 2, 3, 5, 10, 12

16. Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair,
S., Courville, A., Bengio, Y.: Generative adversarial nets. In: Advances in neural
information processing systems. pp. 2672–2680 (2014) 1

17. Gu, J., Shen, Y., Zhou, B.: Image processing using multi-code gan prior. In: Pro-
ceedings of the IEEE/CVF conference on computer vision and pattern recognition.
pp. 3012–3021 (2020) 3

18. Gulrajani, I., Ahmed, F., Arjovsky, M., Dumoulin, V., Courville, A.C.: Improved

training of wasserstein gans (2017) 3

Temporally Consistent Semantic Video Editing

17

19. Guo, J., Zhu, X., Yang, Y., Yang, F., Lei, Z., Li, S.Z.: Towards fast, accurate and

stable 3d dense face alignment. In: ECCV (2020) 4

20. Huang, J.B., Kang, S.B., Ahuja, N., Kopf, J.: Temporally coherent completion of

dynamic video. ACM TOG 35(6), 1–11 (2016) 4

21. Huh, M., Zhang, R., Zhu, J.Y., Paris, S., Hertzmann, A.: Transforming and pro-
jecting images to class-conditional generative networks. In: ECCV (2020) 2, 3
22. H¨ark¨onen, E., Hertzmann, A., Lehtinen, J., Paris, S.: Ganspace: Discovering inter-

pretable gan controls. In: Proc. NeurIPS (2020) 2, 3, 4

23. Jang, W., Ju, G., Jung, Y., Yang, J., Tong, X., Lee, S.: Stylecarigan: caricature
generation via stylegan feature map modulation. ACM Transactions on Graphics
(TOG) 40(4), 1–16 (2021) 3

24. Karras, T., Aila, T., Laine, S., Lehtinen, J.: Progressive growing of gans for im-
proved quality, stability, and variation. In: International Conference on Learning
Representations (2018) 3

25. Karras, T., Aittala, M., Hellsten, J., Laine, S., Lehtinen, J., Aila, T.: Training
generative adversarial networks with limited data. arXiv preprint arXiv:2006.06676
(2020) 3

26. Karras, T., Aittala, M., Hellsten, J., Laine, S., Lehtinen, J., Aila, T.: Training
generative adversarial networks with limited data. In: Proc. NeurIPS (2020) 10
27. Karras, T., Aittala, M., Laine, S., H¨ark¨onen, E., Hellsten, J., Lehtinen, J., Aila,
T.: Alias-free generative adversarial networks. In: Proc. NeurIPS (2021) 3, 4
28. Karras, T., Laine, S., Aila, T.: A style-based generator architecture for generative

adversarial networks. In: CVPR (2019) 1, 3

29. Karras, T., Laine, S., Aittala, M., Hellsten, J., Lehtinen, J., Aila, T.: Analyzing

and improving the image quality of stylegan. In: CVPR (2020) 1, 3

30. Kasten, Y., Ofri, D., Wang, O., Dekel, T.: Layered neural atlases for consistent

video editing. ACM TOG (2021) 4

31. Kingma, D.P., Ba, J.: Adam: A method for stochastic optimization. arXiv preprint

arXiv:1412.6980 (2014) 12, 13

32. Krizhevsky, A., Sutskever, I., Hinton, G.E.: Imagenet classification with deep con-
volutional neural networks. Advances in neural information processing systems 25,
1097–1105 (2012) 11

33. Kwong, S., Huang, J., Liao, J.: Unsupervised image-to-image translation via pre-

trained stylegan2 network. IEEE Transactions on Multimedia (2021) 3

34. Lai, W.S., Huang, J.B., Wang, O., Shechtman, E., Yumer, E., Yang, M.H.: Learning

blind video temporal consistency. In: ECCV (2018) 4

35. Lai, W.S., Huang, J.B., Wang, O., Shechtman, E., Yumer, E., Yang, M.H.: Learning
blind video temporal consistency. In: European Conference on Computer Vision
(2018) 11

36. Lei, C., Xing, Y., Chen, Q.: Blind video temporal consistency via deep video prior.

In: Advances in Neural Information Processing Systems (2020) 4, 11, 13, 14, 15

37. Li, B., Cai, S., Liu, W., Zhang, P., Hua, M., He, Q., Yi, Z.: Dystyle: Dy-
namic neural network for multi-attribute-conditioned style editing. arXiv preprint
arXiv:2109.10737 (2021) 3

38. Liu, Y.L., Lai, W.S., Yang, M.H., Chuang, Y.Y., Huang, J.B.: Learning to see

through obstructions. In: CVPR (2020) 11

39. Livingstone, S.R., Russo, F.A.: The ryerson audio-visual database of emotional
speech and song (ravdess): A dynamic, multimodal set of facial and vocal expres-
sions in north american english. PloS one 13(5), e0196391 (2018) 10

18

Yiran Xu, Badour AlBahar, and Jia-Bin Huang

40. Luo, J., Xu, Y., Tang, C., Lv, J.: Learning inverse mapping by autoencoder based
generative adversarial nets. In: International Conference on Neural Information
Processing. pp. 207–216. Springer (2017) 3

41. Mao, X., Li, Q., Xie, H., Lau, R.Y., Wang, Z., Paul Smolley, S.: Least squares gen-
erative adversarial networks. In: Proceedings of the IEEE international conference
on computer vision. pp. 2794–2802 (2017) 3

42. Miyato, T., Kataoka, T., Koyama, M., Yoshida, Y.: Spectral normalization for

generative adversarial networks (2018) 3

43. Nitzan, Y., Bermano, A., Li, Y., Cohen-Or, D.: Face identity disentanglement via
latent space mapping. ACM Transactions on Graphics (TOG) 39, 1 – 14 (2020) 3
44. Patashnik, O., Wu, Z., Shechtman, E., Cohen-Or, D., Lischinski, D.: Styleclip:
Text-driven manipulation of stylegan imagery. In: Proceedings of the IEEE/CVF
International Conference on Computer Vision (ICCV). pp. 2085–2094 (October
2021) 1, 2, 3, 8, 10, 12

45. Raj, A., Li, Y., Bresler, Y.: Gan-based projector for faster recovery with conver-
gence guarantees in linear inverse problems. In: Proceedings of the IEEE/CVF
International Conference on Computer Vision. pp. 5602–5611 (2019) 3

46. Rav-Acha, A., Kohli, P., Rother, C., Fitzgibbon, A.: Unwrap mosaics: A new rep-

resentation for video editing. ACM TOG (2008) 4

47. Rho, D., Cho, J., Ko, J.H., Park, E.: Neural residual flow fields for efficient video

representations. arXiv preprint arXiv:2201.04329 (2022) 6

48. Richardson, E., Alaluf, Y., Patashnik, O., Nitzan, Y., Azar, Y., Shapiro, S., Cohen-
Or, D.: Encoding in style: a stylegan encoder for image-to-image translation. In:
IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)
(June 2021) 3, 11

49. Roich, D., Mokady, R., Bermano, A.H., Cohen-Or, D.: Pivotal tuning for latent-
based editing of real images. arXiv preprint arXiv:2106.05744 (2021) 2, 3, 4, 5, 9,
10, 12

50. Saha, R., Duke, B., Shkurti, F., Taylor, G.W., Aarabi, P.: Loho: Latent opti-
mization of hairstyles via orthogonalization. In: Proceedings of the IEEE/CVF
Conference on Computer Vision and Pattern Recognition. pp. 1984–1993 (2021) 3
51. Shen, Y., Yang, C., Tang, X., Zhou, B.: Interfacegan: Interpreting the disentangled

face representation learned by gans. TPAMI (2020) 2, 3, 4

52. Shen, Y., Zhou, B.: Closed-form factorization of latent semantics in gans. In: CVPR

(2021) 2, 3, 4

53. Teed, Z., Deng, J.: Raft: Recurrent all-pairs field transforms for optical flow. arXiv

preprint arXiv:2003.12039 (2020) 6

54. Tewari, A., Elgharib, M., Bernard, F., Seidel, H.P., P´erez, P., Zollh¨ofer, M.,
Theobalt, C., et al.: Pie: Portrait image embedding for semantic control. arXiv
preprint arXiv:2009.09485 (2020) 3

55. Tewari, A., Elgharib, M., Bharaj, G., Bernard, F., Seidel, H.P., P´erez, P., Zollhofer,
M., Theobalt, C.: Stylerig: Rigging stylegan for 3d control over portrait images.
In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern
Recognition. pp. 6142–6151 (2020) 3

56. Tov, O., Alaluf, Y., Nitzan, Y., Patashnik, O., Cohen-Or, D.: Designing an encoder
for stylegan image manipulation. ACM Transactions on Graphics (TOG) 40(4),
1–14 (2021) 3, 10

57. Tzaban, R., Mokady, R., Gal, R., Bermano, A.H., Cohen-Or, D.: Stitch it in time:
Gan-based facial editing of real videos. arXiv preprint arXiv:2201.08361 (2022) 3,
4, 10

Temporally Consistent Semantic Video Editing

19

58. Viazovetskyi, Y., Ivashkin, V., Kashin, E.: Stylegan2 distillation for feed-forward
image manipulation. In: European Conference on Computer Vision. pp. 170–186.
Springer (2020) 3

59. Wu, Y., Yang, Y.L., Xiao, Q., Jin, X.: Coarse-to-fine: facial structure editing of
portrait images via latent space classifications. ACM Transactions on Graphics
(TOG) 40(4), 1–13 (2021) 3

60. Wu, Z., Lischinski, D., Shechtman, E.: Stylespace analysis: Disentangled controls
for stylegan image generation. In: Proceedings of the IEEE/CVF Conference on
Computer Vision and Pattern Recognition (CVPR). pp. 12863–12872 (June 2021)
3, 4

61. Xia, W., Zhang, Y., Yang, Y., Xue, J.H., Zhou, B., Yang, M.H.: Gan inversion: A

survey. arXiv preprint arXiv:2101.05278 (2021) 3

62. Yao, X., Newson, A., Gousseau, Y., Hellier, P.: A latent transformer for disen-
tangled face editing in images and videos. In: Proceedings of the IEEE/CVF in-
ternational conference on computer vision. pp. 13789–13798 (2021) 2, 4, 12, 13,
14

63. Y¨uksel, O.K., Simsar, E., Er, E.G., Yanardag, P.: Latentclr: A contrastive learning
approach for unsupervised discovery of interpretable directions. arXiv preprint
arXiv:2104.00820 (2021) 3

64. Zhang, R., Isola, P., Efros, A.A., Shechtman, E., Wang, O.: The unreasonable
effectiveness of deep features as a perceptual metric. In: Proceedings of the IEEE
conference on computer vision and pattern recognition. pp. 586–595 (2018) 7, 9,
11

65. Zhu, J., Shen, Y., Zhao, D., Zhou, B.: In-domain gan inversion for real image
editing. In: Proceedings of European Conference on Computer Vision (ECCV)
(2020) 2, 3

66. Zhu, J.Y., Kr¨ahenb¨uhl, P., Shechtman, E., Efros, A.A.: Generative visual manip-

ulation on the natural image manifold. In: ECCV (2016) 2, 3

