5
2
0
2

v
o
N
6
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
6
5
8
7
0
.
0
1
5
2
:
v
i
X
r
a

XYZCylinder: Towards Compatible Feed-Forward 3D Gaussian Splatting for
Driving Scenes via Unified Cylinder Lifting Method

Haochen Yu, Qiankun Liu (cid:0), Hongyuan Liu, Jianfei Jiang,
Juntao Lyu, Jiansheng Chen, Huimin Ma (cid:0)
University of Science and Technology Beijing
{haochen.yu,hongyuanliu,jiangjf,lyujuntao}@xs.ustb.edu.cn
{liuqk3,jschen,mhmpub}@ustb.edu.cn

Abstract

Feed-forward paradigms for 3D reconstruction have be-
come a focus of recent research, which learn implicit, fixed
view transformations to generate a single scene representa-
tion. However, their application to complex driving scenes
reveals significant limitations. Two core challenges are re-
sponsible for this performance gap. First, the reliance on
a fixed view transformation hinders compatibility to vary-
ing camera configurations. Second, the inherent difficulty
of learning complex driving scenes from sparse 360° views
with minimal overlap compromises the final reconstruction
fidelity. To handle these difficulties, we introduce XYZ-
Cylinder, a novel method built upon a unified cylinder lift-
ing method that integrates camera modeling and feature
lifting. To tackle the compatibility problem, we design a
Unified Cylinder Camera Modeling (UCCM) strategy. This
strategy explicitly models projection parameters to unify di-
verse camera setups, thus bypassing the need for learning
viewpoint-dependent correspondences. To improve the re-
construction accuracy, we propose a hybrid representation
with several dedicated modules based on newly designed
Cylinder Plane Feature Group (CPFG) to lift 2D image fea-
tures to 3D space. Extensive evaluations confirm that XYZ-
Cylinder not only achieves state-of-the-art performance un-
der different evaluation settings but also demonstrates re-
markable compatibility in entirely new scenes with different
camera settings in a zero-shot manner. Project page: here

1. Introduction

3D reconstruction focuses on building a 3D digital model
with spatial structure and visual fidelity from the limited
views of 2D images, which has been a hot topic in computer
graphics and computer vision, and has been widely used in
many tasks, for example, autonomous driving. In this paper,
we focus on the reconstruction of driving scenes using the

Figure 1. Reconstruction results of the proposed method under dif-
ferent evaluation settings. Our model achieves better reconstruc-
tion quality and better compatibility.

sparse views of one timestamp.

Previous iterative reconstruction methods, while capa-
ble of high accuracy, are too computationally expensive for
large-scale 3D asset collection. Generally, these methods
[12, 30, 37, 63] reconstruct the scene based on Neural Radi-
ance Fields (NeRF) [38] or 3D Gaussian Splatting (3DGS)
[23] representations, which need to be iteratively optimized
for different scenes. The inherent high latency and com-
putational cost of the optimization process hinder iterative
reconstruction methods from being applicable to efficiency-
intensive tasks.
In contrast, feed-forward reconstruction
methods [14, 51, 56] reconstruct the scenes within a sin-
gle forward pass and generalize to different scenes, making
them attract more attention from researchers.

Existing feed-forward reconstruction methods [5, 6, 9,
33, 39, 50, 53, 54, 62, 66] mainly learn a fixed view trans-
formation implicitly and reconstruct the scene with a sin-
gle representation. Their compatibility and reconstruction
accuracy are limited when reconstructing driving scenes.
For example, different cars may have different camera con-
figurations, including the number of cameras and the ex-
trinsic and intrinsic parameters of the cameras. The view-
dependent design learns the fixed view transformation, lim-

1

PSNR on nuScenes(Ego-forward)PSNR on Carla-Centric(Ego-inward)InputBetter QualityBetter CompatibilitySOTA in 2 SettingsBetter Zero-shotZero-shot acrossVarious CamerasZero-shot toVariousScenes 
 
 
 
 
 
iting its generalization for different driving scenes. When
meeting various camera configurations, they suffer from se-
vere quality degradation, requiring a complete redesign and
retraining of the networks. Besides, their reconstruction
capability relies on the pixel-based spatial correspondence
learned from the highly overlapping regions between dif-
ferent views, which may fail when the overlapping regions
become small (e.g., ∼6 views for 360◦ panorama in com-
mon driving scenes). In addition, these methods produce
the “2.5D” scene representation based on per-pixel depths
and offsets, which suffers from the issues of deformation,
holes, and distortion due to the scale ambiguity and in-
complete geometry when meeting complex driving scenes.
Though some methods [14, 56] reconstruct driving scenes
with compact cross-view 3D representations (i.e., Triplane
[3] and Tri-Perspective View (TPV) [20]), they suffer from
performance degradation with large-angle view transforma-
tion and sparse geometric cues.

To handle these issues, we propose XYZCylinder,
a feed-forward reconstruction method for driving scenes
based on a unified cylinder lifting method. This method in-
cludes a camera modeling strategy and feature groups. (1)
To improve the compatibility, we design a Unified Cylinder
Camera Modeling (UCCM) strategy (Section 3.1), where
the learning-based view transformation is replaced by a
deterministic and explicit mapping, omitting the learning
of spatial correspondence. By adjusting the training-free
parameters during the construction of the cylinder planes,
the proposed method can achieve zero-shot reconstruction
with different camera configurations, showing its compat-
ibility.
(2) To improve the reconstruction accuracy, we
formulate the scene reconstruction as a hybrid representa-
tion decoded by the newly designed Cylinder Plane Fea-
ture Group (CPFG). With the dedicated occupancy-aware,
volume-aware, and pixel-aware modules, CPFG lifts the
features from 2D space to 3D space (Section 3.2). A
foreground-background decoupling strategy (finite and infi-
nite depth) is also adopted for better modeling (Section 3.3)
to obtain clean scenes without floating artifacts. To evaluate
XYZCylinder, both ego-forward [56] and ego-inward [14]
settings are adopted, as shown in Figure 1. Extensive exper-
imental results show that XYZCylinder achieves SOTA re-
construction results across different evaluation settings, and
can be generalized well to other driving scenes with differ-
ent camera configurations in a zero-shot manner. The main
contributions in this paper include:

• We design a unified cylinder camera modeling strategy to
map different views to a unified cylinder plane with ad-
justable parameters, improving the compatibility of XYZ-
Cylinder across different camera settings.

• We model the driving scene using a hybrid representa-
tion with dedicated modules based on the cylinder plane
feature group, enhancing the reconstruction accuracy of

XYZCylinder.

• The proposed XYZCylinder achieves state-of-the-art re-
construction results under different evaluation settings
and can also be generalized to scenes with different cam-
era settings in a zero-shot manner.

2. Related Works

Feedforward Reconstruction Models. Feedforward re-
construction methods are defined by their scene represen-
tation. Volumetric methods [14, 45, 68] ensure geometric
completeness and handle occlusions effectively, yet they of-
ten produce overly smooth surfaces lacking high-frequency
detail. Conversely, pixel-based models [5, 6, 9, 10, 28, 32,
33, 36, 39, 47, 50, 52–55, 58, 62, 66, 67] excel at generat-
ing dense geometry in forward-facing scenarios but suffer
from voids and occlusions in outward-facing settings like
autonomous driving. This trade-off has motivated hybrid
methods like Omni-Scene [56]. Our work advances this
paradigm, distinguishing itself from Omni-Scene’s pixel-
guided strategy by employing four prediction branches for
each representation, which yields a more complete and de-
tailed geometry.
2D Feature Lifting. Lifting 2D features to a 3D repre-
sentation is fundamental to 3D perception. CaDDN [44]
projects 2D features into a 3D volume using a predicted
categorical depth distribution. LSS [43] forms a Bird’s-Eye-
View (BEV) map by projecting view frustum features with
a predicted per-pixel depth distribution. BEVFormer [29]
employs spatial cross-attention to convert multi-camera
2D features into a unified BEV representation. TPV-
Former [20] uses a transformer to construct three orthog-
onal planes from 2D inputs. DFA3D [26] integrates depth
with a 3D deformable attention mechanism to lift 2D fea-
In contrast, our approach leverages feature spatial
tures.
consistency and channel reordering to restructure 2D fea-
tures into a pillar-based field for subsequent 3D tasks. A
more detailed review of related work is provided in supple-
mentary materials.

3. Methodology

n, ce

Given N views (e.g., N = 6 in common driving scenes) in
one timestamp, the goal is to reconstruct the corresponding
3D scene. Formally, the n-th view is denoted by a tuple
n}, where In ∈ R3×H×W is the
Cn = {In, fn, Pn, We
image captured with the vertical Field of View (FoV) fn,
n ∈ R3 are the in-
and Pn ∈ R4×4, We
n ∈ R4×4, and ce
trinsic parameters of the camera, extrinsic parameters map-
ping from the camera to the ego coordinate system, and the
position of the camera in the ego-vehicle coordinate sys-
tem, respectively. As shown in Figure 2, the reconstruc-
tion pipeline is divided into three stages: (1) In the feature
extraction stage (Section 3.1), a Unified Cylinder Camera

2

Figure 2. Overview of XYZCylinder. The scene is reconstructed in three stages with the unified cylinder camera modeling for feature
extraction and a hybrid representation with different dedicated modules for foreground and background reconstruction.

Figure 3. Overview of the unified cylinder camera modeling (UCCM). The design of UCCM empowers our model with zero-shot
generalization across different datasets.

Modeling (UCCM) is designed to project different views
into a unified cylinder plane; (2) In the foreground recon-
struction stage (Section 3.2), the Occupancy-Aware Mod-
ule, Volume-Aware Module, and Pixel-Aware Module are
designed to produce Cylinder Plane Feature Group (CPFG);
(3) In the background reconstruction and fusion stage (Sec-
tion 3.3), the background (i.e., sky and clouds) is generated
in the 2D space and fused with the rendered 2D foreground
(i.e., cars, roads and buildings) image.

3.1. Feature Extraction

Processing the 360° field of view from N -surrounded cam-
eras is nontrivial. To do this, we design a Unified Cylinder
Camera Modeling (UCCM) strategy to efficiently project
these N views into a cylinder plane as shown in Figure 3.
UCCM defines a cylindrical coordinate system using five
key parameters: the coordinates of the central point cx
u ∈
R3, radius Ru ∈ R, height Zu ∈ R, and resolution Hu×Wu
of the cylinder plane.
Construction of Cylinder Plane. The central point cx
u is
computed by averaging the 3D positions of the N cameras
using cx
n/N , while the cylinder’s height Zu
is derived from the vertical extent of the scene. Specifi-
cally, given a voxelized occupancy grid O ∈ RLo×Ho×Wo,
its corresponding point cloud Xo ∈
we first extract

u = (cid:80)N −1

n=0 ce

Zu/2
tan (ρ·fmin/2) .

R3×Lo×Ho×Wo. The height Zu is the distance between the
top-most and bottom-most points along the vertical axis.
Then, the radius is calculated by Ru =
Production of Cylinder Plane Feature. Given the n-th
view, the image In is fed into the feature extractor (i.e.,
Radio-v2.5 [17]) to produce the image feature Fn. Then
we need to get the n-th view feature for the cylinder plane
based on Fn. To do this, we project the cylindrical coordi-
nates of all discrete points on the cylinder plane to Cartesian
coordinates, which are further projected to 2D camera pixel
coordinates using the coordinate of the central point cx
u, the
extrinsic parameter We
n, and the intrinsic parameter Pn of
the n-th camera. The projected points outside the feature
Fn are abandoned, and only the ones within the feature Fn
are kept. The n-th view cylinder plane feature is obtained
by bilinear interpolation of Fn for those kept points. Fi-
nally, the cylinder plane feature is produced by overlaying
these N views of the cylinder plane feature one-by-one.

Taking the fact into consideration that there exists some
overlap between adjacent views, we overlay these N views
of the cylinder plane feature in two ways: (1) Overlaying
in a clockwise manner. These N views are overlaid from
the 0-th view to the (N − 1)-th view, and the final cylin-
cy ∈ RDf eat×Hu×Wu;
der plane feature is denoted as F+
(2) Overlaying in a counter-clockwise manner. These N

3

RenderNETNETNETVisible？NETCPFGInput viewNovel viewCylinder Plane FeatureFeatureExtractorOccupancy-Aware ModulePixel-AwareModuleUnified Cylinder Camera ModelingVolume-Aware ModuleVolume GSPixel GSBackgroundBackground Reconstruction and FusionForeground ReconstructionGTDepthEstimatorCylinder Plane Featurewith depthFigure 4. (a) Architecture of Y-shaped network for the occupancy-aware module YNetocc and pixel-aware module YNetpix. The network
is mainly implemented based on the ResNet Block [15] and EMA [42]. (b) The cylinder plane feature group is constructed by splitting the
feature in the channel dimension.

views are overlaid from the (N − 1)-th view to the 0-
th view, and the final cylinder plane feature is denoted as
cy ∈ RDf eat×Hu×Wu . During the overlaying procedure,
F−
the features for the overlapping points are produced by over-
writing the existing ones with the incoming ones. Please
refer to the supplementary materials for the illustration of
these two overlay ways. By augmenting the image features
with depth and confidence maps generated by the depth es-
timator (i.e., Metric3D-v2[19]), and then processing them
through the identical pipeline mentioned above, we gener-
ate the cylinder plane feature with depth information, de-
noted as ¯F+
cy ∈ R(Df eat+2)×Hu×Wu .

cy, ¯F−

3.2. Foreground Reconstruction

Based on the cylinder plane feature, we can reconstruct
the driving scene. However, reconstructing the scene from
dense voxels is memory- and computation-intensive, as
most voxels are empty and can be pruned. To handle this,
we reconstruct the foreground and background separately
and then fuse them. In addition, the foreground is sparsely
reconstructed with the dedicated occupancy-aware, volume-
aware, and pixel-aware modules.

The Occupancy-Aware Module is designed to distin-
guish the occupied and empty spaces based on the 2D im-
age features, which is inspired by the work in [57]. The
occupancy-aware module is mainly implemented with a Y-
shaped Network (termed as YNetocc), as shown in Fig-
ure 4. YNetocc takes F+
cy and F−
cy as input with a weight-
shared dual-branch encoder. The output features of these
two branches are fused to be further processed by a sin-
gle branch decoder. Since most of the features in F+
cy and
F−
cy are the same, there exists information redundancy be-
tween them. To handle this, F−
cy is flipped before being fed
into the network, and the output of the encoder is flipped
back before fusion. Let Focc ∈ RKDocc×Hu×Wu be the
output feature of YNetocc, whose channel dimension can be
cy ∈ RDocc×K×Hu×Wu is
evenly divided by K. A CPFG Focc

4

obtained by reshaping Focc, as illustrated in Figure 4. The
spatial awareness of the well-pretrained feature extractor is
lifted with the help of CPFG.

To judge whether the voxels in the occupancy grid
O are occupied or not, the Cartesian coordinates of all
points in Xo are projected into the cylindrical coordi-
nates (please refer to the supplementary materials for the
details of this projection). Then the occupancy feature
∈ RDocc×Lo×Ho×Wo for the occupancy grid O is
Focc
o
obtained by trilinear interpolation of Focc
cy . Based on
the occupancy feature Focc
o , a 3D occupancy probability
map ˆP3D ∈ R2×Lo×Ho×Wo and a 2D BEV occupancy
probability map ˆP2D ∈ RHo×Wo are produced by two
lightweight MLP-based heads. In the inference stage, the
indices of occupied voxels are determined by Iv = {i =
(lv, hv, wv)| ˆP3D[0, i] < ˆP3D[1, i]}.

cy and F−

The Volume-Aware Module is used to generate 3D
Gaussians for the occupied voxels, which renders the
outline of the foreground. As shown in Figure 5,
it
is implemented with an X-shaped Network (termed as
XNetvol). Similar to the YNetocc, XNetvol takes the cylin-
der plane feature F+
cy as input with a weight-
shared dual-branch encoder. But differently,
the fused
feature of the dual-branch is fed into a dual-branch de-
coder, where the two branches produce the geometry fea-
ture Fgeo ∈ RKDgeo×Hu×Wu and the appearance feature
Fapp ∈ RKDapp×Ho×Wo independently. The two features
Fgeo and Fapp are further reshaped into the geometry CPFG
cy ∈ RDgeo×K×Hu×Wu and the appearance CPFG
Fgeo
cy ∈ RDapp×K×Ho×Wo . Similar to the occupancy fea-
Fapp
o ∈ RDgeo×Lo×Ho×Wo
ture Focc
o ∈ RDapp×Lo×Ho×Wo for the
and appearance feature Fapp
occupancy grid are obtained by trilinear interpolation of
Fgeo

cy and Fapp
For an occupied voxel with the index i ∈ Iv, Gv
3D Gaussians Gi = {Xo[; i] + ∆xg
are
generated based on the geometry and appearance features,

o , the geometry feature Fgeo

cy , respectively.

i }Gv−1

i , Σg

i , αg

i , cg

g=0

Share weightsResNet BlockDown SamplingEMAUpSamplingFlip OperatorAddSkip ConnectionCylinder Plane Feature Group (CPFG)Split(a)(b)Figure 5. (a) Architecture of XNetvol, which is composed of a dual-branch encoder for downsampling and a dual-branch decoder for
appearance and geometric feature upsampling. (b) Overview of the Z-Net architecture. It includes upsampling, ray casting and synthesis.

i , cg

i and αg

i , Σg
where Xo[; i] + ∆xg
i are the spatial po-
sition, spherical harmonics coefficients, anisotropic covari-
ance matrix, and opacity of the g-th 3D Gaussian, respec-
tively. Specifically, the spatial offset {∆xg
i }Gv−1
is ob-
tained by a lightweight MLP based on Fgeo
[:, i], while the
rest Gaussian parameters {cg
i }Gv−1
are obtained by
another lightweight MLP based on Fapp
[:, i]. We denote 3D
Gaussians for all occupied voxels as GIv = ∪i∈Iv Gi.

i , Σg

i , αg

g=0

g=0

o

o

The Pixel-Aware Module is used to generate additional
3D Gaussians for the texture refinement of the scene. Simi-
lar to the occupancy-aware module, the pixel-aware module
is also implemented with a Y-shaped network (termed as
YNetpix). Different from YNetocc, YNetpix takes ¯F+
cy and
¯F−
cy as input and utilizes the original attention instead of
EMA. Since YNetpix is designed for the texture refinement,
the input/output of YNetpix is upsampled with the factor
ki/ko before/after being processed by YNetpix to make the
produced feature have higher spatial resolution (ki · ko = 4).

Let Fpix ∈ RDpix×4Hu×4Wu be the upsampled output
of YNetpix, and Ip = {i = (hu, wu)|0 ≤ hu < 4Hu, 0 ≤
wu < 4Wu, } be the indices of all pixels in Fpix, we gener-
i )}Gp−1
ate Gp 3D Gaussians Gi = {(xi + ∆xg
for each pixel i ∈ Ip, where xi is the projected Carte-
sian coordinates of pixel i with the help of the estimated
depth from the depth estimator. The Gaussian parame-
ters {∆xg
are estimated by a lightweight
MLP based on Fpix[:, i]. The 3D Gaussians for all pixels
are denoted as GIp = ∪i∈Ip Gi.

i }Gp−1

i , Σg

i , Σg

i , αg

i , αg

i , cg

i , cg

g=0

g=0

3.3. Background Reconstruction and Fusion

The background is generated in the 2D space with a Z-
shaped Network (termed as ZNetbg) and fused with the ren-
dered foreground image ˆIf g. As shown in Figure 5, ZNetbg
takes the appearance feature Fapp produced by XNetvol as
input, and produces the generated background image. Sim-
ilar to the pixel-aware module YNetpix, ZNetbg also needs
to generate the detailed texture of the background (i.e., the
sky and clouds). Taking this into consideration, the back-
ground image is generated at a higher resolution (in detail,
4Ht × 4Wt) and downsampled to the target resolution (i.e.,
Ht × Wt) and fused with the foreground image.

The generation of background is divided into three steps
within ZNetbg. (1) Upsample the input feature by 2× with
a ResNet-based [15] module. (2) Cast rays from the cam-
era center of the target view through each pixel of the target
resolution Ht × Wt. The intersection points of these rays
and the upsampled feature in step (1) are computed (refer to
the supplementary materials), which are used to bilinearly
sample the target feature (with the resolution of Ht × Wt)
(3) Generate the background image
for the target view.
ˆIbg ∈ R3×4Ht×4Wt using a StyleGAN-based [21] synthesis
module based on the target feature sampled in step (2).

To fuse the background image with the foreground im-
age, the background image ˆIbg is downsampled to the target
resolution ˆI
bg ∈ R3×Ht×Wt. Then, α-blending is adopted
to fuse the downsampled background image with the fore-
ground image ˆI = ˆIf g + (1 − ˆAf g) ⊗ ˆI

′

′

bg.

The foreground is represented by 3D Gaussians as Gf g =
GIv ∪ GIp . Given a target view with the camera parameters
We
t and Pt, and spatial resolution Ht × Wt, we can obtain
the rendered foreground image ˆIf g ∈ R3×Ht×Wt, α-map
ˆAf g ∈ RHt×Wt and depth map ˆDf g ∈ RHt×Wt with the
rasterization rendering of Gf g.

3.4. Optimization of XYZCylinder

The optimization of XYZCylinder is divided into two
stages. (1) Training the occupancy-aware module by super-
vising the 3D and 2D occupancy probability maps ˆP3D and
ˆP2D. The cross-entropy loss, semantic loss [1], and geo-
metric loss [1] are used for ˆP3D, while the BEV loss [18] is

5

Figure 6. Qualitative comparison of different methods on Carla-Centric. Yellow boxes indicate scene void phenomena (i.e., white
regions), purple boxes denote blurring artifacts, and green boxes signify that our XYZCylinder successfully circumvents both aforemen-
tioned issues.

adopted for ˆP2D. The ground-truth occupancy map is gen-
erated by aggregating semantic point clouds using Poisson
reconstruction, followed by a voxelization operation.
(2)
Training the rest modules with the frozen occupancy-aware
module by supervising the rendered image ˆI, α-map ˆAf g,
and depth ˆDf g. Specifically, ˆI is supervised by the recon-
struction L1 loss and perceptual similarity loss [65]. ˆAf g
is only supervised by the reconstruction L1 loss, and the
ground-truth of the α-map is obtained by LISA [24]. ˆDf g is
supervised by the reconstruction L1 loss and Pearson depth
loss [61], and the ground-truth depth map is obtained by the
depth estimator. Please refer to the supplementary materials
for more details of data preprocessing and detailed losses.

4. Experiments

Baselines. We select recent works, including SplatterImage
[49], PixelSplat [5], MVSplat [6], DepthSplat [62], Driv-
ingForward [51], Omni-Scene [56], and 6Img-to-3D [14]
as the baselines for ego-forward and ego-inward tasks. Im-
plementation details and modifications for the baselines on
both datasets are provided in the supplementary materials.
Datasets. We follow Omni-Scene [56] and 6Img-to-3D
[14] to evaluate ego-forward and ego-inward reconstruction
on nuScenes and Carla-Centric, respectively. In both eval-
uation settings, 6 views are used without specification. In
addition, Waymo [48], Pandaset [59], ONCE [35], and Ar-
goverse [4] are used for zero-shot evaluation. For more de-
tails, please refer to the supplementary materials.

Metrics. We evaluate our method’s photometric quality us-
ing the standard metrics of PSNR, SSIM, and LPIPS. To
assess geometric accuracy, we compute the PCC between
the rendered depth maps and predicted depth maps. The
detailed formulas for these metrics can be found in the sup-
plementary materials.
Comparison with Baselines. Table 1 presents the quanti-
tative comparison between the proposed XYZCylinder and
several baselines. We also introduce vanilla 3DGS, and cal-
culate metrics on 100 random scenes from the two datasets
after per-tile training, demonstrating the failure of iterative
methods for sparse-view driving reconstruction. Overall,
XYZCylinder achieves all the best metrics on both datasets.
Beyond its superior hybrid representation and advanced ar-
chitecture, the superior performance of our method also
stems from two aspects. First, by decoupling the recon-
struction of foreground and background, we prevent the
foreground 3D Gaussians Gf g from being misplaced into
the background region. Second, the frozen occupancy-
aware module can constrain the optimization space of the
volume-aware module, benefiting the generation of 3D
Gaussians GIv which are vital to the geometric accuracy.

Interestingly, all methods achieve substantially better
performance on nuScenes than on Carla-Centric. The rea-
son is that the viewpoint shifts between the training and test
sets of nuScenes are smaller than those of Carla-Centric,
reducing the demand for geometric reconstruction capabil-
ity. It demonstrates the necessity of introducing the Carla-
Centric dataset. Taking the PSNR on nuScenes for exam-

6

XYZCylinder (Ours)DepthSplatDrivingForward6Img-to-3DOmni-ScenePixelSplatGTInputInputNovel ViewNovel ViewXYZCylinder (Ours)DepthSplatDrivingForward6Img-to-3DOmni-ScenePixelSplatGTFigure 7. Qualitative comparison of different methods on nuScenes. The baseline method exhibits significant geometric distortions
(warping artifacts), structural defects (incomplete geometries), texture blurring, and visual artifacts. In contrast, our XYZCylinder produces
superior visual quality with much reduced artifacts.

Table 1. Quantitative comparison of our model against the
baselines. The best, second-best, and third-best results are marked
with colors.

nuScenes (ego-forward)

Carla-Centric (ego-inward)

Models
3DGS
SplatterImage
PixelSplat
MVSplat
DepthSplat

PSNR↑ LPIPS↓ SSIM↑ PCC↑ PSNR↑ LPIPS↓ SSIM↑ PCC↑
0.337 -0.078
12.30
0.448 0.180
17.31
0.412 0.554
21.33
0.457 0.566
21.87
0.508 0.581
23.19
0.445 0.696
DrivingForward 23.84
0.620 0.765
20.74
0.462 0.551
24.11
0.622 0.817
24.97

0.317 -0.054
0.442 0.027
0.607 0.077
0.621 0.201
0.675 0.431
0.739 0.437
0.560 0.570
0.734 0.816
0.750 0.887

0.686
0.708
0.565
0.507
0.503
0.541
0.485
0.558
0.359

0.633
0.661
0.376
0.342
0.339
0.280
0.650
0.242
0.231

8.49
13.04
14.67
15.32
16.27
15.38
17.33
15.54
18.40

6Img-to-3D
Omni-Scene
XYZCylinder

ple, some pixel-based methods (e.g., DepthSplat and Driv-
ingForward) achieve better PSNR than the volume-based
method (i.e., 6Img-to-3D), and achieve considerable PSNR
with volume-pixel-based methods (i.e., Omni-Scene and
XYZCylinder). Nevertheless, the geometric accuracy of
pixel-based methods, particularly in depth estimation (i.e.,
PCC), remains limited. Although both our XYZCylinder
and Omni-Scene are volume-pixel-based methods, Omni-
Scene suffers from suboptimal performance. This is pri-
marily because its volumetric branch relies on feature in-
jection from the pixel branch and employs volumetric sam-
pling lacking geometric constraints.

The qualitative comparisons of different methods fur-
ther highlight the superiority of XYZCylinder. As shown
in Figure 6 and Figure 7, XYZCylinder produces signifi-
cantly better visual quality on Carla-Centric with finer tex-
ture details and more accurate geometry, while other meth-
ods are plagued by the artificial holes (i.e., white regions in

7

rendered images of DrivingForward). On nuScenes, XYZ-
Cylinder further demonstrates its advantages through en-
hanced geometric completeness (e.g., reconstructing a com-
plete traffic light), superior texture fidelity with fewer arti-
facts and sharper text, and higher geometric accuracy, free
from ghosting or distortion. Extended analyses and further
discussions are available in the supplementary materials.

Ablation on the Importance of Main Designs. Here, we
show the importance of the separate reconstruction of fore-
ground and background, as well as the necessity of the
occupancy/volume/pixel-aware module for foreground re-
construction. Results are shown in Table 2. When the back-
ground (i.e., sky and clouds) is treated as the foreground and
reconstructed by 3D Gaussians (w/o. Separate Reconstruc-
tion), or the volume-aware and pixel-aware modules are re-
moved (w/o. Volume and w/o. Pixel), all metrics on two
datasets are reduced, indicating the necessity of the key de-
signs. In addition, XYZCylinder runs out of memory if the
occupancy-aware module is removed by treating all vox-
els as occupied (w/o. Occupancy), which means that the
occupancy-aware module can save memory efficiently. The
full model’s superior performance validates our hybrid rep-
resentation’s effectiveness on reconstruction accuracy.

Ablation on the Design of X-shape and Y-shape Net-
works. The common designs in both networks are the
dual-branch encoder and the flip operation of the counter-
clockwise cylinder plane feature. To show the effectiveness
of such designs, we remove the flip operation (w/o. X-flip
and w/o. Y-flip), and replace the dual-branch encoder with
a single-branch encoder which takes the clockwise cylinder

Figure 8. Zero-shot results on other datasets. The XYZCylinder, trained solely on nuScenes, is evaluated. Only the reconstructed 3
views are presented due to the limited space.

Table 2. Ablation study on our main designs.

Table 4. Zeroshot performance of models trained on nuScenes.

nuScenes (ego-forward)

Carla-Centric (ego-inward)

PSNR↑ LPIPS↓ SSIM↑ PCC↑ PSNR↑ LPIPS↓ SSIM↑ PCC↑
0.611 0.797
23.25

0.280

0.371

Models
w/o. Separate
w/o. Occupancy
w/o. Volume
w/o. Pixel
XYZCylinder

0.725 0.854 17.58
Out of Memory
0.722 0.886 15.67
0.661 0.667 18.19
0.750 0.887 18.40

23.92
22.41
24.97

0.256
0.338
0.231

0.589
0.367
0.359

0.455 0.694
0.616 0.521
0.622 0.817

Models

nuScenes (6) → Argoverse (7)

→ Waymo (5)
PSNR LPIPS SSIM PSNR LPIPS SSIM PSNR LPIPS SSIM
DrivingForward 17.21 0.484 0.433 15.47 0.515 0.456 14.77 0.528 0.390
17.28 0.445 0.426 16.69 0.563 0.404 14.65 0.578 0.361
13.54 0.784 0.341
Omni-Scene-V 12.68 0.695 0.454 13.63 0.723 0.382 13.54 0.784 0.341
18.40 0.394 0.520 19.04 0.422 0.501 18.09 0.383 0.567
XYZCylinder

DepthSplat
Omni-Scene

→ Pandaset (6)

Need Retraining

Table 3. Ablation study on the design of X/Y-shape network.

nuScenes(ego-forward)

Carla-Centric(ego-inward)

Models
w/o. X-flip
w/o. Y-flip

PSNR↑ LPIPS↓ SSIM↑ PCC↑ PSNR↑ LPIPS↓ SSIM↑ PCC↑
0.603 0.802
24.88
0.620 0.793
24.33
0.607 0.793
w/o. X-dual enc 24.16
0.618 0.796
w/o. Y-dual enc 24.04
0.620 0.807
w/o. X-dual dec 24.31
0.618 0.800
24.46
0.622 0.817
24.97

0.747 0.890 18.28
0.734 0.881 18.36
0.721 0.876 18.21
0.726 0.887 18.34
0.741 0.885 18.33
0.740 0.875 18.37
0.750 0.887 18.40

0.381
0.364
0.377
0.360
0.367
0.361
0.359

0.240
0.245
0.260
0.256
0.239
0.242
0.231

w/o. Y-depth
XYZCylinder

plane feature as input (w/o. X-dual enc and w/o. Y-dual
enc). In addition, the dual-branch decoder in the X-shape
network (XNetvol) disentangles the geometry and appear-
ance information of the scene, which is beneficial for the
background reconstruction. The effectiveness of such a de-
sign is validated by replacing the dual-branch decoder with
a single-branch decoder (w/o. X-dual dec), where the single
output feature is used for the generation of all parameters
for 3D Gaussians in GIv and the generation of background.
Finally, we remove the depth input of YNetpix to evaluate
the significance of depth input. Results are shown in Ta-
ble 3. As we can see, all the counterpart models achieve in-
ferior performance to XYZCylinder, demonstrating the ef-
fectiveness of our designs. In addition, the models w/o. X-
dual enc and w/o. Y-dual enc produce much worse results
than others, indicating that the construction of the CPFG
relies on better feature extraction.
Zero-shot on Various Datasets. Baselines lack compat-
ibility across driving datasets because their feature repre-
sentations are tailored to a specific number and distribu-
tion of views. The model architecture of DepthSplat and
DrivingForward is independent of the number of views, as
view-related operations are handled at the feature interac-

8

tion stage. In contrast, Omni-Scene requires complete re-
training for a different number of cameras. We construct its
variant Omni-Scene-V, extending the embedding to a spec-
ified number of cameras, demonstrating degraded perfor-
mance (Table 4). In contrast, our XYZCylinder is robust
to camera variations. UCCM aggregates all view features
onto a Cylinder Plane. Consequently, our model, trained
only on nuScenes, shows strong zero-shot generalization on
the Waymo [48] and Argoverse [4] datasets (Figure 8). We
further confirmed this versatility on the ULSD-SS360 [25]
panoramic indoor dataset and panoramic images from the
web. See the supplementary materials for additional zero-
shot results on Pandaset [59] and ONCE [35].

5. Conclusion

We present XYZCylinder, a feedforward framework de-
signed for sparse 3D reconstruction of driving scenes.
XYZCylinder employs a novel Unified Cylinder Lifting
Method to enhance compatibility and reconstruction accu-
racy. Our model utilizes explicit, deterministic view trans-
formations and hybrid representations to reconstruct scenes,
ensuring high-fidelity 3D representation and camera com-
patibility. The success of our model further expands the
capability boundary of the feed-forward models in gener-
ating 3D scenes and constructing simulation environments
for autonomous driving systems. Extensive experiments
on nuScenes and Carla-Centric as well as the zero-shot re-
sults demonstrate the outstanding reconstruction quality and
camera compatibility of XYZCylinder, revealing its enor-
mous potential for connecting multiple data sources to pro-
vide a unified architecture for training large-scale models.

References

[1] Anh-Quan Cao and Raoul De Charette. Monoscene: Monoc-
In Proceedings of
ular 3d semantic scene completion.
the IEEE/CVF Conference on Computer Vision and Pattern
Recognition, pages 3991–4001, 2022. 5, 12

[2] Mathilde Caron, Hugo Touvron, Ishan Misra, Herv´e J´egou,
Julien Mairal, Piotr Bojanowski, and Armand Joulin. Emerg-
ing properties in self-supervised vision transformers. In Pro-
ceedings of the IEEE/CVF international conference on com-
puter vision, pages 9650–9660, 2021. 9

[3] Eric R Chan, Connor Z Lin, Matthew A Chan, Koki Nagano,
Boxiao Pan, Shalini De Mello, Orazio Gallo, Leonidas J
Guibas, Jonathan Tremblay, Sameh Khamis, et al. Efficient
geometry-aware 3d generative adversarial networks. In Pro-
ceedings of the IEEE/CVF conference on computer vision
and pattern recognition, pages 16123–16133, 2022. 2
[4] Ming-Fang Chang, John Lambert, Patsorn Sangkloy, Jag-
jeet Singh, Slawomir Bak, Andrew Hartnett, De Wang, Peter
Carr, Simon Lucey, Deva Ramanan, et al. Argoverse: 3d
tracking and forecasting with rich maps. In Proceedings of
the IEEE/CVF conference on computer vision and pattern
recognition, pages 8748–8757, 2019. 6, 8

[5] David Charatan, Sizhe Lester Li, Andrea Tagliasacchi, and
Vincent Sitzmann. pixelsplat: 3d gaussian splats from image
In Pro-
pairs for scalable generalizable 3d reconstruction.
ceedings of the IEEE/CVF conference on computer vision
and pattern recognition, pages 19457–19467, 2024. 1, 2, 6

[6] Yuedong Chen, Haofei Xu, Chuanxia Zheng, Bohan Zhuang,
Marc Pollefeys, Andreas Geiger, Tat-Jen Cham, and Jianfei
Cai. Mvsplat: Efficient 3d gaussian splatting from sparse
multi-view images. In European Conference on Computer
Vision, pages 370–386. Springer, 2024. 1, 2, 6

[7] Yue Chen, Xingyu Chen, Anpei Chen, Gerard Pons-Moll,
and Yuliang Xiu. Feat2gs: Probing visual foundation models
with gaussian splatting. In Proceedings of the Computer Vi-
sion and Pattern Recognition Conference, pages 6348–6361,
2025. 9

[8] Alexey Dosovitskiy, German Ros, Felipe Codevilla, Anto-
nio Lopez, and Vladlen Koltun. Carla: An open urban driv-
ing simulator. In Conference on robot learning, pages 1–16.
PMLR, 2017. 8

[9] Xin Fei, Wenzhao Zheng, Yueqi Duan, Wei Zhan, Masayoshi
Tomizuka, Kurt Keutzer, and Jiwen Lu. Driv3r: Learn-
ing dense 4d reconstruction for autonomous driving. arXiv
preprint arXiv:2412.06777, 2024. 1, 2

[10] Xin Fei, Wenzhao Zheng, Yueqi Duan, Wei Zhan, Masayoshi
Tomizuka, Kurt Keutzer, and Jiwen Lu. Pixelgaussian: Gen-
eralizable 3d gaussian reconstruction from arbitrary views.
arXiv preprint arXiv:2410.18979, 2024. 2

[11] Stephanie Fu, Mark Hamilton, Laura Brandt, Axel Feldman,
Zhoutong Zhang, and William T Freeman. Featup: A model-
agnostic framework for features at any resolution. arXiv
preprint arXiv:2403.10516, 2024. 9

[12] Ruiyuan Gao, Kai Chen, Zhihao Li, Lanqing Hong, Zhenguo
Li, and Qiang Xu. Magicdrive3d: Controllable 3d genera-
tion for any-view rendering in street scenes. arXiv preprint
arXiv:2405.14475, 2024. 1

[13] Ruiyuan Gao, Kai Chen, Bo Xiao, Lanqing Hong, Zhen-
guo Li, and Qiang Xu. Magicdrive-v2: High-resolution long
video generation for autonomous driving with adaptive con-
trol. arXiv preprint arXiv:2411.13807, 2024. 4, 18

[14] Th´eo Gieruc, Marius K¨astingsch¨afer, Sebastian Bernhard,
6img-to-3d: Few-image large-
and Mathieu Salzmann.
scale outdoor driving scene reconstruction. arXiv preprint
arXiv:2404.12378, 2024. 1, 2, 6, 3

[15] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun.
Deep residual learning for image recognition. In Proceed-
ings of the IEEE conference on computer vision and pattern
recognition, pages 770–778, 2016. 4, 5

[16] Kaiming He, Xinlei Chen, Saining Xie, Yanghao Li, Piotr
Doll´ar, and Ross Girshick. Masked autoencoders are scalable
vision learners. In Proceedings of the IEEE/CVF Conference
on Computer Vision and Pattern Recognition (CVPR), pages
16000–16009, 2022. 4

[17] Greg Heinrich, Mike Ranzinger, Yao Lu, Jan Kautz, Andrew
Tao, Bryan Catanzaro, Pavlo Molchanov, et al. Radio am-
plified: Improved baselines for agglomerative vision foun-
dation models. arXiv preprint arXiv:2412.07679, 2024. 3, 5,
9, 11, 13, 14, 15

[18] Jiawei Hou, Xiaoyan Li, Wenhao Guan, Gang Zhang, Di
Feng, Yuheng Du, Xiangyang Xue, and Jian Pu.
Fas-
tocc: Accelerating 3d occupancy prediction by fusing the
2d bird’s-eye view and perspective view. In 2024 IEEE In-
ternational Conference on Robotics and Automation (ICRA),
pages 16425–16431, 2024. 5, 12

[19] Mu Hu, Wei Yin, Chi Zhang, Zhipeng Cai, Xiaoxiao Long,
Hao Chen, Kaixuan Wang, Gang Yu, Chunhua Shen, and
Shaojie Shen. Metric3d v2: A versatile monocular geomet-
ric foundation model for zero-shot metric depth and surface
normal estimation. IEEE Transactions on Pattern Analysis
and Machine Intelligence, 2024. 4, 12

[20] Yuanhui Huang, Wenzhao Zheng, Yunpeng Zhang, Jie
Zhou, and Jiwen Lu.
Tri-perspective view for vision-
based 3d semantic occupancy prediction. In Proceedings of
the IEEE/CVF conference on computer vision and pattern
recognition, pages 9223–9232, 2023. 2, 7

[21] Tero Karras, Samuli Laine, and Timo Aila. A style-based
generator architecture for generative adversarial networks.
IEEE Transactions on Pattern Analysis and Machine Intel-
ligence, 43(12), 2021. 5

[22] Marius K¨astingsch¨afer, Th´eo Gieruc, Sebastian Bernhard,
Dylan Campbell, Eldar Insafutdinov, Eyvaz Najafli, and
Thomas Brox. Seed4d: A synthetic ego-exo dynamic 4d
In 2025
data generator, driving dataset and benchmark.
IEEE/CVF Winter Conference on Applications of Computer
Vision (WACV), pages 7752–7764. IEEE, 2025. 8

[23] Bernhard Kerbl, Georgios Kopanas, Thomas Leimkuehler,
and George Drettakis. 3d gaussian splatting for real-time
radiance field rendering. ACM Trans. Graph., 42(4), 2023. 1
[24] Xin Lai, Zhuotao Tian, Yukang Chen, Yanwei Li, Yuhui
Yuan, Shu Liu, and Jiaya Jia. Lisa: Reasoning segmentation
via large language model. In Proceedings of the IEEE/CVF
Conference on Computer Vision and Pattern Recognition,
pages 9579–9589, 2024. 6, 12

9

[25] Hao Li, Huai Yu, Jinwang Wang, Wen Yang, Lei Yu, and Se-
bastian Scherer. Ulsd: Unified line segment detection across
ISPRS Journal of
pinhole, fisheye, and spherical cameras.
Photogrammetry and Remote Sensing, 178:187–202, 2021.
8

[26] Hongyang Li, Hao Zhang, Zhaoyang Zeng, Shilong Liu,
Feng Li, Tianhe Ren, and Lei Zhang. Dfa3d: 3d deformable
attention for 2d-to-3d feature lifting. In Proceedings of the
IEEE/CVF International Conference on Computer Vision,
pages 6684–6693, 2023. 2

[27] Leheng Li, Weichao Qiu, Yingjie Cai, Xu Yan, Qing Lian,
Bingbing Liu, and Ying-Cong Chen. Syntheocc: Synthesize
geometric-controlled street view images through 3d semantic
mpis. arXiv preprint arXiv:2410.00337, 2024. 18

[28] Yanyan Li, Yixin Fang, Federico Tombari, and Gim Hee Lee.
Smilesplat: Generalizable gaussian splats for unconstrained
sparse images. arXiv preprint arXiv:2411.18072, 2024. 2

[29] Zhiqi Li, Wenhai Wang, Hongyang Li, Enze Xie, Chong-
hao Sima, Tong Lu, Qiao Yu, and Jifeng Dai. Bevformer:
learning bird’s-eye-view representation from lidar-camera
via spatiotemporal transformers. IEEE Transactions on Pat-
tern Analysis and Machine Intelligence, 2024. 2

[30] Fangfu Liu, Wenqiang Sun, Hanyang Wang, Yikai Wang,
Haowen Sun, Junliang Ye, Jun Zhang, and Yueqi Duan. Re-
conx: Reconstruct any scene from sparse views with video
diffusion model. arXiv preprint arXiv:2408.16767, 2024. 1
[31] Hongyuan Liu, Haochen Yu, Bochao Zou, Juntao Lyu, Qi
Mei, Jiansheng Chen, and Huimin Ma. Protocar: Learning
3d vehicle prototypes from single-view and unconstrained
driving scene images. Proceedings of the AAAI Conference
on Artificial Intelligence, 39(5):5460–5468, 2025. 2

[32] Tianqi Liu, Guangcong Wang, Shoukang Hu, Liao Shen,
Xinyi Ye, Yuhang Zang, Zhiguo Cao, Wei Li, and Ziwei Liu.
Mvsgaussian: Fast generalizable gaussian splatting recon-
struction from multi-view stereo. In European Conference
on Computer Vision, pages 37–53. Springer, 2024. 2
[33] Yifan Liu, Keyu Fan, Weihao Yu, Chenxin Li, Hao Lu, and
Yixuan Yuan. Monosplat: Generalizable 3d gaussian splat-
ting from monocular depth foundation models. In Proceed-
ings of the Computer Vision and Pattern Recognition Con-
ference (CVPR), pages 21570–21579, 2025. 1, 2

[34] Ilya Loshchilov and Frank Hutter. Decoupled weight de-
cay regularization. In International Conference on Learning
Representations, 2019. 13, 14

[35] Jiageng Mao, Minzhe Niu, Chenhan Jiang, hanxue liang,
Jingheng Chen, Xiaodan Liang, Yamin Li, Chaoqiang Ye,
Wei Zhang, Zhenguo Li, Jie Yu, Hang Xu, and Chunjing Xu.
One million scenes for autonomous driving: ONCE dataset.
In Thirty-fifth Conference on Neural Information Processing
Systems Datasets and Benchmarks Track (Round 1), 2021. 6,
8

[36] Sheng Miao, Jiaxin Huang, Dongfeng Bai, Xu Yan, Hongyu
Zhou, Yue Wang, Bingbing Liu, Andreas Geiger, and Yiyi
Liao. Evolsplat: Efficient volume-based gaussian splatting
for urban view synthesis. In Proceedings of the Computer
Vision and Pattern Recognition Conference, pages 11286–
11296, 2025. 2

[37] Marko Mihajlovic, Sergey Prokudin, Siyu Tang, Robert
Maier, Federica Bogo, Tony Tung, and Edmond Boyer.
Splatfields: Neural gaussian splats for sparse 3d and 4d re-
construction. In European Conference on Computer Vision,
pages 313–332, 2024. 1

[38] Ben Mildenhall, Pratul P Srinivasan, Matthew Tancik,
Jonathan T Barron, Ravi Ramamoorthi, and Ren Ng. Nerf:
Representing scenes as neural radiance fields for view syn-
thesis. Communications of the ACM, 65(1):99–106, 2021.
1

[39] Zhiyuan Min, Yawei Luo, Jianwen Sun, and Yi Yang.
Epipolar-free 3d gaussian splatting for generalizable novel
view synthesis. arXiv preprint arXiv:2410.22817, 2024. 1, 2
[40] New House Internet Services B.V. Ptgui: Panorama stitching
software. https://ptgui.com/, 2023. Version 12.29.
Accessed on 2024-05-24. 18

[41] Maxime Oquab, Timoth´ee Darcet, Th´eo Moutakanni, Huy V.
Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez,
Daniel HAZIZA, Francisco Massa, Alaaeldin El-Nouby,
Mido Assran, Nicolas Ballas, Wojciech Galuba, Russell
Howes, Po-Yao Huang, Shang-Wen Li, Ishan Misra, Michael
Rabbat, Vasu Sharma, Gabriel Synnaeve, Hu Xu, Herve Je-
gou, Julien Mairal, Patrick Labatut, Armand Joulin, and Pi-
otr Bojanowski. DINOv2: Learning robust visual features
without supervision. Transactions on Machine Learning Re-
search, 2024. Featured Certification. 9, 15

[42] Daliang Ouyang, Su He, Guozhong Zhang, Mingzhu Luo,
Huaiyong Guo, Jian Zhan, and Zhijie Huang. Efficient
multi-scale attention module with cross-spatial
learning.
In ICASSP 2023-2023 IEEE International Conference on
Acoustics, Speech and Signal Processing (ICASSP), pages
1–5. IEEE, 2023. 4

[43] Jonah Philion and Sanja Fidler. Lift, splat, shoot: Encoding
images from arbitrary camera rigs by implicitly unproject-
ing to 3d. In Computer Vision–ECCV 2020: 16th European
Conference, Glasgow, UK, August 23–28, 2020, Proceed-
ings, Part XIV 16, pages 194–210. Springer, 2020. 2
[44] Cody Reading, Ali Harakeh, Julia Chae, and Steven L
Categorical depth distribution network for
Waslander.
the
monocular 3d object detection.
IEEE/CVF conference on computer vision and pattern
recognition, pages 8555–8564, 2021. 2

In Proceedings of

[45] Xuanchi Ren, Yifan Lu, hanxue liang, Jay Zhangjie Wu,
Huan Ling, Mike Chen, Sanja Fidler, Francis Williams, and
Jiahui Huang. SCube: Instant large-scale scene reconstruc-
In The Thirty-eighth Annual Confer-
tion using voxsplats.
ence on Neural Information Processing Systems, 2024. 2
[46] Oriane Sim´eoni, Huy V Vo, Maximilian Seitzer, Federico
Baldassarre, Maxime Oquab, Cijo Jose, Vasil Khalidov,
Marc Szafraniec, Seungeun Yi, Micha¨el Ramamonjisoa,
et al. Dinov3. arXiv preprint arXiv:2508.10104, 2025. 15

[47] Brandon Smart, Chuanxia Zheng,
Splatt3r:

tor Adrian Prisacariu.
splatting from uncalibrated image pairs.
arXiv:2408.13912, 2024. 2

Iro Laina, and Vic-
Zero-shot gaussian
arXiv preprint

[48] Pei Sun, Henrik Kretzschmar, Xerxes Dotiwalla, Aurelien
Chouard, Vijaysai Patnaik, Paul Tsui, James Guo, Yin Zhou,

10

transportation systems conference (ITSC), pages 3095–3101.
IEEE, 2021. 6, 8

[60] Enze Xie, Wenhai Wang, Zhiding Yu, Anima Anandkumar,
Jose M Alvarez, and Ping Luo. Segformer: Simple and
efficient design for semantic segmentation with transform-
ers. Advances in neural information processing systems, 34:
12077–12090, 2021. 8

[61] Haolin Xiong, Sairisheek Muttukuru, Rishi Upadhyay,
Pradyumna Chari, and Achuta Kadambi. Sparsegs: Real-
time 360 {\deg} sparse view synthesis using gaussian splat-
ting. arXiv preprint arXiv:2312.00206, 2023. 6, 12

[62] Haofei Xu, Songyou Peng, Fangjinhua Wang, Hermann
Blum, Daniel Barath, Andreas Geiger, and Marc Pollefeys.
Depthsplat: Connecting gaussian splatting and depth.
In
Proceedings of the Computer Vision and Pattern Recognition
Conference, pages 16453–16463, 2025. 1, 2, 6

[63] Wangbo Yu, Jinbo Xing, Li Yuan, Wenbo Hu, Xiaoyu Li,
Zhipeng Huang, Xiangjun Gao, Tien-Tsin Wong, Ying Shan,
and Yonghong Tian. Viewcrafter: Taming video diffusion
models for high-fidelity novel view synthesis. arXiv preprint
arXiv:2409.02048, 2024. 1

[64] Yuanwen Yue, Anurag Das, Francis Engelmann, Siyu Tang,
and Jan Eric Lenssen. Improving 2d feature representations
by 3d-aware fine-tuning. In European Conference on Com-
puter Vision, pages 57–74. Springer, 2024. 9, 15

[65] Richard Zhang, Phillip Isola, Alexei A Efros, Eli Shechtman,
and Oliver Wang. The unreasonable effectiveness of deep
features as a perceptual metric. IEEE, 2018. 6

[66] Shangzhan Zhang, Jianyuan Wang, Yinghao Xu, Nan Xue,
Christian Rupprecht, Xiaowei Zhou, Yujun Shen, and Gor-
don Wetzstein. Flare: Feed-forward geometry, appearance
and camera estimation from uncalibrated sparse views.
In
Proceedings of the Computer Vision and Pattern Recognition
Conference, pages 21936–21947, 2025. 1, 2

[67] Yulong Zheng, Zicheng Jiang, Shengfeng He, Yandu Sun,
Junyu Dong, Huaidong Zhang, and Yong Du. Nexusgs:
Sparse view synthesis with epipolar depth priors in 3d gaus-
sian splatting. In Proceedings of the Computer Vision and
Pattern Recognition Conference, pages 26800–26809, 2025.
2

[68] Zi-Xin Zou, Zhipeng Yu, Yuan-Chen Guo, Yangguang Li,
Ding Liang, Yan-Pei Cao, and Song-Hai Zhang. Triplane
meets gaussian splatting: Fast and generalizable single-view
In Proceedings of
3d reconstruction with transformers.
the IEEE/CVF conference on computer vision and pattern
recognition, pages 10324–10335, 2024. 2

Yuning Chai, Benjamin Caine, et al. Scalability in perception
for autonomous driving: Waymo open dataset. In Proceed-
ings of the IEEE/CVF conference on computer vision and
pattern recognition, pages 2446–2454, 2020. 6, 8

[49] Stanislaw Szymanowicz, Chrisitian Rupprecht, and Andrea
Vedaldi. Splatter image: Ultra-fast single-view 3d recon-
In Proceedings of the IEEE/CVF conference
struction.
on computer vision and pattern recognition, pages 10208–
10217, 2024. 6

[50] Zhenggang Tang, Yuchen Fan, Dilin Wang, Hongyu Xu,
Rakesh Ranjan, Alexander Schwing, and Zhicheng Yan.
Mv-dust3r+: Single-stage scene reconstruction from sparse
In Proceedings of the Computer Vi-
views in 2 seconds.
sion and Pattern Recognition Conference, pages 5283–5293,
2025. 1, 2

[51] Qijian Tian, Xin Tan, Yuan Xie, and Lizhuang Ma. Driv-
ingforward: Feed-forward 3d gaussian splatting for driving
scene reconstruction from flexible surround-view input. In
Proceedings of the AAAI Conference on Artificial Intelli-
gence, pages 7374–7382, 2025. 1, 6

[52] Jianyuan Wang, Minghao Chen, Nikita Karaev, Andrea
Vedaldi, Christian Rupprecht, and David Novotny. Vggt: Vi-
sual geometry grounded transformer. In Proceedings of the
Computer Vision and Pattern Recognition Conference, pages
5294–5306, 2025. 2

[53] Shuzhe Wang, Vincent Leroy, Yohann Cabon, Boris
Chidlovskii, and Jerome Revaud. Dust3r: Geometric 3d vi-
sion made easy. In Proceedings of the IEEE/CVF Conference
on Computer Vision and Pattern Recognition, pages 20697–
20709, 2024. 1

[54] Yunsong Wang, Tianxin Huang, Hanlin Chen, and Gim Hee
Lee. Freesplat: Generalizable 3d gaussian splatting towards
free view synthesis of indoor scenes. In Advances in Neu-
ral Information Processing Systems, pages 107326–107349.
Curran Associates, Inc., 2024. 1

[55] Yunsong Wang, Tianxin Huang, Hanlin Chen, and Gim Hee
Freesplat++: Generalizable 3d gaussian splatting
arXiv preprint

Lee.
for efficient indoor scene reconstruction.
arXiv:2503.22986, 2025. 2

[56] Dongxu Wei, Zhiqi Li, and Peidong Liu. Omni-scene: Omni-
gaussian representation for ego-centric sparse-view scene re-
In Proceedings of the Computer Vision and
construction.
Pattern Recognition Conference, pages 22317–22327, 2025.
1, 2, 6, 3, 7

[57] Yi Wei, Linqing Zhao, Wenzhao Zheng, Zheng Zhu, Jie
Zhou, and Jiwen Lu. Surroundocc: Multi-camera 3d occu-
In Proceedings
pancy prediction for autonomous driving.
of the IEEE/CVF International Conference on Computer Vi-
sion, pages 21729–21740, 2023. 4, 8

[58] Feng Xiao, Hongbin Xu, Wanlin Liang, and Wenxiong
Kang. Gssplat: Generalizable semantic gaussian splat-
ting for novel-view synthesis in 3d scenes. arXiv preprint
arXiv:2505.04659, 2025. 2

[59] Pengchuan Xiao, Zhenlei Shao, Steven Hao, Zishuo Zhang,
Xiaolin Chai, Judy Jiao, Zesong Li, Jian Wu, Kai Sun, Kun
Jiang, et al. Pandaset: Advanced sensor suite dataset for
autonomous driving. In 2021 IEEE international intelligent

11

XYZCylinder: Towards Compatible Feed-Forward 3D Gaussian Splatting for
Driving Scenes via Unified Cylinder Lifting Method

Supplementary Material

6. Preliminaries

6.1. 3D Gaussian Splatting .

.

.

.

.

.

.

.

. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .

.

.

7. Detailed Related Work

7.1. Feed-forward Reconstruction Models . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
7.2. 2D Feature Lifting .

.

.

.

.

.

.

.

.

.

.

.
.

.
.

.
.
.
.

.
.
.
.

.
.
.
.

8. Task Settings

9. Discussion

9.1. Inherent Advantages of Our Approach . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
.
9.2. Limitations .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
9.3. Application .
.
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
.
9.4. Future Work .

.
.
.

.
.
.

.
.
.

.
.
.

.
.
.

.
.
.

.
.
.

.
.
.

.
.
.

.
.
.

.
.
.

.
.
.

10. Definition and Derivation

. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
10.1. The Overlaying Procedure .
.
10.2. Sampling in Cylinder Plane Feature Group . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
10.3. Sampling Background Feature on the Cylinder Plane Feature . . . . . . . . . . . . . . . . . . . . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
10.4. Pixel Projection Features .

.

.

.

.

.

.

.

.

.

.

.

11. Data Preprocessing

11.1. Generated Sky Masks for the nuScenes Dataset . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
11.2. Construction of a Custom nuScenes 3D Occupancy Dataset
11.3. Construction of the Carla-Centric Dataset . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
11.4. Selection of the Feature Extractor

.
. . . . . . . . . . . . . . . . . . . . . . . . .
.
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .

.

.

12. Implement details

12.1. Overview of Evaluation Metrics .
.
12.2. A Brief Overview of The Baselines.
12.3. Detailed Architecture of Our Model

.
.
.

.

.
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .

.

.

.

13. More Experimental Results
.
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
13.1. Efficiency Analysis .
.
.
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
13.2. Ablation of Feature Extractor
13.3. Hyperparameters Searching .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
13.4. Visualization of the Prediction Results from the Occupancy-Aware Module . . . . . . . . . . . . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . . . .
13.5. More Visualization of Models Trained on Carla-Centric
.
13.6. More Visualization of Models Trained on nuScenes . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
13.7. More Zero-shot Visualization .

.
.
.

.
.
.

.
.
.

.
.
.

.

.

.

.
.
.
.

.
.
.
.

.
.
.
.

.
.
.

.
.
.
.
.
.
.

14. More Application Results

14.1. Integrate with Generative Models

.

.

.

.

. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .

.

1

9
.
9
. 11
. 11

15
. 15
. 15
. 15
. 16
. 18
. 18
. 18

18
. 18

2
2

2
2
2

3

3
3
4
4
5

5
5
5
6
7

7
7
8
8
9

6. Preliminaries

6.1. 3D Gaussian Splatting

Representing 3D Gaussians as ellipsoids establishes an iso-
morphism between them. Consequently, a collection of
3D Gaussians can model arbitrary 3D geometry. Each
Gaussian is parameterized by its spatial position (mean) X,
an anisotropic covariance matrix Σ, an opacity α, and its
spherical harmonics coefficients c. The covariance matrix
Σ determines the ellipsoid’s geometry and is decomposed
into a scaling matrix S and a rotation matrix Ψ. As illus-
trated in Equation (1), the final shape is formed by applying
an axis-aligned scaling followed by a rotation.

G(X) = e− 1

2 (X)T Σ−1(X), whereΣ = ΨSST ΨT

(1)

The ellipsoids are rendered onto 2D images using a fast ras-
terization pipeline that projects each ellipsoid onto the im-
age plane. The 2D covariance for each projection is com-
puted using the viewing transformation W and the Jaco-
bian J of the projective transformation, as detailed in Equa-
tion (2).

¯Σ = JWΣWT JT

(2)

The final pixel color is synthesized via the alpha composit-
ing technique from Equation (3). This involves blending the
contributions of N Gaussians that overlap the pixel. These
Gaussians are first sorted by depth, and for the i-th Gaus-
sian, its color ci is evaluated from its Spherical Harmonics
(SH) coefficients according to the viewing direction. The
colors are then blended in front-to-back order to yield the
final pixel value.

C =

(cid:88)

ciαi

i−1
(cid:89)

(1 − αj),

i∈N

j=1

(3)

7. Detailed Related Work

7.1. Feed-forward Reconstruction Models

Feed-forward reconstruction methods can be broadly cat-
egorized based on their underlying 3D scene representa-
tion. The first category comprises pixel-based models [5,
6, 9, 10, 28, 32, 33, 36, 39, 47, 50, 52–55, 58, 62, 66, 67],
which typically reconstruct scenes as explicit point clouds
or, more recently, Gaussian splats. These approaches op-
erate by predicting per-pixel attributes like depth and local
offsets, enabling them to generate dense and detailed ge-
ometry, particularly in forward-facing scenarios with sub-
stantial view overlap. However, their reliance on direct
2D-to-3D projection makes them vulnerable in challenging
In
outward-facing settings, such as autonomous driving.
these cases, they often produce reconstructions character-
ized by voids in unobserved regions and struggle to reason

2

In contrast, volumetric meth-
about complex occlusions.
ods [14, 31, 45, 68] represent the scene implicitly within a
continuous or discrete volume (e.g., a neural radiance field
or a voxel grid). This inherent volumetric nature ensures
the generation of topologically complete and hole-free ge-
ometry, offering a natural mechanism for handling occlu-
sions. The trade-off, however, is that these representations
often yield overly smooth surfaces, struggling to capture
the high-frequency textural and geometric details at which
pixel-based methods excel. To harness the complementary
strengths of both paradigms, hybrid methods like Omni-
Scene [56] have emerged. These approaches aim to inte-
grate the detail-rich output of pixel-based techniques with
the completeness of volumetric representations. Our work
aligns with this hybrid philosophy but introduces a key ar-
chitectural divergence. Whereas Omni-Scene employs a
pixel-guided strategy in which one representation heavily
influences the other, our model utilizes independent, paral-
lel prediction branches for each representation. This decou-
pled design allows each branch to specialize, culminating in
a final reconstruction that is more geometrically complete
and more finely detailed than previous methods.

7.2. 2D Feature Lifting

The task of lifting 2D image features into a 3D spatial rep-
resentation is a cornerstone of modern 3D perception. Pio-
neering works in this area often rely on explicit depth esti-
mation. For instance, CaDDN [44] generates a categorical
depth distribution for each pixel to cast 2D features into a
3D volume. Similarly, LSS [43] generates a BEV map by
splatting per-pixel features into a grid, guided by a predicted
continuous depth distribution. More recent paradigms have
shifted towards attention mechanisms to establish this 2D-
to-3D correspondence. BEVFormer [29] pioneered the
use of spatial cross-attention to query and aggregate multi-
camera 2D features into a unified BEV representation. TPV-
Former [20] extends this concept by constructing a more
comprehensive Tri-Perspective View (TPV) representation,
populating three orthogonal planes from the 2D inputs. Fur-
ther advancing this line of work, DFA3D [26] integrates
depth-aware sampling into a 3D deformable attention mech-
anism for more precise feature lifting. Diverging from these
approaches, which learn to lift features via explicit depth
prediction or complex attention queries, our method intro-
duces a novel, principled restructuring technique. We lever-
age the inherent spatial coherence within 2D feature maps,
reordering the channel dimensions to directly form a se-
mantically rich pillar-based representation. This pillar field
serves as an effective and efficient intermediate representa-
tion for downstream 3D tasks.

Figure 9. Comparison of model performance via a radar chart. The area of the radar chart represents the comprehensive performance
of each model. A larger enclosed area indicates a stronger capability to unify the two experimental settings.

ations. In contrast, the ego-inward setting focuses on the
scene itself, evaluating performance under large viewpoint
variations. This latter test probes a model’s robustness, its
ability to handle heterogeneous data sources, and its ca-
pacity for enhancing perception features across wide-span
views.

As illustrated in Figure 10, we define two distinct task
settings. The ego-forward setting evaluates forward-facing
the model processes six input
sequence reconstruction:
views from time T1 and is supervised using ground-truth
views from a temporal window spanning T0, T1, and T2.
In contrast, the ego-inward setting assesses spatial general-
ization. Given the same six views from time T , the model
is evaluated on its ability to synthesize novel views from a
surrounding hemisphere at that identical timestep.

The radar chart in Figure 9 illustrates the strong unifica-
tion capability of our model, where a larger area signifies
superior comprehensive performance. It demonstrates that
our model achieves excellent overall results on two recon-
struction tasks under different settings.

9. Discussion

9.1. Inherent Advantages of Our Approach

Figure 10. Two reconstruction settings for comprehensive
assessment. We introduce two tasks for autonomous driving
scene reconstruction: the Ego-Forward setting, evaluated on the
nuScenes dataset, and the Ego-Inward setting, evaluated on a cus-
tom Carla-Centric dataset. These settings are designed to probe
different model capabilities and serve distinct downstream appli-
cations. The Ego-Forward task targets common driving scenarios,
producing assets suitable for testing and simulating perception al-
gorithms. In contrast, the Ego-Inward task generates a compre-
hensive, omnidirectional scene representation. This holistic view
is particularly valuable for applications involving heterogeneous
data sources, such as Vehicle-to-Everything (V2X) collaboration
and air-to-ground joint perception.

8. Task Settings

The ego-forward setting utilizes forward-facing sequences
from autonomous driving scenarios to assess generaliz-
able reconstruction from sparse views, thereby measuring
a model’s potential of perception in standard driving situ-

Unlike previous approaches such as Omni-Scene [56] and
6Img-to-3D [14], we introduce a more interpretable and
parameter-free Unified Cylinder Camera Model (UCCM)
for handling camera transformations. This design elimi-

3

Ego-ForwardEgo-InwardInput/TestSupervision/TestUnused viewInputBinFigure 11. Effectiveness of directional composition. By employing clockwise manner and counterclockwise manner, the covered area
constitutes only a small fraction of the six images.

nates the need for complex attention mechanisms to learn
large angular shifts between views. The network archi-
tecture operates on the Cylinder Plane Feature, making
it inherently compatible with established 2D feature en-
hancement techniques, such as the patching strategy from
Masked Autoencoders [16]. Furthermore, visualizations of
the Cylinder Plane Feature reveal that while projection arti-
facts do create black borders, these regions are proportion-
ally small. This characteristic allows us to frame the task
as a feature inpainting problem, drawing a direct parallel
to the MAE framework. In essence, our model functions
as an autoencoder. During supervised training, it learns to
progressively fill these border regions with meaningful se-
mantic content, a process that simultaneously strengthens
the representation of the learned features.

Owing to the effective design of the UCCM, our model
exhibits two primary advantages. First, it demonstrates
strong zero-shot generalization, enabling compatibility with
surround-view autonomous driving data from various cam-
Fur-
era types without requiring specific pre-training.
thermore, it can be adapted into a customized model by
fine-tuning on just a small number of samples. Second,
the unified architecture supports joint training on diverse
data sources, including various autonomous driving and
panoramic datasets. This positions our model with the po-
tential to evolve into a foundational reconstruction model
for driving scenes.

9.2. Limitations

While our model currently supports automotive-grade
surround-view cameras and panoramic images, our exper-
iments reveal a performance degradation on indoor scenes.
This is attributable to a bias in the training data. Further-
more, the model’s output quality deteriorates when handling
extreme perspectives, such as aerial views characterized by

distant and densely packed buildings.

The parameters ρ and δh for the UCCM are currently set
heuristically, as our model does not yet incorporate a mech-
anism for automatic inference or adjustment. While setting
these values to 1 and 0 respectively yields favorable results,
fine-tuning them can enhance the zero-shot performance to
some extent.

9.3. Application

Fundamentally, our model is designed as a direct 2D-to-
3D lifting framework. This architectural choice provides a
straightforward yet powerful pathway to elevate existing 2D
autonomous driving scene generation methods into the 3D
domain. For instance, state-of-the-art 2D generation mod-
els like MagicDrive-v2 [13], which excel at producing di-
verse and realistic driving scenarios, could be seamlessly
integrated with our approach. By leveraging their power-
ful 2D backbones and applying our lifting module, we can
directly generate high-fidelity, geometrically consistent 3D
scenes without the need to retrain a large-scale 3D genera-
tor from scratch. This not only democratizes 3D scene gen-
eration but also significantly accelerates the development
cycle. Beyond its application in generation, our work pi-
oneers a new paradigm for 2D-to-3D lifting in the context
of autonomous driving. By re-framing the geometric trans-
formation in a more interpretable and efficient manner, we
unlock latent potential for various downstream perception
tasks. For example, our method could enhance 3D object
detection by providing richer geometric cues or improve
BEV (Bird’s-Eye-View) segmentation by warping 2D fea-
tures into a more robust and spatially aware representation.
We believe this novel approach opens up promising new av-
enues for research, offering a flexible and effective bridge
between the mature 2D vision ecosystem and the burgeon-
ing field of 3D autonomous driving perception.

4

123456123Front → Front Right → Back Right → Back → Back Left → Front Left Front Left → Back Left → Back → Back Right → Front Right → FrontComposition order Composition order 456Shareregion9.4. Future Work

Our proposed framework opens up several promising av-
enues for future research. We outline four key directions
below:

a) Extension to 4D Reconstruction for Dynamic Objects:
Our current model primarily focuses on static scenes. A
natural and critical next step is to extend our 2D-to-3D lift-
ing paradigm to the temporal domain, enabling 4D recon-
struction. This would involve incorporating temporal cues
to model the motion and deformation of dynamic agents,
such as vehicles and pedestrians.

b) End-to-End Semantic and Instance Segmentation in
3D: While our method generates geometrically accurate 3D
structures, integrating rich semantic understanding is cru-
cial. We plan to explore end-to-end architectures that jointly
perform 3D reconstruction and semantic/instance segmen-
tation. Our interpretable feature-lifting mechanism pro-
vides a strong foundation for this, as the lifted 2D semantic
features can be directly supervised in the 3D space, poten-
tially leading to more accurate and consistent segmentation
in complex urban environments.

c) Generalizable Material and Texture Reconstruction:
To enhance the realism of generated scenes for simula-
tion and data augmentation, we aim to reconstruct not
only geometry but also surface materials and textures.
This involves predicting spatially varying Bidirectional Re-
flectance Distribution Functions (BRDFs) or other appear-
ance models. Our framework’s ability to handle complex
projective geometry could be adapted to disentangle mate-
rial properties from illumination effects, paving the way for
high-fidelity, relightable 3D asset creation for autonomous
systems.

d) Large-Scale Scene Generation: This direction in-
volves investigating method for stitching the outputs of mul-
tiple, spatially-distinct predictive modules to generate large-
scale, cohesive 3D environments. This requires ensuring
geometric, semantic, and instance-level consistency across
the boundaries of the individual predictions.

10. Definition and Derivation

10.1. The Overlaying Procedure

In an ideal scenario where the N cameras share the same
location and intrinsic parameters, and only differ in the
poses, the FoV would perfectly match the vertical angle re-
quired for cylindrical projection. Unfortunately, there ex-
ist inevitable camera-to-camera and camera-to-central axis
offsets, leaving the top and bottom regions in the cylinder
plane unprojected and introducing boundary artifacts. To
mitigate this issue, A small height offset is applied to the
u = (cid:80)N −1
central point cx
n/N + (0, 0, ∆h)T
and the effective vertical angle is set to the minimum FoV
fmin ∈ R of these N views, which is further multiplied

u using cx

n=0 ce

by a factor of ρ, thereby mitigating the unprojected regions.
Then, the radius is calculated by Ru =

Zu/2
tan (ρ·fmin/2) .

Note that the parameters ∆h and ρ are adjustable and are
set to different values for occupancy-aware, volume-aware
and pixel-aware modules, as well as different camera con-
figurations, which means that the cylinder plane features are
slightly different for different modules and different camera
configureations.

Definition 1. The ordered composition operators γ(fa, fb)
are defined by the following equations:

γ(fa, fb) =

(cid:40)

fb,
fa,

fb ̸= 0
fb = 0

(4)

Figure 11 provides a schematic illustration of the ordered
composition operators applied to autonomous driving data.
A homogeneous point Xcy = (Ru, θ, z, 1)T ∈ R4
on the cylinder plane is represented in the Cartesian co-
ordinate system as (x, y, z, 1)T . Acquiring image fea-
tures for the i-th discrete points on the cylinder requires
projecting them back onto the camera pixel coordinates
uv ∈ R4. Using the normalized projected 2D coordi-
Xi
nates ˆXi
uv − 1) ∈ R2, we
uv − 1, 2yi
sample the corresponding i-th image feature Fi ∈ RDf eat
obtained by Radio-v2.5 [17] via bilinear interpolation to
uv ∈ RDf eat using
obtain the cylindrical point feature f i
uv = bilinear(Fi, ˆXi
f i

uv = (2xi

uv/zi

uv/zi

uv).

The features of Xcy are constructed via an ordered com-
position process which is governed by Equation (5) where
r(·, ·) is defined above. For i = 0, . . . , N − 2, we have:

f i+1
r− = γ(f i
f i+1
r+ = γ(f i+1, f i

r−, f i+1),
r+),

uv,

f 0
r− = f 0
r+ = f 0
f 0
uv

(5)

The ordered composition process is executed using
two distinct traversal orders: clockwise (+) and counter-
clockwise (−), as depicted in Figure 11. For any given
point on the Cylinder Plane, these two traversals indepen-
dently produce final feature vectors, denoted fr+ = f N −1
r+ ∈
∈ RDf eat , respectively. Ap-
RDf eat and fr− = f N −1
plying this process across the entire plane generates two
complete feature maps: F+
cy ∈
RDf eat×Hu×Wu .

cy ∈ RDf eat×Hu×Wu and F−

r−

10.2. Sampling in Cylinder Plane Feature Group

For any point Xo[; k] = (rk, θk, zk) within CPFG space
with a maximum radius of Rmax and a minimum radius
of Rmin, the geometric relationship is illustrated in Sec-
tion 10.2 and Section 10.2. Within the annular cylindri-
cal region bounded by a near radius Rmin and a far radius
Rmax, the normalized ratios for the radial component tk
and the normalized angular component sk are computed as

5

follows:

tk =

rk − Rmin
Rmax − Rmin

,

sk =

π − θk
2π

(6)

The normalization ratio for the height component pk is lin-
early dependent on the radial distance rk. This is because
the volume is a frustum, where the floor and ceiling heights
change linearly with the radius. Based on the principle of
similar triangles, we can derive pk as follows:

rk
Ru

=

Zcur
Zu

,

( Zcur

2 + zk)
Zcur

= 1 − pk

(7)

Substituting and rearranging the terms, we obtain:

camera viewpoint for each pixel in the image. This process
involves geometric transformations from pixel coordinates
to the world coordinate system.

First, we transform pixel coordinates (i, j) in the image
to normalized camera coordinates. Given the camera intrin-
sic matrix:

K =





fx
0
0



0
fy
0

cx
cy
1



(11)

where fx, fy represent the focal lengths in the x and y direc-
tions respectively, and (cx, cy) denotes the principal point
coordinates. For any pixel position (i, j) in the image, its
normalized coordinates (xc, yc, 1) in the camera coordinate
system can be computed as:

+

zk
Zcur

)

xc =

i − cx + 0.5
fx

,

yc =

j − cy + 0.5
fy

,

(8)

zc = 1 (12)

pk =1 −

( Zcur

2 + zk)
Zcur
zk
Zcur

=

=

1
2

−

= 1 − (

1
2
zkRu
Zurk

1
2

−

To obtain the final normalized coordinates for CPFG sam-

Figure 12. Proportional sampling in the radial, angular and vertical
directions.

The +0.5 offset is used to convert pixel coordinates from
the top-left origin to the pixel center, ensuring that rays em-
anate from the center of each pixel.

Next, we transform the direction vector dc = (xc, yc, 1)
from the camera coordinate system to the world coordinate
system. This transformation is achieved through the cam-
era’s rotation matrix R.

Given the camera extrinsic matrix (camera-to-world

transformation matrix):

Tc2w =

(cid:21)

(cid:20) R t
0T
1

(13)

where R is a 3 × 3 orthogonal rotation matrix and t is the
translation vector. The direction vector in the camera coor-
dinate system is transformed to the world coordinate system
as:







xc
yc
1

pling, the component ratios are rescaled from the [0, 1] in-
terval to the canonical range of [-1, 1]:

dw = R · dc = R ·



(14)

Xk
2(rk − rmin)
rmax − rmin

n = (2tk − 1, 2sk − 1, 2pk − 1)T
−θk
π

−2zkRu
Zur

− 1,

)T

,

= (

Then, we can obtain the occ feature of Xo[; k] using the
following equation:

(9)

Since the direction vector only represents direction, we typ-
ically normalize it to a unit vector:

d =

dw
∥dw∥

= (dx, dy, dz)T

(15)

occ = Trilinear(Focc, Xo[; k])
f k

(10)

Finally, for camera position p = (x0, y0, z0) and normal-
ized direction vector d, the ray can be parameterized as:

Performing the above operation on each point, we can ob-
tain Focc

cy for the occupancy grid O.

10.3. Sampling Background Feature on the Cylin-

der Plane Feature

In our cylindrical projection-based background rendering
method, we need to compute ray direction vectors from the

P(t) = p + td,

t ≥ 0

(16)

where parameter t represents the distance along the ray di-
rection. This parameterized ray equation will be used for
subsequent intersection calculations with the background
cylinder to determine the background texture sampling lo-
cation for each pixel.

6

1-tts1-sFarNearXY-1-ppFor a Cylinder Plane with radius Ru, the intersection
point P(t) = p + td must satisfy the following constraint:

(p + td)2

x + (p + td)2

y = R2
u

(17)

This can be rearranged into a linear equation with two vari-
ables:

t2(d2

x + d2

y) + 2t(x0dx + y0dy) + (x2

0 + y2

0 − R2

u) = 0 (18)

Solving for t, we get:

ˆt =

−(x0dx + y0dy)
x + d2
d2
y

(cid:113)

(x0dx + y0dy)2 − (d2

x + d2

y)(x2

0 + y2

0 − R2
u)

x + d2
d2
y

+

(19)

The intersection point is therefore given by the coordinates:

Pintersect = p + ˆt · d = (px, py, pz)T

(20)

To convert Cartesian coordinates to cylindrical coordinates,
use the following formulas:

the total number of CPFG planes, K, we identify the ad-
jacent planes enclosing the sampling point. Specifically,
the point is located between the CPFG planes with indices
⌊tk · K⌋ and ⌊tk · K⌋ + 1. Finally, we calculate the pre-
cise relative position of the point between these two planes,
which serves as the interpolation weight for subsequent op-
erations. For the projected feature tensor Fproj, which is
initialized with zeros, we assign values to the correspond-
ing positions according to Equation (24).

Fproj[⌊tk · K⌋, ⌊sk⌋, ⌊pk⌋] = (1 − qk) · f k
pix
Fproj[⌊tk · K⌋ + 1, ⌊sk⌋, ⌊pk⌋] = qk · f k
pix
qk = tk · K − ⌊tk · K⌋
where

(24)

Subsequently, this projected feature Fproj is flipped and
then added to both the clockwise and counter-clockwise
volume features (F+
cy), where CVproj is a convolu-
tion module:

cy and F−

cy = F+

F+
cy = F−

cy + CVproj(Fproj)
cy + CVproj(κ(Fproj))

F−

(25)

(cid:113)

α =

x + p2
p2
y,

θ = arctan(py/px),

z = pz

(21)

11. Data Preprocessing

To generate sampling points suitable for interpolation, the
cylindrical coordinates must be normalized. Since θ ∈
[−π, π), z ∈ [− Zu
2 ], the mapping to a normalized
space is performed as follows:

2 , Zu

u = −

θ
π

,

v =

−z
Zu

(22)

The normalized sampling coordinates for bilinear interpo-
lation are therefore given by:

Pintersect = (u, v)T

(23)

10.4. Pixel Projection Features

Drawing inspiration from the feature projection method in
Omni-Scene [56], we propose a novel projection paradigm
In contrast to Omni-Scene,
for the CPFG representation.
which projects pixel features directly onto TPV [20] planes,
our approach projects each pixel feature to its two near-
est neighboring CPFG planes based on its spatial location.
These projected features are then interpolated and fused us-
ing inverse distance weighting.

pix, denoted as pk

We transform the k-th pixel Gaussian centers with pixel
features f k
pixel, from the pixel branch into
the CPFG space. For any point Xk = (rk, θk, zk) within
CPFG space, we compute the normalized sampling coor-
dinates (tk, sk, pk) according to Equation (6) and Equa-
tion (8). Subsequently, using the radial component tk and

11.1. Generated Sky Masks for the nuScenes

Dataset

For precise sky segmentation, we employed the LISA
model by loading its pre-trained weights from the LISA-
13B-llama2-v1-explanatory version. LISA is an advanced
segmentation model fine-tuned from a Large Language
Model (LLM), with the key advantage of comprehending
natural language instructions. Accordingly, we utilized the
text prompt “sky” to guide the model in automatically iden-
tifying and segmenting the sky regions within the images.

Figure 13. Visualization of sky segmentation results from the
LISA model on the nuScenes dataset. Leveraging a language-
guided segmentation model, we achieved highly accurate sky seg-
mentation, even in challenging conditions such as complex and
low-light scenes.

Figure 13 illustrates a selection of visual results from
our sky segmentation process. As can be clearly observed,

7

the LISA model achieves excellent segmentation perfor-
mance even under challenging low-light conditions, such as
at night. Compared to conventional semantic segmentation
models like SegFormer [60], LISA demonstrates significant
advantages in both segmentation accuracy and robustness.
We applied this segmentation procedure to all RGB images
within the nuScenes dataset, encompassing both keyframes
(samples) and intermediate frames (sweeps).

11.2. Construction of a Custom nuScenes 3D Occu-

pancy Dataset

Referring to Wei et al. [57], we utilize a comprehen-
sive pipeline for generating dense 3D semantic occu-
pancy grids from nuScenes LiDAR sequences.
The
method begins by initializing scene parameters including
voxel size δv = 0.4, occupancy grid dimensions Ω =
[Lo, Ho, Wo] = [40, 200, 200], and point cloud range R =
[−40, −40, −3, 40, 40, 13]. For each scene,
the system
processes sequential LiDAR frames, extracting both static
background points and dynamic objects.

Keyframe processing involves several stages. First, static
points are aggregated across frames and transformed to a
consistent coordinate system. Dynamic objects are handled
through instance-centric point accumulation, where object
points from multiple frames are transformed to canonical
coordinates. The complete scene is reconstructed using
Poisson surface reconstruction with configurable depth pa-
rameters and density-based vertex filtering, generating a
watertight mesh M.

The mesh is then voxelized within the predefined spa-
tial bounds R, converting continuous surfaces into discrete
3D grids. Semantic labels are propagated to voxels through
nearest-neighbor matching using the Chamfer distance be-
tween voxel centers and annotated sparse points. Finally,
a denoising stage applies connected-component filtering to
remove small noise regions, 3D morphological operations
to smooth boundaries, and flood-fill algorithms to complete
internal cavities while preserving semantic consistency.

The pipeline efficiently handles large-scale driving
scenes through temporal aggregation of static elements and
object-centric processing of dynamic entities. Output oc-
cupancy grids preserve fine-grained scene structures with
accurate semantic labeling, suitable for downstream au-
tonomous driving perception tasks. Memory management
includes explicit garbage collection after scene processing
to maintain computational efficiency.

Figure 14 illustrates visualization examples from the Occ
dataset, which contains 17 semantic classes distinguished
by different colors. In our methodology, we merge all non-
air classes into a single foreground class, thereby simplify-
ing the original multi-class task into a binary classification
problem for supervision.

Figure 14. Visualization of nuScenes occupancy labels gener-
ated from semantic point cloud processing. Due to the limited
precision of real-world data acquisition and errors from seman-
tic point cloud processing, the occupancy representation in the
nuScenes dataset exhibits a considerable amount of noise artifacts
and sharp geometric features.

11.3. Construction of the Carla-Centric Dataset

We adopted and extended SEED4D [22], a synthetic data
generation system based on the CARLA simulator [8],
which is designed to create dynamic driving scenarios with
ego-inward views. To ensure our generated data fully aligns
with the format and specifications of the nuScenes bench-
mark dataset, we made three key modifications to the origi-
nal SEED4D system. First, we adjusted the camera config-
uration to match that of nuScenes, deploying five surround-
view cameras with a 70-degree Field of View (FoV) and
one rear-view camera with a 110-degree FoV. Second, we
enabled the rendering of the ego-vehicle, ensuring it is visi-
ble in both ego-inward perspectives. Third, we integrated an
additional occupancy grid generation module to synthesize
precise, scene-aligned occupancy labels, with its configura-
tion also adhering to the nuScenes standard.

Figure 15 illustrates a typical scene from our constructed
Carla-Centric dataset. Each scene consists of 6 input images
and 100 ego-inward images. For clarity, only a subset of
20 ego-inward images from this scene is presented in the
figure.

Figure 16 showcases the visualization of occupancy la-
In
bels from our self-developed Carla-Centric dataset.
contrast to datasets based on real-world sensor data like
nuScenes, our approach leverages the near-perfect ground

8

11.4. Selection of the Feature Extractor

To identify the optimal feature extractor, we conducted a
comparative analysis of several mainstream models as Fig-
ure 17 shows. Although the DINO series models (e.g., DI-
NOv2 [41]) demonstrate powerful feature extraction capa-
bilities, they are known to have certain issues, such as the
presence of artifacts in the feature maps generated by DI-
NOv2. Consequently, we focused our investigation on fine-
tuned variants of DINO [2], primarily examining FeatUp
[11] and FiT3D [64]. Specifically, FeatUp addresses the
low-resolution issue of the original DINO features, while
FiT3D is optimized for 3D Gaussian Splatting (3DGS)
scenes, making it more suitable for 3D tasks. Further-
more, for additional comparative visualization, we also uti-
lized features extracted by the open-source Radio-v2.5 [17]
model from NVIDIA as a supplementary baseline.

To assess the representation quality of different models,
we employed Principal Component Analysis (PCA) to vi-
sualize their feature maps. The analysis revealed that mod-
els fine-tuned with FiT3D, regardless of the backbone, pro-
duced overly smooth feature maps, potentially leading to a
loss of fine-grained details. Meanwhile, models fine-tuned
with FeatUp consistently exhibited severe artifacts and blur-
ring, which compromised feature reliability. In stark con-
trast, the Radio-v2.5 series demonstrated a superior capa-
bility in preserving feature details and maintaining strong
spatial consistency, an observation that aligns with the high
praise it received in Feat2GS [7]. Therefore, based on this
qualitative analysis and its clear advantages in feature qual-
ity, we ultimately selected Radio-v2.5-B as the feature ex-
tractor for our method.

12. Implement details

12.1. Overview of Evaluation Metrics

Peak Signal-to-Noise Ratio (PSNR). A widely used metric
for quantifying the reconstruction quality of lossy compres-
sion and generation tasks. It measures the ratio between the
maximum possible power of a signal and the power of cor-
rupting noise that affects its fidelity. For an 8-bit image with
a maximum possible pixel value of L = 255 and a size of
H × W , the PSNR between a ground-truth image I and a
reconstructed image ˆI is defined in decibels (dB) as:

PSNR(I, ˆI) = 10 · log10

(cid:33)

(cid:32)

L2
MSE(I, ˆI)

(26)

i=1

(cid:80)H

(cid:80)W

Where the Mean Squared Error (MSE) is calculated as
j=1(Iij − ˆIij)2. A higher PSNR
MSE(I, ˆI) = 1
HW
value indicates a lower level of error, signifying that the re-
constructed image is closer to the original. While simple
and computationally efficient, PSNR’s reliance on pixel-
wise differences means it may not always align perfectly
with human perceptual judgment of image quality.

Figure 15. A visualization example of a scene from the Carla-
Centric dataset. We present a set of six outward-looking images
from the ego vehicle, along with 20 images sampled from a larger
collection of 100 views that are uniformly distributed on a hemi-
sphere and oriented towards the scene center.

truth available from the CARLA simulation environment.
Benefiting from this high-fidelity ground truth, the resulting
aggregated occupancy grids exhibit significant smoothness
and spatial consistency, effectively mitigating the noise and
sparsity issues commonly found in real-world data.

Figure 16. The visualization of our proposed Carla-centric 3D
occupancy.
In stark contrast to the results from nuScenes, our
method generates a significantly smoother geometry that is free
from noise artifacts and topological holes.

9

InputEgo-InwardFigure 17. Comparative visualization of feature maps extracted by different backbones. Different families of feature extractors
demonstrate distinct characteristics, which in turn lead to a significant disparity in performance.

Structural Similarity Index Measure (SSIM). A percep-
tual metric designed to better approximate the human vi-
sual system’s assessment of image similarity. Unlike PSNR,
SSIM evaluates the degradation of quality as a change in
structural information. It compares two images, I and ˆI,
based on three components: luminance (l), contrast (c), and
structure (s). For two image patches x and y from I and ˆI
respectively, the SSIM is computed as:

SSIM(x, y) =

(2µxµy + c1)(2σxy + c2)
x + µ2

y + c1)(σ2

x + σ2

y + c2)

(µ2

(27)

Where µx, µy are the local means, σx, σy are the local stan-
dard deviations, and σxy is the cross-covariance. The con-
stants c1 = (k1L)2 and c2 = (k2L)2 are included to sta-
bilize the division. The final SSIM score is the mean of
the SSIM values computed over all local windows in the
image. The score ranges from -1 to 1, where 1 indicates
perfect structural similarity.
Learned Perceptual Image Patch Similarity (LPIPS).
Also known as “perceptual loss”,
it measures the dis-
tance between two images in a perceptually relevant feature
space. It more closely mirrors human perception of image
similarity than traditional metrics like PSNR and SSIM. To
compute LPIPS, two images, I and ˆI, are passed through
a pre-trained deep neural network (e.g., VGG or AlexNet).
The feature activations are extracted from multiple layers,
l. For each layer, the activations are unit-normalized in the
channel dimension (F l, ˆF l ∈ RHl×Wl×Cl ). The L2 dis-

tance is then computed, scaled by a learned weight vector
wl, and averaged over spatial dimensions (Hl, Wl):

LPIPS(I, ˆI) =

(cid:88)

l

1
HlWl

(cid:88)

h,w

∥wl ⊙ (F l

hw − ˆF l

hw)∥2

2 (28)

The final LPIPS score is the sum of distances across all con-
sidered layers. A lower LPIPS score signifies that the two
images are more similar from a perceptual standpoint, indi-
cating a higher-quality reconstruction.
Pearson Correlation Coefficient (PCC). A statistical mea-
sure that evaluates the linear relationship between two sets
of data. In the context of computer vision, it is often ap-
plied to depth map evaluation, where it assesses the corre-
lation between the predicted depth values and the ground-
truth depth values, irrespective of absolute scale and shift.
For a predicted depth map ˆD and a ground-truth depth map
D, the PCC is defined as the covariance of the two variables
divided by the product of their standard deviations:

PCC(D, ˆD) =

cov(D, ˆD)
σDσ ˆD

=

(cid:113)(cid:80)N

(cid:80)N

i=1(Di − µD)( ˆDi − µ ˆD)

i=1(Di − µD)2

(cid:113)(cid:80)N

i=1( ˆDi − µ ˆD)2

(29)

Where N is the total number of valid pixels, µD and µ ˆD
are the mean depth values, and σD and σ ˆD are their stan-
dard deviations. The PCC ranges from -1 to +1, where +1

10

FIT3D-CLIPFIT3D-MAEFIT3D-DeiT-IIIFIT3D-DINOv2FIT3D-DINOv2-regFeatUp-Resnet50FeatUp-DINOv2FeatUp-DINO16FeatUp-ViTRadio2.5-LRadio2.5-GRadio2.5-Bindicates a perfect positive linear correlation, 0 indicates no
linear correlation, and -1 indicates a perfect negative linear
correlation. For depth evaluation, a higher PCC value is
desirable.

12.2. A Brief Overview of The Baselines.

6Img-to-3D. We utilize the official
implementation of
6Img-to-3D1. Diverging from the original seed4d dataset
employed in their work, we construct a dataset that is fully
aligned with nuScenes. Please refer to Appendix A.6 for
detailed distinctions between these datasets. Additionally,
we integrate PCC evaluation metrics into the codebase to
facilitate comprehensive experimental comparisons.
Omni-Scene. We utilize the official repository2 of Omni-
Scene. For the Carla-Centric dataset, we adjust the compu-
tation of ray origins and direction vectors to accommodate
its distinct coordinate system. To align with the dataset res-
olution of nuScenes as used in Omni-Scene, we downsam-
pled the Carla-Centric input and target images by a factor of
four. For the experiments on nuScenes, we kept the settings
identical to theirs.

We assign the maximum depth value to sky regions, with
an associated confidence of 1.0. To maintain a rigorous and
fair evaluation, the rendered depth maps undergo a filtering
step at inference time: any depth value surpassing a prede-
fined threshold is subsequently set to zero, thereby ensuring
the consistency of the depth map in our model.
DrivingForward. We utilize the official repository3 of
DrivingForward. The original DrivingForward architecture
is designed to leverage contextual information from three
consecutive frames (t-1, t, t+1) to achieve high-quality re-
construction. For a fair comparison with our single-frame
approach, we adapted its single-frame (SF) variant for our
experiments. Furthermore, we addressed several underly-
ing issues within its codebase to ensure compatibility with
our dataset. A key modification was replacing its rendering
kernel to enable the accurate generation of depth maps, a
prerequisite for computing the Pearson Correlation Coeffi-
cient (PCC) metric.
Depthsplat & MVSplat & PixelSplat. We utilize the offi-
cial repositories of Depthsplat4, MVSplat5 and PixelSplat6.
For the Carla-Centric dataset, which provides ground-truth
(GT) depth maps, we directly utilize these for supervi-
sion, bypassing the need for pseudo-labels from models
like DepthAnything. To ensure the optimal performance
of baseline models that require specific input aspect ratios,
we maintain their original image resolutions during their re-
spective training and inference processes. For a fair and

1https://github.com/continental/6Img-to-3D
2https://github.com/WU-CVGL/Omni-Scene
3https://github.com/fangzhou2000/DrivingForward
4https://github.com/cvg/depthsplat
5https://github.com/donydchen/mvsplat
6https://github.com/dcharatan/pixelsplat

consistent evaluation, the final outputs from all methods
are rendered to a common resolution matching that of our
model before comparison.

SplatterImage. We utilize the official repository7 of
SplatterImage. We observe that the baseline model suf-
fers from significant training instability when applied to our
dataset. The training process is prone to divergence, often
collapsing after approximately 3,000 iterations. This insta-
bility is highly sensitive to the random initialization seed,
frequently resulting in catastrophic performance with PSNR
values below 10. To establish a meaningful benchmark for
comparison, we conduct an extensive search across dozens
of random seeds and report the results from the most suc-
cessful run.

12.3. Detailed Architecture of Our Model

Table 5 and Table 6 provide a detailed breakdown of our
model’s architecture, including the parameters for each per-
ception branch, the configurations of the Cylinder Plane
and CPFG modules, and key training hyperparameters. We
trained our model on 8 NVIDIA L40S GPUs for approxi-
mately 2 days for occupancy prediction and 5 days for re-
construction. The training process required about 32 GB of
GPU memory per device.

We employ Radio-V2.5 [17] as the 2D image encoder,
which performs 16x downsampling to transform an input
image of size 3x896x1600 (4x upsample to the original im-
age) into a 768x56x100 feature map. These features are
then used to construct a Cylinder Plane Feature by inter-
polating information from six source views into a 56x512
feature map, yielding a 768x56x512 feature volume with
its Field of View (FOV) coefficients set to ρo, ρv, ρp and
height offsets set to ∆ho, ∆hv, ∆hp. For the volume-based
module, the feature is processed by XNet, a U-Net-based
network. Each encoder block contains two ResNet blocks
and two ema attention modules, and each decoder block
includes three corresponding blocks, with channel dimen-
sions of 432, 624, and 624. XNet outputs two feature vec-
tors of lengths 432 and 144, which are used for the construc-
tion of the Geometry CPFG and Appearance CPFG. Specif-
ically, the 432-dimensional appearance feature is structured
into an appearance CPFG of 48 equidistant cylindrical bins,
each with a feature length of 36, while the 144-dimensional
geometry feature is processed into a 12-dimensional Geom-
etry CPFG. The YNet, which handles occlusion and pixel-
level information, shares a similar architecture but with dif-
ferent feature dimensions as detailed in Table 5 and Ta-
ble 6. The ZNet comprises three ResNet blocks with an
upsample module followed by synthesis blocks with pro-
gressively decreasing feature lengths and finally synthe-
sizing an RGB image. Each network has its correspond-
ing decoders to form occupancy, BEV, geometry, and tex-

7https://github.com/szymanowiczs/splatter-image

11

ture. We formulate occupancy prediction as a binary
classification task to distinguish between occupied and free
space, rather than predicting semantic labels. The module
is trained with a composite loss Locc from Equation (30),
combining semantic (Lsem
scal), and cross-
entropy (Lce) losses from MonoScene [1] with a BEV loss
(Lbev) from FastOcc [18]. The ground-truth labels P3D and
P2D are generated as described in Section 11. The terms
λsem, λgeo, λce, λbev are weights for each loss component.

scal), geometric (Lgeo

scal( ˆP3D, P3D)
scal( ˆP3D, P3D)
+λceLce( ˆP3D, P3D) + λbevLbev( ˆP2D, P2D)

Locc = λsemLsem
+λgeoLgeo

(30)

The overall optimization objective of our model is com-
posed of several loss components: an image reconstruc-
1(ˆI, I), a perceptual similarity loss Llpips(ˆI, I),
tion loss LI
an L1 loss for the sky mask Lsky( ˆAf g, Af g), and both
L1 and Pearson depth losses refer to [61] for the depth
( ˆDf g, Df g), Lpear( ˆDf g, Df g), as formulated
map Ldepth
1
in Equation (31). The ground truth for the depth map
is generated by the Metric3D-v2 [19], while that for the
sky mask is obtained from the LISA [24] as described in
Section 11. The terms λI , λlpips, λsky, λdepth, λpear are
weights for each loss component.

Ltotal = λI LI
+λskyLsky + λdepthLdepth

1 + λlpipsLlpips
+ λpearLpear

1

(31)

12

Table 5. Model architecture and training specifications of our model on nuScenes.

(a) Network Architecture
2D Image Encoder backbone

Out resolution

Radio-v2.5 [17]
768 × 56 × 100

Cylinder Plane

resolution Df eat × Hu × Wu
#ρo, ρv, ρp, ∆ho, ∆hv, ∆hp

768 × 56 × 512
0.9, 0.98, 0.98,0.0,0.4,0.4

Occupancy-Aware

# blocks per resolution
# downsample dims
# upsample dims
# out dims

Occupancy-CPFG # CPFG planes num K

# CPFG planes dims Docc

Volume-Aware

Volume-CPFG

Pixel-Aware

Background

Occ Decoder

BEV Decoder

Pixel Decoder

Volume Decoder

# blocks per resolution
# downsample dims
# upsample dims
# texture out dims
# geometry out dims
# CPFG planes num K
# CPFG planes dims Dgeo, Dapp

# Upsampling factor ki, ko
# Upsample output dim Dpix
# blocks per resolution
# downsample dims
# upsample dims
# out dims

# block dims
# block dims after ray cast
# target resolution Ht, Wt

# MLP layers
# MLP input dims
# MLP width
# MLP output dims
# MLP layers
# MLP input dims
# MLP width
# MLP output dims

# groupnorm channel
# groupnorm groups
# MLP layers
# MLP input dims
# MLP width
# MLP output dims
# Gaussians per pixel Gp

# MLP layers
# MLP input dims
# MLP width
# MLP output dims
# Gaussians per voxel Gv

2
384, 576, 576
576, 576, 384
384
48
8

2
432, 624, 624
624, 624, 432
432
144
48
12,36

4,1
128
1
128, 256, 512, 512
512, 512, 256. 128
128

24, 24, 24
24, 12, 6, 3
224,400

4
8
4
4
3
128
64
2

128
32
1
128
None
14
1

3
48
96
42
3

(b) Hyperparameters

Loss Weights

# λsem, λgeo, λce, λbev
# λ1, λlpips, λsky, λdepth, λpear 1.0, 0.05, 0.5, 0.01, 0.01

0.02, 0.02, 0.1, 0.1

Training Details

learning rate scheduler
# iterations
# learning rate
optimizer
# beta1, beta2
# weight decay
# warm-up
# gradient clip

Cosine
100,000
1e-4
AdamW [34]
0.9, 0.999
0.01
1000
1.0

13

Table 6. Model architecture and training specifications of our model on Carla-Centric.

(a) Network Architecture
2D Image Encoder backbone

Out resolution

Radio-v2.5 [17]
768 × 56 × 100

Cylinder Plane

resolution Df eat × Hu × Wu
#ρo, ρv, ρp, ∆ho, ∆hv, ∆hp

768 × 56 × 512
0.9, 1.6, 1.6,0.0,0.0,0.0

Volume-Aware

Volume-CPFG

Occupancy-Aware

# blocks per resolution
# downsample dims
# upsample dims
# texture out dims
# geometry out dims
# CPFG planes num
# CPFG planes dims Dgeo, Dapp

# blocks per resolution
# downsample dims
# upsample dims
# out dims

Occupancy-CPFG # CPFG planes num K

# CPFG planes dims Docc

Pixel-Aware

Background

Occ Decoder

BEV Decoder

Pixel Decoder

Volume Decoder

# Upsampling factor ki, ko
# Upsample output dim Dpix
# blocks per resolution
# downsample dims
# upsample dims
# out dims

# block dims
# block dims after ray cast
# target resolution Ht, Wt

# MLP layers
# MLP input dims
# MLP width
# MLP output dims
# MLP layers
# MLP input dims
# MLP width
# MLP output dims

# groupnorm channel
# groupnorm groups
# MLP layers
# MLP input dims
# MLP width
# MLP output dims
# Gaussians per pixel Gp

# MLP layers
# tex MLP input dims
# geo MLP input dims
# MLP width
# tex MLP output dims
# geo MLP output dims
# Gaussians per voxel Gv

2
432, 624, 624
624, 624, 432
432
144
48
12,36

2
384, 576, 576
576, 576, 384
384
48
8

2,2
24
2
48, 48, 48
48, 48, 48
48

24, 24, 24
24, 12, 6, 3
150,200

4
8
4
4
3
128
64
2

24
6
4
24
24
14
1

8
48
12
64
33
9
3

(b) Hyperparameters

Loss Weights

# λsem, λgeo, λce, λbev
# λ1, λlpips, λsky, λdepth, λpear 1.0, 0.05, 0.5, 0.01, 0.01

0.02, 0.02, 0.1, 0.1

Training Details

learning rate scheduler
# iterations
# learning rate
optimizer
# beta1, beta2
# weight decay
# warm-up
# gradient clip

Cosine
100,000
1e-4
AdamW [34]
0.9, 0.999
0.01
1000
1.0

14

13. More Experimental Results

13.1. Efficiency Analysis

We compare the performance of different feed-forward
models for autonomous driving in terms of inference speed
and GPU memory consumption. As shown in Table 7, while
the inference speed of our proposed model is marginally
slower than that of existing methods, it remains within
an acceptable range. Furthermore, the model has a low
VRAM footprint, allowing it to be readily deployed on
consumer-grade graphics cards.
Importantly, our model
achieves state-of-the-art performance in both visual quality
and depth estimation, and it exhibits excellent compatibil-
ity. Therefore, the slower inference speed is a reasonable
trade-off for these superior performance metrics.

Table 7. Efficiency comparison on the nuScenes dataset.

Figure 18. PSNR on the nuScenes dataset for models trained from
scratch with varying hyperparameters.

FPS↑ Mem.↓ PSNR↑ SSIM↑ PCC ↑ Compatible

Method
6Img-to-3D 2.63 15.65 20.74 0.560 0.570
24.11 0.734 0.816
8.34
Omin-Scene
2.5
24.97 0.750 0.887
9.81
XYZCylinder 2.1

×
×
✓

Table 8. Ablation of Feature Extractor.

PSNR↑ SSIM↑ LPIPS↓ PCC ↑
Extractor
0.242 0.878
24.34 0.732
DINOv2-vitb14
0.230 0.884
24.53 0.747
DINOv3-vitb16
0.233 0.887
FIT3D-MAE
24.81 0.741
0.231 0.887
Radio-v2.5b (ours) 24.97 0.750

13.2. Ablation of Feature Extractor

We compare our model’s performance on the nuScenes
dataset using different feature extractors. We selected the
base versions of the most common feature extractors, such
as DINOv2 [41], DINOv3 [46], FIT3D [64] and Radio-v2.5
[17], all of which have comparable parameter counts. The
results in Table 8 demonstrate the robust performance of
Radio-v2.5. The DINO series of models were slightly out-
performed by Radio and FIT3D. We attribute this to the
fact that FIT3D fine-tunes its feature extractor on 3D data,
whereas Radio distills knowledge from multiple extractors,
yielding a knowledge space that is either more expansive
or better aligned with 3D representations. DINOv3 outper-
forms DINOv2 as it was trained on a more extensive dataset.

13.3. Hyperparameters Searching

We conduct an ablation study to analyze the impact of
two critical hyperparameters on reconstruction quality: the
number of CPFG feature groups, K, and the number of pre-
dicted Gaussians per voxel in the volume-aware branch, Gv.
We evaluated combinations of K from 36, 48, 60 and Gv

Figure 19. PSNR on the Carla-Centric dataset for models trained
from scratch with varying hyperparameters.

from 1, 2, 3, resulting in nine experimental configurations
per dataset.

As shown in Figure 18 and Figure 19, on the nuScenes
dataset, the model achieves its best PSNR with the config-
uration (K = 48, Gv = 3). The PSNR is notably sensi-
tive to the value of Gv; performance improves as Gv in-
creases. This is because models trained on nuScenes are
challenged by high-frequency texture details, which cause
the pixel branch to produce holes or voids. This, in turn,
requires the volumetric representation branch to fill these
voids as much as possible. A smaller Gv value weakens
this gap-filling capability, leading to lower performance.

In contrast, for the Carla-Centric dataset,

the model
demonstrates greater sensitivity to the value of K. This
stems from its ego-inward setting, which demands high
fidelity across all parts of the scene, unlike the limited
forward-facing perspective. This makes the volumetric rep-

15

3236404448525660640123424.0124.1624.2824.7124.9224.9724.4624.6824.65GvK3236404448525660640123417.6117.5817.6318.3818.3718.418.2818.4218.35NvKTable 9. Quantitative comparison of our model against the baselines. The best, second-best, and third-best results are marked with
corresponding cell colors, reflecting nuanced performance across different metrics.

Carla-Centric

nuScenes

K Gv
1
36
2
36
3
36
1
48
2
48
3
48
1
60
2
60
3
60

PSNR↑
17.61
17.58
17.63
18.38
18.37
18.40
18.28
18.42
18.35

LPIPS↓
0.448
0.451
0.449
0.362
0.364
0.359
0.375
0.368
0.371

SSIM↑
0.582
0.579
0.581
0.619
0.620
0.622
0.611
0.616
0.615

PCC↑
0.796
0.794
0.795
0.818
0.819
0.817
0.809
0.814
0.812

PSNR↑
24.01
24.16
24.28
24.71
24.92
24.97
24.46
24.68
24.65

LPIPS↓
0.275
0.268
0.262
0.250
0.244
0.231
0.255
0.246
0.237

SSIM↑
0.705
0.712
0.719
0.733
0.755
0.750
0.729
0.746
0.742

PCC↑
0.853
0.859
0.866
0.871
0.889
0.887
0.868
0.880
0.875

Figure 20. Visualization of occupancy prediction results on the nuScenes dataset. We present visualizations of the features from our
BEV branch. In contrast to the Ground Truth, the predicted occupancy exhibits superior smoothness. We attribute this improvement to the
strong generalization capability of our feedforward architecture, which enhances the model’s robustness against inherent noise within the
dataset. The BEV feature maps also demonstrate strong semantic discriminability, particularly for the “tree” category.

resentation dominant. Consequently, a small K leads to low
field resolution and thus an inaccurate volumetric represen-
tation. Conversely, while a larger K might improve per-
formance, it comes at the cost of significantly higher GPU
memory consumption.

Taking into account the performance on both datasets,
the frequency of peak performance occurrences in the ab-
lation table, and the inherent trade-offs, we select K =
48, Gv = 3 as our optimal configuration.

13.4. Visualization of the Prediction Results from

the Occupancy-Aware Module

Figure 20 visualizes the results from the occupancy-aware
(occ-aware) branch of our model. This branch takes six-

view images as input and outputs a classification score for
each voxel in the 3D space. A voxel is classified as occupied
if its occupancy score surpasses its “air” score.

Compared with the ground truth (GT) occupancy, the ge-
ometry predicted by our model is considerably smoother
and more regular. This is attributed to the model’s strong
generalization capability, which effectively filters out the
significant noise present in the GT labels. This effect is
particularly evident in the geometry of “trees”. Due to the
high uncertainty inherent in the complex structure of dense
branches and leaves, the model tends to learn and predict
a smooth, “averaged” overall geometry, rather than a fine-
grained structure with numerous internal voids. Further-
more, we also present the Bird’s-Eye-View (BEV) feature

16

gliDFYawPQNLPred OccGT OccBEV FeatGT BEVInputFigure 21. Qualitative results on sample frames from the nuScenes dataset. As demonstrated, the model produces high-fidelity
predictions, where the BEV features exhibit clear semantic discriminability. This is evident in the distinct separation between classes such
as “wall” and “drivable surface”.

Table 10. Summary of camera configurations for common autonomous driving datasets.

Dataset

nuScenes
Waymo
Pandaset
ONCE
Argoverse

Number of cameras

Coverage

Horizontal Field of View

6 ring cameras
5 ring cameras
6 ring cameras
6 ring cameras + 1 wide-angle camera
7 ring cameras + 2 stereo cameras

=360°
>180°
=360°
=360°
=360°

70°,70°,70°,110°,70°,70°
50°,50°,50°,50°,50°
50°,107°,107°,107°,107°,107°
90°,90°,90°,90°,90°,90°
69°,69°,69°,69°,69°,69°,69°

that our model has successfully learned a common and ro-
bust feature representation for the tree category.

Table 11. UCCM Parameter Settings for Zero-shot Generalization
on Other Autonomous Driving Datasets.

UCCM parameters

Dataset
nuScenes
Waymo
Pandaset
ONCE
Argoverse

ρo
0.90
1.20
2.00
1.80
0.09

∆ho
0.00
0.00
0.00
0.00
0.00

ρv
0.98
0.98
1.60
1.00
0.98

∆hv
0.40
0.40
0.00
0.50
0.00

ρp
0.98
0.98
1.60
1.00
0.98

∆hp
0.40
0.40
0.00
0.50
0.00

Figure 21 visualizes the occupancy-branch predictions
trained on Carla-Centric synthetic data. Thanks to the ab-
sence of sensor noise in simulation, the occupancy labels
are highly accurate, and the scenes are less complex than
those in real-world nuScenes. Consequently, the model

Figure 22. Processing method for Waymo cameras. Symmetric
virtual cameras are constructed to complete unseen views and en-
sure pixel-level continuity. This process allows models trained on
nuScenes to generalize directly to the Waymo dataset.

map from this branch. As can be clearly observed, the fea-
ture response in the regions corresponding to trees is highly
prominent and exhibits a consistent color. This indicates

17

gliDFYawPQNLPred OccGT OccBEV FeatGT BEVInputgliDFYawPQNLgliDFYawPQNLgliDFYawPQNLgliDFYawPQNLNuscenes CameraWaymoCameraMirrorCenter MirrorSymmetricCameraOriginalCameraOur ModelTrainingInferenceachieves superior predictive performance.

13.5. More Visualization of Models Trained on

Carla-Centric

Figure 23 presents additional qualitative results on the
Carla-centric dataset to further demonstrate the superiority
of our method. Our model not only synthesizes novel-view
images with richer high-frequency details but also produces
depth maps that more accurately align with the ground truth.
In stark contrast, the baseline methods suffer from notice-
able blurring artifacts and significant voids (holes) in their
rendered images and depth estimations.

13.6. More Visualization of Models Trained on

nuScenes

As visualized in Figure 24, our model demonstrates a
remarkable ability to reconstruct scenes with both high
photometric realism and strong geometric integrity on the
nuScenes dataset. In comparison, baseline methods fail on
both fronts, suffering from a range of issues such as blurred
textures, color shifts, distorted geometry, and unreliable
depth. Our approach, conversely, excels in all these aspects,
producing sharp textures, accurate colors, and a structurally
sound 3D representation, as confirmed by its highly accu-
rate depth maps.

13.7. More Zero-shot Visualization

We use the model trained on nuScenes to test its zero-shot
capability on the Waymo dataset.
It is worth noting that
nuScenes employs a 360-degree surround-view setup with
a total of six cameras: five with a 70-degree Field of View
(FOV) and one rear camera with a 110-degree FOV. All six
cameras share the same resolution. In contrast, the Waymo
dataset has only five cameras, covering a scene of slightly
more than 180 degrees, and there are resolution differences
between the cameras. The Pandaset and ONCE datasets are
similar to nuScenes, both featuring six cameras and a 360-
degree view, but their camera intrinsics differ. The Argo-
verse dataset contains seven cameras, also covering a 360-
degree scene. The camera configurations for these datasets
are summarized in Table 10.

We conduct our experiments using only the images cap-
tured by the surround-view cameras and modify the rele-
vant parameters of UCCM for each dataset, as shown in Ta-
ble 11. Special handling is required for the Waymo dataset
due to the severe lack of viewing angles.

For the Waymo dataset, we adopt the processing method
illustrated in Figure 22. Specifically, we mirror the front,
front-left, and front-right cameras across a plane to the rear
of the vehicle, thereby constructing three symmetric virtual
cameras. The images for these virtual cameras are mirrored
versions of the forward-facing ones. For the side cameras,
we horizontally flip their images along the vertical center-

18

line to create virtual side cameras. This process results in
an 8-camera configuration including the virtual cameras,
whose collective views are seamlessly connected from left
to right. Figure 25 and Figure 26 showcase the strong cam-
era adaptability of our model with additional zero-shot re-
sults on the Waymo, Pandaset, and Argoverse datasets.

By design, the UCCM is inherently compatible with
panoramic image inputs. We validated this capability us-
ing a selection of images sourced from Polyhaven and other
panoramic imagery websites, with the results illustrated in
the figure. For supplementary validation, we also captured
images using game engines (Genshin Impact and Star Rail)
and a smartphone camera, and subsequently stitched them
into panoramic images using the PTGUI tool [40].

14. More Application Results

14.1. Integrate with Generative Models

As a model designed for lifting 2D driving scenes to 3D,
our approach exhibits a natural compatibility with 2D gen-
erative models. To demonstrate this, we have selected
MagicDrive-V2 [13], a classic model in driving scene video
generation, to enable the generation of 3D driving scenes
from text prompts.

As illustrated in Figure 27, our model can serve as a pow-
erful interface for state-of-the-art 2D generative models. We
demonstrate this by integrating it with MagicDrive-V2 for
text-to-3D driving scene generation. In this workflow, our
model is tasked with establishing a robust and geometri-
cally accurate 3D scene structure, which MagicDrive-V2
then “paints” with photorealistic textures guided by a text
prompt. This synergy highlights that our method effectively
bridges the gap from 2D generation to 3D-consistent scene
creation, empowering existing models with strong 3D con-
trol.

To further enhance the controllability of our generation
process, we demonstrate that our model can be seamlessly
integrated with layout-based generative models. We chose
SyntheOcc [27], a voxel-conditioned scene generator, and
fine-tuned our model to incorporate its Gaussian-rendered
semantic occupancy as an additional control signal. This
hybrid approach enables a powerful decoupling of control:
users can define the high-level artistic style and global at-
tributes via a text prompt, while simultaneously dictating
the precise spatial layout of scene elements (e.g., vehicles,
roads) through the semantic map. As shown in Figure 28
and Figure 29, this dual-guidance mechanism yields highly
controllable results that adhere to both textual and structural
constraints.

Figure 23. Qualitative results on the Carla-Centric dataset. Our model demonstrates superior performance in generating both photo-
realistic imagery and accurate geometry. It produces images with significantly sharper texture details and concurrently estimates highly
accurate depth maps. Notably, our method effectively eliminates the blurring artifacts and voids (holes) that commonly plague other ap-
proaches, resulting in visually clean and structurally complete scene representations.

19

gliDFYawPQNLOursDepthSplatDrivingForward6Img-to-3DOmni-ScenePixelSplatGTInputNovel ViewInputNovel ViewInputNovel ViewInputNovel ViewFigure 24. The visualization results on the nuScenes dataset. Our model achieves smaller photometric error and superior geometric
representation. Particularly for high-frequency details like fences, our model renders fine textures without significant distortion. Further-
more, our model is less prone to artifacts and demonstrates better clarity on certain textures, such as text. Additionally, thanks to our
sky-decoupled representation, we obtain a more complete geometry. In contrast, baseline methods tend to incorrectly learn distant, detailed
objects into the sky’s depth.

20

Figure 25. More zero-shot visualization results. The model trained on nuScenes generalizes well to other datasets.

21

Figure 26. A comparison of our model’s performance against the baselines under a zero-shot setting. Our model demonstrates
a superior advantage in maintaining geometric accuracy. Due to their inherent model designs, 6img-to-3D and Omni-Scene cannot be
directly transferred to driving datasets with a different number of cameras. Although the architecture of Omni-Scene-V, a variant of Omni-
Scene, is aligned with the new dataset, it still fails to achieve effective compatibility.

22

Figure 27. Application cases 1: Combining our model with advanced driving scene generators with text prompts.

23

gliDFYawPQNLA driving scene image at boston-seaport. Rain, industrial, turn right, turn right, parked cars.gliDFYawPQNLgliDFYawPQNLA driving scene image at singapore-onenorth. Overtake parked car, parked bicycle.gliDFYawPQNLgliDFYawPQNLFigure 28. Application cases 2: Combining our model with advanced driving scene generators with text prompts and occupancy condi-
tions.

24

gliDFYawPQNLcyberpunkcityscape atnight, heavy rain, futuristic autonomous vehicledriving through a dense urban canyon, wet asphalt reflecting neon signs,massive holographic advertisements glowing, flying cars (spinners) in thesky, towering skyscrapers, blue and magenta lighting, atmospheric haze,sci-fi, blade runner aestheticgliDFYawPQNLgliDFYawPQNLblizzard conditions on a remote country road during daytime, driver'spoint of view, extremelyheavy snowfall, near-whiteout with very lowvisibility, road is barely visible, tire tracks in the deep snow, pinetrees on the roadside heavily laden with snow, bright, flat, overcastlightinggliDFYawPQNLgliDFYawPQNLFigure 29. Generalization Across Diverse Texture Domains. We fine-tune SyntheOcc on SDXL to ensure superior style control.

25

Figure 30. Visualization results with panoramic images as input.

26

