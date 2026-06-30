5
2
0
2

c
e
D
1
2

]

V
C
.
s
c
[

5
v
1
0
5
4
1
.
7
0
5
2
:
v
i
X
r
a

Advances in Feed-Forward 3D Reconstruction
and View Synthesis: A Survey

Jiahui Zhang1∗, Yuelei Li2∗, Anpei Chen3,4, Muyu Xu1, Kunhao Liu1, Jianyuan Wang5, Xiao-Xiao Long6,7,
Hanxue Liang8, Zexiang Xu9, Hao Su4, Christian Theobalt10, Christian Rupprecht5, Andrea Vedaldi5,
Kaichen Zhou11,12, Hanspeter Pfister11, Paul Pu Liang12, Shijian Lu1†, Fangneng Zhan11,12

1NTU, 2Caltech, 3Westlake University, 4UCSD, 5University of Oxford, 6Nanjing University, 7HKU,
8University of Cambridge, 9Hillbot, 10MPI for Informatics, 11Harvard University, 12MIT

Figure 1: This survey discusses various feed-forward 3D reconstruction and novel view synthesis methods. Images are from [WLC∗24a,
WCK∗25, WZH∗25, LCR24, CLTS24, LRM∗24, JJT∗25, YXY∗24, SZS∗25, HZG∗23, LZW∗24a, SCZ∗23, DTX∗25, MLC25, ZSZ∗25].

Abstract
3D reconstruction and view synthesis are foundational problems in computer vision, graphics, and immersive technologies
such as augmented reality (AR), virtual reality (VR), and digital twins. Traditional methods rely on computationally intensive
iterative optimization in a complex chain, limiting their applicability in real-world scenarios. Recent advances in feed-forward
approaches, driven by deep learning, have revolutionized this field by enabling fast and generalizable 3D reconstruction and
view synthesis. This survey offers a comprehensive review of feed-forward techniques for 3D reconstruction and view synthe-
sis, with a taxonomy according to the underlying representation architectures including point cloud, 3D Gaussian Splatting
(3DGS), Neural Radiance Fields (NeRF), etc. We examine key tasks such as pose-free reconstruction, dynamic 3D reconstruc-
tion, and 3D-aware image and video synthesis, highlighting their applications in digital humans, SLAM, robotics, and beyond.
In addition, we review commonly used datasets with detailed statistics, along with evaluation protocols for various downstream
tasks. We conclude by discussing open research challenges and promising directions for future work, emphasizing the potential
of feed-forward approaches to advance the state of the art in 3D vision. The project page is available at Feed-Forward-3D.

CCS Concepts
• Computing methodologies → Computer vision; Rendering;

∗ Equal contribution.

† Corresponding author.

Continuous ReconstructionTwo-ViewReconstructionMultiple-ViewReconstructionImageMatchingStatic3DGSNVSw/o3DInductiveBiasNeRFGenerationVideoDiffusionforNVSDynamic3DGS3DGSGenerationMeshGenerationImageDiffusionforNVSLarge-ScaleReconstructionRoboticApplicationsSLAM 
 
 
 
 
 
2

J. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

1. Introduction

3D reconstruction and rendering are long-standing and central chal-
lenges in computer vision and computer graphics. They enable
a wide range of applications, from digital content creation, aug-
mented reality, and virtual reality to robotics, autonomous systems,
and digital twins. Traditionally, high-quality 3D reconstruction and
view synthesis have relied on optimization-based pipelines such
as Structure-from-Motion (SfM) [SF16] and 3D Gaussian Splat-
ting [KKLD23]. However, these methods typically require per-
scene optimization, converge slowly, and rely on dense multiview
inputs, limiting their practicality in real-world scenarios. In light of
this, feed-forward methods have emerged as an important research
line in 3D vision.

Feed-forward models are learning-based methods that infer out-
puts, such as 3D geometry or novel views, in a single forward pass
of a neural network, without requiring per-scene iterative optimiza-
tion in classical methods. Early examples include cost-volume-
based Multi-View Stereo [YLL∗18] and layered representations
such as multiplane images (MPI) [ZTF∗18], which demonstrate
the potential of learning-based inference over per-scene optimiza-
tion. In recent years, fueled by breakthroughs in deep learning and
neural representations, feed-forward methods [FSG17, WZX∗16,
YYTK21] have emerged as a transformative alternative in 3D re-
construction and view synthesis. By learning from large scale data,
these models enable orders of magnitude faster inference and better
generalization compared to classical optimization methods. Their
ability to produce predictions in real time makes them particu-
larly attractive for time-sensitive and scalable applications, such as
robotic perception and interactive 3D asset creation.

This survey focuses on feed-forward methods developed primar-
ily after the emergence of neural radiance fields (NeRF) [MST∗21]
in 2020, which catalyzed a rapid evolution in feed-forward ap-
proaches, as shown in Fig. 2. We present a comprehensive review
of feed-forward methods for 3D reconstruction and view synthe-
sis, with an emphasis on the scene representations, core architec-
tures, and downstream applications that define this fast-evolving
area. Specifically, we systematically categorize existing approaches
based on their underlying scene representations, which determine
how 3D structure and appearance are modeled and rendered. In
this way, we identify five major categories: 1) models built on
Neural Radiance Fields (NeRF) [MST∗21], which leverage vol-
umetric rendering through learned radiance fields; 2) pointmap-
based approaches [WLC∗24a], which operate on pixel-aligned
3D pointmaps; 3) 3D Gaussian Splatting (3DGS)-based mod-
els [KKLD23], which use rasterizable Gaussian primitives for fast
and efficient rendering; 4) methods based on other 3D representa-
tions like mesh, occupancy and signed distance function (SDF);
and 5) 3D-free models, which leverage deep neural networks to
synthesize views directly without an explicit 3D representation. For
each category, we provide an in-depth analysis of representative
and state-of-the-art methods, highlighting their core architectural
designs and feature representations.

We also highlight several high-impact 3D vision applications
enabled by feed-forward methods, as illustrated in Fig. 1. These
methods offer scalable, fast, and generalizable solutions across do-
mains, supporting tasks such as multi-view 3D reconstruction, dy-

Figure 2: Timeline of representative feed-forward works catego-
rized by methods.

namic 3D Gaussian Splatting, and diffusion-based view synthesis.
Beyond reconstruction and view synthesis, they also advance image
matching, 3D-aware segmentation, and optical flow estimation. In
the broader context of robotics and SLAM, feed-forward models
enable efficient real-time scene understanding and tracking, while
in digital humans, they support generalizable avatar reconstruction
from sparse inputs.

To facilitate future research, we review widely used benchmark
datasets and evaluation protocols for feed-forward 3D reconstruc-
tion and view synthesis. These datasets cover synthetic and real-
world scenes across objects, indoor and outdoor environments, and
static or dynamic settings, with varying levels of annotation such as
RGB, depth, LiDAR, and optical flow. We also summarize standard
evaluation metrics for assessing image quality, geometry accuracy,
camera pose estimation, and other relevant tasks. Together, these
benchmarks and metrics provide essential foundations for compar-
ing methods and driving progress toward more generalizable, accu-
rate, and robust feed-forward 3D models.

Despite impressive progress, feed-forward models still face ma-
jor challenges, including limited modality diversity in datasets,
poor generalization in free-viewpoint synthesis, and the high com-
putational cost of long-context processing. Addressing these chal-
lenges will require advances in efficient architectures and scal-
able datasets. Finally, we conclude with the societal impact of this
method, highlighting the importance of responsible deployment
and transparent modeling practices.

2. Methods

We broadly categorize the feed-forward 3D reconstruction and
view synthesis methods into five categories based on their under-

DUSt3RCVPR2024Easi3RICCV2025Fast3RCVPR2025CUT3RCVPR2025MonST3RICLR2025Splatter ImageCVPR2024MVSplatECCV2024LGMECCV2024PixelSplatCVPR2024PixelNerfCVPR2021NopoSplatICLR2025MVSNeRFICCV2021LRMICLR2024IBRNetCVPR2021NeuRayCVPR2022WaveNeRFICCV2023RenderDiffusionCVPR2023MeshFormerNeurIPS2024Shape-EarXiv2023SRTCVPR2022OSRTNeurIPS2022RUSTCVPR2023LVSMICLR2025CAT4DCVPR202520212022202320242025VGGTCVPR2025MegaSaMCVPR2025SLAM3RCVPR2025Zero123ICCV2023GeoNeRFCVPR2022More to come...J. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

3

lying representation: NeRF models (Sec. 2.1), Pointmap models
(Sec. 2.2), 3DGS models (Sec. 2.3), models employing other com-
mon representations (e.g., mesh, occupancy, SDFs in Sec. 2.4), and
3D-free models (Sec. 2.5).

2.1. NeRF
Neural radiance fields (NeRF) [MST∗21] have recently gained sig-
nificant attention for high-quality novel view synthesis using vol-
umetric scene representations and differentiable volume rendering.
By leveraging MLPs, NeRF reconstructs 3D scenes from multi-
view 2D images, enabling the generation of novel views with excel-
lent multiview consistency. However, a major limitation of NeRF is
its requirement for per-scene optimization, so it cannot generalize
to unseen scenes. To address this, feed-forward approaches have
been proposed, where neural networks learn to infer NeRF repre-
sentations directly from sparse input views, thereby eliminating the
need for scene-specific optimization. As a pioneering feed-forward
NeRF work, PixelNeRF [YYTK21] introduces a conditional NeRF
framework that leverages pixel-aligned image features extracted
from input images, allowing the model to generalize across diverse
scenes and perform novel view synthesis from sparse observations.
A large number of follow-ups adopt various techniques for feed-
forward NeRF, and we broadly categorize them into the following
categories based on feature representations.

2.1.1. 1D Feature-based Methods

Several methods have been proposed to encode a global 1D latent
code for NeRF prediction, where the same latent code is shared be-
tween all 3D points in a scene. For example, CodeNeRF [JA21],
as illustrated in Fig. 3(a), introduces a disentanglement strategy
that jointly learns separate embeddings for texture and shape, along
with an MLP conditioned on these embeddings to predict the color
and volumetric density of each 3D point. ShaRF [RMBF21] intro-
duces latent codes for shape and appearance, which serve as condi-
tioning inputs for NeRF reconstruction. In addition, Shap-E [JN23]
encodes point clouds and RGBA input images into a series of latent
vectors that are subsequently used for generating NeRF’s MLPs.

2.1.2. 2D Feature-based Methods

2D feature-based methods typically leverage an image encoder
to extract image features of source views and obtain features of
arbitrary 3D points by ray projection without relying on 3D in-
termediate features. For example, GRF [TY21], as illustrated in
Fig. 3(b) projects each 3D point along a camera ray onto source
views to extract corresponding multiview features. These features
are then aggregated and passed through an MLP to predict color
and density. IBRNet [WWG∗21] follows a similar approach, pro-
jecting 3D points onto nearby source views to extract image fea-
tures that are aggregated across views for NeRF inference. NeR-
Former [RSH∗21] also employs ray-projected features and per-
forms multiview feature aggregation to guide the NeRF predic-
tion. In addition, SRF [CBLPM21] projects 3D points onto mul-
tiview images to construct a stereo feature matrix, which is pro-
cessed by a 2D CNN to produce view-aligned features for radi-
ance prediction. To provide additional geometric cues for NeRF
prediction, GNT [WCC∗22] introduces a view transformer that

uses epipolar constraint to aggregate projected features from mul-
tiple views in a geometrically consistent manner. Its successor,
GNT-MOVE [CLW∗23], bridges the view transformer with the
Mixture-of-Experts concept from large language models, enhanc-
ing its cross-scene generalization capability. Instead of relying on
epipolar lines, MatchNeRF [CXW∗23] explicitly models the cor-
respondence information by computing the similarity between ray-
projected features from pairs of nearby source views, using this
information as a conditioning input for NeRF prediction. In ad-
dition, ContraNeRF [YHL∗23] introduces geometry-aware con-
trastive learning [CKNH20] to learn multiview consistent 2D fea-
tures to mitigate synthetic-to-real generalization issues.

2.1.3. 3D Feature-based Methods

3D Volume Features.

Inspired by multiview stereo
[YLL∗18, GFZ∗20, CXZ∗20], MVSNeRF [CXZ∗21]
(MVS)
constructs 3D cost volumes that store the matching costs of
pixels/features across multiple images from input images (usually
along depth values). These cost volumes are used to generate a
neural scene encoding volume, which stores per-voxel features
representing both local geometry and appearance, as shown in
Fig. 3(c). For any 3D point, its features are obtained via trilinear
interpolation from the encoding volume and then decoded by an
MLP to predict the corresponding density and color. To improve
rendering quality in both fine-detail areas and occluded regions,
GeoNeRF [JLF22] extends MVSNeRF by first constructing
cascaded 3D cost volumes for each source view, followed by
an attention-based volume aggregation across views. Similarly
addressing occlusions, NeuRay [LPL∗22] leverages cost volumes
to predict the visibility of 3D points, which can identify feature
inconsistencies caused by occlusion. WaveNeRF [XZZ∗23] further
enhances geometry reconstruction by integrating wavelet fre-
quency volumes into the MVS pipeline to preserve high-frequency
details.

For efficient rendering, ENeRF [LPX∗22] samples a limited
number of points near the scene surface, guided by coarse scene
geometry predicted from a cascaded cost volume, thereby speeding
up rendering; Instead of constructing cost volumes for all reference
input views, MuRF [XCC∗24] efficiently constructs a target view
frustum volume to aggregate information from the input images; To
improve the quality of geometry estimation, GeFu [LYS∗24] intro-
duces an adaptive cost aggregation module that learns to reweight
contributions from different source views, enabling more accurate
cost volume construction.

3D Triplane Features. The 3D triplane serves as an efficient vol-
umetric representation [PNM∗20,CLC∗22], making it highly com-
patible with feed-forward models. Specifically, Large Reconstruc-
tion Model (LRM) [HZG∗23] employs a large transformer-based
encoder-decoder architecture and directly regresses a feature tri-
plane representation as shown in Fig. 3(d), enabling NeRF predic-
tion from triplane features. Pf-LRM [WTB∗23] extends LRM to a
pose-free setting, which jointly reconstructs the triplane NeRF rep-
resentations and predicts relative camera poses. TripoSR [TPL∗24]
further advances LRM by carefully curating a subset of Obja-
verse [DSS∗23] for training, along with improved architectures and
training strategies. To address the scarcity, licensing constraints,

4

J. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

Figure 3: Representative frameworks of feed-forward NeRF, including methods based on (a) 1D features, (b) 2D features, and (c) & (d) 3D
features. The samples are adapted from [JA21] [TY21] [CXZ∗21] [HZG∗23].

and inherent biases of 3D data, LRM-Zero [XBS∗24] introduces
the Zeroverse dataset and performs training entirely on synthe-
sized data. Beyond reconstruction alone, several methods integrate
LRM with diffusion models. For example, Instant3D [LTZ∗23] first
leverages a fine-tuned 2D diffusion model [PEL∗23] to generate 4-
view images from a text prompt and then uses a transformer-based
large reconstruction model to predict a NeRF; DMV3D [XTL∗23]
incorporates LRM into multiview diffusion, which gradually recon-
structs a clean triplane NeRF representation from noisy multiview
images in the diffusion process.

2.1.4. Other Methods.

In addition to the methods discussed above, several approaches
have explored feed-forward NeRF reconstruction with other types
of features. For example, VisionNeRF [LLL∗23] proposes to lever-
age vision transformer [DBK∗20] and convolutional networks to
extract global 1D features and 2D image features, respectively, and
constructs a multi-level feature map that serves as the conditioning
inputs of NeRF prediction to enhance rendering quality, particu-
larly in occluded regions. MINE [LFS∗21] integrates NeRF and
multiplane image (MPI) [TS20] representations to enable general-
izable, occlusion-aware 3D reconstruction from a single image.

2.2. Pointmap

Pointmaps [WLC∗24a, BKN∗17, BR18, BR21, DWZ∗22], encode
scene geometry, pixel-to-scene correspondences, and viewpoint re-
lationships, allowing for camera poses, depths, and explicit 3D
primitive estimation as shown in Fig. 4. The pioneering feed-
forward pointmap reconstruction method DUSt3R [WLC∗24a]
learns a transformer-based encoder-decoder to directly output two
pixel-aligned pointmaps from image pairs without posed cam-
eras, enabling dense unconstrained stereo 3D reconstruction. The
follow-up work, MASt3R [LCR24], improves DUSt3R by intro-
ducing local feature matching.

To handle more views, Fast3R [YSL∗25] builds on DUSt3R and
designs a global fusion transformer to process multiview inputs
simultaneously. MV-DUSt3R [TFW∗25] instead leverages mul-
tiview decoder blocks to learn both the reference-to-source and
source-to-source view relationships, thereby extending DUSt3R to
a multiview setting. SLAM3R [LDW∗25] introduces an Image-
to-Points module that enables simultaneous processing of multi-
view inputs, effectively enhancing reconstruction quality without
sequential reconstruction.

Notably, several works incorporate a memory mechanism that
incrementally processes inputs and updates a scene’s latent state,
progressively adding points to a canonical 3D representation.
Spann3R [WA24] introduces a spatial memory network that en-
ables multiview inputs while improving efficiency, removing the
need for global alignment. Similarly, MUSt3R [CSA∗25] extends
the DUSt3R architecture with a symmetric design and a memory
mechanism, effectively reducing computational complexity when
processing multiview inputs. CUT3R [WZH∗25] proposes a Con-
tinuous Updating Transformer that simultaneously updates the state
with new information and retrieves the information stored in the
state. This formulation is general, supporting video and photo
collections as well as static and dynamic scenes. However, with
the increased number of processed frames, memory-based meth-
ods face capacity constraints, which can result in the degrada-
tion or loss of information from earlier frames. To address this is-
sue, Point3R [WZZL25] takes inspiration from the human mem-
ory mechanism and proposes a spatial pointer memory, where
each pointer is anchored at a 3D position and links to a dynami-
cally evolving spatial feature. Driv3R [FZD∗24] extends the mem-
ory mechanism to support efficient temporal integration, enabling
large-scale dynamic scene reconstruction from multiview input se-
quences.

In addition, several methods are proposed to develop new SfM
pipelines for efficient 3D reconstruction. Specifically, Light3R-
SfM [EZLT25] replaces optimization-based global alignment with

(a) 1D Feature-basedMethod(c) 3D Feature-based Method (3D Volume Features)(d) 3D Feature-based Method (3D Triplane Features）Point CoordinateView Direction1DFeature CodeInput Image 1Input Image 𝑗…Query View(b) 2D Feature-basedMethodNeural Encoding VolumeImage EncoderFeature Warping3D CNNCost VolumeImageTriplane DecoderTriplaneImage EncoderVolumeRenderingMLPVolumeRenderingMLPVolumeRenderingMLPVolumeRenderingMLP…ImagesJ. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

5

Figure 4: The framework of feed-forward pointmap reconstruction. It also supports broader tasks, such as camera estimation, depth estima-
tion, and point tracking, within the same framework. The samples are adapted from [WZH∗25].

a learnable latent alignment module, enabling the efficient SfM and
3D reconstruction. Regist3R [LLQD25] introduces a stereo foun-
dation model to build a scalable incremental SfM pipeline for effi-
cient 3D reconstruction.

To facilitate accurate 3D reconstruction, Pow3R [JWL∗25] flex-
ibly integrates available priors at test time, such as camera intrin-
sics, sparse or dense depth, or relative poses, as lightweight and
diverse conditioning. In contrast, Rig3R [LKC∗25] exploits the
rig metadata as conditions to improve both the camera pose esti-
mation and 3D reconstruction. Meanwhile, MoGe [WXD∗25] im-
proves geometry learning by replacing DUSt3R’s scale-invariant
pointmaps with affine-invariant ones, and further
introduces
a global alignment solver
to correct scale and shift errors
in affine-invariant pointmaps. Similarly focused on geometric
consistency, Test3R [YSW∗25] takes advantage of test
time
training to improve the geometric consistency of pointmaps.
AerialMegaDepth [VGR∗25] instead focuses on aerial-ground ge-
ometric reconstruction from a data perspective.

As a promising and powerful foundation for 3D reconstruc-
tion, VGGT [WCK∗25] presents a large feed-forward transformer-
based architecture that directly predicts all essential 3D attributes,
such as camera intrinsics and extrinsics, point maps, depth maps,
and 3D point tracks, without the need for post-processing, lead-
ing to state-of-the-art 3D point and camera pose reconstruction.
VGGT-Long [DTX∗25] extends VGGT to handle kilometer-scale
sequences through a chunk-and-align pipeline, effectively mitigat-
ing its memory constraints in long-sequence handling.

2.3. 3DGS

3D Gaussian Splatting (GS) [KKLD23] is a recent advance for ef-
ficient 3D reconstruction and rendering built on rasterization. De-
spite its high fidelity in reconstruction, 3DGS requires per-scene
optimization, which limits its training efficiency and generalization
capabilities. Recently, feed-forward 3DGS reconstruction methods
have been developed by leveraging neural networks to directly pre-
dict Gaussian parameters, eliminating the need for per-scene opti-
mization. We categorize these methods based on the representation
of predicted Gaussian outputs: 2D map and 3D volume.

2.3.1. Gaussian Map

A Gaussian map refers to a 2D-based representation of 3D Gaus-
sians, where each 2D location encodes a 3D Gaussian. As a pio-

neering effort, Splatter Image [SRV24] employs a U-Net encoder-
decoder architecture [RFB15] to predict pixel-aligned 3D Gaus-
sians for single-view 3D object reconstruction as illustrated in
Fig. 5. To improve the reconstruction quality, subsequent meth-
ods leverage generic scene priors learned from large-scale datasets.
GRM [XSY∗24] directly maps input image pixels to pixel-aligned
3D Gaussians for feed-forward object reconstruction, based on
LRM [HZG∗23] that learns general reconstruction priors from
large-scale datasets of 3D objects; Flash3D [SIZ∗24] further intro-
duces a high-quality depth predictor as prior to achieve single-view
scene-level reconstruction. Concurrently, GS-LRM [ZBT∗24] in-
corporates Transformer-based LRM to formulate per-pixel Gaus-
sian prediction as a sequence-to-sequence mapping, achieving
remarkable performance across both objects and scenes. This
line of research has been further advanced by several works:
eFreeSplat [MLSY24] leverages a large vision transformer en-
coder [DBK∗20] as 3D priors for Gaussian image prediction;
Long-LRM [ZTZ∗24] that combines Mamba2 blocks [DG24] with
Transformer layers to handle long sequences of input images; and
FreeSplatter [XGS24] achieves pose-free Gaussian map prediction.
However, these works are limited to reconstructing existing im-
age observations without generative capabilities. To overcome this
limitation, LGM [TCC∗24] introduces pre-trained diffusion mod-
els [LGL∗24, SCZ∗23, SWY∗23, WS23] to generate multiview im-
ages, which are then used by large multiview Gaussian models for
multiview Gaussian prediction. Wonderland [LCG∗25] further en-
hances this approach by leveraging a pre-trained video diffusion
model [YTZ∗24] to generate informative video latents from a sin-
gle image for 3DGS prediction. In addition to the methods above,
another line of work focuses on the geometric quality of 3D scene
reconstruction by incorporating geometric designs or priors, such
as epipolar constraints, cost volumes, and pre-trained reconstruc-
tion models.

Epipolar-based Methods. As a pioneering epipolar-based method,
PixelSplat [CLTS24] leverages an epipolar line to resolve the scale
ambiguity issue and capture cross-view features, estimating a prob-
abilistic depth distribution as 3D Gaussian positions. Although Pix-
elSplat is effective in regions strongly correlated with the input ob-
servations, it struggles in areas of high uncertainty, leading to blurry
or failed reconstructions. To address this, LatentSplat [WRI∗24]
combines the strengths of regression-based and generative ap-
proaches to obtain high-quality reconstructions in uncertain areas.
Building further on PixelSplat, GGRt [LGZ∗24] introduces a joint

InputsModelOutputsPointMapsImage EncoderPredictionHeadTransformer…CamerasDepthMapsTracks6

J. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

Figure 5: Representative frameworks with different outputs of 3D Gaussian representations, including Gaussian Map (e.g., Image Splatter and
pointmap) and Gaussian Volume (e.g., Triplane and 3D Volume). The samples are adapted from [SRV24] [CXE∗24] [SZLP24] [ZYG∗24].

learning framework that integrates pose estimation with a 3DGS
prediction network to enable pose-free 3D Gaussian prediction.

Cost Volume-based Methods. A key limitation of PixelSplat is
the inherent ambiguity and unreliability in mapping image fea-
tures to depth distributions, resulting in suboptimal geometry re-
construction. To address this problem, MVSplat [CXZ∗24] and
MVSGaussian [PMSB24] adopt a plane-sweeping-based cost vol-
ume to facilitate multiview Gaussian image prediction,
lever-
aging cross-view feature similarities to improve depth estima-
tion. However, these methods heavily depend on precise multi-
view feature matching, which becomes particularly challenging
in scenes with occlusions, low texture, or repetitive patterns. To
address this issue, TranSplat [ZZL∗25] introduces a depth-aware
deformable matching transformer to generate a depth confidence
map to facilitate multiview feature matching. Similarly, Depth-
Splat [XPW∗24] uses a multiview depth model that leverages
pre-trained monocular depth features to enhance the feed-forward
3DGS reconstruction. This line of research is further extended
by several works. HiSplat [TYY∗24] introduces hierarchical rep-
resentations to capture large-scale structures and fine texture de-
tails; PanSplat [ZXW∗24] builds a hierarchical spherical cost vol-
ume for 4K panorama view synthesis; MVSplat360 [CZX∗24]
adapts MVSplat to support 360° novel view synthesis for large-
scale scenes; and LongSplat [HWG∗25] designs an online updating
framework for long-sequence image streams.

Pre-trained Reconstruction Models. With the advent of feed-
forward pointmap reconstruction methods [WLC∗24a, LCR24,
WA24] as mentioned in Sec. 2.2, several feed-forward 3DGS meth-
ods directly use pre-trained models to generate dense pointmaps
for 3D Gaussian reconstruction. For example, Splatt3R [SZLP24]
builds on the large-scale pretrained foundation 3D MASt3R
model [LCR24] by integrating a Gaussian decoder, enabling
pose-free feed-forward 3DGS. NoPoSplat [YLX∗24] also uses
MASt3R as the backbone and predicts 3D Gaussians in a canon-
ical space without ground-truth camera poses and depth. Smile-
Splat [LFTL24] instead uses DUSt3R as the backbone to pre-

dict Gaussian surfels with a multi-head Gaussian regression de-
coder. SelfSplat [KYP∗24] unifies Gaussian prediction with self-
supervised learning of depth and camera poses, enabling simulta-
neous prediction of geometry, pose, and Gaussian attributes. How-
ever, methods relying on DUSt3R and MASt3R inherit the lim-
itation of pairwise inputs, which restricts their scalability. Thus,
PREF3R [CYY24] adopts Spann3R [WA24] as the geometric prior,
which introduces a spatial memory network to handle multiview
images. Except for feed-forward pointmap prediction models, pre-
trained 3D diffusion models [JN23] have also been explored as a
geometric prior for 3D Gaussian prediction [LGD∗24].

2.3.2. Gaussian Volume
Gaussian volume [CXE∗24] represents 3D with Gaussian voxel
grids, where each voxel comprises multiple Gaussian primitives.
A typical feed-forward 3DGS method using a Gaussian volume
representation is LaRa [CXE∗24], which aims to reduce the heavy
training cost associated with 360° bounded radiance field recon-
struction. As shown in Fig. 5 (b), it first builds 3D features and
embedding volumes and then leverages a volume transformer to
reconstruct a Gaussian volume, enabling progressively and implic-
itly feature matching that leads to higher quality results and faster
convergence. Building on the notion of structured volumetric Gaus-
sians, GaussianCube [ZCY∗24] proposes a structured and explicit
radiance representation for 3D object generation from a single im-
age. In parallel, QuickSplat [LHND25], based on G3R [CWY∗24],
predicts voxel-level features using neural networks, which are sub-
sequently decoded into Gaussian primitives with MLPs for sur-
face reconstruction. To further enrich volumetric representations,
GD [NSK∗25] builds upon LaRa and introduces a generative densi-
fication that exploits prior knowledge from large multiview datasets
and densifies feature representations from feed-forward 3DGS.
SCube [RLL∗24] advances this direction toward large-scale scene
reconstruction by proposing VoxSplat, a high-resolution sparse-
voxel Gaussian representation generated via a hierarchical latent
diffusion model conditioned on sparse posed images. Most re-
cently, AnySplat [JMX∗25] constructs volumetric Gaussians by

(b)VolumeMethod(a)TriplaneMethod(b) PointmapMethodInfo SharingImageEncoderDecoder1Decoder23D Location(x, y, z)GaussianDecoderImage EncoderDecoderDecoderPoint Cloud HeadFeature Matching HeadGaussian HeadPoint Cloud HeadFeature Matching HeadGaussian Head(µ,𝛴,𝛼,𝑆)Gaussian ParametersPoint CloudGaussian SplatTriplane(µ,𝛴,𝛼,𝑆)Per-Pixel Gaussians(a)ImageSplatterMethodImage…Image Encoder…VolumeTransformerInjectRaysGaussian VolumeImagesFeature VolumesEmbeddingVolumeGaussianDecoderImageTransformer2DU-NetGaussianMapGaussianVolumeImagesJ. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

7

voxelizing the Gaussian maps from variable numbers of input
views, yielding a unified and efficient model capable of handling
both sparse and dense views.

To mitigate the high computational cost of the 3D volume, an ef-
ficient triplane structure [PNM∗20, CLC∗22] is also explored for
Gaussian volume prediction. It is typically constructed by pre-
dicting a triplane representation first and then leveraging the la-
tent triplane features to decode 3D Gaussians, as illustrated in
Fig. 5. For example, Triplane-Gaussian [ZYG∗24] leverages sev-
eral transformer-based networks pre-trained in large-scale datasets
to build a Gaussian triplane, enabling high-quality single-view 3D
reconstruction. AGG [XYM∗24] also mixes triplane and 3D Gaus-
sians, which first represents scene textures as triplane and then de-
codes 3D Gaussians from triplane-based texture features queried
by 3D locations.

2.4. Other 3D Representations

Except for the methods mentioned above, there have been several
efforts dedicated to the feed-forward reconstruction with different
3D representations. In this section, we introduce several represen-
tative types, including methods based on the mesh, occupancy, and
signed distance function (SDF).

2.4.1. Mesh

Meshes are compatible with various graphics pipelines and have
gained significant attention in feed-forward 3D reconstruction
in recent years. For instance, Pixel2Mesh [WZL∗18] generates
a 3D mesh from a single image by extracting features with a
2D CNN and progressively deforming an initial mesh; Mesh R-
CNN [GMJ19] introduces a voxel branch based on Mask R-
CNN [HGDG17] to predict a coarse cubified mesh followed by
further refinement.

This field has been further advanced by the development of
diffusion models. For example, One-2-3-45 [LXJ∗23] builds on
the diffusion-based model to generate multiview images, which
are then processed by a generalizable surface reconstruction mod-
ule [LLW∗22] for mesh reconstruction; One-2-3-45++ [LSC∗24]
further utilizes a 3D diffusion-based module conditioned on multi-
ple views to generate a textured mesh in a coarse-to-fine manner. To
improve geometry consistency, Wonder3D [LGL∗24] introduces
a cross-domain diffusion model to generate multiview-consistent
normal maps and RGB images simultaneously, which can be used
for mesh reconstruction. Similarly, Unique3D [WLC∗24b] em-
ploys a multiview diffusion model alongside a normal diffusion
model to generate multiview-consistent images and normal maps,
which are fed into a fast and consistent mesh reconstruction mod-
ule.

In addition, several methods are proposed to take advantage
of large reconstruction model [HZG∗23] to achieve high-quality
mesh reconstruction. For example, MeshLRM [WZB∗24] inte-
grates differentiable surface extraction and rendering into a large
reconstruction model, enabling direct 3D mesh generation; In-
stantMesh [XCG∗24] utilizes a transformer-based large reconstruc-
tion model to generate a high-quality 3D mesh from multiview im-
ages; MeshFormer [LZW∗24a] leverages 3D voxel representations

and combines transformers with 3D convolutions to improve 3D
mesh geometry.

To generate artist-created meshes with high-quality topology,
several methods draw inspiration from large language models,
treating 3D meshes as sequences and introducing autoregressive
transformer architectures tailored to this sequential representation.
Specifically, MeshGPT [SAA∗24] leverages VQVAE [VDOV∗17]
to learn a mesh vocabulary and employs a decoder-only transformer
to autoregressively generate triangle meshes. To mitigate cumula-
tive errors inherent in VQVAE-based methods, MeshXL [CCP∗24]
further introduces a neural coordinate field for sequential 3D mesh
representation. To address the problem that the above methods
struggle to learn the shape and topology distributions together, Me-
shAnything [CHH∗24] uses a pre-trained encoder [ZLC∗23] to in-
ject shape features into a VQVAE-based sequence, removing the
need to learn shape distribution and enabling focused topology
learning.

2.4.2. Occupancy
Occupancy [MON∗19, PNM∗20] refers to the property that de-
scribes whether a given point in a 3D space is inside or out-
side a surface or object. Several methods have been proposed to
achieve feed-forward occupancy prediction from images. For ex-
ample, Any-Shot GIN [XCB∗22] aims to model occupancy-based
3D implicit reconstruction. It begins with front-back depth estima-
tion to generate depth maps for constructing a voxel-based repre-
sentation, subsequently extracting 3D features from this volume to
infer the occupancy of any 3D point in the space; MCC [WJM∗23]
encodes a compressed representation of the scene appearance and
geometry, and then uses the representation to predict occupancy
probability and RGB color for each 3D point; ZeroShape [HST∗24]
employs intermediate geometric representation and explicit reason-
ing to achieve 3D occupancy regression. While there are also many
works on semantic occupancy prediction for autonomous driving,
we do not cover these methods here, as the focus of this survey is
on 3D reconstruction and view synthesis.

2.4.3. SDF
Signed Distance Function (SDF) [PFS∗19] is a mathematical func-
tion that represents the geometry of a shape or surface in space. For
any point in 3D space (or 2D), the SDF returns the shortest distance
from that point to the surface of the object. The sign of the distance
indicates whether the point is inside or outside the object. Several
methods have been proposed to enable feed-forward SDF repre-
sentations. For example, SparseNeuS [LLW∗22] initially builds a
hierarchy of volumes that represent local surface details, which are
then used to infer SDF-based surfaces through a progressive coarse-
to-fine process; Shap-E [JN23] transforms point clouds and RGBA
input images into a sequence of latent vectors for SDF prediction.
Some works also incorporate multiview stereo (MVS) for SDF
prediction. For instance, C2F2NeUS [XGW∗23] constructs a hi-
erarchy of geometric frustums to capture local-to-global geometry
for SDF prediction; UFORecon [NKH∗24] introduces a cross-view
matching transformer to extract cross-view matching features to
construct hierarchical correlation volumes, enabling SDF-based re-
construction with limited camera view overlaps. Without relying on

8

J. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

geometric transform attention to embed the geometrical structure
of tokens into the transformer and integrates it into SRT to en-
hance transformer-based rendering. However, despite the improved
model performance, geometrical designs often integrate additional
3D inductive biases. LVSM [JJT∗25] removes the geometrical de-
signs and leverages a transformer-based large reconstruction model
with self-attention to regress the target view pixels. To enable novel
view synthesis without ground truth of cameras, RayZer [JTW∗25]
introduces a self-supervised multiview model that first learns cam-
era parameters and latent scene representations from unposed input
images, and then renders novel views.

2.5.2. Generative View Synthesis

Regression-based methods work well for view interpolation, while
it struggles with view extrapolation, e.g., estimating unseen regions
of the scene. In contrast, generative methods instead leverage gen-
erative models to synthesize realistic novel views based on learned
data distributions, enabling view extrapolation even from a single
input image.

Earlier works primarily used transformer-based autoregressive
models [VDOV∗17, ERO21]. For example, GFVS [REO21] ap-
proaches novel view synthesis by sampling target images from
a learned distribution conditioned on a source image and cam-
era transformation, where the distribution is modeled autoregres-
sively with a transformer. ViewFormer [KDSB22] further extends
single-view NVS of GFVS to multiview NVS through a proposed
branching attention. Recently, latent diffusion models [RBL∗22]
have been widely used in novel view synthesis due to their ability
in generating high-resolution images. These models encode inputs
into a latent space using a pretrained variational autoencoder and
perform diffusion within the latent space. We categorize them into
latent image diffusion models and video diffusion models.

Image Diffusion Models. Zero-1-to-3 [LWVH∗23] leverages
the latent diffusion model [RBL∗22] pretrained for text-to-image
generation and replaces text embedding with relative camera poses
as conditioning to achieve novel view synthesis as illustrated
in Fig. 7(a). ZeroNVS [SLS∗24] extends Zero-1-to-3 to achieve
single-view scene-level novel view synthesis, with an additional
field of view as camera parameters to solve the scale ambigu-
ity. However, these methods still face challenges in generating
consistent novel views. SyncDreamer [LLZ∗23] addresses this
by initializing a diffusion model with Zero-1-to-3 weights and
modeling the joint distribution of multiview images. Zero123++
[SCZ∗23] arranges six views in a single image for improved multi-
view representation modeling. ViewDiff [HBM∗24] also exploits
diffusion priors, with an emphasis on multiview consistency in
real-world data. Consistent123 [WYW∗23] combines Zero-1-to-
3 and stable diffusion to provide case-aware diffusion priors to
ensure multiview-consistency, while ConsistNet [YCD∗24] per-
forms parallel viewpoint-specific diffusion and aligns the gener-
ated images accordingly to enforce multiview geometric consis-
tency. MVDream [SWY∗23] proposes a multiview diffusion model
that leverages both 2D and 3D data, combining the generalizabil-
ity of 2D diffusion models with the consistency of 3D renderings.
With similar multiview diffusion architectures, CAT3D [GHH∗24]
& SEVA [ZGV∗25] and CAT4D [WGP∗25] substantially advance
the performance for static and dynamic view synthesis.

Figure 6: Typical frameworks of regression-based 3D-free models.
The image is adapted from [JJT∗25].

MVS, CRM [WWC∗24] predicts SDF by incorporating geometric
priors into network designs based on the spatial alignment between
triplanes and six input orthographic views generated by a multiview
diffusion model. There have also been works that explore trans-
formers for SDF prediction, including VolRecon [RWZ∗23] which
employs a view transformer to integrate cross-view features and a
ray transformer to estimate SDF values, and ReTR [LHC23] which
introduces an occlusion transformer and a render transformer to
fuse features and perform rendering.

2.5. 3D-Free Models

Feed-forward 3D-free models aim to directly synthesize novel
views without 3D representations (e.g., NeRF and 3DGS). We
broadly categorize the methods into two categories: regression-
based methods (Sec. 2.5.1) and generative methods (Sec. 2.5.2).

2.5.1. Regression-based View Synthesis

Regression-based methods aim to formulate the rendering process
as a regression problem, learning a rendering function (typically
a transformer-based network) to predict the pixel colors of novel
views from sparse-view inputs directly, eliminating the inductive
bias inherent in 3D representations as shown in Fig. 6.

Scene representation transformer (SRT) [SMP∗22] leverages a
transformer-based encoder to map multiview input images to la-
tent representations first and then outputs novel-view images from
a transformer-based decoder with light field rays. RUST [SMK∗23]
inherits an encoder-decoder architecture and enables novel view
synthesis solely from RGB images, without the need for camera
poses. With a focus on object-centric 3D scenes, OSRT [SDM∗22]
incorporates a slot attention module on SRT to map the encoded la-
tent representations to object-centric slot representations. To extend
SRT to large-scale scenes, RePAST [SDS23] integrates relative
camera pose information into the attention layer of SRT. However,
these methods often suffer from degraded details and suboptimal
rendering quality. To address this issue, several approaches incor-
porate geometric information to improve model performance. For
example, GPNR [SESM22] integrates epipolar geometry within its
encoder-decoder architecture, while Du et al. [DSTS23] introduce
a multiview vision transformer and epipolar line sampling to im-
prove scene geometry. GBT [VAST23] incorporates ray distance-
based geometry reasoning into multihead attention layers of trans-
formers in the encoder and decoder. GTA [MJWG23] introduces

CameraPose (Target View)…Input Image 1 & CameraPoseInput Image j& CameraPoseEncodingEncodingEncodingTargetImageNeuralNetworkJ. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

9

Figure 7: Representative frameworks of generative 3D-free models. The samples are adapted from [LWVH∗23] and [LSW∗24].

Video Diffusion Models. Video diffusion models [HSG∗22,
XXZ∗24] have achieved impressive performance in video synthe-
sis and are believed to implicitly capture 3D structures. Building on
this capability, recent approaches have explored leveraging video
diffusion priors to generate multiview images for high-quality
3D reconstruction. For example, ReconX [LSW∗24], shown in
Fig. 7(b), uses the generative prior of large pretrained video dif-
fusion models [XXZ∗24] to synthesize novel views. It encodes
extracted point clouds as 3D structural conditions, ensuring mul-
tiview consistency in the generated novel views. Instead of di-
rectly using point clouds as condition, ViewCrafter [YXY∗24]
renders point cloud into images as conditions of the video dif-
fusion model [XXZ∗24] to enable consistent and accurate novel
view synthesis. MultiDiff [MSR∗24] leverages a single reference
image and a predefined target camera trajectory as conditions of
diffusion models, with depth cues to encourage consistent novel
view synthesis. More recently, DifFusion3D+ [WZT∗25], Spatial-
Crafter [ZXG∗25], and GenFusion [WXH∗25] have bridged recon-
struction and generation by using video diffusion models as scene
reconstruction refiners, enabling both artifact removal and scene
content expansion.

3. Tasks & Applications

The preceding methods section highlights the core architectures of
feed-forward models, which also include the corresponding basic
tasks of novel view synthesis or static 3D reconstruction. In con-
trast, this section extends beyond the basic tasks and explores the
wide variety of applications enabled by feed-forward models. No-
tably, we do not cover tasks and applications centered on depth, as
this is an independent research line, even though depth is some-
times an output of feed-forward models.

3.1. Camera Pose Estimation

Feed-forward models that predict pointmaps enable efficient recov-
ery of camera parameters without the need for explicit multi-stage
SfM pipelines. DUSt3R demonstrates how pose estimation tasks
can be naturally derived from pointmap output. Specifically, cam-
era intrinsics such as the focal length can be solved by minimizing

reprojection errors of pointmaps. The relative camera motion be-
tween two views can be recovered either by first performing pixel
matching and intrinsics estimation to compute the essential ma-
trix [HZ03], or more directly by aligning the predicted pointmaps
across views through Procrustes alignment [LH99], which yields
rotation and translation up to scale. To improve robustness against
noise and outliers, pointmap alignment can also be integrated with
PnP-RANSAC [FB81, HZ03, LMNF09].

Instead of relying on pointmaps to derive camera parameters,
another line of research [ZWX∗25, WZH∗25, WCK∗25] aims to
predict camera parameters directly in a feed-forward manner. Typ-
ically, a learnable camera token is prepended to the image tokens,
which allows for interaction with other views to capture image-
level information, e.g., camera motions. On the other hand, most
of them anchor their pose estimation to a reference viewpoint like
the first frame, which is an inductive bias that can lead to inferior
results when the reference is suboptimal. π3 [WZZ∗25] instead pro-
poses to estimate the relative camera pose between views, achiev-
ing superior performance of camera pose estimation and benefiting
other associated tasks such as pointmap estimation.

3.2. Pose-Free 3D Reconstruction & View Synthesis

The development of feed-forward models has enabled the recon-
struction of 3D scenes from unposed images or videos without the
need for per-scene optimization. FlowCam [SDTS23] uses a single-
view feed-forward NeRF combined with optical flow to estimate
poses and fuse multiview point maps for NeRF-based 3D recon-
struction. CoPoNeRF [HJS∗24b] builds and refines 4D correlation
maps from image pairs to estimate flow and poses, enabling color
and depth rendering.

To extend these approaches to 3DGS, GGRt [LGZ∗24] em-
ploys PixelSplat [CLTS24] for predicting viewpoint-specific 3D
Gaussian maps and introduces a pose estimation module that
jointly optimizes camera poses alongside Gaussian predictions.
PF3plat [HJS∗24a] proposes a coarse-to-fine strategy, estimating
depth, confidence, and camera poses from input images to guide
the prediction of 3D Gaussians.

Additionally, several methods build upon DUSt3R [WLC∗24a]
for pose-free 3D reconstruction. DUSt3R itself, as a pioneering

(a) Image Diffusion Model(b) Video Diffusion ModelLatent DiffusionGaussian NoiseInput ViewOutput View…Output Views…Point Cloud3DFeature2DFeatureGaussian NoiseInput ViewsLatent Video DiffusionRelative Pose10

J. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

feed-forward method, utilizes a transformer-based architecture to
regress 3D point maps directly from image pairs. Spann3R [WA24]
augments DUSt3R with a spatial memory network, allowing mul-
tiview inputs and improving efficiency by eliminating global align-
ment. However, Spann3R’s sequential processing introduces error
accumulation in reconstruction. Fast3R [YSL∗25] overcomes this
limitation by introducing a global fusion transformer, processing
multiple views simultaneously, and significantly improving recon-
struction quality. In contrast, CUT3R [WZH∗25] refines sequential
reconstruction by maintaining and incrementally updating a persis-
tent internal state that encodes scene content.

Based on pointmap reconstruction, several methods have fur-
ther developed high-quality novel view synthesis through 3D Gaus-
sian reconstruction. Splatt3R [SZLP24] extends DUSt3R by adding
a Gaussian head decoder that predicts Gaussian parameters di-
rectly from image pairs. LSM [FZC∗24a] similarly integrates a
Gaussian head and further incorporates semantic embeddings from
input images to augment anisotropic Gaussian predictions. No-
Posplat [YLX∗24], after integrating a Gaussian head, performs
full-parameter training to predict 3D Gaussians in a canonical
space without relying on ground-truth camera poses or depth.
PREF3R [CYY24], based on Spann3R, also adds a Gaussian head
to achieve 3D Gaussian predictions. SmileSplat [LFTL24], another
Spann3R derivative, opts to predict Gaussian surfels instead of tra-
ditional 3D Gaussians. SelfSplat [KYP∗24] integrates DUSt3R-
based Gaussian predictions with self-supervised depth and pose
estimation, jointly predicting depth, camera poses, and Gaussian
attributes in a unified neural network. Lastly, FLARE [ZWX∗25]
incorporates additional modules for pose estimation and global
geometry projection, facilitating alignment of DUSt3R-based net-
work token outputs.

Recent research has also explored pose-free feed-forward ap-
proaches at the object level. FORGE [JJGZ24] transforms per-
view voxel features into a shared space using estimated relative
camera poses and fuses them into a neural volume for render-
ing. LEAP [JJZH23] selects a canonical view from the input im-
ages, defines the neural volume in its local camera coordinate sys-
tem, and reconstructs a radiance field by iteratively updating the
volume via multiview encoding and a 2D-to-3D mapping mod-
ule. PF-LRM [WTB∗23] jointly predicts a triplane NeRF and rel-
ative poses from sparse unposed images, supervising reconstruc-
tion with rendering losses and refining poses via a differentiable
PnP solver. MVDiffusion++ [TCW∗24] enables 3D consistency
across views through 2D self-attention and view dropout, enabling
dense and high-resolution synthesis without explicit pose supervi-
sion. SpaRP [XLC∗24] pushes further by integrating sparse, un-
posed views into a composite image, which is then processed by a
finetuned 2D diffusion model to enable both pose estimation and
textured mesh reconstruction.

3.3. Dynamic 3D Reconstruction & View Synthesis

estimation to mitigate moving object interference, together with dy-
namic area segmentation for updating changing environments.

Seminal work on monocular depth estimation methods learned
to predict temporally consistent depth video using temporal atten-
tion layers [LHS∗20] and generative priors [HGL∗25, SYZ∗25].
Though they demonstrate pleasure 3D points on camera space, they
fail to provide global scene geometry due to the lack of camera pose
estimation.

To jointly resolve pose and obtain a point cloud in canon-
ical space, Robust-CVD [KRH21] and CasualSAM [ZCL∗22]
integrate a depth prior with geometric optimization to esti-
mate a smooth camera trajectory, as well as a detailed and
recently,
stable depth and motion map reconstruction. Most
MegaSaM [LTC∗25] further improves pose and depth accuracy by
combining the strengths of several prior works, including DROID-
SLAM [TD21], optical flow [WLD24], and a monocular depth es-
timation model [YKH∗24], leading to results with previously un-
achievable quality.

Alternatively, instead of taking advantage of monocular prior
models, some methods aim to train a dynamic 3D model from
multiview 3D reconstruction models, e.g., DUSt3R [WLC∗24a].
MonST3R [ZHH∗25] estimates the pointmap at each timestep and
processes them using a temporal sliding window to compute pair-
wise pointmap for each frame pair with MonST3R and optical flow
from an off-the-shelf method. These intermediates then serve as in-
puts to optimize a global point cloud and per-frame camera poses
and intrinsics. Video depth can be directly derived from this unified
representation. To speed up the optimization process in MonST3R,
DAS3R [XTPY24] trains a dense prediction transformer [RBK21]
for motion segmentation inference and models the static scene
as Gaussian splats with dynamics-aware optimization, allowing
for more accurate background reconstruction results. Recent work
CUT3R [WZH∗25] fine-tunes DUSt3R on both static and dynamic
data to enable feed-forward reconstruction, but it does not predict
dynamic object segmentation. While effective, such approaches of-
ten require expensive training over a wide range of motion patterns
to generalize well. In contrast, Easi3R [CCX∗25] takes a different
path, exploring a training-free and plug-and-play adaptation that
enhances the generalization of DUSt3R variants for dynamic scene
reconstruction, achieving accurate dynamic region segmentation,
camera pose estimation, and 4D dense point map reconstruction at
almost no additional cost on top of DUSt3R. To mitigate the con-
flict between camera pose estimation and geometry reconstruction
requires, PAGE-4D [ZWC∗25] proposes to disentangle static and
dynamic information by predicting a dynamic mask, suppressing
motion cues for pose estimation while amplifying them for geom-
etry reconstruction. Driv3R [FZD∗24] further enables dynamic 3D
reconstruction in large-scale autonomous driving scenarios by in-
troducing a memory mechanism that supports efficient temporal
integration. Besides, it also eliminates the global alignment opti-
mization to reduce computational cost.

Compared to the basic task of static scene reconstruction, dynamic
scene reconstruction [TKB∗23] poses significant challenges mainly
due to the presence of moving objects, changing viewpoints, and
temporal variations in scene geometry. Extending feedforward 3D
reconstruction for dynamic scenarios mainly involves robust pose

In addition to pointmap-based dynamic scene reconstruction,
several recent methods based on 3D Gaussian Splatting (3DGS)
have also been proposed for feed-forward dynamic reconstruc-
tion. L4GM [RXM∗24] proposes the first 4D reconstruction
model that produces animated objects from single-view videos us-

J. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

11

ing per-frame 3DGS representation. 4D-LRM [MCY∗25] builds
upon a transformer-based large reconstruction model, leverag-
ing data-driven training for dynamic object reconstruction. It
draws inspiration from 4D Gaussian Splatting [YYPZ23] and re-
constructs dynamic objects as anisotropic 4D Gaussian clouds.
While prior works focus on dynamic object reconstruction, Bul-
letTimer [LRM∗24] introduces the first feed-forward model for
dynamic scene reconstruction. Building on GS-LRM [ZBT∗24],
it incorporates a bullet-time embedding into the input frames
and aggregates information across all context frames, enabling
feed-forward 3D Gaussian Splatting reconstruction at a specific
timestamp. In addition, DGS-LRM [LLW∗25] presents the first
feed-forward deformable 3D Gaussian prediction from monocular
videos using a transformer-based LRM, while 4DGT [XLD∗25]
extends transformer-based modeling to 4D Gaussian prediction
from real-world monocular videos, demonstrating scalability in
real-world settings.

Another line of research focuses on leveraging video pre-trained
models for point map prediction by modeling 3D scenes as geom-
etry videos. These approaches utilize diffusion models to learn the
joint distribution of multiview RGB and geometric frames. A ge-
ometry video consists of standard RGB channels augmented with
geometry channels, which encode structural information such as
depth [LHL∗25], XYZ coordinates [MZL∗25], color point ren-
dering [CZL∗25, RSH∗25], or a combination of point-depth-ray
maps [JZL∗25]. Notably, Aether [TZW∗25] presents a unified
framework that takes as input both image and action latents —
such as ray maps — and produces predictions for images, actions,
and depth. By flexibly combining different input conditions, Aether
successfully achieved 4D dynamic reconstruction from video-only
input, image-to-video generation from a single image, and camera-
conditioned video synthesis given an image and a camera trajec-
tory.

To enable 3D point tracking, Stereo4D [JTL∗25] proposes a dy-
naDUSt3R architecture by incorporating a motion head for scene
flow prediction. They use stereo videos from the Internet to cre-
ate a dataset of more than 100,000 real-world 4D scenes with
metric scale and long-term 3D motion trajectories for training.
Instead of predicting point map and flow map at reference and
target viewpoints, St4RTrack [FZW∗25] outputs two point maps
of different time steps for the reference view given two dynamic
frames. The network is trained by reprojected supervision signals,
including 2D trajectories and monocular depth, without the need
for direct scene flow annotation. Inspired by ZeroCo [AKP∗25],
D2USt3R [HAJ∗25] establishes dense correspondence of two
pointmaps using the cross-attention maps of DUSt3R [WLC∗24a].

3.4. Image Matching

Recent advances in feed-forward 3D reconstruction have led to
significant progress in image matching. One notable example is
MASt3R [LCR24], which builds on the DUSt3R [WLC∗24a] to en-
able efficient and robust image matching in a single forward pass.
By augmenting the DUSt3R architecture with a dedicated head for
dense local feature extraction, MASt3R introduces a mechanism to
improve matching accuracy while maintaining the robustness char-
acteristic of pointmap-based regression. However, MASt3R is fun-

damentally limited to processing image pairs with poor scalability
for large image collections. To address this issue, MASt3R-SfM
[DZW∗24] proposes to leverage the frozen encoder of MASt3R
for image retrieval, enabling it to process large and unconstrained
image collections with quasi-linear complexity in a scalable way.
Importantly, the robustness of MASt3R’s local reconstructions al-
lows the SfM pipeline to dispense with traditional RANSAC-based
filtering. Instead, optimization is performed through successive
gradient-based refinement in both 3D space (via a matching loss)
and 2D image space (via reprojection loss), thus highlighting the
potential of feed-forward paradigms to serve as both matching en-
gines and geometric optimizers.

In parallel, to improve generalization for stereo matching, Wen
et al. introduce FoundationStereo [WTA∗25], a large-scale foun-
dation model designed for zero-shot stereo correspondence estima-
tion, pushing the state-of-the-art standard in stereo matching.

3.5. 3D-Aware Image Synthesis

Feed-forward 3D models can be naturally applied to achieve 3D-
aware image synthesis by combining 3D representation and gener-
ative models (e.g., GAN or diffusion models).

Several earlier methods employ voxel-based representations
(e.g., PlatonicGAN [HMR19]) or 3D feature representations (e.g.,
HoloGAN [NPLT∗19] and BlockGAN [NPRM∗20]). However,
these approaches often suffer from limited multiview consistency.
To address this, GRAF [SLNG20] introduces a generative radi-
ance field as a 3D representation, significantly improving consis-
tency across different viewpoints. PiGAN [CMK∗21] leverages
implicit neural representations with periodic activation functions
to model scenes as view-consistent radiance fields. Subsequently,
GIRAFFE [NG21] constructs compositional generative radiance
fields for scene representations, enabling controllable image syn-
thesis. StyleNeRF [GLWT21] combines NeRF-based 3D represen-
tations with a style-based generative model for high-resolution,
3D-consistent image synthesis. EG3D [CLC∗22] introduces an
explicit-implicit triplane representation to achieve efficient and
high-quality 3D-aware image synthesis. Due to the high computa-
tional cost of volume rendering in implicit NeRF-based scene rep-
resentations, Hyun et al. propose GSGAN [HH24], which replaces
NeRF with 3D Gaussian Splatting (3DGS), enabling more efficient
scene rendering through rasterization-based splatting. To stabilize
the training of 3DGS-based 3D-aware image synthesis, GSGAN
introduces hierarchical Gaussian representations, enabling coarse-
to-fine scene modeling.

With the emergence of diffusion models, a series of
works [CNC∗23, TYC∗23, GTL∗23, SRV23] make use of existing
2D diffusion backbones for 3D-aware synthesis by incorporating
geometry priors in the form of 3D radiance fields. Instead of pre-
dicting NeRF, DiffSplat [LPY∗25] proposes to generate 3D Gaus-
sian parameters by fine-tuning image diffusion models with struc-
tured 3DGS representations. To mitigate the difficulty of 3DGS
prediction, Bolt3D [SZS∗25] employs a diffusion model to predict
pointmaps, which are further decoded into 3DGS parameters in a
feed-forward manner.

12

J. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

3.6. Camera-Controlled Video Generation

Camera-controlled video generation can be viewed as a natural ex-
tension of feed-forward 3D-free view synthesis into video gener-
ation. To enable camera pose control in the video generation pro-
cess, MotionCtrl [WYW∗24], CameraCtrl [HXG∗24], I2VControl-
Camera [FLT∗24] inject the camera parameters (extrinsic, Plücker
embedding, or point trajectory) into a pretrained video diffusion
model. Building upon this, CamCo [XNL∗24] integrates epipo-
lar constraints into attention layers, while CamTrol [HWZC24],
NVS-Solver [YZLH24], and ViewExtrapolator [LSL24] lever-
age explicit 3D point cloud renderings to guide the sampling
process of the video diffusion models in a training-free man-
ner. AC3D [BSQ∗25] carefully designs the camera representa-
tion injection to the pretrained model. ViewCrafter [YXY∗24],
Gen3C [RSH∗25], and See3D [MGD∗25] fine-tuned video diffu-
sion models on point cloud renderings to enable better novel view
synthesis. VD3D [BSS∗24] enables camera control to transformer-
based video diffusion models. Beyond static scenes, CameraC-
trl II [HYL∗25], and ReCamMaster [BXF∗25] enable camera-
controlled video generation on dynamic scenes by conditioning the
video diffusion models on camera extrinsic parameters, while Tra-
jectoryCrafter [YHXS25] also enables dynamic scene view synthe-
sis by conditioning the video diffusion models on dynamic point
cloud. Several recent works have advanced beyond single-camera
scenarios: CVD [KCH∗24], Vivid-ZOO [LZZ∗24], and SynCam-
Master [BXW∗24] develop frameworks for multi-camera synchro-
nization.

3.7. 3D Understanding

There have been works that embed features into feed-forward 3D
reconstruction models, enabling 3D querying and segmentation
through feature representations. Among earlier efforts, Large Spa-
tial Model [FZC∗24b] employs a point-based transformer that fa-
cilitates local context aggregation and hierarchical fusion to recon-
struct a set of semantic anisotropic 3D Gaussians in a supervised
end-to-end manner. GSemSplat [WLZ∗24] introduces a semantic
head that predicts both region-specific and context-aware semantic
features, which are then decoded into high-dimensional representa-
tions using MLP blocks for open-vocabulary semantic understand-
ing. PE3R [HWW25] builds on the feed-forward pointmap method
(e.g., DUSt3R) and a foundational segmentation model to achieve
efficient semantic field reconstruction. In contrast to these three
works, which focus on open-vocabulary segmentation, SplatTalk
[TPG∗25] tackles the broader challenge of free-form language rea-
soning required for 3D visual question answering (3D-VQA). It
incorporates a feed-forward feature field as a submodule, includ-
ing training a Gaussian encoder and a Gaussian latent decoder to
reconstruct a 3D-language Gaussian field.

3.8. Digital Human

Recent progress in feed-forward 3D reconstruction has attracted
increasing attention in photorealistic 3D avatars. For example,
GPS-Gaussian [ZZS∗24] defines 2D Gaussian parameter maps on
the input views and directly predicts 3D Gaussians in a feed-
forward manner, enabling efficient and generalizable human novel

view synthesis. Avat3r [KRS∗25] builds upon the Large Gaussian
Reconstruction Model [XSY∗24] to predict 3D Gaussians corre-
sponding to each pixel of the input image, achieving animatable
3D reconstruction and high-quality 3D head avatars. Addition-
ally, GaussianHeads [TKG∗24] and GIGA [ZZG∗25] further en-
hance 3DGS-based avatars, with the former enabling real-time head
reconstruction under large deformations and the latter achieving
large-scale generalization by training on thousands of data. How-
ever, only a few works is superficially covered as digital human is
not the primary focus of this survey.

3.9. SLAM & Visual Localization

Recent SLAM systems have increasingly adopted feed-forward
models to replace traditional geometric pipelines, offering real-time
and dense reconstruction from monocular RGB videos. MASt3R-
SLAM [MDD25] leverages the MASt3R [LCR24] prior to build
a real-time dense monocular SLAM system that operates without
requiring known camera calibration. Similarly, based on DUSt3R,
SLAM3R [LDW∗25] introduces a real-time, end-to-end dense re-
construction system that directly predicts 3D pointmaps from RGB
videos. Its Image-to-Points (I2P) module extends DUSt3R to mul-
tiview inputs for improved local geometry, while the Local-to-
World (L2W) module incrementally aligns local pointmaps into a
global frame—eliminating the need for camera pose estimation or
global optimization. However, MASt3R and DUSt3R, being inher-
ently two-view, limit each inference to a fixed image pair, making
large-scale fusion dependent on iterative matching and optimiza-
tion. VGGT-SLAM [MLC25] addresses this limitation by adopting
the more powerful VGGT transformer, which supports arbitrary-
length image sets (within memory constraints) and jointly predicts
dense point clouds, camera poses, and intrinsics in a single forward
pass. This allows VGGT-SLAM to construct larger submaps and
align them via projective transformations optimized on the SL(4)
manifold.

For visual localization, Reloc3R [DWL∗25] builds on DUSt3R
as its backbone and introduces a symmetric relative pose regres-
sion and a motion averaging module, enabling strong generaliza-
tion with accurate camera pose estimation.

3.10. Robot Manipulation
GraspNeRF [DZG∗23] employs a generalizable NeRF to predict
TSDF values, and then a grasp prediction network takes TSDF val-
ues as input to predict grasping poses for transparent and spec-
ular objects. ManiGaussian [LZW∗24b] adopts a feed-forward
3DGS model for robotics manipulation. It introduces a dynamic GS
framework to model the propagation of diverse semantic features,
along with a Gaussian world model that supervises learning by
reconstructing future scenes for scene-level dynamics mining. Its
follow-up work ManiGaussian++ [YLY∗25], extends ManiGaus-
sian by introducing the hierarchical Gaussian world model to learn
the multibody spatiotemporal dynamics for bimanual tasks. While
many works use optimization-based NeRF and 3D Gaussians for
robotics tasks like manipulation and navigation, few adopt feed-
forward 3D models due to reconstruction quality concerns. How-
ever, as feed-forward reconstruction quality rapidly improves, more

J. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

13

Table 1: Summarization of popular datasets for feed-forward 3D reconstruction and view synthesis.

Datasets
DTU [JDV∗14]
Pix3D [SWZ∗18]
GSO [DFK∗22]
OmniObject3D [WZF∗23]
CO3D [RSH∗21]
WildRGBD [XFLW24]
ShapeNet [CFG∗15]
MVImgNet [YXZ∗23]
Zeroverse [XBS∗24]
Objaverse [DSS∗23]
Objaverse-XL [DLW∗23]
7Scenes [SGZ∗13]
Replica [SWM∗19]
TUM RGBD [SBC12]
Matterport3D [CDF∗17]
HyperSim [RRR∗21]
Dynamic Replica [KRG∗23]
ScanNet++ [YLND23]
ScanNet [DCS∗17]
ARKitScenes [BCD∗21]
MegaSynth [JXX∗25]
Virtual KITTI2 [CMH20]
KITTI360 [LXG22]
Spring [MSJ∗23]
MegaDepth [LS18]
ACID [LTJ∗21]
MipNeRF360 [BMV∗22]
Tanks&Temples [KPZK17]
ETH3D [SSG∗17]
PointOdyssey [ZHS∗23]
TartanAir [WZW∗20]
DL3DV-10K [LST∗24]
RealEstate10K [ZTF∗18]
BlendedMVS [DSS∗23]

#Scenes (Objects)

Type

Real

Static Dynamic

Camera

Point Cloud Depth Mesh

LiDAR

Semantic Mask Optical Flow

124
395
1,030
6,000
18,619
23,049
51,300
219,188
400K
818K
10.2M
7
18
39
90
461
524
1,006
1,513
1,661
700K
5
11
47
196
13,047
9
21
25
159
1,037
10,510
74,766
113

Objects
Objects
Objects
Objects
Objects
Objects
Objects
Objects
Objects
Objects
Objects
Indoor Scenes
Indoor Scenes
Indoor Scenes
Indoor Scenes
Indoor Scenes
Indoor Scenes
Indoor Scenes
Indoor Scenes
Indoor Scenes
Indoor Scenes
Outdoor Scenes
Outdoor Scenes
Outdoor Scenes
Outdoor Scenes
Outdoor Scenes
Indoor & Outdoor
Indoor & Outdoor
Indoor & Outdoor
Indoor & Outdoor
Indoor & Outdoor
Indoor & Outdoor
Indoor & Outdoor
Indoor & Outdoor

Real
Real
Real
Synthetic
Real
Real
Synthetic
Real
Synthetic
Synthetic
Synthetic
Real
Real
Real
Real
Synthetic
Synthetic
Real
Real
Real
Synthetic
Synthetic
Real
Synthetic
Real
Real
Real
Real
Real
Synthetic
Synthetic
Real
Real
Synthetic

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
✓
✓
✓
✓
✗
✓
✓
✓
✓
✗
✗
✗
✓
✓
✓
✓
✓
✗
✓
✓
✓
✓

✗
✗
✗
✗
✗
✗
✗
✗
✗
✓
✓
✗
✗
✓
✗
✗
✓
✗
✗
✗
✗
✓
✓
✓
✗
✗
✗
✗
✗
✓
✓
✗
✗
✗

✓
✓
✓
✓
✓
✓
✗
✓
✗
✗
✗
✓
✗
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
✗
✗
✓
✓
✓
✗
✓
✗
✗
✗
✗
✗
✗
✗
✗
✗
✓
✗
✓
✗
✗
✓
✗
✗
✗
✗
✓
✓
✗
✓
✗
✗
✗

✗
✗
✗
✓
✓
✓
✗
✗
✗
✗
✗
✓
✗
✓
✓
✓
✓
✓
✓
✓
✓
✓
✗
✓
✓
✗
✗
✗
✓
✓
✓
✗
✗
✓

✗
✓
✓
✓
✗
✗
✓
✗
✓
✓
✓
✓
✓
✗
✓
✓
✗
✓
✓
✓
✗
✗
✗
✗
✗
✗
✗
✓
✗
✗
✗
✗
✗
✓

✗
✗
✗
✗
✗
✗
✗
✗
✗
✗
✗
✗
✗
✗
✗
✗
✗
✓
✗
✓
✗
✗
✓
✗
✗
✗
✗
✗
✗
✗
✓
✗
✗
✗

✗
✗
✗
✗
✗
✗
✗
✗
✗
✗
✗
✗
✓
✗
✓
✓
✗
✓
✓
✗
✗
✓
✓
✗
✗
✗
✗
✗
✗
✗
✓
✗
✗
✗

✗
✓
✗
✗
✓
✓
✗
✓
✗
✗
✗
✗
✗
✗
✗
✗
✓
✗
✗
✗
✗
✗
✗
✗
✓
✗
✗
✗
✓
✓
✗
✗
✗
✓

✗
✗
✗
✗
✗
✗
✗
✗
✗
✗
✗
✗
✗
✗
✗
✗
✓
✗
✗
✗
✗
✓
✗
✓
✗
✗
✗
✗
✗
✗
✓
✗
✗
✗

works are expected to shift toward these models for their signifi-
cantly faster inference speed.

4. Evaluation

4.1. Datasets

Datasets are the core of feed-forward 3D reconstruction and view
synthesis. To give an overall picture of the datasets, we tabulate
detailed scene and annotation types in popular datasets in Table 1.
The scene types are divided into objects, indoor and outdoor scenes.
And we also indicate synthetic datasets (e.g., Objaverse [DSS∗23]),
where MegaSynth [JXX∗25] and Zeroverse [XBS∗24] are
procedurally synthesized datasets,
(e.g.,
ACID [LTJ∗21]), static datasets (e.g., ARKitScenes [BCD∗21])
and dynamic datasets (e.g., KITTI360 [LXG22]). Notably, several
datasets, for example TartanAir [WZW∗20], include both static and
dynamic scenes.

real-world datasets

4.2. Evaluation Metrics

Several metrics have been widely adopted for faithful evaluations
in various feed-forward 3D reconstruction and view synthesis tasks.
For novel view synthesis evaluation, PSNR (Peak Signal-to-Noise
Ratio), SSIM (Structural Similarity Index) [WBSS04], and LPIPS
(Learned Perceptual Image Patch Similarity) [ZIE∗18] are com-
monly used to evaluate image quality from different perspectives.

For camera pose estimation, RTA (Relative Translation Accu-

racy), RRA (Relative Rotation Accuracy), and AUC (Area Un-
der Curve) are widely adopted. RTA and RRA measure the rela-
tive angular errors in translation and rotation between image pairs,
respectively. AUC computes the area under the accuracy curve
across different angular thresholds. In point map evaluation, stan-
dard metrics include point cloud Accuracy (or precision), Com-
pleteness (or recall), and Chamfer distance. The point cloud ac-
curacy is the average nearest-neighbor distance from each pre-
dicted point to the ground-truth surface, indicating how precisely
predicted points are placed. The point cloud completeness is the
average nearest-neighbor distance from each ground-truth point to
the reconstruction, reflecting how fully the ground-truth surface is
covered. The Chamfer Distance combines the Accuracy and Com-
pleteness scores.

For monocular depth estimation, people usually calculate the ab-
solute relative error |y− ˆy|/y where y is the ground-truth and ˆy is the
prediction, and the percentage of inlier points δ < T , which is the
percentage of predicted depths within a T-factor of true depth. For
multiview depth estimation, several metrics are usually reported
including: 1) Accuracy, which measures the smallest Euclidean
distance from the prediction to the ground-truth surface; 2) Com-
pleteness, which measures the smallest Euclidean distance from the
ground truth to prediction; 3) Overall, which is the mean of Accu-
racy and Completeness, equivalent to the Chamfer distance. No-
tably, scale ambiguity is an unavoidable issue for monocular depth
estimation. A common practice is to perform scale alignment dur-
ing evaluation, such as median scaling or least-squares fitting.

14

J. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

Methods

DUSt3R [WLC∗24a]
Fast3R [YSL∗25]
Spann3R [WA24]
CUT3R [WZH∗25]
STream3R [LLH∗25]
Aether [TZW∗25]
MonST3R [ZHH∗25]
FLARE [ZWX∗25]
VGGT [WCK∗25]
PAGE-4D [ZWC∗25]
π3 [WZZ∗25]

Sintel

TUM-dynamics

ScanNet

RealEstate10K

Co3Dv2

ATE↓ RPE trans↓ RPE rot↓ ATE↓ RPE trans↓ RPE rot↓ ATE↓ RPE trans↓ RPE rot↓ RRA@30 ↑ RTA@30 ↑ AUC@30 ↑ RRA@30 ↑ RTA@30 ↑ AUC@30 ↑

0.290
0.371
0.329
0.217
0.213
0.189
0.108
0.207
0.167
0.143
0.074

0.132
0.298
0.110
0.070
0.076
0.054
0.042
0.090
0.062
0.078
0.040

7.869
13.75
4.471
0.636
0.868
0.694
0.732
3.015
0.491
0.538
0.282

0.140
0.090
0.056
0.047
0.026
0.092
0.074
0.026
0.012
0.016
0.014

0.106
0.101
0.021
0.015
0.013
0.012
0.019
0.013
0.010
0.011
0.009

3.286
1.425
0.591
0.451
0.330
1.106
0.905
0.475
0.311
0.323
0.312

0.246
0.155
0.096
0.094
0.052
0.176
0.068
0.064
0.035
-
0.031

0.108
0.123
0.023
0.022
0.021
0.028
0.017
0.023
0.015
-
0.013

8.210
3.491
0.661
0.629
0.850
1.204
0.545
0.971
0.382
-
0.347

-
99.05
-
99.82
-
-
-
99.69
99.97
-
99.99

-
81.86
-
95.10
-
-
-
95.23
93.13
-
95.62

-
61.68
-
81.47
-
-
-
80.01
77.62
-
85.90

-
97.49
-
96.19
-
-
-
96.38
98.96
-
99.05

-
91.11
-
92.69
-
-
-
93.76
97.13
-
97.33

-
73.43
-
75.82
-
-
-
73.99
88.59
-
88.41

Table 2: Evaluation of camera pose estimation. For Sintel [BPT∗21], TUMdynamics [SEE∗12], and ScanNet [DCS∗17], metrics measure
the distance error of rotation/translation. For RealEstate10K [ZTF∗18] and Co3Dv2 [RSH∗21], metrics measure the distance error of rota-
tion/translation. Results are adopted from [WZZ∗25, ZWC∗25, LLH∗25].

Methods

Types

Accuracy ↓

7-Scenes
Completion ↓

DUSt3R-GA [WLC∗24a]
MASt3R-GA [MDD25]
MonST3R-GA [ZHH∗25]
Spann3R [WA24]
CUT3R [WZH∗25]
STream3R [LLH∗25]
SLAM3R [LDW∗25]
Fast3R [YSL∗25]
VGGT [WCK∗25]

Optim.
Optim.
Optim.
Stream
Stream
Stream
Stream
Full
Full

Mean

0.146
0.185
0.248
0.298
0.126
0.122
0.287
0.164
0.087

Median

0.077
0.081
0.185
0.226
0.047
0.044
0.155
0.108
0.039

Mean

0.181
0.180
0.266
0.205
0.154
0.110
0.226
0.163
0.091

Median

0.067
0.069
0.167
0.112
0.031
0.038
0.066
0.080
0.039

Normal Consistency ↑
Mean

Median

0.736
0.701
0.672
0.650
0.727
0.746
0.644
0.686
0.787

0.839
0.792
0.759
0.730
0.834
0.856
0.720
0.775
0.890

Accuracy ↓

NRGBD
Completion ↓

Mean

0.144
0.085
0.272
0.416
0.099
-
-
-
-

Median

0.019
0.033
0.114
0.323
0.031
-
-
-
-

Mean

0.154
0.063
0.287
0.417
0.076
-
-
-
-

Median

0.018
0.028
0.110
0.285
0.026
-
-
-
-

Normal Consistency ↑
Mean

Median

0.870
0.794
0.758
0.684
0.837
-
-
-
-

0.982
0.928
0.843
0.789
0.971
-
-
-
-

Table 3: Evaluation of point map estimation on 7-Scenes [SGZ∗13] and NRGBD [AMBG∗22]. ‘GA’ denotes Global Alignment. Results are
mainly adopted from [WZH∗25, LLH∗25].

For dynamic point tracking, OA (Occlusion Accuracy), σvis
avg, and
AJ (Average Jaccard) [DGM∗22] are used together. OA measures
the binary accuracy of the occlusion predictions; σx
avg measures the
fraction of points that are accurately tracked within a certain pixel
threshold; Average Jaccard considers both occlusion and prediction
accuracy.

4.3. Evaluation Results

Tables 2-5 summarize quantitative results across major bench-
marks, covering camera pose estimation, point map reconstruction,
video depth estimation, and novel view synthesis. These compar-
isons demonstrate the rapid evolution of feed-forward 3D recon-
struction models in terms of accuracy and scalability.

shown in Table 2,

Camera Pose Estimation. As

re-
transformer-based methods (e.g., VGGT [WCK∗25] and
cent
π3 [WZZ∗25]) achieve state-of-the-art performance on Sintel,
TUM-dynamics, ScanNet, RealEstate10K, and Co3Dv2. Com-
pared to early baselines such as DUSt3R and Spann3R, these large-
scale models reduce both translation and rotation errors by more
than 50% while maintaining high accuracy under wide-baseline
conditions. Notably, PAGE-4D [ZWC∗25] improves pose estima-
tion in dynamic scenes by disentangling static and dynamic cues,
demonstrating strong robustness for real-world motion sequences.

forward stream-based approaches such as CUT3R and STream3R
surpass optimization-based pipelines (DUSt3R-GA, MASt3R-GA)
in both accuracy and normal consistency, without causing a large
burden with the continuous updating mechanisms.

Video Depth Estimation. In Table 4, models are evaluated on
Sintel, Bonn, and KITTI. Under both scale-aligned and scale-shift
aligned protocols, π3 again delivers the most accurate depth with
the lowest absolute relative error (0.21–0.23) and highest inlier
ratio (δ < 1.25 up to 0.99). VGGT and CUT3R follow closely,
while MVDUSt3R+ demonstrates stable performance across vary-
ing numbers of input views. These results suggest that feed-forward
models can generalize to complex video geometry without per-
sequence optimization.

Novel View Synthesis. For single-image novel view synthesis
(Table 5), generative diffusion-based approaches have advanced
image quality on Tanks-and-Temples, RealEstate10K, and DL3DV
datasets. PE-Fields achieves the highest PSNR (22.1–22.2) and
lowest LPIPS (0.15–0.17), surpassing previous state-of-the-art
methods such as SEVA and GEN3C. Recent large multiview dif-
fusion models (e.g., See3D and MVGenMaster) show consistent
improvement in perceptual realism and structural similarity, mark-
ing a clear trend toward unified feed-forward novel view synthesis
and image generation.

Point Map Estimation. Table 3 reports evaluations on 7-
Scenes and NRGBD datasets. VGGT achieves the best over-
all results, attaining mean accuracy below 0.09 and the highest
normal consistency (0.89), confirming the effectiveness of large
transformer architectures in maintaining geometric fidelity. Feed-

5. Open Challenges

Though feed-forward 3D models have made notable progress and
achieved superior performance in recent years, there exist several
challenges that need further exploration. In this section, we provide

J. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

15

Methods

Sintel

Scale Alignment
Bonn

KITTI

Sintel

Scale & Shift Alignment
Bonn

KITTI

Abs Rel ↓

δ < 1.25 ↑

Abs Rel ↓

δ < 1.25 ↑

Abs Rel ↓

δ < 1.25 ↑

Abs Rel ↓

δ < 1.25 ↑

Abs Rel ↓

δ < 1.25 ↑

Abs Rel ↓

δ < 1.25 ↑

DUSt3R [WLC∗24a]
MASt3R [MDD25]
MonST3R [ZHH∗25]
Fast3R [YSL∗25]
MVDUSt3R+ [TFW∗25]
CUT3R [WZH∗25]
Stream3R [LLH∗25]
Aether [TZW∗25]
FLARE [ZWX∗25]
VGGT [WCK∗25]
π3 [WZZ∗25]

0.662
0.558
0.399
0.638
0.805
0.417
0.264
0.324
0.729
0.299
0.233

0.434
0.487
0.519
0.422
0.283
0.507
70.5
0.502
0.336
0.638
0.664

0.151
0.188
0.072
0.194
0.426
0.078
0.069
0.273
0.152
0.057
0.049

0.839
0.765
0.957
0.772
0.357
0.937
0.952
0.594
0.790
0.966
0.975

0.143
0.115
0.107
0.138
0.456
0.122
0.080
0.056
0.356
0.062
0.038

0.814
0.848
0.884
0.834
0.342
0.876
0.947
0.978
0.570
0.969
0.986

0.570
0.480
0.402
0.518
0.619
0.534
-
0.314
0.791
0.230
0.210

0.493
0.517
0.526
0.486
0.332
0.558
-
0.604
0.358
0.678
0.726

0.152
0.189
0.070
0.196
0.482
0.075
-
0.308
0.142
0.052
0.043

0.835
0.771
0.958
0.768
0.357
0.943
-
0.602
0.797
0.969
0.975

0.135
0.115
0.098
0.139
0.401
0.111
-
0.054
0.357
0.052
0.037

0.818
0.849
0.883
0.808
0.355
0.883
-
0.977
0.579
0.968
0.985

Table 4: Evaluation of video depth estimation on Sintel [BPT∗21], Bonn [PBL∗19] and KITTI [GLSU13]. Results are mainly adopted
from [WZZ∗25].

Methods

ZeroNVS [SLS∗24]
CameraCtrl [HXG∗24]
GenWarp [SFS∗24]
ViewCrafter [YXY∗24]
DimensionX [SCL∗24]
SEVA [ZGV∗25]
MVGenMaster [CYL∗25]
See3D [MGD∗25]
Voyager [HZW∗25]
GEN3C [RSH∗25]
PE-Fields [BLH25]

PSNR↑

Tanks-and-Temples
SSIM↑

LPIPS↓

PSNR↑

RealEstate10K
SSIM↑

LPIPS↓

PSNR↑

DL3DV
SSIM↑

LPIPS↓

13.14
15.34
16.45
17.18
17.78
17.61
18.03
18.35
18.61
19.18
22.12

0.327
0.534
0.513
0.589
0.635
0.621
0.622
0.641
0.669
0.681
0.732

0.516
0.331
0.377
0.346
0.228
0.235
0.253
0.244
0.238
0.207
0.174

15.23
17.74
15.30
17.75
18.21
17.58
17.87
18.24
18.56
20.64
21.65

0.540
0.681
0.538
0.681
0.717
0.688
0.701
0.735
0.723
0.754
0.816

0.386
0.278
0.371
0.315
0.307
0.334
0.321
0.293
0.264
0.229
0.162

14.17
16.31
15.81
17.24
18.22
18.01
17.71
18.41
18.84
19.14
22.23

0.441
0.552
0.531
0.571
0.653
0.638
0.586
0.631
0.636
0.658
0.742

0.481
0.352
0.382
0.329
0.201
0.214
0.277
0.215
0.227
0.198
0.154

Table 5: Evaluation of novel view synthesis from a single input image on Tanks-and-Temples [KPZK17], RealEstate10K [ZTF∗18], and
DL3DV [LST∗24] datasets. Results are mainly adopted from [BLH25].

an overview of typical challenges, share our humble opinions on
possible solutions, and highlight future research directions.

5.1. Limited Modality in Datasets

Most existing 3D reconstruction and view synthesis datasets have
a limited coverage of data modalities. Specifically, many widely-
used benchmarks, such as RealEstate10K [ZTF∗18] and MipN-
eRF360 [BMV∗22], comprise RGB images only without includ-
ing essential complementary signals like depth, LiDAR, or se-
mantic annotations. Even large-scale collections like Objaverse-
XL [DLW∗23] (10.2M objects) focus primarily on synthetic mesh
data, lacking the real-world data modalities needed to train robust
models. Many studies address this imbalance issue by merging
multiple datasets of different modalities, but this inevitably intro-
duces domain shifts and annotation inconsistencies. The modality
limitation is particularly acute in the area of dynamic scene un-
derstanding. While several datasets provide dynamic sequences,
those with comprehensive multi-modal annotations (e.g., synchro-
nized RGB, depth, optical flow, and 3D motion) remain signifi-
cantly fewer than their static counterparts. Most dynamic datasets
prioritize either camera motion or object movement, but rarely cap-
ture both simultaneously with full sensor suites. This scarcity of
richly annotated dynamic data severely constrains the development
of models capable of handling real-world scenarios that often in-
volve both camera motion and object motion.

A fundamental challenge emerges: how to create scalable,
modality-rich datasets that combine the diversity of synthetic col-
lections like Objaverse [DSS∗23] with the multi-sensor complete-

ness of real-world benchmarks such as ScanNet++ [YLND23].
Current approaches address this issue by patching together incom-
patible data sources, which ultimately limits progress toward gen-
eralizable 3D understanding. The field is facing an urgent need of
comprehensive resources that provide aligned multi-modal signals,
including RGB, depth, and semantics, all collected under a unified
protocol for mitigating the data modality limitation.

5.2. Reconstruction Accuracy

Feed-forward 3D reconstruction models have made notable
progress in recent years. However, their reconstruction accuracy,
particularly in terms of depth map precision, is still inferior to
traditional multiview stereo (MVS) methods [GCS06, YLL∗18,
ZPHW23] that explicitly utilize camera parameters for all input
frames. Specifically, MVS approaches typically leverage known
camera parameters and hypothesized depth sets to construct cost
volumes, subsequently processed to predict accurate depth or dis-
parity maps. An intriguing hypothesis is that feed-forward 3D re-
construction models might spontaneously learn an approximation
of such cost volumes. Modern feed-forward reconstruction mod-
els [WCK∗25, YSL∗25] mostly employ self-attention layers, the-
oretically enabling them to approximate or even exceed the rep-
resentational capacity of traditional cost volumes. With sufficient
high-quality training data, these feed-forward models have the po-
tential to match and even surpass the accuracy of MVS-based meth-
ods. Moreover, incorporating explicit camera parameters or addi-
tional priors into the feature backbone, such as through Diffusion
Transformers [PX23], offers another promising avenue to improve

16

J. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

the reconstruction accuracy. Consequently, we anticipate that feed-
forward models will continue to evolve, eventually much outper-
forming traditional MVS methods and achieving sensor-level ac-
curacy, comparable to technologies like LiDAR or high-precision
scanning systems.

infrastructure for simulation and maintenance planning. Addition-
ally, 3D reconstruction can help cultural heritage preservation, as it
allows ancient artifacts and statues to be digitally preserved before
they deteriorate.

5.3. Free-viewpoint Rendering

The challenge of free-viewpoint rendering lies in the difficulty of
generating high-quality novel views that are far from the train-
ing views, primarily due to disocclusions, geometric uncertainty,
and limited generalization of feed-forward models. When extrap-
olating beyond the input camera distribution, unseen regions often
lead to artifacts such as blurring, ghosting, or incorrect geometry,
as existing methods rely heavily on local consistency and struggle
to infer plausible content for occluded areas. Additionally, view-
dependent effects and complex light transport further complicate
synthesis, requiring models to reason beyond interpolation-based
priors. Addressing this challenge demands advancements in scene
understanding, robust geometric priors, and techniques that can hal-
lucinate missing details while maintaining consistency across novel
views.

5.4. Long Context Input

Existing methods for 3D geometry reasoning and novel view syn-
thesis often rely on full attention mechanisms, which lead to a cu-
bic increase in token count and computational cost. For example,
inferring from 50 images with VGGT [WCK∗25] requires approx-
imately 21 GB of GPU memory, while scaling to 150 images - even
with advanced techniques like FlashAttention2 [Dao24] - demands
around 43 GB. Training on more than 32 views remains infeasible
even on the most powerful GPUs. A promising alternative is the
use of recurrent mechanisms, such as Cut3R [WZH∗25], which in-
crementally integrate new views while maintaining a memory state.
Although this approach keeps inference memory usage consistently
low (i.e., around 8 GB in practice), it suffers from forgetting previ-
ously seen information, leading to significant performance degra-
dation as the number of input views increases. Efficiently reasoning
over hundreds or even thousands of views while keeping memory
and computation costs manageable remains an open and pressing
challenge.

6. Social Impacts

Feed-forward 3D reconstruction and view synthesis have gained
considerable attention recently due to their broad applications
across various industries. This section will discuss its applications
and misuses from a societal aspect.

6.1. Applications

3D reconstruction models have a wide range of applications with
positive societal impacts. To name a few, they have the potential
to transform the film and gaming industries with more realistic vi-
sual effects and production speed by using reconstructed or gener-
ated 3D assets. They are also valuable in the development of smart
cities, where they can be used to create "digital twins" of critical

6.2. Misuse

The widespread availability of 3D reconstruction models could in-
troduce various misuses. One typical concern is related to privacy.
For example, private property could be reconstructed without the
owner’s permission simply by taking a few pictures. To address
this issue, new regulations should be established as 3D reconstruc-
tion technologies become increasingly accessible. In addition, the
generative capabilities of feed-forward 3D reconstruction models
can be misused to create false evidence, such as fabricated crime
scenes. To handle such misuse, advanced detection models should
be developed that can distinguish between generated and real con-
tent. People can also develop techniques to add "invisible water-
marks" on generated outputs, allowing simple decoding to verify if
content is artificially created.

6.3. Environment

Feed-forward 3D reconstruction models inherently demand sub-
stantial GPU resources and energy because they usually need to
learn generic scene priors from large-scale datasets. Their inference
stage, though, is more efficient: unlike optimization-based methods
that update network weights at runtime, feed-forward models pro-
duce the results in a single pass within seconds. To further reduce
computational costs, a promising research direction is to improve
model generalizability. A pretrained model with strong generaliza-
tion across diverse datasets can significantly accelerate downstream
training by offering rich semantic information.

7. Conclusion

Feed-forward 3D reconstruction and view synthesis have redefined
the landscape of 3D vision, enabling real-time, generalizable, and
scalable 3D understanding across a wide range of tasks and appli-
cations. This review covers the main approaches in feed-forward
3D reconstruction and view synthesis. Specifically, we provide an
overview of these methods based on their underlying representa-
tions, such as NeRF, 3DGS, and Pointmap. In addition, we discuss
the tasks and applications of the feed-forward approaches, rang-
ing from image and video generation to various types of 3D re-
construction. We also introduce commonly used datasets and eval-
uation metrics for assessing the performance of 3D feed-forward
models in these tasks. Finally, we summarize the open challenges
and future directions, including the need for more diverse modal-
ities, more accurate reconstruction, free-viewpoint synthesis, and
long-context generation.

Acknowledgments

Jiahui Zhang, Muyu Xu, Kunhao Liu and Shijian Lu are funded
by the Ministry of Education Singapore, under the Tier-2 project
scheme with a project number MOE-T2EP20123-0003.

J. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

17

References

[AKP∗25] AN H., KIM J. H., PARK S., JUNG J., HAN J., HONG S.,
KIM S.: Cross-view completion models are zero-shot correspondence
estimators. In Proceedings of the Computer Vision and Pattern Recogni-
tion Conference (2025). 11

[AMBG∗22] AZINOVI ´C D., MARTIN-BRUALLA R., GOLDMAN D. B.,
NIESSNER M., THIES J.: Neural rgb-d surface reconstruction. In Pro-
ceedings of the IEEE/CVF Conference on Computer Vision and Pattern
Recognition (2022), pp. 6290–6301. 14

[BCD∗21] BARUCH G., CHEN Z., DEHGHAN A., DIMRY T., FEIGIN
Y., FU P., GEBAUER T., JOFFE B., KURZ D., SCHWARTZ A., ET AL.:
Arkitscenes: A diverse real-world dataset for 3d indoor scene under-
arXiv preprint arXiv:2111.08897
standing using mobile rgb-d data.
(2021). 13

[BKN∗17] BRACHMANN E., KRULL A., NOWOZIN S., SHOTTON J.,
MICHEL F., GUMHOLD S., ROTHER C.: Dsac-differentiable ransac for
camera localization. In CVPR (2017), pp. 6684–6692. 4

[BLH25] BAI Y., LI H., HUANG Q.: Positional encoding field. arXiv

preprint arXiv:2510.20385 (2025). 15

[BMV∗22] BARRON J. T., MILDENHALL B., VERBIN D., SRINIVASAN
P. P., HEDMAN P.: Mip-nerf 360: Unbounded anti-aliased neural radi-
ance fields. In Proceedings of the IEEE/CVF conference on computer
vision and pattern recognition (2022), pp. 5470–5479. 13, 15

[BPT∗21] BOZIC A., PALAFOX P., THIES J., DAI A., NIESSNER M.:
Transformerfusion: Monocular rgb scene reconstruction using trans-
formers. Advances in Neural Information Processing Systems 34 (2021),
1403–1414. 14, 15

[BR18] BRACHMANN E., ROTHER C.: Learning less is more-6d camera
localization via 3d surface regression. In CVPR (2018), pp. 4654–4662.
4

[BR21] BRACHMANN E., ROTHER C.: Visual camera re-localization
IEEE transactions on pattern

from rgb and rgb-d images using dsac.
analysis and machine intelligence 44, 9 (2021), 5847–5865. 4

[BSQ∗25] BAHMANI S., SKOROKHODOV I., QIAN G., SIAROHIN A.,
MENAPACE W., TAGLIASACCHI A., LINDELL D. B., TULYAKOV S.:
Ac3d: Analyzing and improving 3d camera control in video diffusion
transformers. In Proceedings of the Computer Vision and Pattern Recog-
nition Conference (2025), pp. 22875–22889. 12

[BSS∗24] BAHMANI S., SKOROKHODOV I., SIAROHIN A., MENAPACE
W., QIAN G., VASILKOVSKY M., LEE H.-Y., WANG C., ZOU J.,
TAGLIASACCHI A., ET AL.: Vd3d: Taming large video diffusion trans-
formers for 3d camera control. arXiv preprint arXiv:2407.12781 (2024).
12

[BXF∗25] BAI J., XIA M., FU X., WANG X., MU L., CAO J., LIU Z.,
HU H., BAI X., WAN P., ET AL.: Recammaster: Camera-controlled gen-
erative rendering from a single video. arXiv preprint arXiv:2503.11647
(2025). 12

[BXW∗24] BAI J., XIA M., WANG X., YUAN Z., FU X., LIU Z.,
HU H., WAN P., ZHANG D.: Syncammaster: Synchronizing multi-
arXiv preprint
camera video generation from diverse viewpoints.
arXiv:2412.07760 (2024). 12

[CBLPM21] CHIBANE J., BANSAL A., LAZOVA V., PONS-MOLL G.:
Stereo radiance fields (srf): Learning view synthesis for sparse views of
novel scenes. In Proceedings of the IEEE/CVF Conference on Computer
Vision and Pattern Recognition (2021), pp. 7911–7920. 3

[CCP∗24] CHEN S., CHEN X., PANG A., ZENG X., CHENG W., FU Y.,
YIN F., WANG B., YU J., YU G., ET AL.: Meshxl: Neural coordinate
field for generative 3d foundation models. Advances in Neural Informa-
tion Processing Systems 37 (2024), 97141–97166. 7

[CCX∗25] CHEN X., CHEN Y., XIU Y., GEIGER A., CHEN A.: Easi3r:
Estimating disentangled motion from dust3r without training. arXiv.org
(2025). 10

[CDF∗17] CHANG A., DAI A., FUNKHOUSER T., HALBER M., NIESS-
NER M., SAVVA M., SONG S., ZENG A., ZHANG Y.: Matterport3d:
arXiv preprint
Learning from rgb-d data in indoor environments.
arXiv:1709.06158 (2017). 13

[CFG∗15] CHANG A. X., FUNKHOUSER T., GUIBAS L., HANRAHAN
P., HUANG Q., LI Z., SAVARESE S., SAVVA M., SONG S., SU H.,
ET AL.: Shapenet: An information-rich 3d model repository. arXiv
preprint arXiv:1512.03012 (2015). 13

[CHH∗24] CHEN Y., HE T., HUANG D., YE W., CHEN S., TANG J.,
CHEN X., CAI Z., YANG L., YU G., ET AL.: Meshanything: Artist-
created mesh generation with autoregressive transformers. arXiv preprint
arXiv:2406.10163 (2024). 7

[CKNH20] CHEN T., KORNBLITH S., NOROUZI M., HINTON G.: A
simple framework for contrastive learning of visual representations. In
International conference on machine learning (2020), PmLR, pp. 1597–
1607. 3

[CLC∗22] CHAN E. R., LIN C. Z., CHAN M. A., NAGANO K., PAN B.,
DE MELLO S., GALLO O., GUIBAS L. J., TREMBLAY J., KHAMIS S.,
ET AL.: Efficient geometry-aware 3d generative adversarial networks. In
Proceedings of the IEEE/CVF conference on computer vision and pat-
tern recognition (2022), pp. 16123–16133. 3, 7, 11

[CLTS24] CHARATAN D., LI S. L., TAGLIASACCHI A., SITZMANN V.:
pixelsplat: 3d gaussian splats from image pairs for scalable generaliz-
able 3d reconstruction. In Proceedings of the IEEE/CVF conference on
computer vision and pattern recognition (2024), pp. 19457–19467. 1, 5,
9

[CLW∗23] CONG W., LIANG H., WANG P., FAN Z., CHEN T., VARMA
M., WANG Y., WANG Z.: Enhancing nerf akin to enhancing llms:
In Pro-
Generalizable nerf transformer with mixture-of-view-experts.
ceedings of the IEEE/CVF International Conference on Computer Vision
(2023), pp. 3193–3204. 3

[CMH20] CABON Y., MURRAY N., HUMENBERGER M.: Virtual kitti 2.

arXiv preprint arXiv:2001.10773 (2020). 13

[CMK∗21] CHAN E. R., MONTEIRO M., KELLNHOFER P., WU J.,
WETZSTEIN G.: pi-gan: Periodic implicit generative adversarial net-
works for 3d-aware image synthesis. In Proceedings of the IEEE/CVF
conference on computer vision and pattern recognition (2021), pp. 5799–
5809. 11

[CNC∗23] CHAN E. R., NAGANO K., CHAN M. A., BERGMAN A. W.,
PARK J. J., LEVY A., AITTALA M., DE MELLO S., KARRAS T., WET-
ZSTEIN G.: Generative novel view synthesis with 3d-aware diffusion
models. In Proceedings of the IEEE/CVF International Conference on
Computer Vision (2023), pp. 4217–4229. 11

[CSA∗25] CABON Y., STOFFL L., ANTSFELD L., CSURKA G.,
CHIDLOVSKII B., REVAUD J., LEROY V.: Must3r: Multi-view network
for stereo 3d reconstruction. In Proceedings of the Computer Vision and
Pattern Recognition Conference (2025), pp. 1050–1060. 4

[CWY∗24] CHEN Y., WANG J., YANG Z., MANIVASAGAM S., URTA-
SUN R.: G3r: Gradient guided generalizable reconstruction. In European
Conference on Computer Vision (2024), Springer, pp. 305–323. 6

[CXE∗24] CHEN A., XU H., ESPOSITO S., TANG S., GEIGER A.: Lara:
In European Conference on

Efficient large-baseline radiance fields.
Computer Vision (2024), Springer. 6

[CXW∗23] CHEN Y., XU H., WU Q., ZHENG C., CHAM T.-J., CAI
J.: Explicit correspondence matching for generalizable neural radiance
fields. arXiv preprint arXiv:2304.12294 (2023). 3

[CXZ∗20] CHENG S., XU Z., ZHU S., LI Z., LI L. E., RAMAMOORTHI
R., SU H.: Deep stereo using adaptive thin volume representation with
uncertainty awareness. In Proceedings of the IEEE/CVF conference on
computer vision and pattern recognition (2020), pp. 2524–2534. 3
[CXZ∗21] CHEN A., XU Z., ZHAO F., ZHANG X., XIANG F., YU J.,
SU H.: Mvsnerf: Fast generalizable radiance field reconstruction from
multi-view stereo. In Proceedings of the IEEE/CVF international con-
ference on computer vision (2021), pp. 14124–14133. 3, 4

18

J. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

[CXZ∗24] CHEN Y., XU H., ZHENG C., ZHUANG B., POLLEFEYS M.,
GEIGER A., CHAM T.-J., CAI J.: Mvsplat: Efficient 3d gaussian splat-
ting from sparse multi-view images. In European Conference on Com-
puter Vision (2024), Springer, pp. 370–386. 6

[CYL∗25] CAO C., YU C., LIU S., WANG F., XUE X., FU Y.: Mv-
genmaster: Scaling multi-view generation from any image via 3d priors
enhanced diffusion model. In Proceedings of the Computer Vision and
Pattern Recognition Conference (2025), pp. 6045–6056. 15

[CYY24] CHEN Z., YANG J., YANG H.: Pref3r: Pose-free feed-forward
arXiv

3d gaussian splatting from variable-length image sequence.
preprint arXiv:2411.16877 (2024). 6, 10

[CZL∗25] CAO C., ZHOU J., LI S., LIANG J., YU C., WANG F., XUE
X., FU Y.: Uni3c: Unifying precisely 3d-enhanced camera and human
motion controls for video generation. arXiv.org (2025). 11

[CZX∗24] CHEN Y., ZHENG C., XU H., ZHUANG B., VEDALDI A.,
CHAM T.-J., CAI J.: Mvsplat360: Feed-forward 360 scene synthesis
from sparse views. arXiv preprint arXiv:2411.04924 (2024). 6

[Dao24] DAO T.: FlashAttention-2: Faster attention with better paral-
lelism and work partitioning. In International Conference on Learning
Representations (ICLR) (2024). 16

[DBK∗20] DOSOVITSKIY A., BEYER L., KOLESNIKOV A., WEIS-
SENBORN D., ZHAI X., UNTERTHINER T., DEHGHANI M., MIN-
DERER M., HEIGOLD G., GELLY S., ET AL.: An image is worth 16x16
arXiv preprint
words: Transformers for image recognition at scale.
arXiv:2010.11929 (2020). 4, 5

[DCS∗17] DAI A., CHANG A. X., SAVVA M., HALBER M.,
FUNKHOUSER T., NIESSNER M.: Scannet: Richly-annotated 3d recon-
structions of indoor scenes. In CVPR (2017), pp. 5828–5839. 13, 14

[DFK∗22] DOWNS L., FRANCIS A., KOENIG N., KINMAN B., HICK-
MAN R., REYMANN K., MCHUGH T. B., VANHOUCKE V.: Google
scanned objects: A high-quality dataset of 3d scanned household items.
In 2022 International Conference on Robotics and Automation (ICRA)
(2022), IEEE, pp. 2553–2560. 13

[DG24] DAO T., GU A.: Transformers are ssms: Generalized models and
efficient algorithms through structured state space duality. arXiv preprint
arXiv:2405.21060 (2024). 5

[DGM∗22] DOERSCH C., GUPTA A., MARKEEVA L., RECASENS A.,
SMAIRA L., AYTAR Y., CARREIRA J., ZISSERMAN A., YANG Y.: Tap-
vid: A benchmark for tracking any point in a video. Advances in Neural
Information Processing Systems 35 (2022), 13610–13626. 14

[DLW∗23] DEITKE M., LIU R., WALLINGFORD M., NGO H., MICHEL
O., KUSUPATI A., FAN A., LAFORTE C., VOLETI V., GADRE S. Y.,
ET AL.: Objaverse-xl: A universe of 10m+ 3d objects. Advances in
Neural Information Processing Systems 36 (2023), 35799–35813. 13,
15

[DSS∗23] DEITKE M., SCHWENK D., SALVADOR J., WEIHS L.,
MICHEL O., VANDERBILT E., SCHMIDT L., EHSANI K., KEMBHAVI
A., FARHADI A.: Objaverse: A universe of annotated 3d objects.
In
Proceedings of the IEEE/CVF conference on computer vision and pat-
tern recognition (2023), pp. 13142–13153. 3, 13, 15

[DSTS23] DU Y., SMITH C., TEWARI A., SITZMANN V.: Learning to
render novel views from wide-baseline stereo pairs. In Proceedings of
the IEEE/CVF Conference on Computer Vision and Pattern Recognition
(2023), pp. 4970–4980. 8

[DTX∗25] DENG K., TI Z., XU J., YANG J., XIE J.: Vggt-long: Chunk
it, loop it, align it–pushing vggt’s limits on kilometer-scale long rgb se-
quences. arXiv preprint arXiv:2507.16443 (2025). 1, 5

[DWL∗25] DONG S., WANG S., LIU S., CAI L., FAN Q., KANNALA J.,
YANG Y.: Reloc3r: Large-scale training of relative camera pose regres-
sion for generalizable, fast, and accurate visual localization. In Proceed-
ings of the Computer Vision and Pattern Recognition Conference (2025),
pp. 16739–16752. 12

[DWZ∗22] DONG S., WANG S., ZHUANG Y., KANNALA J., POLLE-
FEYS M., CHEN B.: Visual localization via few-shot scene region clas-
sification. In 2022 International Conference on 3D Vision (3DV) (2022),
IEEE, pp. 393–402. 4

[DZG∗23] DAI Q., ZHU Y., GENG Y., RUAN C., ZHANG J., WANG
H.: Graspnerf: Multiview-based 6-dof grasp detection for transparent
and specular objects using generalizable nerf, 2023. URL: https://
arxiv.org/abs/2210.06575, arXiv:2210.06575. 12

[DZW∗24] DUISTERHOF B., ZUST L., WEINZAEPFEL P., LEROY V.,
CABON Y., REVAUD J.: Mast3r-sfm: a fully-integrated solution for
unconstrained structure-from-motion. arXiv preprint arXiv:2409.19152
(2024). 11

[ERO21] ESSER P., ROMBACH R., OMMER B.: Taming transformers for
high-resolution image synthesis. In Proceedings of the IEEE/CVF con-
ference on computer vision and pattern recognition (2021), pp. 12873–
12883. 8

[EZLT25] ELFLEIN S., ZHOU Q., LEAL-TAIXÉ L.: Light3r-sfm: To-
wards feed-forward structure-from-motion. In Proceedings of the Com-
puter Vision and Pattern Recognition Conference (2025), pp. 16774–
16784. 4

[FB81] FISCHLER M. A., BOLLES R. C.: Random sample consensus: a
paradigm for model fitting with applications to image analysis and auto-
mated cartography. Communications of the ACM 24, 6 (1981), 381–395.
9

[FLT∗24] FENG W., LIU J., TU P., QI T., SUN M., MA T., ZHAO S.,
ZHOU S., HE Q.: I2vcontrol-camera: Precise video camera control with
adjustable motion strength. arXiv preprint arXiv:2411.06525 (2024). 12

[FSG17] FAN H., SU H., GUIBAS L. J.: A point set generation net-
work for 3d object reconstruction from a single image. In Proceedings of
the IEEE conference on computer vision and pattern recognition (2017),
pp. 605–613. 2

[FZC∗24a] FAN Z., ZHANG J., CONG W., WANG P., LI R., WEN K.,
ZHOU S., KADAMBI A., WANG Z., XU D., ET AL.: Large spatial
model: End-to-end unposed images to semantic 3d. Advances in neu-
ral information processing systems 37 (2024), 40212–40229. 10

[FZC∗24b] FAN Z., ZHANG J., CONG W., WANG P., LI R., WEN K.,
ZHOU S., KADAMBI A., WANG Z., XU D., IVANOVIC B., PAVONE
M., WANG Y.: Large spatial model: End-to-end unposed images to se-
mantic 3d, 2024. URL: https://arxiv.org/abs/2410.18956,
arXiv:2410.18956. 12

[FZD∗24] FEI X., ZHENG W., DUAN Y., ZHAN W., TOMIZUKA M.,
KEUTZER K., LU J.: Driv3r: Learning dense 4d reconstruction for au-
tonomous driving. arXiv preprint arXiv:2412.06777 (2024). 4, 10

[FZW∗25] FENG H., ZHANG J., WANG Q., YE Y., YU P., BLACK
M. J., DARRELL T., KANAZAWA A.: St4rtrack: Simultaneous 4d re-
construction and tracking in the world. arXiv.org (2025). 11

[GCS06] GOESELE M., CURLESS B., SEITZ S. M.: Multi-view stereo
revisited. In 2006 IEEE Computer Society Conference on Computer Vi-
sion and Pattern Recognition (CVPR’06) (2006), vol. 2, IEEE, pp. 2402–
2409. 15

[GFZ∗20] GU X., FAN Z., ZHU S., DAI Z., TAN F., TAN P.: Cascade
cost volume for high-resolution multi-view stereo and stereo matching.
In Proceedings of the IEEE/CVF conference on computer vision and pat-
tern recognition (2020), pp. 2495–2504. 3

[GHH∗24] GAO R., HOLYNSKI A., HENZLER P., BRUSSEE A.,
MARTIN-BRUALLA R., SRINIVASAN P., BARRON J. T., POOLE B.:
Cat3d: Create anything in 3d with multi-view diffusion models. arXiv
preprint arXiv:2405.10314 (2024). 8

[GLSU13] GEIGER A., LENZ P., STILLER C., URTASUN R.: Vision
meets robotics: The kitti dataset. The international journal of robotics
research 32, 11 (2013), 1231–1237. 15

[GLWT21] GU J., LIU L., WANG P., THEOBALT C.: Stylenerf: A style-
based 3d-aware generator for high-resolution image synthesis. arXiv
preprint arXiv:2110.08985 (2021). 11

J. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

19

[GMJ19] GKIOXARI G., MALIK J., JOHNSON J.: Mesh r-cnn. In Pro-
ceedings of the IEEE/CVF international conference on computer vision
(2019), pp. 9785–9795. 7

[GTL∗23] GU J., TREVITHICK A., LIN K.-E., SUSSKIND J. M.,
THEOBALT C., LIU L., RAMAMOORTHI R.: Nerfdiff: Single-image
view synthesis with nerf-guided distillation from 3d-aware diffusion.
In International Conference on Machine Learning (2023), PMLR,
pp. 11808–11826. 11

[HAJ∗25] HAN J., AN H., JUNG J., NARIHIRA T., SEO J., FUKUDA
K., KIM C., HONG S., MITSUFUJI Y., KIM S.: Dˆ 2ust3r: Enhancing
3d reconstruction with 4d pointmaps for dynamic scenes. arXiv preprint
arXiv:2504.06264 (2025). 11

[HBM∗24] HÖLLEIN L., BOŽI ˇC A., MÜLLER N., NOVOTNY D.,
TSENG H.-Y., RICHARDT C., ZOLLHÖFER M., NIESSNER M.: Viewd-
iff: 3d-consistent image generation with text-to-image models. In Pro-
ceedings of the IEEE/CVF conference on computer vision and pattern
recognition (2024), pp. 5043–5052. 8

[HGDG17] HE K., GKIOXARI G., DOLLÁR P., GIRSHICK R.: Mask r-
cnn. In Proceedings of the IEEE international conference on computer
vision (2017), pp. 2961–2969. 7

[HGL∗25] HU W., GAO X., LI X., ZHAO S., CUN X., ZHANG Y.,
QUAN L., SHAN Y.: Depthcrafter: Generating consistent long depth
sequences for open-world videos. 10

[HH24] HYUN S., HEO J.-P.: Gsgan: Adversarial learning for hierarchi-
cal generation of 3d gaussian splats. Advances in Neural Information
Processing Systems 37 (2024), 67987–68012. 11

[HJS∗24a] HONG S., JUNG J., SHIN H., HAN J., YANG J., LUO C.,
KIM S.: Pf3plat: Pose-free feed-forward 3d gaussian splatting. arXiv
preprint arXiv:2410.22128 (2024). 9

[HJS∗24b] HONG S., JUNG J., SHIN H., YANG J., KIM S., LUO C.:
Unifying correspondence pose and nerf for generalized pose-free novel
view synthesis. In Proceedings of the IEEE/CVF Conference on Com-
puter Vision and Pattern Recognition (2024), pp. 20196–20206. 9

[HMR19] HENZLER P., MITRA N. J., RITSCHEL T.:

Escaping
In Proceedings of
plato’s cave: 3d shape from adversarial rendering.
the IEEE/CVF International Conference on Computer Vision (2019),
pp. 9984–9993. 11

[HSG∗22] HO J., SALIMANS T., GRITSENKO A., CHAN W., NOROUZI
M., FLEET D. J.: Video diffusion models. Advances in Neural Informa-
tion Processing Systems 35 (2022), 8633–8646. 9

[HST∗24] HUANG Z., STOJANOV S., THAI A., JAMPANI V., REHG
J. M.: Zeroshape: Regression-based zero-shot shape reconstruction. In
Proceedings of the IEEE/CVF Conference on Computer Vision and Pat-
tern Recognition (2024), pp. 10061–10071. 7

[HWG∗25] HUANG G., WANG R., GAO X., SUN C., WU Y., GAO S.,
JIA Y.: Longsplat: Online generalizable 3d gaussian splatting from long
sequence images. arXiv preprint arXiv:2507.16144 (2025). 6

[HWW25] HU J., WANG S., WANG X.: Pe3r: Perception-efficient 3d

reconstruction. arXiv preprint arXiv:2503.07507 (2025). 12

[HWZC24] HOU C., WEI G., ZENG Y., CHEN Z.: Training-free camera
control for video generation. arXiv preprint arXiv:2406.10126 (2024).
12

[HXG∗24] HE H., XU Y., GUO Y., WETZSTEIN G., DAI B., LI H.,
YANG C.: Cameractrl: Enabling camera control for text-to-video gener-
ation. arXiv preprint arXiv:2404.02101 (2024). 12, 15

[HYL∗25] HE H., YANG C., LIN S., XU Y., WEI M., GUI L., ZHAO
Q., WETZSTEIN G., JIANG L., LI H.: Cameractrl ii: Dynamic scene
exploration via camera-controlled video diffusion models. arXiv preprint
arXiv:2503.10592 (2025). 12

[HZ03] HARTLEY R., ZISSERMAN A.: Multiple view geometry in com-

puter vision. Cambridge university press, 2003. 9

[HZG∗23] HONG Y., ZHANG K., GU J., BI S., ZHOU Y., LIU D., LIU
F., SUNKAVALLI K., BUI T., TAN H.: Lrm: Large reconstruction model

for single image to 3d. arXiv preprint arXiv:2311.04400 (2023). 1, 3, 4,
5, 7

[HZW∗25] HUANG T., ZHENG W., WANG T., LIU Y., WANG Z., WU
J., JIANG J., LI H., LAU R. W., ZUO W., ET AL.: Voyager: Long-range
and world-consistent video diffusion for explorable 3d scene generation.
arXiv preprint arXiv:2506.04225 (2025). 15

[JA21]

JANG W., AGAPITO L.: Codenerf: Disentangled neural radiance
fields for object categories. In Proceedings of the IEEE/CVF Interna-
tional Conference on Computer Vision (2021), pp. 12949–12958. 3, 4

[JDV∗14]

JENSEN R., DAHL A., VOGIATZIS G., TOLA E., AANÆS H.:
Large scale multi-view stereopsis evaluation. In CVPR (2014), pp. 406–
413. 13

[JJGZ24]

JIANG H., JIANG Z., GRAUMAN K., ZHU Y.: Few-view ob-
ject reconstruction with unknown categories and camera poses. In 2024
International Conference on 3D Vision (3DV) (2024), IEEE, pp. 31–41.
10
[JJT∗25]

JIN H., JIANG H., TAN H., ZHANG K., BI S., ZHANG T.,
LUAN F., SNAVELY N., XU Z.: Lvsm: A large view synthesis model
with minimal 3d inductive bias. In The Thirteenth International Confer-
ence on Learning Representations (2025). 1, 8

[JJZH23]

JIANG H., JIANG Z., ZHAO Y., HUANG Q.: Leap: Lib-
arXiv preprint

erate sparse-view 3d modeling from camera poses.
arXiv:2310.01410 (2023). 10

[JLF22]

JOHARI M. M., LEPOITTEVIN Y., FLEURET F.:

Geon-
In Proceedings of the
erf: Generalizing nerf with geometry priors.
IEEE/CVF Conference on Computer Vision and Pattern Recognition
(2022), pp. 18365–18375. 3

[JMX∗25]

JIANG L., MAO Y., XU L., LU T., REN K., JIN Y., XU X.,
YU M., PANG J., ZHAO F., ET AL.: Anysplat: Feed-forward 3d gaussian
splatting from unconstrained views. arXiv preprint arXiv:2505.23716
(2025). 6

[JN23]

JUN H., NICHOL A.: Shap-e: Generating conditional 3d implicit

functions. arXiv preprint arXiv:2305.02463 (2023). 3, 6, 7

[JTL∗25]

JIN L., TUCKER R., LI Z., FOUHEY D., SNAVELY N.,
HOLYNSKI A.: Stereo4d: Learning how things move in 3d from internet
stereo videos. 11

[JTW∗25]

JIANG H., TAN H., WANG P., JIN H., ZHAO Y., BI
S., ZHANG K., LUAN F., SUNKAVALLI K., HUANG Q., ET AL.:
Rayzer: A self-supervised large view synthesis model. arXiv preprint
arXiv:2505.00702 (2025). 8

[JWL∗25]

JANG W., WEINZAEPFEL P., LEROY V., AGAPITO L., RE-
VAUD J.: Pow3r: Empowering unconstrained 3d reconstruction with
In Proceedings of the Computer Vision and
camera and scene priors.
Pattern Recognition Conference (2025), pp. 1071–1081. 5

[JXX∗25]

JIANG H., XU Z., XIE D., CHEN Z., JIN H., LUAN F., SHU
Z., ZHANG K., BI S., SUN X., ET AL.: Megasynth: Scaling up 3d scene
reconstruction with synthesized data. In Proceedings of the Computer
Vision and Pattern Recognition Conference (2025), pp. 16441–16452.
13
[JZL∗25]

JIANG Z., ZHENG C., LAINA I., LARLUS D., VEDALDI A.:
Geo4d: Leveraging video generators for geometric 4d scene reconstruc-
tion, 2025. 11

[KCH∗24] KUANG Z., CAI S., HE H., XU Y., LI H., GUIBAS L. J.,
WETZSTEIN G.: Collaborative video diffusion: Consistent multi-video
generation with camera control. Advances in Neural Information Pro-
cessing Systems 37 (2024), 16240–16271. 12

[KDSB22] KULHÁNEK J., DERNER E., SATTLER T., BABUŠKA R.:
Viewformer: Nerf-free neural rendering from few images using trans-
formers. In European Conference on Computer Vision (2022), Springer,
pp. 198–216. 8

[KKLD23] KERBL B., KOPANAS G., LEIMKÜHLER T., DRETTAKIS G.:
3d gaussian splatting for real-time radiance field rendering. ACM Trans.
Graph. 42, 4 (2023), 139–1. 2, 5

20

J. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

[KPZK17] KNAPITSCH A., PARK J., ZHOU Q.-Y., KOLTUN V.: Tanks
and temples: Benchmarking large-scale scene reconstruction. ACM
Transactions on Graphics (ToG) 36, 4 (2017), 1–13. 13, 15

[KRG∗23] KARAEV N., ROCCO I., GRAHAM B., NEVEROVA N.,
VEDALDI A., RUPPRECHT C.: Dynamicstereo: Consistent dynamic
depth from stereo videos. In Proceedings of the IEEE/CVF Conference
on Computer Vision and Pattern Recognition (2023), pp. 13229–13239.
13

[KRH21] KOPF J., RONG X., HUANG J.-B.: Robust consistent video

depth estimation. In CVPR (2021). 10

[KRS∗25] KIRSCHSTEIN T., ROMERO J., SEVASTOPOLSKY A.,
NIESSNER M., SAITO S.: Avat3r: Large animatable gaussian re-
construction model for high-fidelity 3d head avatars. arXiv preprint
arXiv:2502.20220 (2025). 12

[KYP∗24] KANG G., YOO J., PARK J., NAM S., IM H., SHIN S., KIM
S., PARK E.: Selfsplat: Pose-free and 3d prior-free generalizable 3d
gaussian splatting. arXiv preprint arXiv:2411.17190 (2024). 6, 10
[LCG∗25] LIANG H., CAO J., GOEL V., QIAN G., KOROLEV S., TER-
ZOPOULOS D., PLATANIOTIS K. N., TULYAKOV S., REN J.: Wonder-
land: Navigating 3d scenes from a single image. In Proceedings of the
Computer Vision and Pattern Recognition Conference (2025), pp. 798–
810. 5

[LCR24] LEROY V., CABON Y., REVAUD J.: Grounding image matching
in 3d with mast3r. In European Conference on Computer Vision (2024),
Springer, pp. 71–91. 1, 4, 6, 11, 12

[LDW∗25] LIU Y., DONG S., WANG S., YIN Y., YANG Y., FAN Q.,
CHEN B.: Slam3r: Real-time dense scene reconstruction from monocu-
lar rgb videos. In Proceedings of the Computer Vision and Pattern Recog-
nition Conference (2025), pp. 16651–16662. 4, 12, 14

[LFS∗21] LI J., FENG Z., SHE Q., DING H., WANG C., LEE G. H.:
Mine: Towards continuous depth mpi with nerf for novel view synthesis.
In Proceedings of the IEEE/CVF International Conference on Computer
Vision (2021), pp. 12578–12588. 4

[LFTL24] LI Y., FANG Y., TOMBARI F., LEE G. H.: Smilesplat: Gener-
alizable gaussian splats for unconstrained sparse images. arXiv preprint
arXiv:2411.18072 (2024). 6, 10

[LGD∗24] LU L., GAO H., DAI T., ZHA Y., HOU Z., WU J., XIA S.-T.:
Large point-to-gaussian model for image-to-3d generation. In Proceed-
ings of the 32nd ACM International Conference on Multimedia (2024),
pp. 10843–10852. 6

[LGL∗24] LONG X., GUO Y.-C., LIN C., LIU Y., DOU Z., LIU L., MA
Y., ZHANG S.-H., HABERMANN M., THEOBALT C., ET AL.: Won-
der3d: Single image to 3d using cross-domain diffusion. In Proceedings
of the IEEE/CVF conference on computer vision and pattern recognition
(2024), pp. 9970–9980. 5, 7

[LGZ∗24] LI H., GAO Y., ZHANG D., WU C., DAI Y., ZHAO C., FENG
H., DING E., WANG J., HAN J.: Ggrt: Towards generalizable 3d gaus-
sians without pose priors in real-time. arXiv e-prints (2024), arXiv–2403.
5, 9

[LH99] LUO B., HANCOCK E. R.: Procrustes alignment with the em
algorithm. In International Conference on Computer Analysis of Images
and Patterns (1999), Springer, pp. 623–631. 9

[LHC23] LIANG Y., HE H., CHEN Y.: Retr: Modeling rendering via
transformer for generalizable neural surface reconstruction. Advances in
neural information processing systems 36 (2023), 62332–62351. 8
[LHL∗25] LU J., HUANG T., LI P., DOU Z., LIN C., CUI Z., DONG Z.,
YEUNG S.-K., WANG W., LIU Y.: Align3r: Aligned monocular depth
estimation for dynamic videos. 11

[LHND25] LIU Y.-C., HÖLLEIN L., NIESSNER M., DAI A.: Quick-
splat: Fast 3d surface reconstruction via learned gaussian initialization.
arXiv preprint arXiv:2505.05591 (2025). 6

[LHS∗20] LUO X., HUANG J.-B., SZELISKI R., MATZEN K., KOPF J.:
Consistent video depth estimation. ACM Trans. on Graphics (2020). 10

[LKC∗25] LI S., KACHANA P., CHIDANANDA P., NAIR S., FURUKAWA
Y., BROWN M.: Rig3r: Rig-aware conditioning for learned 3d recon-
struction. arXiv preprint arXiv:2506.02265 (2025). 5

[LLH∗25] LAN Y., LUO Y., HONG F., ZHOU S., CHEN H., LYU Z.,
YANG S., DAI B., LOY C. C., PAN X.: Stream3r: Scalable sequential 3d
reconstruction with causal transformer. arXiv preprint arXiv:2508.10893
(2025). 14, 15

[LLL∗23] LIN K.-E., LIN Y.-C., LAI W.-S., LIN T.-Y., SHIH Y.-C.,
RAMAMOORTHI R.: Vision transformer for nerf-based view synthesis
from a single input image. In Proceedings of the IEEE/CVF winter con-
ference on applications of computer vision (2023), pp. 806–815. 4

[LLQD25] LIU S., LI W., QIAO P., DOU Y.: Regist3r: Incremental reg-
istration with stereo foundation model. arXiv preprint arXiv:2504.12356
(2025). 5

[LLW∗22] LONG X., LIN C., WANG P., KOMURA T., WANG W.:
Sparseneus: Fast generalizable neural surface reconstruction from sparse
views. In European Conference on Computer Vision (2022), Springer,
pp. 210–227. 7

[LLW∗25] LIN C. H., LV Z., WU S., XU Z., NGUYEN-PHUOC T.,
TSENG H.-Y., STRAUB J., KHAN N., XIAO L., YANG M.-H., ET AL.:
Dgs-lrm: Real-time deformable 3d gaussian reconstruction from monoc-
ular videos. arXiv preprint arXiv:2506.09997 (2025). 11

[LLZ∗23] LIU Y., LIN C., ZENG Z., LONG X., LIU L., KOMURA T.,
WANG W.: Syncdreamer: Generating multiview-consistent images from
a single-view image. arXiv preprint arXiv:2309.03453 (2023). 8

[LMNF09] LEPETIT V., MORENO-NOGUER F., FUA P.: Ep n p: An
International journal of

accurate o (n) solution to the p n p problem.
computer vision 81, 2 (2009), 155–166. 9

[LPL∗22] LIU Y., PENG S., LIU L., WANG Q., WANG P., THEOBALT
C., ZHOU X., WANG W.: Neural rays for occlusion-aware image-based
In Proceedings of the IEEE/CVF Conference on Computer
rendering.
Vision and Pattern Recognition (2022), pp. 7824–7833. 3

[LPX∗22] LIN H., PENG S., XU Z., YAN Y., SHUAI Q., BAO H., ZHOU
X.: Efficient neural radiance fields for interactive free-viewpoint video.
In SIGGRAPH Asia 2022 Conference Papers (2022), pp. 1–9. 3

[LPY∗25] LIN C., PAN P., YANG B., LI Z., MU Y.: Diffsplat: Repurpos-
ing image diffusion models for scalable gaussian splat generation. arXiv
preprint arXiv:2501.16764 (2025). 11

[LRM∗24] LIANG H., REN J., MIRZAEI A., TORRALBA A., LIU Z.,
GILITSCHENSKI I., FIDLER S., OZTIRELI C., LING H., GOJCIC Z.,
ET AL.: Feed-forward bullet-time reconstruction of dynamic scenes from
monocular videos. arXiv preprint arXiv:2412.03526 (2024). 1, 11

[LS18] LI Z., SNAVELY N.: Megadepth: Learning single-view depth pre-

diction from internet photos. In CVPR (2018), pp. 2041–2050. 13

[LSC∗24] LIU M., SHI R., CHEN L., ZHANG Z., XU C., WEI X.,
CHEN H., ZENG C., GU J., SU H.: One-2-3-45++: Fast single image
to 3d objects with consistent multi-view generation and 3d diffusion. In
Proceedings of the IEEE/CVF conference on computer vision and pat-
tern recognition (2024), pp. 10072–10083. 7

[LSL24] LIU K., SHAO L., LU S.: Novel view extrapolation with video

diffusion priors. arXiv preprint arXiv:2411.14208 (2024). 12

[LST∗24] LING L., SHENG Y., TU Z., ZHAO W., XIN C., WAN K.,
YU L., GUO Q., YU Z., LU Y., ET AL.: Dl3dv-10k: A large-scale
In Proceedings of
scene dataset for deep learning-based 3d vision.
the IEEE/CVF Conference on Computer Vision and Pattern Recognition
(2024), pp. 22160–22169. 13, 15

[LSW∗24] LIU F., SUN W., WANG H., WANG Y., SUN H., YE J.,
ZHANG J., DUAN Y.: Reconx: Reconstruct any scene from sparse views
with video diffusion model. arXiv preprint arXiv:2408.16767 (2024). 9
[LTC∗25] LI Z., TUCKER R., COLE F., WANG Q., JIN L., YE V.,
KANAZAWA A., HOLYNSKI A., SNAVELY N.: MegaSaM: accurate,
fast, and robust structure and motion from casual dynamic videos. 10

J. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

21

[LTJ∗21] LIU A., TUCKER R., JAMPANI V., MAKADIA A., SNAVELY
N., KANAZAWA A.: Infinite nature: Perpetual view generation of natural
scenes from a single image. In Proceedings of the IEEE/CVF Interna-
tional Conference on Computer Vision (2021), pp. 14458–14467. 13
[LTZ∗23] LI J., TAN H., ZHANG K., XU Z., LUAN F., XU Y., HONG
Y., SUNKAVALLI K., SHAKHNAROVICH G., BI S.: Instant3d: Fast text-
to-3d with sparse-view generation and large reconstruction model. arXiv
preprint arXiv:2311.06214 (2023). 4

[LWVH∗23] LIU R., WU R., VAN HOORICK B., TOKMAKOV P., ZA-
KHAROV S., VONDRICK C.: Zero-1-to-3: Zero-shot one image to 3d
In Proceedings of the IEEE/CVF international conference on
object.
computer vision (2023), pp. 9298–9309. 8, 9

[LXG22] LIAO Y., XIE J., GEIGER A.: Kitti-360: A novel dataset and
benchmarks for urban scene understanding in 2d and 3d. IEEE Transac-
tions on Pattern Analysis and Machine Intelligence 45, 3 (2022), 3292–
3310. 13

[LXJ∗23] LIU M., XU C., JIN H., CHEN L., VARMA T M., XU Z., SU
H.: One-2-3-45: Any single image to 3d mesh in 45 seconds without per-
shape optimization. Advances in Neural Information Processing Systems
36 (2023), 22226–22246. 7

[LYS∗24] LIU T., YE X., SHI M., HUANG Z., PAN Z., PENG Z., CAO
Z.: Geometry-aware reconstruction and fusion-refined rendering for gen-
eralizable neural radiance fields. In Proceedings of the IEEE/CVF Con-
ference on Computer Vision and Pattern Recognition (2024), pp. 7654–
7663. 3

[LZW∗24a] LIU M., ZENG C., WEI X., SHI R., CHEN L., XU C.,
ZHANG M., WANG Z., ZHANG X., LIU I., ET AL.: Meshformer: High-
In The
quality mesh generation with 3d-guided reconstruction model.
Thirty-eighth Annual Conference on Neural Information Processing Sys-
tems (2024). 1, 7

[LZW∗24b] LU G., ZHANG S., WANG Z., LIU C., LU J., TANG Y.:
Manigaussian: Dynamic gaussian splatting for multi-task robotic manip-
ulation, 2024. URL: https://arxiv.org/abs/2403.08321,
arXiv:2403.08321. 12

[LZZ∗24] LI B., ZHENG C., ZHU W., MAI J., ZHANG B., WONKA P.,
GHANEM B.: Vivid-zoo: Multi-view video generation with diffusion
model. Advances in Neural Information Processing Systems 37 (2024),
62189–62222. 12

[MCY∗25] MA Z., CHEN X., YU S., BI S., ZHANG K., ZIWEN C.,
XU S., YANG J., XU Z., SUNKAVALLI K., ET AL.: 4d-lrm: Large
space-time reconstruction model from and to any view at any time. arXiv
preprint arXiv:2506.18890 (2025). 11

[MDD25] MURAI R., DEXHEIMER E., DAVISON A. J.: Mast3r-slam:
In Proceedings
Real-time dense slam with 3d reconstruction priors.
of the Computer Vision and Pattern Recognition Conference (2025),
pp. 16695–16705. 12, 14, 15

[MGD∗25] MA B., GAO H., DENG H., LUO Z., HUANG T., TANG L.,
WANG X.: You see it, you got it: Learning 3d creation on pose-free
In Proceedings of the Computer Vision and Pattern
videos at scale.
Recognition Conference (2025). 12, 15

[MJWG23] MIYATO T., JAEGER B., WELLING M., GEIGER A.: Gta: A
geometry-aware attention mechanism for multi-view transformers. arXiv
preprint arXiv:2310.10375 (2023). 8

[MLC25] MAGGIO D., LIM H., CARLONE L.: Vggt-slam: Dense rgb
slam optimized on the sl (4) manifold. arXiv preprint arXiv:2505.12549
(2025). 1, 12

[MLSY24] MIN Z., LUO Y., SUN J., YANG Y.: Epipolar-free 3d gaus-
sian splatting for generalizable novel view synthesis. arXiv preprint
arXiv:2410.22817 (2024). 5

[MON∗19] MESCHEDER L., OECHSLE M., NIEMEYER M., NOWOZIN
S., GEIGER A.: Occupancy networks: Learning 3d reconstruction in
function space. In Proceedings of the IEEE/CVF conference on computer
vision and pattern recognition (2019), pp. 4460–4470. 7

[MSJ∗23] MEHL L., SCHMALFUSS J., JAHEDI A., NALIVAYKO Y.,
BRUHN A.: Spring: A high-resolution high-detail dataset and bench-
In Proceedings of the
mark for scene flow, optical flow and stereo.
IEEE/CVF Conference on Computer Vision and Pattern Recognition
(2023), pp. 4981–4991. 13

[MSR∗24] MÜLLER N., SCHWARZ K., RÖSSLE B., PORZI L., BULÒ
S. R., NIESSNER M., KONTSCHIEDER P.: Multidiff: Consistent
In Proceedings of the
novel view synthesis from a single image.
IEEE/CVF Conference on Computer Vision and Pattern Recognition
(2024), pp. 10258–10268. 9

[MST∗21] MILDENHALL B., SRINIVASAN P. P., TANCIK M., BARRON
J. T., RAMAMOORTHI R., NG R.: Nerf: Representing scenes as neural
radiance fields for view synthesis. Communications of the ACM 65, 1
(2021), 99–106. 2, 3

[MZL∗25] MAI J., ZHU W., LIU H., LI B., ZHENG C., SCHMIDHUBER
J., GHANEM B.: Can video diffusion model reconstruct 4d geometry?
arXiv.org (2025). 11

[NG21] NIEMEYER M., GEIGER A.: Giraffe: Representing scenes
In Proceedings of
as compositional generative neural feature fields.
the IEEE/CVF conference on computer vision and pattern recognition
(2021), pp. 11453–11464. 11

[NKH∗24] NA Y., KIM W. J., HAN K. B., HA S., YOON S.-E.: Ufore-
con: generalizable sparse-view surface reconstruction from arbitrary and
unfavorable sets. In Proceedings of the IEEE/CVF Conference on Com-
puter Vision and Pattern Recognition (2024), pp. 5094–5104. 7

[NPLT∗19] NGUYEN-PHUOC T., LI C., THEIS L., RICHARDT C.,
YANG Y.-L.: Hologan: Unsupervised learning of 3d representations
from natural images. In Proceedings of the IEEE/CVF international con-
ference on computer vision (2019), pp. 7588–7597. 11

[NPRM∗20] NGUYEN-PHUOC T. H., RICHARDT C., MAI L., YANG
Y., MITRA N.: Blockgan: Learning 3d object-aware scene representa-
tions from unlabelled images. Advances in neural information process-
ing systems 33 (2020), 6767–6778. 11

[NSK∗25] NAM S., SUN X., KANG G., LEE Y., OH S., PARK E.: Gen-
erative densification: Learning to densify gaussians for high-fidelity gen-
eralizable 3d reconstruction. In Proceedings of the Computer Vision and
Pattern Recognition Conference (2025), pp. 26683–26693. 6

[PBL∗19] PALAZZOLO E., BEHLEY J., LOTTES P., GIGUERE P.,
STACHNISS C.: Refusion: 3d reconstruction in dynamic environments
for rgb-d cameras exploiting residuals. In 2019 IEEE/RSJ International
Conference on Intelligent Robots and Systems (IROS) (2019), IEEE,
pp. 7855–7862. 15

[PEL∗23] PODELL D., ENGLISH Z., LACEY K., BLATTMANN A.,
DOCKHORN T., MÜLLER J., PENNA J., ROMBACH R.: Sdxl: Improv-
ing latent diffusion models for high-resolution image synthesis. arXiv
preprint arXiv:2307.01952 (2023). 4

[PFS∗19] PARK J. J., FLORENCE P., STRAUB J., NEWCOMBE R.,
LOVEGROVE S.: Deepsdf: Learning continuous signed distance func-
tions for shape representation. In Proceedings of the IEEE/CVF confer-
ence on computer vision and pattern recognition (2019), pp. 165–174.
7

[PMSB24] PHAM P., MATHUR A. N., SHARMA O., BERA A.: Mvgaus-
sian: High-fidelity text-to-3d content generation with multi-view guid-
ance and surface densification. arXiv preprint arXiv:2409.06620 (2024).
6

[PNM∗20] PENG S., NIEMEYER M., MESCHEDER L., POLLEFEYS M.,
GEIGER A.: Convolutional occupancy networks. In European Confer-
ence on Computer Vision (2020), Springer, pp. 523–540. 3, 7

[PX23] PEEBLES W., XIE S.: Scalable diffusion models with transform-
ers. In Proceedings of the IEEE/CVF international conference on com-
puter vision (2023), pp. 4195–4205. 15

[RBK21] RANFTL R., BOCHKOVSKIY A., KOLTUN V.: Vision trans-

formers for dense prediction. In ICCV (2021). 10

22

J. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

[RBL∗22] ROMBACH R., BLATTMANN A., LORENZ D., ESSER P.,
OMMER B.: High-resolution image synthesis with latent diffusion mod-
els. In Proceedings of the IEEE/CVF conference on computer vision and
pattern recognition (2022), pp. 10684–10695. 8

[REO21] ROMBACH R., ESSER P., OMMER B.:
Geometry-free
In Proceedings of
view synthesis: Transformers and no 3d priors.
the IEEE/CVF International Conference on Computer Vision (2021),
pp. 14356–14366. 8

[RFB15] RONNEBERGER O., FISCHER P., BROX T.: U-net: Convolu-
tional networks for biomedical image segmentation. In Medical image
computing and computer-assisted intervention–MICCAI 2015: 18th in-
ternational conference, Munich, Germany, October 5-9, 2015, proceed-
ings, part III 18 (2015), Springer, pp. 234–241. 5

[RLL∗24] REN X., LU Y., LIANG H., WU Z., LING H., CHEN M., FI-
DLER S., WILLIAMS F., HUANG J.: Scube: Instant large-scale scene
reconstruction using voxsplats. Advances in Neural Information Pro-
cessing Systems 37 (2024), 97670–97698. 6

[RMBF21] REMATAS K., MARTIN-BRUALLA R., FERRARI V.: Sharf:
Shape-conditioned radiance fields from a single view. arXiv preprint
arXiv:2102.08860 (2021). 3

[RRR∗21] ROBERTS M., RAMAPURAM J., RANJAN A., KUMAR A.,
BAUTISTA M. A., PACZAN N., WEBB R., SUSSKIND J. M.: Hyper-
sim: A photorealistic synthetic dataset for holistic indoor scene under-
standing. In Proceedings of the IEEE/CVF international conference on
computer vision (2021), pp. 10912–10922. 13

[RSH∗21] REIZENSTEIN J., SHAPOVALOV R., HENZLER P., SBOR-
DONE L., LABATUT P., NOVOTNY D.: Common objects in 3d: Large-
scale learning and evaluation of real-life 3d category reconstruction. In
Proceedings of the IEEE/CVF international conference on computer vi-
sion (2021), pp. 10901–10911. 3, 13, 14

[RSH∗25] REN X., SHEN T., HUANG J., LING H., LU Y., NIMIER-
DAVID M., MÜLLER T., KELLER A., FIDLER S., GAO J.: Gen3c: 3d-
informed world-consistent video generation with precise camera control.
In Proceedings of the Computer Vision and Pattern Recognition Confer-
ence (2025), pp. 6121–6132. 11, 12, 15

[RWZ∗23] REN Y., WANG F., ZHANG T., POLLEFEYS M.,
SÜSSTRUNK S.: Volrecon: Volume rendering of signed ray distance
functions for generalizable multi-view reconstruction. In Proceedings of
the IEEE/CVF Conference on Computer Vision and Pattern Recognition
(2023), pp. 16685–16695. 8

[RXM∗24] REN J., XIE C., MIRZAEI A., KREIS K., LIU Z., TOR-
RALBA A., FIDLER S., KIM S. W., LING H., ET AL.: L4gm: Large
4d gaussian reconstruction model. Advances in Neural Information Pro-
cessing Systems 37 (2024), 56828–56858. 10

[SAA∗24] SIDDIQUI Y., ALLIEGRO A., ARTEMOV A., TOMMASI T.,
SIRIGATTI D., ROSOV V., DAI A., NIESSNER M.: Meshgpt: Generat-
ing triangle meshes with decoder-only transformers. In Proceedings of
the IEEE/CVF conference on computer vision and pattern recognition
(2024), pp. 19615–19625. 7

[SBC12] STURM J., BURGARD W., CREMERS D.: Evaluating egomo-
tion and structure-from-motion approaches using the tum rgb-d bench-
In Proc. of the Workshop on Color-Depth Camera Fusion in
mark.
Robotics at the IEEE/RJS International Conference on Intelligent Robot
Systems (IROS) (2012), vol. 13, p. 6. 13

[SCL∗24] SUN W., CHEN S., LIU F., CHEN Z., DUAN Y., ZHANG J.,
WANG Y.: Dimensionx: Create any 3d and 4d scenes from a single im-
age with controllable video diffusion. arXiv preprint arXiv:2411.04928
(2024). 15

[SCZ∗23] SHI R., CHEN H., ZHANG Z., LIU M., XU C., WEI X.,
CHEN L., ZENG C., SU H.: Zero123++: a single image to consis-
tent multi-view diffusion base model. arXiv preprint arXiv:2310.15110
(2023). 1, 5, 8

[SDM∗22] SAJJADI M. S., DUCKWORTH D., MAHENDRAN A.,
VAN STEENKISTE S., PAVETIC F., LUCIC M., GUIBAS L. J., GREFF

K., KIPF T.: Object scene representation transformer. Advances in neu-
ral information processing systems 35 (2022), 9512–9524. 8

[SDS23] SAFIN A., DUCKWORTH D., SAJJADI M. S.: Repast: Rel-
ative pose attention scene representation transformer. arXiv preprint
arXiv:2304.00947 (2023). 8

[SDTS23] SMITH C., DU Y., TEWARI A., SITZMANN V.: Flowcam:
Training generalizable 3d radiance fields without camera poses via pixel-
aligned scene flow. arXiv preprint arXiv:2306.00180 (2023). 9

[SEE∗12] STURM J., ENGELHARD N., ENDRES F., BURGARD W.,
CREMERS D.: A benchmark for the evaluation of rgb-d slam systems.
In 2012 IEEE/RSJ international conference on intelligent robots and sys-
tems (2012), IEEE, pp. 573–580. 14

[SESM22] SUHAIL M., ESTEVES C., SIGAL L., MAKADIA A.: Gener-
alizable patch-based neural rendering. In European Conference on Com-
puter Vision (2022), Springer, pp. 156–174. 8

[SF16] SCHONBERGER J. L., FRAHM J.-M.: Structure-from-motion re-
visited. In Proceedings of the IEEE conference on computer vision and
pattern recognition (2016), pp. 4104–4113. 2

[SFS∗24] SEO J., FUKUDA K., SHIBUYA T., NARIHIRA T., MURATA
N., HU S., LAI C.-H., KIM S., MITSUFUJI Y.: Genwarp: Single image
to novel views with semantic-preserving generative warping. Advances
in Neural Information Processing Systems 37 (2024), 80220–80243. 15
[SGZ∗13] SHOTTON J., GLOCKER B., ZACH C., IZADI S., CRIMINISI
A., FITZGIBBON A.: Scene coordinate regression forests for camera
relocalization in rgb-d images. In CVPR (2013), pp. 2930–2937. 13, 14
[SIZ∗24] SZYMANOWICZ S., INSAFUTDINOV E., ZHENG C., CAMP-
BELL D., HENRIQUES J. F., RUPPRECHT C., VEDALDI A.: Flash3d:
Feed-forward generalisable 3d scene reconstruction from a single image.
arXiv preprint arXiv:2406.04343 (2024). 5

[SLNG20] SCHWARZ K., LIAO Y., NIEMEYER M., GEIGER A.: Graf:
Generative radiance fields for 3d-aware image synthesis. Advances in
Neural Information Processing Systems 33 (2020), 20154–20166. 11
[SLS∗24] SARGENT K., LI Z., SHAH T., HERRMANN C., YU H.-X.,
ZHANG Y., CHAN E. R., LAGUN D., FEI-FEI L., SUN D., ET AL.:
Zeronvs: Zero-shot 360-degree view synthesis from a single image. In
Proceedings of the IEEE/CVF Conference on Computer Vision and Pat-
tern Recognition (2024), pp. 9420–9429. 8, 15

[SMK∗23] SAJJADI M. S., MAHENDRAN A., KIPF T., POT E., DUCK-
WORTH D., LU ˇCI ´C M., GREFF K.: Rust: Latent neural scene represen-
tations from unposed imagery. In Proceedings of the IEEE/CVF Con-
ference on Computer Vision and Pattern Recognition (2023), pp. 17297–
17306. 8

[SMP∗22] SAJJADI M. S., MEYER H., POT E., BERGMANN U., GR-
EFF K., RADWAN N., VORA S., LU ˇCI ´C M., DUCKWORTH D., DOSO-
VITSKIY A., ET AL.: Scene representation transformer: Geometry-free
In Pro-
novel view synthesis through set-latent scene representations.
ceedings of the IEEE/CVF Conference on Computer Vision and Pattern
Recognition (2022), pp. 6229–6238. 8

[SRV23] SZYMANOWICZ S., RUPPRECHT C., VEDALDI A.: Viewset
diffusion:(0-) image-conditioned 3d generative models from 2d data. In
Proceedings of the IEEE/CVF international conference on computer vi-
sion (2023), pp. 8863–8873. 11

[SRV24] SZYMANOWICZ S., RUPPRECHT C., VEDALDI A.: Splat-
In Proceedings of
ter image: Ultra-fast single-view 3d reconstruction.
the IEEE/CVF conference on computer vision and pattern recognition
(2024), pp. 10208–10217. 5, 6

[SSG∗17] SCHOPS T., SCHONBERGER J. L., GALLIANI S., SATTLER
T., SCHINDLER K., POLLEFEYS M., GEIGER A.: A multi-view stereo
benchmark with high-resolution images and multi-camera videos.
In
CVPR (2017), pp. 3260–3269. 13

[SWM∗19] STRAUB J., WHELAN T., MA L., CHEN Y., WIJMANS E.,
GREEN S., ENGEL J. J., MUR-ARTAL R., REN C., VERMA S., ET AL.:
The replica dataset: A digital replica of indoor spaces. arXiv preprint
arXiv:1906.05797 (2019). 13

J. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

23

[SWY∗23] SHI Y., WANG P., YE J., LONG M., LI K., YANG X.:
arXiv preprint

Mvdream: Multi-view diffusion for 3d generation.
arXiv:2308.16512 (2023). 5, 8

[TZW∗25] TEAM A., ZHU H., WANG Y., ZHOU J., CHANG W., ZHOU
Y., LI Z., CHEN J., SHEN C., PANG J., HE T.: Aether: Geometric-
aware unified world modeling. arXiv.org (2025). 11, 14, 15

[SWZ∗18] SUN X., WU J., ZHANG X., ZHANG Z., ZHANG C., XUE
T., TENENBAUM J. B., FREEMAN W. T.: Pix3d: Dataset and methods
for single-image 3d shape modeling. In CVPR (2018), pp. 2974–2983.
13

[SYZ∗25] SHAO J., YANG Y., ZHOU H., ZHANG Y., SHEN Y.,
GUIZILINI V., WANG Y., POGGI M., LIAO Y.: Learning temporally
consistent video depth from video diffusion priors. CVPR (2025). 10

[SZLP24] SMART B., ZHENG C., LAINA I., PRISACARIU V. A.:
Splatt3r: Zero-shot gaussian splatting from uncalibrated image pairs.
arXiv preprint arXiv:2408.13912 (2024). 6, 10

[SZS∗25] SZYMANOWICZ S., ZHANG J. Y., SRINIVASAN P., GAO R.,
BRUSSEE A., HOLYNSKI A., MARTIN-BRUALLA R., BARRON J. T.,
HENZLER P.: Bolt3d: Generating 3d scenes in seconds. arXiv preprint
arXiv:2503.14445 (2025). 1, 11

[TCC∗24] TANG J., CHEN Z., CHEN X., WANG T., ZENG G., LIU Z.:
Lgm: Large multi-view gaussian model for high-resolution 3d content
creation. In European Conference on Computer Vision (2024), Springer,
pp. 1–18. 5

[TCW∗24] TANG S., CHEN J., WANG D., TANG C., ZHANG F., FAN
Y., CHANDRA V., FURUKAWA Y., RANJAN R.: Mvdiffusion++: A
dense high-resolution multi-view diffusion model for single or sparse-
In European Conference on Computer
view 3d object reconstruction.
Vision (2024), Springer, pp. 175–191. 10

[TD21] TEED Z., DENG J.: Droid-slam: Deep visual slam for monocular,

stereo, and rgb-d cameras. NIPS (2021). 10

[TFW∗25] TANG Z., FAN Y., WANG D., XU H., RANJAN R., SCHWING
A., YAN Z.: Mv-dust3r+: Single-stage scene reconstruction from sparse
views in 2 seconds. In Proceedings of the Computer Vision and Pattern
Recognition Conference (2025), pp. 5283–5293. 4, 15

[TKB∗23] TRETSCHK E., KAIRANDA N., BR M., DABRAL R., KO-
RTYLEWSKI A., EGGER B., HABERMANN M., FUA P., THEOBALT C.,
GOLYANIK V.: State of the art in dense monocular non-rigid 3d recon-
struction. In Computer Graphics Forum (2023), vol. 42, Wiley Online
Library, pp. 485–520. 10

[TKG∗24] TEOTIA K., KIM H., GARRIDO P., HABERMANN M., EL-
GHARIB M., THEOBALT C.: Gaussianheads: End-to-end learning of
drivable gaussian head avatars from coarse-to-fine representations. ACM
Transactions on Graphics (TOG) 43, 6 (2024), 1–12. 12

[TPG∗25] THAI A., PENG S., GENOVA K., GUIBAS L., FUNKHOUSER
T.: Splattalk: 3d vqa with gaussian splatting, 2025. URL: https:
//arxiv.org/abs/2503.06271, arXiv:2503.06271. 12
[TPL∗24] TOCHILKIN D., PANKRATZ D., LIU Z., HUANG Z., LETTS
A., LI Y., LIANG D., LAFORTE C., JAMPANI V., CAO Y.-P.: Tri-
posr: Fast 3d object reconstruction from a single image. arXiv preprint
arXiv:2403.02151 (2024). 3

[TS20] TUCKER R., SNAVELY N.: Single-view view synthesis with mul-
tiplane images. In Proceedings of the IEEE/CVF Conference on Com-
puter Vision and Pattern Recognition (2020), pp. 551–560. 4

[TY21] TREVITHICK A., YANG B.: Grf: Learning a general radi-
In Proceedings of
ance field for 3d representation and rendering.
the IEEE/CVF International Conference on Computer Vision (2021),
pp. 15182–15192. 3, 4

[TYC∗23] TEWARI A., YIN T., CAZENAVETTE G., REZCHIKOV S.,
TENENBAUM J., DURAND F., FREEMAN B., SITZMANN V.: Diffu-
sion with forward models: Solving stochastic inverse problems without
direct supervision. Advances in Neural Information Processing Systems
36 (2023), 12349–12362. 11

[TYY∗24] TANG S., YE W., YE P., LIN W., ZHOU Y., CHEN T.,
OUYANG W.: Hisplat: Hierarchical 3d gaussian splatting for gener-
alizable sparse-view reconstruction. arXiv preprint arXiv:2410.06245
(2024). 6

[VAST23] VENKAT N., AGARWAL M., SINGH M., TULSIANI S.:
Geometry-biased transformers for novel view synthesis. arXiv preprint
arXiv:2301.04650 (2023). 8

[VDOV∗17] VAN DEN OORD A., VINYALS O., ET AL.: Neural discrete
representation learning. Advances in neural information processing sys-
tems 30 (2017). 7, 8

[VGR∗25] VUONG K., GHOSH A., RAMANAN D., NARASIMHAN S.,
TULSIANI S.: Aerialmegadepth: Learning aerial-ground reconstruction
and view synthesis. In Proceedings of the Computer Vision and Pattern
Recognition Conference (2025), pp. 21674–21684. 5

[WA24] WANG H., AGAPITO L.: 3d reconstruction with spatial memory.

arXiv preprint arXiv:2408.16061 (2024). 4, 6, 10, 14

[WBSS04] WANG Z., BOVIK A. C., SHEIKH H. R., SIMONCELLI E. P.:
Image quality assessment: from error visibility to structural similarity.
IEEE transactions on image processing 13, 4 (2004), 600–612. 13
[WCC∗22] WANG P., CHEN X., CHEN T., VENUGOPALAN S., WANG
arXiv preprint

that nerf needs?

Is attention all

Z., ET AL.:
arXiv:2207.13298 (2022). 3

[WCK∗25] WANG J., CHEN M., KARAEV N., VEDALDI A., RUP-
PRECHT C., NOVOTNY D.: Vggt: Visual geometry grounded trans-
former. In Proceedings of the IEEE/CVF Conference on Computer Vision
and Pattern Recognition (2025). 1, 5, 9, 14, 15, 16

[WGP∗25] WU R., GAO R., POOLE B., TREVITHICK A., ZHENG C.,
BARRON J. T., HOLYNSKI A.: Cat4d: Create anything in 4d with multi-
view video diffusion models. In Proceedings of the Computer Vision and
Pattern Recognition Conference (2025), pp. 26057–26068. 8

[WJM∗23] WU C.-Y., JOHNSON J., MALIK J., FEICHTENHOFER C.,
GKIOXARI G.: Multiview compressive coding for 3d reconstruction.
In Proceedings of the IEEE/CVF Conference on Computer Vision and
Pattern Recognition (2023), pp. 9065–9075. 7

[WLC∗24a] WANG S., LEROY V., CABON Y., CHIDLOVSKII B., RE-
In Proceedings of
VAUD J.: Dust3r: Geometric 3d vision made easy.
the IEEE/CVF Conference on Computer Vision and Pattern Recognition
(2024). 1, 2, 4, 6, 9, 10, 11, 14, 15

[WLC∗24b] WU K., LIU F., CAI Z., YAN R., WANG H., HU Y., DUAN
Y., MA K.: Unique3d: High-quality and efficient 3d mesh generation
from a single image. In The Thirty-eighth Annual Conference on Neural
Information Processing Systems (2024). 7

[WLD24] WANG Y., LIPSON L., DENG J.: Sea-raft: Simple, efficient,

accurate raft for optical flow. In ECCV (2024). 10

[WLZ∗24] WANG X., LAN C., ZHU H., CHEN Z., LU Y.: Gsemsplat:
Generalizable semantic 3d gaussian splatting from uncalibrated im-
age pairs, 2024. URL: https://arxiv.org/abs/2412.16932,
arXiv:2412.16932. 12

[WRI∗24] WEWER C., RAJ K., ILG E., SCHIELE B., LENSSEN J. E.:
latentsplat: Autoencoding variational gaussians for fast generalizable 3d
In European Conference on Computer Vision (2024),
reconstruction.
Springer, pp. 456–473. 5

[WS23] WANG P., SHI Y.: Imagedream: Image-prompt multi-view dif-
fusion for 3d generation. arXiv preprint arXiv:2312.02201 (2023). 5
[WTA∗25] WEN B., TREPTE M., ARIBIDO J., KAUTZ J., GALLO O.,
BIRCHFIELD S.: Foundationstereo: Zero-shot stereo matching. In Pro-
ceedings of the Computer Vision and Pattern Recognition Conference
(2025), pp. 5249–5260. 11

[WTB∗23] WANG P., TAN H., BI S., XU Y., LUAN F., SUNKAVALLI
K., WANG W., XU Z., ZHANG K.: Pf-lrm: Pose-free large recon-
struction model for joint pose and shape prediction. arXiv preprint
arXiv:2311.12024 (2023). 3, 10

[WWC∗24] WANG Z., WANG Y., CHEN Y., XIANG C., CHEN S., YU
D., LI C., SU H., ZHU J.: Crm: Single image to 3d textured mesh

24

J. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

with convolutional reconstruction model.
Computer Vision (2024), Springer, pp. 57–74. 8

In European Conference on

[WWG∗21] WANG Q., WANG Z., GENOVA K., SRINIVASAN P. P.,
ZHOU H., BARRON J. T., MARTIN-BRUALLA R., SNAVELY N.,
FUNKHOUSER T.: Ibrnet: Learning multi-view image-based rendering.
In Proceedings of the IEEE/CVF conference on computer vision and pat-
tern recognition (2021), pp. 4690–4699. 3

[WXD∗25] WANG R., XU S., DAI C., XIANG J., DENG Y., TONG X.,
YANG J.: Moge: Unlocking accurate monocular geometry estimation
for open-domain images with optimal training supervision. In Proceed-
ings of the Computer Vision and Pattern Recognition Conference (2025),
pp. 5261–5271. 5

[WXH∗25] WU S., XU C., HUANG B., ANDREAS G., CHEN A.: Gen-
fusion: Closing the loop between reconstruction and generation via
videos. In CVPR (2025). 9

[WYW∗23] WENG H., YANG T., WANG J., LI Y., ZHANG T., CHEN
C., ZHANG L.: Consistent123: Improve consistency for one image to 3d
object synthesis. arXiv preprint arXiv:2310.08092 (2023). 8

[WYW∗24] WANG Z., YUAN Z., WANG X., LI Y., CHEN T., XIA M.,
LUO P., SHAN Y.: Motionctrl: A unified and flexible motion controller
In ACM SIGGRAPH 2024 Conference Papers
for video generation.
(2024), pp. 1–11. 12

[WZB∗24] WEI X., ZHANG K., BI S., TAN H., LUAN F., DESCHAIN-
TRE V., SUNKAVALLI K., SU H., XU Z.: Meshlrm: Large reconstruc-
tion model for high-quality meshes. arXiv preprint arXiv:2404.12385
(2024). 7

[WZF∗23] WU T., ZHANG J., FU X., WANG Y., REN J., PAN L., WU
W., YANG L., WANG J., QIAN C., ET AL.: Omniobject3d: Large-
vocabulary 3d object dataset for realistic perception, reconstruction and
generation. In Proceedings of the IEEE/CVF Conference on Computer
Vision and Pattern Recognition (2023), pp. 803–814. 13

[WZH∗25] WANG Q., ZHANG Y., HOLYNSKI A., EFROS A. A.,
KANAZAWA A.: Continuous 3d perception model with persistent state.
In Proceedings of the IEEE/CVF Conference on Computer Vision and
Pattern Recognition (2025). 1, 4, 5, 9, 10, 14, 15, 16

[WZL∗18] WANG N., ZHANG Y., LI Z., FU Y., LIU W., JIANG Y.-
G.: Pixel2mesh: Generating 3d mesh models from single rgb images.
In Proceedings of the European conference on computer vision (ECCV)
(2018), pp. 52–67. 7

[WZT∗25] WU J. Z., ZHANG Y., TURKI H., REN X., GAO J., SHOU
M. Z., FIDLER S., GOJCIC Z., LING H.: Difix3d+: Improving 3d re-
constructions with single-step diffusion models. In CVPR (2025). 9
[WZW∗20] WANG W., ZHU D., WANG X., HU Y., QIU Y., WANG C.,
HU Y., KAPOOR A., SCHERER S.: Tartanair: A dataset to push the
In 2020 IEEE/RSJ International Conference on
limits of visual slam.
Intelligent Robots and Systems (IROS) (2020), IEEE, pp. 4909–4916. 13
[WZX∗16] WU J., ZHANG C., XUE T., FREEMAN B., TENENBAUM J.:
Learning a probabilistic latent space of object shapes via 3d generative-
adversarial modeling. Advances in neural information processing sys-
tems 29 (2016). 2

[WZZ∗25] WANG Y., ZHOU J., ZHU H., CHANG W., ZHOU Y., LI
Z., CHEN J., PANG J., SHEN C., HE T.: \π3: Scalable permutation-
equivariant visual geometry learning. arXiv preprint arXiv:2507.13347
(2025). 9, 14, 15

[WZZL25] WU Y., ZHENG W., ZHOU J., LU J.: Point3r: Streaming
3d reconstruction with explicit spatial pointer memory. arXiv preprint
arXiv:2507.02863 (2025). 4

[XBS∗24] XIE D., BI S., SHU Z., ZHANG K., XU Z., ZHOU Y.,
Lrm-zero: Training
arXiv preprint

PIRK S., KAUFMAN A., SUN X., TAN H.:
large reconstruction models with synthesized data.
arXiv:2406.09371 (2024). 4, 13

[XCB∗22] XIAN Y., CHIBANE J., BHATNAGAR B. L., SCHIELE B.,
AKATA Z., PONS-MOLL G.: Any-shot gin: Generalizing implicit net-
works for reconstructing novel classes. In 2022 International Conference
on 3D Vision (3DV) (2022), IEEE, pp. 526–535. 7

[XCC∗24] XU H., CHEN A., CHEN Y., SAKARIDIS C., ZHANG Y.,
POLLEFEYS M., GEIGER A., YU F.: Murf: multi-baseline radiance
fields. In Proceedings of the IEEE/CVF Conference on Computer Vision
and Pattern Recognition (2024), pp. 20041–20050. 3

[XCG∗24] XU J., CHENG W., GAO Y., WANG X., GAO S., SHAN
Instantmesh: Efficient 3d mesh generation from a single im-
arXiv preprint

Y.:
age with sparse-view large reconstruction models.
arXiv:2404.07191 (2024). 7

[XFLW24] XIA H., FU Y., LIU S., WANG X.: Rgbd objects in the wild:
scaling real-world 3d object learning from rgb-d videos. In Proceedings
of the IEEE/CVF Conference on Computer Vision and Pattern Recogni-
tion (2024), pp. 22378–22389. 13

[XGS24] XU J., GAO S., SHAN Y.:

sian splatting for sparse-view 3d reconstruction.
arXiv:2412.09573 (2024). 5

Freesplatter: Pose-free gaus-
arXiv preprint

[XGW∗23] XU L., GUAN T., WANG Y., LIU W., ZENG Z., WANG
J., YANG W.: C2f2neus: Cascade cost frustum fusion for high fi-
delity and generalizable neural surface reconstruction. In Proceedings
of the IEEE/CVF International Conference on Computer Vision (2023),
pp. 18291–18301. 7

[XLC∗24] XU C., LI A., CHEN L., LIU Y., SHI R., SU H., LIU M.:
Sparp: Fast 3d object reconstruction and pose estimation from sparse
views. In European Conference on Computer Vision (2024), Springer,
pp. 143–163. 10

[XLD∗25] XU Z., LI Z., DONG Z., ZHOU X., NEWCOMBE R., LV Z.:
4dgt: Learning a 4d gaussian transformer using real-world monocular
videos. arXiv preprint arXiv:2506.08015 (2025). 11

[XNL∗24] XU D., NIE W., LIU C., LIU S., KAUTZ J., WANG Z., VAH-
DAT A.: Camco: Camera-controllable 3d-consistent image-to-video gen-
eration. arXiv preprint arXiv:2406.02509 (2024). 12

[XPW∗24] XU H., PENG S., WANG F., BLUM H., BARATH D.,
GEIGER A., POLLEFEYS M.: Depthsplat: Connecting gaussian splat-
ting and depth. arXiv preprint arXiv:2410.13862 (2024). 6

[XSY∗24] XU Y., SHI Z., YIFAN W., CHEN H., YANG C., PENG S.,
SHEN Y., WETZSTEIN G.: Grm: Large gaussian reconstruction model
for efficient 3d reconstruction and generation. In European Conference
on Computer Vision (2024), Springer, pp. 1–20. 5, 12

[XTL∗23] XU Y., TAN H., LUAN F., BI S., WANG P., LI J., SHI Z.,
SUNKAVALLI K., WETZSTEIN G., XU Z., ET AL.: Dmv3d: Denoising
multi-view diffusion using 3d large reconstruction model. arXiv preprint
arXiv:2311.09217 (2023). 4

[XTPY24] XU K., TSE T. H. E., PENG J., YAO A.: Das3r: Dynamics-
arXiv.org

aware gaussian splatting for static scene reconstruction.
(2024). 10

[XXZ∗24] XING J., XIA M., ZHANG Y., CHEN H., YU W., LIU H.,
LIU G., WANG X., SHAN Y., WONG T.-T.: Dynamicrafter: Animating
open-domain images with video diffusion priors. In European Confer-
ence on Computer Vision (2024), Springer, pp. 399–417. 9

[XYM∗24] XU D., YUAN Y., MARDANI M., LIU S., SONG J., WANG
Z., VAHDAT A.: Agg: Amortized generative 3d gaussians for single
image to 3d. arXiv preprint arXiv:2401.04099 (2024). 7

[XZZ∗23] XU M., ZHAN F., ZHANG J., YU Y., ZHANG X., THEOBALT
C., SHAO L., LU S.: Wavenerf: Wavelet-based generalizable neural ra-
diance fields. In Proceedings of the IEEE/CVF International Conference
on Computer Vision (2023), pp. 18195–18204. 3

[YCD∗24] YANG J., CHENG Z., DUAN Y., JI P., LI H.: Consistnet: En-
forcing 3d consistency for multi-view images diffusion. In Proceedings
of the IEEE/CVF Conference on Computer Vision and Pattern Recogni-
tion (2024), pp. 7079–7088. 8

[YHL∗23] YANG H., HONG L., LI A., HU T., LI Z., LEE G. H., WANG
L.: Contranerf: Generalizable neural radiance fields for synthetic-to-
In Proceedings of
real novel view synthesis via contrastive learning.
the IEEE/CVF Conference on Computer Vision and Pattern Recognition
(2023), pp. 16508–16517. 3

J. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

25

[YHXS25] YU M., HU W., XING J., SHAN Y.: Trajectorycrafter: Redi-
recting camera trajectory for monocular videos via diffusion models.
arXiv preprint arXiv:2503.05638 (2025). 12

[YKH∗24] YANG L., KANG B., HUANG Z., XU X., FENG J., ZHAO
H.: Depth anything: Unleashing the power of large-scale unlabeled data.
In CVPR (2024). 10

[YLL∗18] YAO Y., LUO Z., LI S., FANG T., QUAN L.: Mvsnet: Depth
inference for unstructured multi-view stereo. In Proceedings of the Eu-
ropean conference on computer vision (ECCV) (2018), pp. 767–783. 2,
3, 15

[YLND23] YESHWANTH C., LIU Y.-C., NIESSNER M., DAI A.: Scan-
net++: A high-fidelity dataset of 3d indoor scenes. In Proceedings of the
IEEE/CVF International Conference on Computer Vision (2023), pp. 12–
22. 13, 15

[YLX∗24] YE B., LIU S., XU H., LI X., POLLEFEYS M., YANG M.-
H., PENG S.: No pose, no problem: Surprisingly simple 3d gaussian
splats from sparse unposed images. arXiv preprint arXiv:2410.24207
(2024). 6, 10

[YLY∗25] YU T., LU G., YANG Z., DENG H., CHEN S. S., LU J., DING
W., HU G., TANG Y., WANG Z.: Manigaussian++: General robotic
bimanual manipulation with hierarchical gaussian world model, 2025.
URL: https://arxiv.org/abs/2506.19842, arXiv:2506.
19842. 12

[YSL∗25] YANG J., SAX A., LIANG K. J., HENAFF M., TANG H., CAO
A., CHAI J., MEIER F., FEISZLI M.: Fast3r: Towards 3d reconstruction
of 1000+ images in one forward pass. arXiv preprint arXiv:2501.13928
(2025). 4, 10, 14, 15

[YSW∗25] YUAN Y., SHEN Q., WANG S., YANG X., WANG X.: Test3r:
Learning to reconstruct 3d at test time. arXiv preprint arXiv:2506.13750
(2025). 5

[YTZ∗24] YANG Z., TENG J., ZHENG W., DING M., HUANG S., XU J.,
YANG Y., HONG W., ZHANG X., FENG G., ET AL.: Cogvideox: Text-
to-video diffusion models with an expert transformer. arXiv preprint
arXiv:2408.06072 (2024). 5

[YXY∗24] YU W., XING J., YUAN L., HU W., LI X., HUANG Z.,
GAO X., WONG T.-T., SHAN Y., TIAN Y.: Viewcrafter: Taming video
diffusion models for high-fidelity novel view synthesis. arXiv preprint
arXiv:2409.02048 (2024). 1, 9, 12, 15

[YXZ∗23] YU X., XU M., ZHANG Y., LIU H., YE C., WU Y., YAN Z.,
ZHU C., XIONG Z., LIANG T., ET AL.: Mvimgnet: A large-scale dataset
of multi-view images. In Proceedings of the IEEE/CVF conference on
computer vision and pattern recognition (2023), pp. 9150–9161. 13

[YYPZ23] YANG Z., YANG H., PAN Z., ZHANG L.: Real-time photo-
realistic dynamic scene representation and rendering with 4d gaussian
splatting. arXiv preprint arXiv:2310.10642 (2023). 11

[YYTK21] YU A., YE V., TANCIK M., KANAZAWA A.: pixelnerf:
In Proceedings of
Neural radiance fields from one or few images.
the IEEE/CVF conference on computer vision and pattern recognition
(2021), pp. 4578–4587. 2, 3

[YZLH24] YOU M., ZHU Z., LIU H., HOU J.: Nvs-solver: Video
diffusion model as zero-shot novel view synthesizer. arXiv preprint
arXiv:2405.15364 (2024). 12

[ZBT∗24] ZHANG K., BI S., TAN H., XIANGLI Y., ZHAO N.,
SUNKAVALLI K., XU Z.: Gs-lrm: Large reconstruction model for 3d
gaussian splatting. In European Conference on Computer Vision (2024),
Springer, pp. 1–19. 5, 11

[ZCL∗22] ZHANG Z., COLE F., LI Z., SNAVELY N., RUBINSTEIN M.,
FREEMAN W. T.: Structure and motion from casual videos. In ECCV
(2022). 10

[ZCY∗24] ZHANG B., CHENG Y., YANG J., WANG C., ZHAO F., TANG
Y., CHEN D., GUO B.: Gaussiancube: Structuring gaussian splatting
arXiv preprint
using optimal transport for 3d generative modeling.
arXiv:2403.19655 (2024). 6

[ZGV∗25] ZHOU J. J., GAO H., VOLETI V., VASISHTA A., YAO C.-
H., BOSS M., TORR P., RUPPRECHT C., JAMPANI V.: Stable virtual
camera: Generative view synthesis with diffusion models. arXiv preprint
arXiv:2503.14489 (2025). 8, 15

[ZHH∗25] ZHANG J., HERRMANN C., HUR J., JAMPANI V., DARRELL
T., COLE F., SUN D., YANG M.-H.: Monst3r: A simple approach for
estimating geometry in the presence of motion. In ICLR (2025). 10, 14,
15

[ZHS∗23] ZHENG Y., HARLEY A. W., SHEN B., WETZSTEIN G.,
GUIBAS L. J.: Pointodyssey: A large-scale synthetic dataset for long-
term point tracking. In Proceedings of the IEEE/CVF International Con-
ference on Computer Vision (2023), pp. 19855–19865. 13

[ZIE∗18] ZHANG R., ISOLA P., EFROS A. A., SHECHTMAN E., WANG
O.: The unreasonable effectiveness of deep features as a perceptual
metric, 2018. URL: https://arxiv.org/abs/1801.03924,
arXiv:1801.03924. 13

[ZLC∗23] ZHAO Z., LIU W., CHEN X., ZENG X., WANG R., CHENG
P., FU B., CHEN T., YU G., GAO S.: Michelangelo: Conditional 3d
shape generation based on shape-image-text aligned latent representa-
tion. Advances in neural information processing systems 36 (2023),
73969–73982. 7

[ZPHW23] ZHANG Z., PENG R., HU Y., WANG R.: Geomvsnet: Learn-
In Proceedings of
ing multi-view stereo with geometry perception.
the IEEE/CVF conference on computer vision and pattern recognition
(2023), pp. 21508–21518. 15

[ZSZ∗25] ZHEN H., SUN Q., ZHANG H., LI J., ZHOU S., DU Y., GAN
C.: Tesseract: learning 4d embodied world models. arXiv preprint
arXiv:2504.20995 (2025). 1

[ZTF∗18] ZHOU T., TUCKER R., FLYNN J., FYFFE G., SNAVELY N.:
Stereo magnification: Learning view synthesis using multiplane images.
arXiv preprint arXiv:1805.09817 (2018). 2, 13, 14, 15

[ZTZ∗24] ZIWEN C., TAN H., ZHANG K., BI S., LUAN F., HONG Y.,
FUXIN L., XU Z.: Long-lrm: Long-sequence large reconstruction model
for wide-coverage gaussian splats. arXiv preprint arXiv:2410.12781
(2024). 5

[ZWC∗25] ZHOU K., WANG Y., CHEN G., CHANG X., BEAUDOUIN
G., ZHAN F., LIANG P. P., WANG M.: Page-4d: Disentangled pose and
geometry estimation for 4d perception. arXiv preprint arXiv:2510.17568
(2025). 10, 14

[ZWX∗25] ZHANG S., WANG J., XU Y., XUE N., RUPPRECHT C.,
ZHOU X., SHEN Y., WETZSTEIN G.: Flare: Feed-forward geometry,
appearance and camera estimation from uncalibrated sparse views. arXiv
preprint arXiv:2502.12138 (2025). 9, 10, 14, 15

[ZXG∗25] ZHANG S., XU H., GUO S., XIE Z., LIU P., BAO H., XU W.,
ZOU C.: Spatialcrafter: Unleashing the imagination of video diffusion
models for scene reconstruction from limited observations. 9

[ZXW∗24] ZHANG C., XU H., WU Q., GAMBARDELLA C. C., PHUNG
D., CAI J.: Pansplat: 4k panorama synthesis with feed-forward gaussian
splatting. arXiv preprint arXiv:2412.12096 (2024). 6

[ZYG∗24] ZOU Z.-X., YU Z., GUO Y.-C., LI Y., LIANG D., CAO Y.-
P., ZHANG S.-H.: Triplane meets gaussian splatting: Fast and general-
izable single-view 3d reconstruction with transformers. In Proceedings
of the IEEE/CVF conference on computer vision and pattern recognition
(2024), pp. 10324–10335. 6, 7

[ZZG∗25] ZUBEKHIN A., ZHU H., GOTARDO P., BEELER T., HABER-
MANN M., THEOBALT C.: Giga: Generalizable sparse image-driven
gaussian avatars. arXiv preprint arXiv:2504.07144 (2025). 12

[ZZL∗25] ZHANG C., ZOU Y., LI Z., YI M., WANG H.: Transplat:
Generalizable 3d gaussian splatting from sparse multi-view images with
transformers. In Proceedings of the AAAI Conference on Artificial Intel-
ligence (2025), vol. 39, pp. 9869–9877. 6

[ZZS∗24] ZHENG S., ZHOU B., SHAO R., LIU B., ZHANG S., NIE
L., LIU Y.: Gps-gaussian: Generalizable pixel-wise 3d gaussian splat-
In Proceedings of
ting for real-time human novel view synthesis.

26

J. Zhang, Y. Li, et al. / Advances in Feed-Forward 3D Reconstruction and View Synthesis

the IEEE/CVF conference on computer vision and pattern recognition
(2024), pp. 19680–19690. 12

