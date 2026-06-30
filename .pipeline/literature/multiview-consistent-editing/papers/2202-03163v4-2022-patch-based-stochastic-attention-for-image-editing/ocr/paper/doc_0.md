1

3
2
0
2

v
o
N
1

]

V
C
.
s
c
[

4
v
3
6
1
3
0
.
2
0
2
2
:
v
i
X
r
a

Patch-Based Stochastic Attention for Image Editing

Nicolas Cherela,∗∗, Andr´es Almansab, Yann Gousseaua, Alasdair Newsona

aLTCI, T´el´ecom Paris, Institut Polytechnique de Paris, France
bMAP5, CNRS & Universit´e Paris Cit´e, France

ABSTRACT

Attention mechanisms have become of crucial importance in deep learning in recent years. These
non-local operations, which are similar to traditional patch-based methods in image processing, comple-
ment local convolutions. However, computing the full attention matrix is an expensive step with heavy
memory and computational loads. These limitations curb network architectures and performances, in
particular for the case of high resolution images. We propose an efficient attention layer based on the
stochastic algorithm PatchMatch, which is used for determining approximate nearest neighbors. We
refer to our proposed layer as a “Patch-based Stochastic Attention Layer” (PSAL). Furthermore, we
propose different approaches, based on patch aggregation, to ensure the differentiability of PSAL, thus
allowing end-to-end training of any network containing our layer. PSAL has a small memory footprint
and can therefore scale to high resolution images. It maintains this footprint without sacrificing spatial
precision and globality of the nearest neighbors, which means that it can be easily inserted in any
level of a deep architecture, even in shallower levels. We demonstrate the usefulness of PSAL on
several image editing tasks, such as image inpainting, guided image colorization, and single-image
super-resolution. Our code is available at: https://github.com/ncherel/psal

© 2023 Elsevier Ltd. All rights reserved.

1. Introduction

resolution images or features.

Attention mechanisms (Vaswani et al., 2017) have become of
crucial importance in many deep learning architectures. Originat-
ing in Natural Language Processing (NLP), where self-attention
models have seen great successes (Devlin et al., 2019), these
attention mechanisms have spread to other domains, and in par-
ticular, images. The use of attention has helped deep learning
introduce long range dependencies. This addresses a drawback
of the commonly used convolutions, which are local operations.
Even if deeper networks and dilated convolutions can address
this drawback by extending the receptive field of the network,
they nevertheless fall short when non-local behaviors are impor-
tant. This happens in text processing where words referring to a
same subject can be far apart, in video classification (Wang et al.,
2018) when the action is changing position in time and space, or
for image editing to maintain a global coherence (Zhang et al.,
2019; Yu et al., 2018).

In spite of this recent increase in popularity, the standard
method to compute attention suffers from poor algorithmic com-
plexity, scaling quadratically with the number of elements in a
tensor. This reduces the number of feasible applications to low

∗∗Corresponding author:

e-mail: cherel@telecom-paris.fr (Nicolas Cherel)

Attention models share their underlying principles with non-
local methods (Buades et al., 2005), and are mostly used in
conjunction with the highly popular transformers, as well as
with image restoration and image editing networks.

Despite the success of attention models and transformers,
their widespread use has been limited by their large memory
footprint and computational cost. Early approaches to alleviate
these shortcomings are based on either subsampling or spatial
localization, which lead to undesirable artifacts in the context of
image restoration and image editing. Indeed, the latter approach
(localization) is unable to model long range interactions, and the
first approach (subsampling) is unable to provide pixel-precise
attention maps, leading to blurred results or jagged edges where
they should be smooth. In this work we aim at drastically reduc-
ing the memory and computational requirements of the attention
layer, by a novel approach that avoids the artifacts commonly
associated with subsampling or localization techniques.

It turns out that the attention layer is very closely linked to the
problem of Nearest Neighbor (NN) search. The softmax layer
in effect biases the distribution of weights towards a handful of
similar points. In this paper, we show that when dealing with
images, attention mechanisms can be efficiently estimated via an
Approximate Nearest Neighbor (ANN) search. For this search,
we turn to the prominent PatchMatch algorithm (Barnes et al.,

 
 
 
 
 
 
2009), a fast algorithm for ANN search that is especially effi-
cient for comparing similar images. In order to overcome the
computational limits of the traditional attention layer, we pro-
pose an attention layer which employs the PatchMatch method,
specifically designed for the case of images, which we name
Patch-Based Stochastic Attention Layer (PSAL). PSAL has a
small memory impact, scaling linearly with the input image size.
As a result, it can be applied to large-size two-dimensional inputs
and in particular allows us to apply the attention mechanism to
high resolution images or to both shallow and deep 2D feature
maps. Such situations are out of reach for classical attention
mechanisms, because of memory limitations, and require the
use of a sub-sampling strategy or a restriction to very deep fea-
tures. These approaches are problematic for image editing in
several situations: handling high resolution images, using low
level features closer to the original image or applying attention
mechanisms at the pixel level.

We illustrate the usefulness of PSAL on several image editing
tasks: image colorization, image inpainting, and single-image
super-resolution. In the inpainting case in particular, we show
that our approach can handle high resolution images without
impairing the quality of results.

The paper is organised as follows. In Section 2, we detail
previous work related to attention layers and patch-based image
editing. In Section 3, we describe the classical attention layer
and then the approach proposed in this paper. In Section 4, we
evaluate our approach on five tasks. Firstly, we compare theoret-
ical and true memory usage, then we validate the approximation
performance of our approach on an image reconstruction task.
Thirdly, we compare PSAL with other attention layers on a task
of image colorization. Fourthly, we show how PSAL can be
used for image inpainting, allowing us to process high-resolution
images. Finally, we show PSAL can also work in the context
of single-image super-resolution. To summarize, we propose a
new attention layer for images that has a greatly reduced mem-
ory complexity compared to traditional attention layers, while
maintaining a similar functionality. In particular, this means that
attention-based architectures can be easily modified to process
images with a much higher resolution than is currently attainable.
As a concrete example, Full Attention memory requirements
scale quadratically with the number of pixels (requiring 16 GB
of memory for a 256 × 256 image and an infeasible 256 GB for
512×512 images). PSAL, on the other hand, scales linearly, and
needs only 786 kB and 3.15 MB, respectively, demonstrating
the great reduction of memory requirements which the proposed
method entails.

2. Related work

2.1. Attention models

The origins of attention models can be found in the work
of Vaswani et al. (2017) on NLP, where they became a cru-
cial element of subsequent networks (Devlin et al., 2019). In
computer vision, self-attention has been applied successfully
to generative adversarial networks (Zhang et al., 2019), object
detection (Carion et al., 2020) and video classification (Wang
et al., 2018). Attention models are also closely related to the

2

Non-Local operations presented by (Wang et al., 2018). In their
framework, self-attention with a softmax activation function
becomes a specific non-local layer.

Self-Attention has a quadratic complexity in memory O(n2),
which has inspired works on more efficient alternatives. Some
works have focused on reducing the amount of distances to com-
pute. Child et al. (2019) propose the Sparse Transformer which
factorizes the attention matrix with strided and fixed patterns. Za-
heer et al. (2020) combine random attention, local attention, and
global attention. Kitaev et al. (2020) introduce a layer based on
Locality Sensitive Hashing (LSH), an ANN method. Other meth-
ods have looked at approximations of the softmax using linear
operations. Katharopoulos et al. (2020) approximate the softmax
with a linear operation through a fixed projection, making the
attention much faster and more efficient. Performers (Choroman-
ski et al., 2020) estimate the attention matrix with orthogonal
random features. Wang et al. (2020) proposed the Linformer,
which factorizes the self-attention into low-rank matrices. Tay
et al. (2020) have written a comprehensive survey of efficient
transformers.

Efficient attention models for vision-related tasks are needed
given the high dimensionality of images. Local Attention (Par-
mar et al., 2018, 2019) reduces the attention to a smaller neigh-
borhood. To further extend the attention range, Swin (Liu et al.,
2021) proposed local windows with cycling shifts. Calian et al.
(2019), close in spirit to the proposal of this paper, propose an at-
tention layer derived from PatchMatch to compute the attention,
however in their preprint the authors do not verify the validity
of their layer in a practical deep learning setting, meaning that
there is no way of knowing if the layer functions correctly.

Since we will be evaluating PSAL on image editing, in partic-
ular on the inpainting problem, and given the close link of this
domain with patch-based methods, we now briefly introduce the
context of image editing.

2.2. Image editing

Image editing has long used patch-based approaches for in-
painting (Criminisi et al., 2004; Wexler et al., 2007), retarget-
ing (Barnes et al., 2009), style transfer (Frigo et al., 2016), and
other image editing tasks (Darabi et al., 2012), making heavy
use of NN patches. Self-similarity has also been identified as a
key component for single-image super-resolution (Glasner et al.,
2009; Michaeli and Irani, 2014). The search for NN patches,
the bottleneck of such approaches, was greatly accelerated by
PatchMatch (Barnes et al., 2009), an ANN algorithm that works
by propagating good matches to neighbors.

Recently, deep learning alternatives have used encoder-
decoder architectures and the GAN framework for image in-
painting (Pathak et al., 2016; Iizuka et al., 2017). Yu et al. (2018)
have observed that the textures often lack details, and propose to
use an attention layer to reuse existing patches, bridging the gap
between deep learning and patch-based methods. ShiftNet (Yan
et al., 2018) shares a similar idea but replaces the softmax stage
by an argmax, effectively reducing the attention layer to an NN
layer.

For single-image super-resolution, deep networks have pro-
gressively replaced these methods with the introduction of large

datasets (Zhang et al., 2018). Attention layers have been inte-
grated within recent image restoration networks, increasing their
modelling power with non-local operations (Liu et al., 2018;
Dai et al., 2019). The work of Mei et al. (2020) highlights the
importance of attention across multiple scales.

Finally, diffusion models (Ho et al., 2020) have been shown
to be very powerful models using attention layers for image
generation or image inpainting (Rombach et al., 2022).

3. Patch-Based Stochastic Attention

3.1. Full Attention

We first give the mathematical definition of what we refer to
as the Full Attention layer (FA layer), the classical dot-product
attention mechanism introduced in (Vaswani et al., 2017). Let
Q ∈ Rm×d denote a set of m queries packed into a matrix, each
query being a vector of Rd. Intuitively, these queries correspond
to the different elements for which we want an attention vector.
In the context of images, this may be a set of patches. The
queries are compared to a set of n keys, packed into the matrix
K ∈ Rn×d. These keys correspond to elements that we want
to use as a reference to give more or less importance to the
queries. In the image case, the keys may be a set of patches (not
necessarily the same as the queries). Given a vector V ∈ Rn×d′
,
the attention output is the following weighted sum:

Attention(Q, K, V) = softmax(QKT )V

(1)

where the softmax function is applied to each row of the matrix
QKT . Recall that the softmax of a vector x ∈ Rn is defined by
softmax(x)i = exi/ (cid:80)n
j=1 ex j . Thus, the final result of the atten-
tion is a vector for each query, containing a weighted average
of values, weighted by the dot product of the query with the
elements in K (the keys). In this paper, we concentrate on the
case where these contain image patches. For simplicity, in all
that follows, we will consider that m = n. However, we note
that our approach is equally applicable in the general case where
m (cid:44) n.

The dot-product attention in Equation (1) requires the compu-
tation of the full matrix QKT with n2 entries. This results in a
computational complexity of O(n2d), and a memory complexity
of O(n2), n being the input size e.g. sequence length or number
of pixels. For 1-dimensional vectors, this can be implemented
with simple matrix multiplications. For 2-dimensional vectors
i.e. patches, dot products can be computed as 2D convolutions
as remarked by Li and Wand (2016).

This memory requirement is the most problematic limitation
of the FA layers. To address this problem, Yu et al. (2018)
subsample the set of keys. Another approach, proposed by Liu
et al. (2018) for image restoration, is to compute the attention
restricted to a local neighborhood. While such approximations
are useful, they nevertheless rely on many pairwise distances
to be computed. In practice, we remark that after the softmax
operation in Equation (1), only a few elements actually matter.
One way of viewing the attention layer is as a “soft” NN search
layer. Consequently, in order to limit algorithmic complexity,
we propose to switch to a sparse layer, keeping only a single
non-zero value in each row in the matrix QKT , corresponding to

3

the NN. The crux of the problem is now to solve the NN search
quickly and with little memory overhead. For this purpose,
we propose to employ an efficient ANN algorithm, designed
specifically for images: the PatchMatch algorithm (Barnes et al.,
2009).

3.2. Patch-based Stochastic Attention Layer (PSAL)

Recall that our goal is to replace the traditional attention
layer, which is cumbersome in terms of memory, with a more
efficient approach, designed for images. As we have noted above,
attention layers are closely related to the search of NNs. We
start by defining the NN mapping ψ, between the query vectors
and the key vectors:

ψ(i) = arg max
j∈{1,...,n}

(cid:68)

Qi, K j

(cid:69)

,

(2)

where Qi is the ith line of the matrix Q, corresponding to the
vector i, and likewise for K. In the attention literature, the dot
product is commonly used to compare patches, but for more
generality, we introduce a patch similarity function s(Qi, K j),
which is high when patches are similar.

Finally, we introduce the associated sparse matrix A ∈ Rn×n

defined as:

Ai, j =



1

0

if ψ(i) = j
otherwise

.

(3)

Our definition of attention, which can be seen as a rewriting of
Equation (1), is simply

Attention(Q, K, V) = AV.

(4)

The next step is to provide a fast and light way to approximate
ψ. In the general case, this can be implemented using ANN
algorithms, like kd-trees or Locality Sensitive Hashing as done
by Kitaev et al. (2020). For images and image-like tensors such
as feature maps, where vectors are patches, PatchMatch is an
efficient alternative. It accelerates the search for NNs by drawing
on a specific regularity property of images: the shift map (ie. the
values ψ(i)−i) between NNs in different images is approximately
piece-wise constant. Note that this implicitly requires a spatial
organisation (1D, 2D, etc) of the data, which is the present case
of images.

PatchMatch is an efficient, stochastic, algorithm for searching
for ANNs of patches in images and videos, between a query
image and a key image. PatchMatch starts out by randomly asso-
ciating ANNs to the query patches. In general, these ANNs will
be of poor quality, however from time to time a good association
ψ(i) will be found. The algorithm then attempts to propagate the
shift ψ(i) − i given by this ANN to other query patches in the
spatial patch neighborhood of i, with the hypothesis that these
shifts are piece-wise constant. This happens, for example, when
a coherent object is found in both the query image and the key
image.

After the random initialization, the PatchMatch algorithm

relies on two alternating steps:

1. Propagation, in which good shifts are propagated to spatial

neighbors

4

Fig. 1. Illustration of patch NN search. (a) Full Attention computes a complete attention matrix but many elements have negligible weight. (b) Patch-Based
Stochastic Attention only probes randomly a few elements. (c) Good matches are propagated to neighbors

Algorithm 1 Propagation step using Jump-Flooding

Require: queries Q, keys K, ANN field ψ
Ensure: Updated ANN field ψ
1: parfor p = 1 . . . m do
for l = 1, 2, 4, 8 do
2:
3:

for δ in [(−l, 0), (l, 0), (0, −l), (0, l)] do

▷ Look up,

down, left, right

q ← ψ(p + δ) − δ
if s(Qp, Kq) > s(Qp, Kψ(p)) then

▷ Candidate position q

ψ(p) ← q

end if

end for

4:
5:
6:
7:
8:

end for
9:
10: end parfor

2. Random search for better ANNs for each query patch

The random search is carried out by randomly looking in a win-
dow of decreasing size, around the current ANN. An illustration
of the idea of PatchMatch can be seen in Figure 1.

A drawback of PatchMatch is that it is an iterative algorithm
that is not naturally parallelizable, with the propagation step
being inherently sequential, thus making it problematic for use
in deep learning. However, we employ a semi-parallel approxi-
mation to this propagation step known as jump-flooding (Barnes
et al., 2009; Rong and Tan, 2006) described in Algorithm 1. A
significant advantage of PatchMatch is that it keeps only the
current ANN, which vastly reduces the memory requirements.

3.3. Complexity

The computational complexity of our proposed PSAL is
O(ndN log(n)) with N the number of iterations of propagation
/ random search. The derivations are the following: the Patch-
Match algorithm consists of N iterations of propagation and
random search for each of the n patches. Following the usual
practice for random search, we sample 1 candidate in windows
of geometrically decreasing size of ratio 0.5, leading to O(log(n))
candidates. For the propagation step, the parallel approach (Al-
gorithm 1) uses 4 × 4 = 16 candidates. Finally, the cost of a
similarity computation (dot product, cosine similarity, or L2
distance) between two patches has a complexity O(d) for d the

dimension of the patch. Putting all together, we have a com-
putational complexity of O(ndN max(log(n), 16)). The memory
complexity is simply O(n), as we only have to store the shift map
ψ, our mapping for each patch. This is to be compared with the
Full Attention layer, whose complexities are O(n2d) and O(n2),
respectively.

In particular, the memory complexity is linear with respect to
the number of queries, while that of Full Attention is quadratic.
This has important consequences, in particular on the maximum
resolution of images that can be processed by deep learning
architectures which employ attention layers.

3.4. Differentiability

Unfortunately PatchMatch, using a single NN, is not differen-
tiable with respect to Q and K because of the argmax operator
in equation (2).

We propose to overcome this limitation by the use of multiple
neighbors, and the adaptation of the softmax operator. Note that
another work, by (Pl¨otz and Roth, 2018), also proposed the use
of nearest neighbours. However, it is based on a continuous
relaxation of the k-Nearest Neighbor (KNN) attention matrix,
and thus has the same computational and memory complexity
as Full Attention, which is precisely what we wish to avoid.

We now assume that we have access to multiple NNs instead
of only one so that the support of our rows, or the shift-map, is
now a set ψ(i) with k elements. The matrix A writes:

Ai, j =

(cid:80)




0

exp(S i j)
j′∈ψ(i) exp(S i j′ )

otherwise

if

j ∈ ψ(i)

.

(5)

The matrix S ∈ Rn×n is an intermediate matrix storing the
similarities between elements of Q and K. We will give further
details on how S is established later in the paper.

We propose two ways to construct A in a computationally-
and memory-efficient way: one based on using several NNs,
and one based on patch aggregation. Our theoretical findings
are confirmed by the experiments (Section 4.3.3), in which the
importance of the differentiability property will be shown.

We show that this restores differentiability with respect to Q
and K as long as the number k = |ψ(i)| of NNs is larger than 1.

(a)(b)(c)5

(a) Full Attention

(b) PSAL

Fig. 2. Full Attention (left) and PSAL (right) reconstruction using another frame of the same video. The memory constraints and the subsequent subsampling
step make it impossible for the Full Attention to capture all details

3.4.1. Derivatives

We give the derivatives with respect to all input variables in
the case of scalar values i.e. Q ∈ Rn×1, K ∈ Rn×1, V ∈ Rn×1. We
have : ∀i, j:

∂(AV)i
∂V j

= Ai j

∂(AV)i
∂Q j

= 1i= j

(cid:88)

k∈ψ(i)

AikVk





∂S ik
∂Q j

(cid:88)

−

Ai j′

j′∈ψ(i)





∂S i j′
∂Q j

∂(AV)i
∂K j

= 1 j∈ψ(i)

∂S i j
∂K j

(cid:88)

k∈ψ(i)

(cid:104)1 j=k − Aik

(cid:105)

Vk

Aik

(6)

(7)

(8)

The derivatives with respect to Q, K involve the derivatives of
the similarity function used S i j = s(Qi, K j) with respect to its
inputs but are of no difficulty when s is the Euclidean distance
or the dot product. In the case where |ψ(i)| = 1, the derivatives
with respect to Q j and K j are equal to 0 for all j, confirming the
need for multiple neighbors in our method.

3.4.2. k-Nearest Neighbors differentiability

In order to overcome the aforementioned differentiability
problem which arises when we have only a single NN, we
propose to enrich the matrix S using several NNs for each
patch, which can be done with a modified version of Patch-
Match (Barnes and Shechtman, 2010). In this case, each ψ(i) is
now a set of k NN correspondences. We start by redefining the
matrix S i, j as:

Then by applying a softmax operation along the rows, we obtain
the differentiable ˜At = softmaxt(S ) with the same behavior
than the original implementation. It can be seen that the Full
Attention implementation corresponds to ˜At in the case where
k = N. There is only a light computational overhead to manage
the k nearest neighbors using a max heap and the associated
memory extension. Finally PSAL-k has O(ndN log(n) log(k))
computational complexity and O(nk) memory complexity.

3.4.3. Patch aggregation differentiability

The second approach we propose is to perform spatial aggre-
gation. Intuitively, we enrich the list of NNs for a given patch
by using the NNs of the spatial neighbors of this patch. To
put it more colloquially, the neighbor of my spatial neighbor is
my neighbor. In this case, we redefine S in terms of a spatial
neighbor i′ and its patch-space neighbor j′ as1:

S i, j =





s(Qi′ , K j′)

if





i′ ∈ Ni and j′ ∈ ψ(i′)
and i′ − i = j′ − j

(10)

−∞

otherwise.

where Ni is the spatial patch neighborhood of i. The condi-
tion in Equation (10) basically says that, for a patch i, we are
analyzing its spatial neighbor i′ and the NN of i′, ψ(i′). We then
check that the spatial shift between the patch i and i′ is the same
as the NN patches j and j′. The last condition is necessary to
link j to j′. In practice, we choose the spatial neighborhood to
be the patch neighborhood. This aggregation can be useful to
other sparse attention layers. PSAL Agg. has O(p2n) memory
complexity and O(p2n + ndN log(n)) computational complexity
for a patch size of p.

S i, j =





s(Qi, K j)
−∞

if j ∈ ψ(i)
otherwise.

(9)

1Note that this also impacts the definition of A in Equation (5)

6

Table 1. Memory (mem.) (GB) required by the attention layer when the input size is increasing. n is the number of pixels. For Local Attention, the window
size w is set to 50. For Performer, we use the recommended parameter M = d log d. Tested in conditions with patch size p = 7 and 16 channels. PSAL and
PSAL Aggreg. have a low enough memory footprint to make batches larger than 1 possible. ∗ Linear Attention, Performer, and Reformer use 1D vectors,
gathering patches and unrolling them consumes a significant amount of memory.

Attention Method

Mem. complexity

Full Attention
Local Attention
Linear Attention
Performer
Reformer
PSAL 3
PSAL Aggreg.

O(n2)
O(w2n)
O(n)∗
O(nd log d)∗
O(128n)∗
O(3n)
O(p2n)

Mem. (GB) for
64x64
0.30
0.19
0.11
0.71
0.47
0.01
0.05

Mem. (GB) for
128x128
4.98
0.64
0.46
2.84
1.86
0.01
0.19

Mem. (GB) for
256x256
15.26
3.23
1.85
11.55
7.42
0.04
0.74

Mem. (GB) for
512x512
250.04
13.12
7.47
17.68
21.47
0.18
2.95

These previous two differentiability methods can be combined
as desired. We present experiments in the next Section that show
that without these approaches, networks have great difficulty
learning, and produce poor results.

3.5. Similarity function

One of the key components of the attention mechanism is the
similarity function used to build the similarity matrix S . The
original work of Vaswani et al. (2017) used the dot product with
a scaling parameter, however other options such as the cosine
similarity (Yu et al., 2018) are better suited in some situations.
PSAL can be used with any similarity metric. This is impor-
tant for providing a flexible attention layer, especially given
than the similarity function can significatively impact the perfor-
mance of a whole network. For instance, we found out that the
dot product similarity performs poorly compared to the ℓ2 dis-
tance in the reconstruction and colorization tasks (Sections 4.2
and 4.3). Linear Attention (Katharopoulos et al., 2020) and
Reformer (Choromanski et al., 2020) are linear approximations
and are thus limited in some cases.

4. Results

We now present quantitative and qualitative results showing
the advantages of our proposed attention layer. We compare our
layer in 5 different situations:

1. We analyze the memory consumption of different attention
layers. We observe in particular that PSAL requires orders
of magnitude less memory than alternatives

2. Image reconstruction. We show that by replacing the FA
layer with the proposed PSAL, the NN patches reconstruct
an image well. This evaluation is motivated by the fact
that the examples in the matrix V should reconstruct or
approximate the initial queries

3. Image colorization. PSAL performs better than other atten-
tion layers in the context of guided image colorization, an
image editing task for which attention is crucial

4. Image inpainting. We show that it is possible to replace
a classical FA layer directly with a PSAL, without affect-
ing the inpainting quality, allowing for inpainting of high-
resolution images

Fig. 3. Architecture for our colorization network. We have used as simple
an architecture as possible to isolate the contribution of the attention layer.

5. Single-image super-resolution. Similarly to inpainting, clas-
sical FA layer can be replaced with PSAL without affecting
the performance but allowing high resolution processing
which is beneficial

We compare our work with Full Attention and other state-of-
the-art attention layers: Local Attention (Parmar et al., 2018),
Performer (Choromanski et al., 2020), Reformer (Kitaev et al.,
2020), and Linear Attention (Katharopoulos et al., 2020). We
compare these with two differentiable PSAL approaches: PSAL
3 which uses k-NNs with k = 3 and PSAL with aggregation,
(PSAL Aggreg.).

4.1. Memory benchmark

We recall that one of our initial motivations is to develop an
efficient attention layer that can be used in any situation. In
particular, we designed our layer to not be memory-bounded
when applying it to mid to large images. In this section, we
measure the memory footprint of various attention layers for
different feature maps size. We also compare the theoretical
complexity with the true memory occupation. These results can
be seen in Table 1. We see that our PSAL requires vastly less
memory than FA and competing methods. For example, in the
case of 512 × 512 images, FA requires 250GB, whereas PSAL
0.18GB or 2.95GB (PSAL 3 or PSAL Aggreg.).

4.2. Image reconstruction task

We now compare the performances of PSAL and that of a FA
layer on the task of image reconstruction using patches. The goal
of this experiment is to check that using ANNs does not induce

ATTENTIONCONCATCONVCONVCONVCONVTable 2. Reconstruction error of PSAL layers vs other attention layers.

Attention Method
Full Attention
Local Attention
Linear Attention
PSAL 3
PSAL Aggreg.

ℓ2 loss
0.0022
0.0119
0.0576
0.0011
0.0008

Table 3. Reconstruction error of PSAL layers vs Full Attention.
PSAL 3

Image size

Stride

512
256
128
64

10
5
2
1

Full
Attention
0.0022
0.0031
0.0038
0.0048

0.0011
0.0017
0.0029
0.0048

any loss of quality with respect to the “standard” attention. In
the case of images, we can directly view this quality, contrary to
the case of deep features.

We reconstruct an image by applying the attention layer using
the ℓ2 distance, Q the set of patches from image A, K the set of
patches from image B and V the pixels of image B. Image A and
B are taken from the same video sequence.

We first show that PSAL can efficiently appproximate Full
Attention on this reconstruction task, using patches of size 7 ×
7. Table 3 indicates that the performances of PSAL and Full
Attention (with stride 1) are equivalent but limits the size of the
input to 64×64. As the resolution is increased, an approximation
has to be used for Full Attention. Among the different options,
we decide to keep all the queries Q but the keys K are obtained
using a stride to decrease the memory pressure. We observe
better results for PSAL in these cases.

We then consider a realistic case where images are of size
512 × 512. Quantitative results for 30 pairs of images 10 frames
apart are shown in Table 2. The metrics confirm that the naive
approximation of Full Attention via subsampling is more dam-
ageable to the performance than the approximation of PSAL. For
Linear Attention, the approximation proposed by Katharopoulos
et al. (2020) is an approximation of the dot product which is
not well-suited in this case. Similarly Local Attention performs
poorly as the displacement between the reference and the image
to reconstruct is often larger than the local window.

Table 4. Colorization error of PSAL layers with different parameters. PSAL-
1 is not fully differentiable which limits learning and performance. These
experiments confirm that the solutions we proposed in Section 3.4 do indeed
allow for efficient learning

Attention Method
PSAL 1
PSAL 3
PSAL 7
PSAL 15
PSAL 31
PSAL1 Aggreg

ℓ2 loss
0.00832
0.00228
0.00234
0.00237
0.00232
0.001939

7

Figure 2 shows the results of the image reconstruction task.
We observe that not only does PSAL maintain good reconstruc-
tion, it in fact performs better than FA, which is not able to
reconstruct fine details (see the zooms in the red squares on
the bottom right of the images). This is a result of the stride
induced by strong memory requirements. On the other hand,
PSAL reconstruction has crisp details. This ability of PSAL to
recover details is interesting when attention layers are used for
tasks such as single image super-resolution (Parmar et al., 2018).
More reconstruction results can be found in the appendix.

4.3. Colorization

We evaluate PSAL on the task of guided image colorization.
Given a grayscale image and a colorful reference image, we train
a network to recover the color information. We use as simple a
network as possible, to isolate the contribution of the attention
layer. This architecture can be seen in Figure 3. Because we
are using similar images, but not identical, attention is a crucial
component to identify the best regions from which to copy the
colors.

We compare our results with the other attention models by
keeping the same architecture, but changing only the attention
layer. We use images of size 256x256 which are large by feature
map standards but low resolution in the modern context. If we
plot the ℓ2 error as a function of the memory usage or number
of Floating Point OPerations (FLOPs), (Figure 5), it is clear that
PSAL does not trade performance for memory or computations,
and performs favorably against all other considered methods.
Full Attention has close results but is limited by memory con-
straints: to fit into memory a subsampling step (of stride 3)
is necessary which limits the set of keys considered. For Lo-
cal Attention (Parmar et al., 2018), the model performs well for
frames with little or no displacement but degrades abruptly when
distant neighbors are required. PSAL 3 reaches good results
but may sometimes match patches incorrectly. PSAL Aggreg.
helps with this aspect, the aggregation step helps smoothing
out irregularities. As in the case of image reconstruction (Sec-
tion 4.2), the choice of either ℓ2 distance or dot product when
comparing patches has a significant impact on performance. Our
method is compatible with any metric. For FA and Local At-
tention (Parmar et al., 2018), we replaced the dot product with
a ℓ2 operation. For the Performer, which is based on softmax
approximations of the dot product, we left them as described
by their authors, since there is no obvious way to adapt their
algorithm to the ℓ2 case. They indeed produce poorer results
generally. Reformer is very similar to our solution by using LSH
to efficiently identify the nearest neighbors. For cross-attention,
the proposed implementation of Kitaev et al. (2020) is far from
perfect as it may create buckets containing only keys or queries,
hence it has difficulty matching neighbors together. We also
compare our method to a linear approximation of the attention :
Linear Attention (Katharopoulos et al., 2020). In this case, we
observe that non linearity is needed and the approximation is
thus severely hurting the performance.

Figure 4 shows the visual results. We observe that FA and
Performer produce faded results, while Local Attention has
visible square artifacts because of local windows. PSAL Aggreg.

8

(a) Ground truth

(b) Full Attention

(c) Local Attention

(d) Performer

(e) PSAL 3

(f) PSAL Aggreg.

Fig. 4. Results on the colorization task. PSAL 3 and PSAL Aggreg. have good results despite some wrong matches (gray skin).

Fig. 5. Performance vs computation constraints (memory and GFLOPs) in the colorization task. Full Attention performs well at the cost of high memory
and many GFLOPs. Local Attention is an efficient approximation of Full Attention with a limited drop in performance. Performer does not perform well.
PSAL 3 and PSAL Aggreg. have better performance, largely reduced memory usage, and require less FLOPs than alternatives. ∗Full Attention still requires
a subsampling step to fit into GPU memory.

produces the best results in this case. Further results are available
in the supplementary material B.9.

4.3.1. Training details

The colorization network is minimal, only containing: a single
layer of 3x3 convolutions (16 output channels), the attention
layer, and another 3x3 convolution (3 output channels). The
goal is to put the emphasis on the attention layer and not on the
problem of colorization, which is complex with an extensive
literature. We add a residual connection so that the attention
layer only has to provide color information.

Training is done on DAVIS dataset (Perazzi et al., 2016):
train + test-dev. Testing is done on test-challenge. Images are
resized to 256x256. The patch size is set to 7. We use the Adam
optimizer with a learning rate of 0.001 for 200k iterations and a
batch size of 1.

4.3.2. ℓ2 vs dot product

For image colorization, we observed a large discrepancy
between methods employing an ℓ2 distance and a dot prod-
uct similarity measure in the attention e.g. s(q, k) = ⟨q, k⟩ vs.
s(q, k) = −∥q − k∥2
2. Indeed, all methods using an ℓ2 distance
(Full Attention, Local Attention, PSAL) are performing better
than the methods based on dot product (Performer, Reformer,
Linear Attention) in Figure 5. Table 5 shows this gap for the
Full Attention layer for the same hyper parameters.

We hypothesize that in this bare-bones experiment without
additional layers and especially normalization layers, the dot
product is not well adapted.

4.3.3. Differentiability and neighbors

We now show experimental evidence that our proposed strate-
gies for PSAL’s differentiability are effective and are crucial

02468Memory (GB)0.0020.0030.0040.0050.0060.0070.008L2 errorPSAL 3PSAL Aggreg.Local AttentionPerformerFull Attention*ReformerLinear Attention02505007501000125015001750GFLOPs0.0020.0030.0040.0050.0060.0070.008L2 errorPSAL 3PSAL Aggreg.Local AttentionPerformerFull Attention*ReformerLinear AttentionTable 5. ℓ2 vs dot product colorization results when using Full Attention.
The choice of similarity metric is very important for the task. We see that
ℓ2 performs much better.

Similarity function
Dot product s(q, k) = ⟨q, k⟩
ℓ2 distance s(q, k) = −∥q − k∥2
2

ℓ2 loss
0.0064
0.0024

for end-to-end training. Looking at Table 4, we see a large
performance gap between PSAL-1 and PSAL-3/PSAL Aggreg.
PSAL-1 is indeed not fully differentiable with respect to all its
parameters and cannot learn the projection matrices Q and K.
The attention does not help in this case and performances are
poor. The performance does not improve beyond k ≥ 3. PSAL
with aggregration uses more neighbors and aggregates values
differently than PSAL-k.

PSAL-3, on the other hand, employs a 3-NN PSAL layer
which makes optimization possible. Similarly, PSAL Aggreg.
performs extremely well. This experiment confirms that our two
approaches for making PSAL differentiable are effective. This
also shows that the adaptation of PatchMatch to feature maps is
not as straightforward as it looks.

4.4. Image inpainting

A prominent field of application of attention models is im-
age inpainting. This is the process of automatically filling in
unknown or damaged regions in an image. Deep learning in-
painting algorithms are able to inpaint semantic objects, such as
positioning an eye in a face. However, one of the blindspots of
such approaches to image inpainting is the correct reconstruction
of textures and fine details. It turns out that this problem is, in
turn, well addressed by using patch-based approaches (Criminisi
et al., 2004; Wexler et al., 2007). Thus, the ideal inpainting
method would be able to unite the strengths of both deep learn-
ing and patch-based approaches in a single algorithm. This has
motivated the introduction of attention layers in deep inpainting
networks.

Recently, Yu et al. (2018) have introduced an attention layer
with great success in their inpainting network, which we refer
to as ContextualAttention (CA). After a first coarse inpainting,
the image is refined flowing into 2 different branches: a fully
convolutional network, and an attention-based network. The
outputs are then merged. At its core, CA is a Full Attention layer
based on 3x3 patches in feature maps. Unfortunately, even with
mid-level features, the remaining spatial size is too large to avoid
a memory overflow especially during training. Yu et al. limit
the number of patches to be computed using a downsampling
scheme. Once again, this illustrates the practical need for an
attention layer which scales to large images. Given the setting,
the proposed PSAL is a good fit in the network.

We directly replace the FA layer with our PSAL 3. We use a
patch size of 7 for PSAL, which is equivalent to a patch size of
3 plus a downsampling with a factor of 2 as used by CA. The
quantitative results shows no significant differences between
PSAL and ContextualAttention for different metrics (Table 6).
We also include the Total Variation (TV) loss which measures
the smoothness of the inpainted image and does not depend on
the ground truth:

9

Fig. 6. A 2700x3300 image inpainted using PSAL. The initial occlusions
are outlined in green. We show the full page version in the supplementary
material (C.12). Original picture by Didier Descouens - Licensed under CC
BY-SA 4.0

(cid:88)

|xi+1 − xi| + |x j+1 − x j|

i, j

This confirms that the PSAL can indeed replace the CA layer,
with no quality loss, but with a great reduction in memory re-
quirements.

Note that we do not need to compare with other attention
approaches, since our goal here is not to improve the quality
of inpainting, but rather to show that our PSAL can be easily
inserted into any existing architecture, without any loss in quality,
while greatly reducing memory requirements (which we showed
in Table 1).

4.4.1. Inpainting results

For completeness, we produce visual comparisons of inpaint-
ing results. Figure 7 shows very similar results between our
method and the one from Yu et al. (2018). This is exactly what
we aimed for, since we want to achieve the same inpainting
results with our more memory efficient PSAL. This is reflected
by close quantitative inpainting metrics.

4.4.2. Training

We retrain Contextual Attention (Yu et al., 2018) us-
ing the same hyper-parameters than the authors and an
implementation by Du Ang https://github.com/daa233/

Table 6. Average inpainting metrics on Places2 validation set. Quantitative measures show similar performance using our layer with reduced memory
requirements. ∗ retrained.

Attention Method
ContextualAttention∗ (Yu et al., 2018)
PSAL (ours)

ℓ1 loss ↓
11.8%
11.6%

ℓ2 loss ↓
3.6%
3.6%

PSNR (dB) ↑
16.4
16.6

TV loss ↓
6.6%
6.9%

SSIM ↑
53.7
54.1

10

(a) Ground truth

(b) ContextualAttention

(c) PSAL

(d) Ground truth

(e) ContextualAttention

(f) PSAL

(g) Ground truth

(h) ContextualAttention

(i) PSAL

(j) Ground truth

(k) ContextualAttention

(l) PSAL

Fig. 7. Here, we show the results of the ContextualAttention (Yu et al., 2018) and our version of the algorithm where the FA layer is replaced with a PSAL.
We observe that the results are of very similar quality, validating the direct and straightforward replacement of FA with PSAL.

generative-inpainting-pytorch. Specifically, we train our
networks for 800k iterations with a batch size of 16 on Places2.
For PSAL, we train for the same number of iterations. We use
a patch size of 7, remove the downsampling step in the attention,
reconstruct only from the central pixel, and use 5 iterations of
PatchMatch.

Table 7. For single-image super-resolution, Cross-Scale attention (Mei et al.,
2020) can be efficiently approximated with PSAL as indicated by similar
PSNR scores on the Urban 100 dataset.

Attention Method
Cross-Scale Attention
PSAL

Zoom x2
33.383
33.375

Zoom x3
29.123
29.112

Zoom x4
27.288
27.184

4.5. High resolution inpainting

Finally, in Figure 6 we show that with PSAL we can inpaint
high resolution images, which is the initial goal that motivates
this work (extending attention layers to larger resolution images).
The low memory requirements make it possible to handle images
of resolution up to 3300x3300 on a NVIDIA GTX 1080 Ti with
11 GB of memory. Processing such a large image using the FA
layer without subsampling would require more than 1000 GB of
memory.

The images are processed at their native resolutions without
memory-saving tricks. The network is still limited by its re-
ceptive field which makes it only possible to fill small holes
(128x128). Note that the maximum size of the occlusions/holes
(128×128) is imposed by the network architecture of Contextu-
alAttention. We could certainly create another architecture using
PSAL for larger occlusion sizes, but to be fair to the original
work we kept the same sizes.

4.6. Super-Resolution

Attention can also be very useful for the super-resolution
task (Liu et al., 2018). Patch recurrence in natural images at
different scales have been identified as a strong prior for super
resolution, providing rich information (Glasner et al., 2009;
Michaeli and Irani, 2014). Recent adaptations to attention with
In-Scale attention and Cross-Scale Attention by Mei et al. (2020)
confirm these findings for deep learning.

Recurring patches naturally occur at long range due to perspec-
tive, thus limiting the usefulness of local or restrained attention.
Looking at the work of Mei et al., we propose to replace the
Full Attention layer which they use in the Cross-Scale branch
by PSAL.

Our results (Table 7) on the Urban 100 dataset for different
zoom factors indicate that we can use PSAL to efficiently approx-
imate the Cross-Scale attention which benefits from long range
dependencies. The In-Scale attention branch is more efficiently
approximated with a local attention. We test our hypothesis by
keeping the same weights and changing only the Cross-Scale
attention layer. Similar performance is reached using only a
fraction of the memory (Table 7), this is of high interest for
handling images with repetitive structures at a distance i.e. at
high resolution.

Early works on patch recurrence Glasner et al. (2009);
Michaeli and Irani (2014) showed that the benefits of Cross-
Scale are most spectacular at very large resolutions and zoom
levels, which cannot be achieved by full attention implementa-
tions such as the one in Mei et al. (2020) due to GPU memory
limitations. By replacing this implementation with PSAL in the
Cross-Scale branch we expect to be able to retrain the architec-
ture for much larger zoom levels and image sizes, thus showing
the full potential of patch recurrence. This will be the subject of
future research.

4.7. Pretrained networks

One advantage of our attention layer is that it can replace
the attention layers in already trained models. More generally,
because PSAL-k is an approximation of Full Attention, we can
replace attention layers, keeping similar results at a fraction of
the original computational cost. This is particularly useful when
performing inference on large inputs.

We show this effect on the colorization task using PSAL-1
as a replacement for other attention layers at inference time.
While the parameters of PSAL-1 are not all trainable, we can
still use it if we do not need to train the network. PSAL-1 is
still a fast, light, and good approximation of Full Attention or
other PSAL-k layers. In the colorization task, we trained and
froze several different networks, and then we switched attention
layers to PSAL-1. We observed very good results with this
approach. Table 8 shows for instance that Full Attention can be
approximated with no drop in performance but with 40x less
computations and 225x less memory.

5. Conclusion

In this work, we have presented PSAL, an efficient patch-
based stochastic attention layer that is not limited by GPU mem-
ory. We have showed that our layer gives a much lighter memory
load, scaling to very high resolution images. This makes the pro-
cessing of high resolution images possible with deep networks
using attention, without any of the customary tricks currently
used (subsampling, etc). Furthermore, new network architec-
tures using attention mechanisms on low level features are now
conceivable. We have demonstrated the use of PSAL in several
tasks, showing in particular that high resolution image inpainting
is achievable with PSAL.

We plan to continue this work by applying the proposed at-
tention layer to other image editing tasks, and in particular to
be able to process videos, which is not achievable at this point
in time by classical attention architectures, due to the memory
constraints addressed in the present work. PSAL could also pos-
sibly be employed for the most recent, well-performing, neural
networks involved in restoration tasks, such as diffusion models.

Acknowledgements

The authors acknowledge support from the French Research
Agency through the PostProdLEAP project (ANR-19- CE23-
0027-01). Nicolas Cherel is supported by the Institut Mines-
T´el´ecom, Fondation Mines-T´el´ecom, and l’Institut Carnot TSN
through the ”Futur et Ruptures” grant.

References

Barnes, C., Shechtman, E., 2010. The generalized patchmatch correspondence
algorithm, in: (ECCV) European Conference on Computer Vision, pp. 29–43.
Barnes, C., Shechtman, E., Finkelstein, A., Goldman, D.B., 2009. PatchMatch:
a randomized correspondence algorithm for structural image editing, in:
SIGGRAPH 2009.

Buades, A., Coll, B., Morel, J.M., 2005. A non-local algorithm for image
denoising, in: 2005 IEEE Computer Society Conference on Computer Vision
and Pattern Recognition (CVPR’05), IEEE. pp. 60–65.

11

Calian, D.A., Roelants, P., Cali, J., Carr, B., Dubba, K., Reid, J.E., Zhang,
D., 2019. SCRAM: Spatially Coherent Randomized Attention Maps.
arXiv:1905.10308 [cs, stat] ArXiv: 1905.10308.

Carion, N., Massa, F., Synnaeve, G., Usunier, N., Kirillov, A., Zagoruyko, S.,
2020. End-to-End Object Detection with Transformers, in: Vedaldi, A.,
Bischof, H., Brox, T., Frahm, J.M. (Eds.), Computer Vision – ECCV 2020,
Springer International Publishing, Cham. pp. 213–229.

Child, R., Gray, S., Radford, A., Sutskever, I., 2019. Generating Long Sequences

with Sparse Transformers. ArXiv .

Choromanski, K., Likhosherstov, V., Dohan, D., Song, X., Gane, A., Sarl´os, T.,
Hawkins, P., Davis, J., Mohiuddin, A., Kaiser, L., Belanger, D., Colwell, L.J.,
Weller, A., 2020. Rethinking Attention with Performers. ArXiv .

Criminisi, A., Perez, P., Toyama, K., 2004. Region Filling and Object Re-
moval by Exemplar-Based Image Inpainting. IEEE Transactions on Image
Processing 13, 1200–1212.

Dai, T., Cai, J., Zhang, Y., Xia, S.T., Zhang, L., 2019. Second-Order Attention
Network for Single Image Super-Resolution, in: 2019 IEEE/CVF Conference
on Computer Vision and Pattern Recognition (CVPR), IEEE, Long Beach,
CA, USA. pp. 11057–11066. doi:10.1109/CVPR.2019.01132.

Darabi, S., Shechtman, E., Barnes, C., Goldman, D.B., Sen, P., 2012. Image

melding. ACM Trans. Graph. .

Devlin, J., Chang, M.W., Lee, K., Toutanova, K., 2019. BERT: Pre-training of
Deep Bidirectional Transformers for Language Understanding, in: NAACL-
HLT.

Frigo, O., Sabater, N., Delon, J., Hellier, P., 2016. Split and Match: Example-
Based Adaptive Patch Sampling for Unsupervised Style Transfer, in: (CVPR)
Conference on Computer Vision and Pattern Recognition, IEEE. pp. 553–561.
Glasner, D., Bagon, S., Irani, M., 2009. Super-resolution from a single image, in:
2009 IEEE 12th International Conference on Computer Vision, pp. 349–356.
doi:10/dqph3d.

Ho, J., Jain, A., Abbeel, P., 2020. Denoising Diffusion Probabilistic Models,
in: Advances in Neural Information Processing Systems, Curran Associates,
Inc.. pp. 6840–6851.

Iizuka, S., Simo-Serra, E., Ishikawa, H., 2017. Globally and locally consistent
image completion. ACM Transactions on Graphics 36, 107:1–107:14.
Katharopoulos, A., Vyas, A., Pappas, N., Fleuret, F., 2020. Transformers are
rnns: Fast autoregressive transformers with linear attention, in: Proceedings
of the International Conference on Machine Learning (ICML).

Kitaev, N., Kaiser, L., Levskaya, A., 2020. Reformer: The Efficient Transformer.

ICLR .

Li, C., Wand, M., 2016. Combining Markov Random Fields and Convolu-
tional Neural Networks for Image Synthesis, in: 2016 IEEE Conference on
Computer Vision and Pattern Recognition (CVPR), pp. 2479–2486. ISSN:
1063-6919.

Liu, D., Wen, B., Fan, Y., Loy, C.C., Huang, T.S., 2018. Non-Local Recurrent
Network for Image Restoration. Advances in Neural Information Processing
Systems 31.

Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., Guo, B., 2021.
Swin Transformer: Hierarchical Vision Transformer using Shifted Win-
dows, in: (ICCV) International Conference on Computer Vision, p. 11.
arXiv:2103.14030.

Mei, Y., Fan, Y., Zhou, Y., Huang, L., Huang, T.S., Shi, H., 2020.

Image
Super-Resolution With Cross-Scale Non-Local Attention and Exhaustive
Self-Exemplars Mining, in: 2020 IEEE/CVF Conference on Computer Vision
and Pattern Recognition (CVPR), IEEE, Seattle, WA, USA. pp. 5689–5698.
doi:10.1109/CVPR42600.2020.00573.

Michaeli, T., Irani, M., 2014. Blind Deblurring Using Internal Patch Recurrence,
in: Fleet, D., Pajdla, T., Schiele, B., Tuytelaars, T. (Eds.), Computer Vision –
ECCV 2014, Springer International Publishing, Cham. pp. 783–798. doi:10/
gg87x9.

Parmar, N., Ramachandran, P., Vaswani, A., Bello, I., Levskaya, A., Shlens,
J., 2019. Stand-alone self-attention in vision models, in: Wallach, H.M.,
Larochelle, H., Beygelzimer, A., d’Alch´e-Buc, F., Fox, E.B., Garnett, R.
(Eds.), Advances in Neural Information Processing Systems 32: Annual
Conference on Neural Information Processing Systems 2019, NeurIPS 2019,
December 8-14, 2019, Vancouver, BC, Canada, pp. 68–80.

Parmar, N., Vaswani, A., Uszkoreit, J., Kaiser, L., Shazeer, N.M., Ku, A., Tran,

D., 2018. Image Transformer. ICML .

Pathak, D., Krahenbuhl, P., Donahue, J., Darrell, T., Efros, A.A., 2016. Con-
text Encoders: Feature Learning by Inpainting, in: (CVPR) Conference
on Computer Vision and Pattern Recognition, IEEE Computer Society. pp.
2536–2544. doi:10.1109/CVPR.2016.278, arXiv:1604.07379.

Table 8. Colorization performance when using weights from pretrained models but replacing the attention layer with PSAL-1 at test time. PSAL-1 can
replace the attention layers in trained networks with similar performance but a significant reduction in FLOPS and memory usage.

12

Attention during training Attention during test

PSAL 1
PSAL Aggreg
PSAL Aggreg.
PSAL 3
PSAL 3
Full Attention
Full Attention
Local Attention
Local Attention

PSAL 1
PSAL Aggreg.
PSAL 1
PSAL 3
PSAL 1
Full Attention
PSAL 1
Local Attention
PSAL 1

ℓ2 loss
0.0083
0.0019
0.0023
0.0023
0.0023
0.0024
0.0024
0.0032
0.0035

Test GFLOPs
30
37
30
36
30
1173
30
385
30

Test Memory (GB)
0.05
0.74
0.05
0.08
0.05
9.32
0.045
3.23
0.045

Perazzi, F., Pont-Tuset, J., McWilliams, B., Van Gool, L., Gross, M., Sorkine-
Hornung, A., 2016. A Benchmark Dataset and Evaluation Methodology for
Video Object Segmentation, in: 2016 IEEE Conference on Computer Vision
and Pattern Recognition (CVPR), pp. 724–732. ISSN: 1063-6919.

Pl¨otz, T., Roth, S., 2018. Neural nearest neighbors networks, in: (NeurIPS)
Advances in Neural Information Processing Systems, pp. 1087–1098.
arXiv:1810.12575.

Rombach, R., Blattmann, A., Lorenz, D., Esser, P., Ommer, B., 2022. High-
Resolution Image Synthesis With Latent Diffusion Models, in: Proceedings
of the IEEE/CVF Conference on Computer Vision and Pattern Recognition,
pp. 10684–10695.

Rong, G., Tan, T.S., 2006. Jump flooding in GPU with applications to Voronoi
diagram and distance transform, in: Proceedings of the 2006 symposium on
Interactive 3D graphics and games - SI3D ’06, ACM Press, Redwood City,
California. p. 109.

Tay, Y., Dehghani, M., Bahri, D., Metzler, D., 2020. Efficient Transformers: A

Survey. ArXiv .

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A.N.,
Kaiser, L., Polosukhin, I., 2017. Attention is All you Need, in: (NeurIPS)
Advances in Neural Information Processing Systems 30, Curran Associates,
Inc.. pp. 5998–6008.

Wang, S., Li, B.Z., Khabsa, M., Fang, H., Ma, H., 2020. Linformer: Self-

attention with linear complexity. arXiv preprint arXiv:2006.04768 .

Wang, X., Girshick, R.B., Gupta, A., He, K., 2018. Non-local Neural Networks.
2018 IEEE/CVF Conference on Computer Vision and Pattern Recognition .
Wexler, Y., Shechtman, E., Irani, M., 2007. Space-Time Completion of Video.
IEEE Transactions on Pattern Analysis and Machine Intelligence 29, 463–
476.

Yan, Z., Li, X., Li, M., Zuo, W., Shan, S., 2018. Shift-Net: Image Inpainting
via Deep Feature Rearrangement, in: Ferrari, V., Hebert, M., Sminchisescu,
C., Weiss, Y. (Eds.), Computer Vision – ECCV 2018. Springer International
Publishing, Cham. volume 11218, pp. 3–19. Series Title: Lecture Notes in
Computer Science.

Yu, J., Lin, Z.L., Yang, J., Shen, X., Lu, X., Huang, T.S., 2018. Generative
Image Inpainting with Contextual Attention. 2018 IEEE/CVF Conference on
Computer Vision and Pattern Recognition .

Zaheer, M., Guruganesh, G., Dubey, K.A., Ainslie, J., Alberti, C., Ontanon, S.,
Pham, P., Ravula, A., Wang, Q., Yang, L., et al., 2020. Big bird: Transformers
for longer sequences. Advances in Neural Information Processing Systems
33.

Zhang, H., Goodfellow, I., Metaxas, D.N., Odena, A., 2019. Self-Attention

Generative Adversarial Networks, in: ICML.

Zhang, Y., Li, K., Li, K., Wang, L., Zhong, B., Fu, Y., 2018. Image Super-
Resolution Using Very Deep Residual Channel Attention Networks, in: Fer-
rari, V., Hebert, M., Sminchisescu, C., Weiss, Y. (Eds.), Computer Vision –
ECCV 2018. Springer International Publishing, Cham. volume 11211, pp.
294–310. doi:10.1007/978-3-030-01234-2_18.

Full Attention

PSAL 3

PSAL Aggreg.

13

Fig. A.8. More results on the reconstruction task. Best seen with zoom-in.

Appendix A. Reconstruction

To complete Section 4.2, we present additional reconstruction results comparing PSAL 3, PSAL Aggreg. and Full Attention

(stride 10), see Figure B.9. A failure case is shown in Figure B.10.

Appendix B. Colorization

Appendix B.1. Why does Performer perform so badly on our colorization benchmark?

We split this question into two subsequent questions: 1) Why Performer does not successfully complete the task? 2) Why are

Performer’s memory and FLOPS worse than Full Attention despite linear complexity?

For the first question, we gave a hint in Section 4.3.2. For a simple network without normalization layers, the ℓ2 patch distance is a
better metric than the dot product. Indeed, in the case of unnormalized patches, the dot product is maximized by patches of large
norm rather than similar patches. This has been observed for Full Attention and we hypothesize that the same conclusion holds for
Performer. We have not found an obvious adaptation of Performer to the ℓ2 metric.

For the second question, we used the recommended parameter, setting the dimension of the projection to M = d log d. In our case,
the patch dimension d is 7 × 7 × 16 = 784 and therefore M = 784 log(784) = 5224. This explains the large memory usage: contrary
to the other methods, each patch must be gathered and projected to this large space.

Appendix B.2. Failure cases

An example of a failure case for the colorization task is shown in Figure B.11.

Appendix C. High resolution inpainting

We present further high resolution inpainting results. Figure C.12 and Figure C.13 really highlight the completion of details and

structures for which attention is important

14

(a) Ground truth

(b) Full Attention

(c) Local Attention

(d) Performer

(e) PSAL 3

(f) PSAL Aggreg.

(g) Ground truth

(h) Full Attention

(i) Local Attention

(j) Performer

(k) PSAL 3

(l) PSAL Aggreg.

Fig. B.9. More results on the colorization task. Performer and Full Attention produce bland results. Because of large displacements between frames local
attention is not enough to recover the true colors resulting in artifacts. PSAL 3 and PSAL Aggreg. have good results despite some wrong matches.

(a) Ground Truth

(b) PSAL-3 result

Fig. B.10. Reconstruction failure case with PSAL

15

(a) Ground Truth

(b) PSAL-3 result

Fig. B.11. Colorization failure case with PSAL: the colors are wrongly matched

16

Fig. C.12. A 2700x3300 image inpainted using PSAL. The initial occlusions are outlined in green. Note that the maximum size of the occlusions/holes
(128×128) is imposed by the network architecture of ContextualAttention. We could certainly create another architecture using PSAL for larger occlusion
sizes, but to be fair to the original work we kept the same sizes. Original picture by Didier Descouens - Licensed under CC BY-SA 4.0

17

Fig. C.13. A 3600x2700 image inpainted using PSAL. The initial occlusions are outlined in green. Original picture by MOSSOT - Licensed under CC BY-SA
3.0

