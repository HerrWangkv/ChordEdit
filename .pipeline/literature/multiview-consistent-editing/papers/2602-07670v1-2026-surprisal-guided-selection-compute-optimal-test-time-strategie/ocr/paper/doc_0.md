Surprisal-Guided Selection: Compute-Optimal Test-Time Strategies
for Execution-Grounded Code Generation

Jarrod Barnes 1

6
2
0
2

b
e
F
7

]

G
L
.
s
c
[

1
v
0
7
6
7
0
.
2
0
6
2
:
v
i
X
r
a

Abstract

Test-time training (TTT) adapts language mod-
els through gradient-based updates at inference.
But is adaptation the right strategy? We study
compute-optimal test-time strategies for verifiable
execution-grounded (VEG) tasks, domains like
GPU kernel optimization where a deterministic
evaluator provides dense, continuous reward sig-
nals.

Using KernelBench as our testbed and a 120B-
parameter model (GPT-OSS-120B with LoRA
adaptation), we find that search outperforms
minimal adaptation (1-5 gradient steps): Best-
of-N sampling achieves 90% task success (18/20
tasks) at K = 64 across the full KernelBench L1
eval set while TTT’s best checkpoint reaches only
30.6% (3-seed mean), with TTT’s “equivalent K”
falling below 1, worse than single-sample infer-
ence. The failure mode is over-sharpening: gra-
dient updates collapse diversity toward mediocre
solutions rather than discovering optimal ones.

Our main contribution is surprisal-guided se-
lection: selecting the highest-surprisal (lowest-
confidence) correct sample yields 80% success
vs. 50% for most-confident selection, a 30% im-
provement. Extending to surprisal-guided-top3
matches oracle performance at 100%. This zero-
cost strategy, validated through length-controlled
analysis, recovers oracle performance.

For dense-reward VEG tasks, compute should
be allocated to sample diversity and intelligent
selection rather than gradient adaptation. The
surprisal-guided selection principle may general-
ize to other execution-grounded domains where
optimal solutions occupy the distribution tail.

1Arc Intelligence. Correspondence to: Jarrod Barnes <jar-

rod@arc.computer>.

Preprint. February 10, 2026.

1

Figure 1. Test-time strategy comparison. Best-of-N scaling
(gray) saturates at K = 16. At K = 64, TTT (31%, red) is
2× worse than random selection (59%); surprisal-guided (blue)
matches oracle. The +30% bracket: confidence (50%) vs. surprisal
(80%).

1. Introduction

This paper studies compute-optimal test-time strategies for
verifiable execution-grounded (VEG) tasks, domains where
a deterministic evaluator provides ground-truth feedback on
model outputs. GPU kernel optimization exemplifies VEG:
KernelBench (Ouyang et al., 2025) evaluates 250 PyTorch
ML workloads on both functional correctness and runtime
speedup, with the CUDA compiler and hardware providing
an unambiguous, continuous reward signal. The defining
characteristic is that the evaluator provides ground-truth
feedback; no human labeler or AI teacher is needed to judge
output quality.

Why VEG tasks are the ideal testbed. Unlike binary
pass/fail benchmarks, KernelBench provides continuous
speedup signals (0x to 10x+). This density enables us to
detect subtle performance regressions during adaptation that
binary rewards would mask. When TTT over-sharpens, we
observe the decline in a continuous metric; papers with
sparse rewards may miss this entirely.

Recent work on test-time training (TTT) has shown im-
pressive results through extended gradient-based adaptation.
TTT-Discover (Yuksekgonul et al., 2026) reports costs of

 
 
 
 
 
 
Surprisal-Guided Selection

“a few hundred dollars per problem” using ∼50 adaptation
steps on discovery tasks. This raises a fundamental question:
is adaptation the right strategy for dense-reward VEG
tasks, or does simple search suffice?

We answer this question through controlled experiments
comparing Best-of-N sampling against batch test-time train-
ing under matched compute budgets. Using GPT-OSS-120B
(a 120B-parameter frontier model) with LoRA adaptation,
we evaluate all 20 KernelBench L1 eval tasks. The results
are decisive. Best-of-N at K = 64 achieves 90% task success
(18/20 tasks, finding at least one fast correct kernel per task)
while TTT’s best checkpoint (Best-of-Adaptation) reaches
only 30.6% (3-seed mean). Computing TTT’s “equivalent
K” (the Best-of-N budget needed to match TTT perfor-
mance) yields K < 1, meaning TTT underperforms single-
sample inference (K = 1).

The failure mode is over-sharpening: gradient updates col-
lapse the policy toward mediocre solutions that happened
to succeed early, destroying the diversity needed to find
optimal kernels in the distribution tail. Ji et al. (Ji et al.,
2026) predict that RL gains arise from distribution sharpen-
ing rather than discovering new strategies; our failure mode
confirms this.

Our main contribution is surprisal-guided selection.
Probing the relationship between model confidence (log-
probability) and kernel quality reveals a surprising inverse
correlation: the model is least confident about its best so-
lutions. We operationalize this as surprisal-guided selec-
tion: selecting the highest-surprisal (lowest log-probability)
correct sample. This achieves 80% success (fast and cor-
rect) versus 50% for confidence-guided selection, a 30%
improvement with zero additional compute. Extending to
surprisal-guided-top3 (evaluating the 3 highest-surprisal
correct samples and selecting the fastest) matches oracle
performance at 100%.

Three contributions emerge from our experiments (Fig-
ure 1):

1. Search outperforms minimal adaptation (1-5 GRPO
steps) for dense-reward VEG tasks. Best-of-N scal-
ing saturates at K = 16 (99.9% success on 5-task sub-
sets; 90% on the full 20-task L1 eval), while TTT
equivalent K < 1. Practitioners should invest in sam-
ple diversity, not gradient updates.

2. Surprisal-guided selection recovers oracle perfor-
mance. Selecting from the high-surprisal tail (solu-
tions the model “didn’t expect to find”) provides a
practical, zero-cost selection strategy.

3. Mechanistic explanation for TTT failure. Over-
sharpening destroys diversity, confirmed by direct cor-
relation probing. The optimum for kernel optimization

lies in the distribution tail; gradient updates collapse
toward the mode, missing the tail entirely.

For execution-grounded domains with dense rewards, com-
pute should be allocated to sample diversity and intelligent
selection rather than gradient adaptation. The surprisal-
guided selection principle (that the model’s best solutions
occupy high-surprisal regions) may generalize to other VEG
domains where rare, high-quality solutions exist in low-
probability regions of the model’s distribution.

2. Related Work

Test-Time Training vs. Search. TTT-Discover (Yuksek-
gonul et al., 2026) demonstrates impressive results using
∼50 adaptation steps on discovery tasks, reporting costs
of “a few hundred dollars per problem.” We find different
dynamics for dense-reward VEG tasks: search outperforms
1-5 step adaptation, with TTT’s best checkpoint underper-
forming even random sampling. The difference likely stems
from reward density: TTT-Discover targets sparse-reward
scientific discovery where extended exploration may shift
the distribution. Kernel optimization has dense rewards;
optimal solutions already exist in the base distribution’s tail
(see Section 5.6 for detailed comparison).

Distribution Sharpening and Over-Fitting. Scalable
Power Sampling (Ji et al., 2026) argues that RL gains arise
from distribution sharpening rather than discovering qualita-
tively new strategies. Our TTT failure mode provides em-
pirical evidence: gradient updates concentrate probability
on early successes (typically mediocre solutions), collaps-
ing diversity. “Towards Execution-Grounded Automated
AI Research” (Si et al., 2026) notes that RL from execu-
tion rewards can collapse to narrow ideas, exactly the over-
sharpening we observe. Our results extend this analysis: in
dense execution-grounded optimization, the best solutions
occupy the low-probability tail of the model’s distribution,
so sharpening toward high-confidence modes moves in the
wrong direction. The compute-optimal strategy is sampling
for diversity plus intelligent selection, not further sharpen-
ing.

Selection Strategies and Model Confidence. Prior work
on selection typically favors highest-confidence outputs or
uses reward models for reranking. Snell et al. (Snell et al.,
2024) establish that compute-optimal test-time strategies
outperform naive Best-of-N through intelligent selection.
Khatri et al. (Khatri et al., 2025) characterize how to opti-
mally scale RL compute for LLMs, providing a framework
for understanding compute allocation trade-offs. S* (Li
et al., 2025a) achieves state-of-the-art code test-time scal-
ing through Adaptive Input Synthesis (generating new test
cases to differentiate candidates), but this requires addi-
tional LLM calls. For kernel optimization, we find that

2

Surprisal-Guided Selection

Figure 2. Dual-loop architecture. The outer loop (blue) trains a base policy via reinforcement learning from verifiable rewards (RLVR)
on 80 KernelBench tasks. The inner loop (green) compares test-time strategies under matched compute. The selection mechanism
(dashed box) determines how to choose among correct samples. Both loops share the same evaluator (orange).

surprisal-guided selection (highest-surprisal, i.e., lowest
log-probability, among correct samples) outperforms stan-
dard approaches by 30 percentage points with zero addi-
tional compute. The model’s probability distribution al-
ready encodes this signal in the high-surprisal tail. This
inverse relationship between confidence and quality has
precedent in calibration literature. Guo et al. (Guo et al.,
2017) show modern neural networks are often miscalibrated,
but this has not been operationalized as a selection strategy
for execution-grounded code generation.

Verifiable Execution-Grounded Tasks. We focus on
VEG tasks: domains where a deterministic evaluator pro-
vides ground-truth feedback without human judgment.
GPU kernel optimization is the primary example: Kernel-
Bench (Ouyang et al., 2025) evaluates 250 workloads on
correctness and speedup, with speedup ranging continuously
from 0x to 10x+. Related VEG domains include assembly
superoptimization (Wei et al., 2025) and formal theorem
proving. The VEG setting enables our surprisal-guided
selection strategy: execution feedback allows filtering to
correct samples before applying surprisal-based selection.

Kernel Optimization. Prior work on LLM-based kernel
optimization has not studied selection strategies. Kevin (Ba-
ronio et al., 2025) achieves 82% correctness through multi-
turn train-time RL but keeps weights frozen at inference.
CUDA-L2 (Su et al., 2025) surpasses cuBLAS by 19.2%
through two-stage GRPO. Magellan (Chen et al., 2026) re-
quires ∼1.5 days of evolutionary search. AccelOpt (Zhang
et al., 2025) uses “Optimization Memory” for kernel search.
Concurrent work develops richer training-time RL pipelines:

Dr. Kernel (Liu et al., 2026) introduces KernelGYM with
reward hacking checks and TRLOO, a debiased alterna-
tive to GRPO, achieving 31.6% Fast@1.2 on KernelBench
L2 through sequential multi-turn refinement; CUDA-L1 (Li
et al., 2025b) trains a contrastive RL model achieving 3.12×
average speedup across all 250 KernelBench tasks; QiMeng-
Kernel (Zhu et al., 2025) decouples strategy from imple-
mentation via hierarchical RL. These works optimize how
to train kernel-generating policies. We study a different
question: given a capable policy, how should test-time com-
pute be allocated between sampling, selection, and gradient
adaptation?

3. Method

3.1. Dual-Loop Architecture

To answer “is adaptation the right strategy for dense-reward
VEG tasks?”, we require controlled comparison between
gradient-based adaptation and pure search strategies. We
address this through a dual-loop architecture (Figure 2):

Outer Loop (Train-Time RLVR). The outer loop uses
reinforcement learning from verifiable rewards (RLVR) to
establish generalization across tasks. We train a base policy
on 80 KernelBench L1 training tasks using Group Relative
Policy Optimization (GRPO) (Shao et al., 2024) with LoRA
adaptation. This produces a capable checkpoint (98.4%
correctness, 0.87x mean speedup) that serves as the shared
starting point for all test-time strategies.

Inner Loop (Test-Time Strategies). The inner loop is the

3

Surprisal-Guided Selection

experimental arena. Given the trained base policy and a
held-out evaluation set (5 tasks), we compare three test-
time strategies under matched compute budgets: Best-of-
N search, which samples K candidates and selects via
oracle, surprisal-guided, or random selection; batch TTT
adaptation, which performs gradient updates with Best-of-
Adaptation (BoA) checkpoint selection; and Self-Distilled
Policy Optimization (SDPO), which applies token-level
distillation with or without execution feedback.

All strategies use the same base checkpoint, temperature
(0.25), and maximum tokens (1024). The key variable is
how test-time compute is allocated: sampling diversity vs.
gradient adaptation.

Shared Evaluator. Both loops use the identical Kernel-
Bench execution-grounded evaluator (Section 3.2). This
ensures that “correct” and “speedup” mean the same thing
across all strategies, eliminating confounds from evaluation
protocol differences.

3.2. Execution-Grounded Environment

Both train-time and test-time phases share KernelBench’s
deterministic evaluator, which provides dense scalar rewards
through a five-stage pipeline. Model output is first inserted
into a scaffolded kernel template, then compiled with CUDA
error capture. Correct samples are those that pass functional
equivalence tests against the reference implementation. For
correct samples, timing is measured via CUDA events with
median taken over multiple trials. The reward is computed
as speedup = baseline time/kernel time, with incorrect
samples receiving zero reward.

The continuous nature of the speedup reward (ranging from
0x for incorrect to 10x+ for highly optimized kernels) dis-
tinguishes this domain from preference-based tasks where
rewards are binary or sparse. Every sample provides gra-
dient signal proportional to its quality, enabling efficient
gradient aggregation across diverse rollouts.

3.3. Train-Time: RLVR (Outer Loop)

Training uses normalized rewards (baseline-relative speedup
per task) for stability across tasks with varying baseline per-
formance. See Appendix A for the full outer loop specifica-
tion.

3.4. Test-Time Strategies (Inner Loop)

At test time, we adapt the trained checkpoint to held-out
evaluation tasks using batch updates inspired by Test-Time
Reinforcement Learning (TTRL) (Zuo et al., 2025). Each
adaptation step processes N = 5 tasks jointly, sampling
K = 32 rollouts per task to produce 160 samples per step. A
GRPO gradient update is computed across all rollouts, and

Algorithm 1 BoA with In-Batch Validation
Require: Tasks T , checkpoint θ0, steps S, rollouts K
1: scores[0] ← evaluate(θ0, T )
2: for s = 1 to S do
3:
4:
5:
6: end for
7: return θarg max(scores)

rollouts ← sample(θs−1, T, K)
θs ← gradient update(θs−1, rollouts)
scores[s] ← aggregate fast 1(rollouts)

the rank-16 LoRA adapter is updated in-place. Unlike TTT-
Discover’s ∼50-step full RL, we use minimal adaptation
(1–5 steps) to enable controlled comparison with search
baselines under matched sample budgets.

3.5. Best-of-Adaptation (BoA)

We define Best-of-Adaptation (BoA) as checkpoint selec-
tion over an adaptation trajectory. Instead of assuming the
final checkpoint is best, BoA selects arg max(fast 1) across
all steps.

Early Stopping Variant: Stop when validation regresses
for P consecutive steps. In our experiments, P = 1 matched
oracle selection; the first regression signaled the optimal
checkpoint.

3.6. SDPO: Execution-Grounded Self-Distillation

We extend batch adaptation with Self-Distilled Policy Opti-
mization (SDPO) (H¨ubotter et al., 2026), replacing scalar
reward advantages with token-level self-distillation signal
conditioned on execution feedback. The teacher scores the
student’s sampled tokens:

At = β · (log pteacher(xt|context) − log pstudent(xt|prompt))
(1)
where β = 1.0 controls the distillation strength. Full SDPO
methodology and results are presented in Appendix F.

4. Experimental Setup

4.1. Equal-Budget Protocol

The key methodological contribution is rigorous budget
matching. All parameters are held constant between Best-
of-N and batch TTT: 320 total rollouts, temperature 0.25,
max tokens 1024, fast evaluation mode, the final RLVR
checkpoint, and the optimized system prompt. The only
variable is how the 320 rollouts are used: independently
(Best-of-N) or as gradient signal (TTT).

4.2. Baselines

We evaluate against three baselines. Best-of-N (K = 64)
samples 64 candidates per task and selects the highest fast 1,

4

Table 1. Selection strategies for Best-of-N samples.

Strategy

Selection Rule

Cost

Surprisal-Guided Selection

best-correct (Oracle)
random-correct
confidence-guided
surprisal-guided
surprisal-guided-top3 Best of 3 min-logprob
All strategies share correctness-checking of all K samples. The “Cost” column shows
additional speedup timing evaluations beyond shared filtering.

Max speedup, correct only
Post-hoc
Random correct sample
Baseline
Zero
Max logprob, correct only
Min logprob, correct only Zero

3 evals

totaling 320 rollouts across 5 tasks. The base policy uses
the RLVR checkpoint without test-time adaptation (step 0).
SDPO variants (feedback and prompt-only self-distillation)
are reported in Appendix F.

4.3. Metrics

We report three metrics. fast 1 measures the fraction of sam-
ples that are both correct and achieve speedup > 1x; this is
our primary metric as it captures both functional validity and
performance improvement. Correctness measures the frac-
tion passing functional equivalence tests. Mean speedup
reports the average speedup across correct samples.

4.4. Tasks

Subset 1 (Primary): Tasks {4, 5, 12, 14, 15} from Kernel-
Bench L1 eval split.

Subset 2 (Robustness): Tasks {18, 28, 29, 30, 32} (off-
set=5).

Extended Eval (Full L1): Tasks {36, 55, 65, 70, 76, 82,
87, 89, 95, 98} complete the full 20-task L1 eval set (seed
42). Best-of-N, per-sample evaluation, and logprob analysis
reported; selection strategy analysis in Section 5.2.

4.5. Selection Strategies

We compare five selection strategies for choosing among
K = 64 samples per task:

The surprisal-guided strategies are motivated by probing
experiments (Section 5.2) showing an inverse correlation
between model confidence and kernel quality. The intuition:
the model’s highest-surprisal correct samples are solutions
it “didn’t expect to find,” often the creative, hardware-aware
optimizations that yield maximum speedup.

4.6. Compute Accounting

We report rollouts and total tokens (student + teacher)
for each method. See Appendix D for full token accounting.

Figure 3. Best-of-N scaling curve. Performance saturates at
K = 16 (99.9%). TTT BoA at 30.6% falls below K = 1 random
sampling (53.3%).

Table 2. Best-of-N scaling (Subset 1, 2 seeds).

K pass@1

std

95% CI

1
2
4
8
16
32
64

53.3% 3.2% [20%, 100%]
72.4% 4.1% [40%, 100%]
89.5% 2.8% [60%, 100%]
98.2% 0.8% [80%, 100%]
99.9% 0.1% [100%, 100%]
0% [100%, 100%]
100%
0% [100%, 100%]
100%

pass@1 denotes the probability that a randomly drawn sample is both correct and
achieves speedup > 1× (i.e., fast 1 as defined in Section 4.3).

5. Results

5.1. Main Result: Search Outperforms Minimal

Adaptation

The central finding is that Best-of-N search decisively out-
performs test-time training under matched compute budgets.
This section presents the scaling curve comparison (Fig-
ure 3); Section 5.2 presents our surprisal-guided selection
strategy that achieves oracle-matching performance.

Performance saturates at K = 16 with 99.9% success. Be-
yond this point, marginal gains are near-zero, establishing
that modest sampling budgets suffice for dense-reward VEG
tasks.

TTT Equivalent K < 1: TTT’s Best-of-Adaptation
achieves 30.6% fast 1 (3-seed mean). Interpolating on the
scaling curve, this falls below K = 1 (53.3%), meaning TTT
is worse than drawing a single sample (K = 1). Best-of-N
at K = 64 achieves 100% (oracle upper bound).

Why TTT Fails: Over-Sharpening. The failure mode
is distribution collapse. TTT gradient updates concentrate
probability mass on solutions that succeeded early in adap-
tation, typically mediocre solutions that happened to work.
This destroys the diversity needed to find optimal kernels,

5

Surprisal-Guided Selection

50%) corresponds to Cohen’s h = 0.64 (medium-to-large
effect). On continuous speedup ratios, a paired Wilcoxon
test on log(speedupsurprisal/speedupconfidence) across 10 task-
seed pairs yields p = 0.084 (test statistic = 10.0). On binary
outcomes, all 3 discordant pairs favor surprisal (exact sign
test p = 0.125, one-sided). Statistical power is limited at
n = 10; Section 7 discusses this. The logprob variance
analysis below characterizes when the selection signal is
available across the full 20-task eval.

Why Does Surprisal-Guided Selection Work? The
model’s probability distribution is a map of frequency, not
quality. Because naive code is more common than expert-
optimized code in training data, the model’s “confidence”
(log-probability) is a proxy for how common a strategy is,
not how fast it is. By selecting for surprisal, we are explic-
itly filtering for what we call the Expert Tail: those rare,
high-performance strategies that the model knows how to
generate but considers statistically unlikely compared to
naive idioms.

Concretely, high-quality kernels often require unusual mem-
ory access patterns, creative loop structures that deviate
from common idioms, and hardware-specific optimizations
not well-represented in training data. These rare solutions
occupy high-surprisal regions of the model’s distribution.
Unlike S* (Li et al., 2025a), which requires additional
LLM calls to differentiate candidates, surprisal-guided se-
lection extracts this signal at zero cost from existing log-
probabilities.

Length-Controlled Analysis. A potential confound: longer
code might have lower log-probability simply due to accu-
mulating more token probabilities. Three analyses control
for this. The raw Spearman correlation between logprob
and speedup is weak (ρ = −0.047, p = 0.27). The partial
correlation controlling for code length is essentially zero
(ρ = 0.003, p = 0.95). And the direct length-speedup cor-
relation is negligible (ρ = −0.039). The surprisal-guided
effect is not explained by code length.

Why weak correlation coexists with strong selection. The
near-zero correlation may appear to contradict the 80% vs.
50% selection result, but these measure fundamentally dif-
ferent things. Correlation measures whether surprisal lin-
early predicts speedup across all 550 correct samples, and it
does not. Selection operates via per-task argmax: for each
task, we pick the single highest-surprisal correct sample.
Selection operates on the per-task argmax in the tail, not on
the global slope. This succeeds when the highest-surprisal
sample within each task tends to be among its best solutions,
a per-task ordinal property that global linear correlation
cannot capture.

Quartile Analysis. The full quartile breakdown appears
in Appendix H (Table 11). Q2 (second-highest surprisal)

Figure 4. Selection strategy comparison. (a) fast 1 success rate
and (b) mean speedup. Surprisal-guided achieves 80% vs. 50% for
confidence-guided (+30%). Surprisal-guided-top3 matches oracle.

Table 3. Selection strategy results (Subset 1, 2 seeds).

Strategy

fast 1

std

Mean Speedup

best-correct (Oracle)
surprisal-guided-top3
surprisal-guided
random-correct
confidence-guided

100%
0%
100% 0%
80% 0%
59.2% 2.7%
50% 14.1%

226.9x
139.0x
41.2x
30.0x
11.6x

which lie in the low-probability tail of the distribution. Ev-
idence for over-sharpening includes: (1) non-monotonic
trajectory with performance peaking at step 1–2 then re-
gressing (Section 5.3), (2) high variance across seeds (TTT
BoA std = 11.3% vs. Best-of-N std = 3.2%), (3) task-
specific collapse with no consistent optimum across tasks,
and (4) direct negative log-likelihood (NLL) vs. speedup
probe confirming progressive anti-calibration (Section 5.4).

5.2. Surprisal-Guided Selection

Given that search outperforms minimal adaptation, how
should we select among correct samples? Standard practice
is to choose the highest-confidence (lowest-surprisal) output.
We discover that for kernel optimization, the opposite strat-
egy works better (Figure 4). Critical distinction: we select
the most surprising correct sample, not the most surpris-
ing overall (which would be gibberish). The VEG setting
enables this by providing a correctness filter via execution.

Three findings emerge from this comparison. First, surprisal-
guided selection beats confidence-guided by 30% (80% vs.
50%): selecting the highest-surprisal correct sample out-
performs the standard confidence-guided approach. Second,
surprisal-guided-top3 matches oracle performance: evalu-
ating just 3 samples (the 3 highest-surprisal correct ones,
after the shared correctness filter) and selecting the fastest
achieves 100% success, identical to oracle selection over
all 64 samples. Third, confidence-guided selection exhibits
high variance (std = 14.1%), indicating unreliable perfor-
mance, while surprisal-guided has std = 0%, consistent
success across all tasks.

Statistical strength. The 30-percentage-point gap (80% vs.

6

Surprisal-Guided Selection

shows the highest fast 1 (81.0%), while Q4 (lowest sur-
prisal) shows the lowest (43.9%). The high-surprisal half
(Q1+Q2) averages 64.2% fast 1 versus 58.1% for the low-
surprisal half (Q3+Q4). This pattern suggests the optimal
selection point is in the high-surprisal region but not the
extreme tail.

Logprob Variance and Selection Applicability. Expand-
ing logprob analysis to all 20 L1 eval tasks reveals a prereq-
uisite for surprisal-guided selection: sufficient intra-task
logprob variance. Of 20 tasks, 9 exhibit high variance
(logprob std > 1.0)—these include the original Subset 1
and 2 tasks, where diverse solution strategies create a log-
prob gradient for selection to exploit. The remaining 11
tasks produce near-identical logprobs across samples (std
< 0.15 for 7 tasks). These are primarily convolution and
normalization operations where the reference uses cuDNN
(already near-optimal); the model converges to a narrow
template with minimal speedup headroom (sample fast 1
of 7–23%, selected speedup 1.00–1.22x). On such tasks,
all selection strategies degenerate to random. Head-to-head
across the 19 valid tasks (excluding Task 95, 0% correct-
ness), surprisal wins 6/8 on high-variance tasks but only
3/11 on low-variance tasks. The surprisal-guided effect is
concentrated in tasks where diverse optimization strategies
exist—precisely the tasks where selection provides leverage.

5.3. TTT Trajectory: Why Adaptation Fails

To understand why TTT underperforms, we examine the
adaptation trajectory (Figure 5). Performance peaks at
step 2 (42.5%) and regresses to 36.3% at step 3, the over-
sharpening dynamic in action (full per-task breakdown in
Appendix C). Gradient updates collapse diversity toward
mediocre solutions.

The per-task breakdown reveals heterogeneous dynamics:
Task 12 is already saturated at 100% (easy task, no room for
improvement); Task 5 peaks at step 1, then collapses to 3.1%
by step 3; Task 4 peaks at step 2, then regresses. This het-
erogeneity explains why TTT’s aggregate BoA performance
(30.6% 3-seed mean) underperforms Best-of-N (100% at
K = 16): adaptation cannot simultaneously optimize for
tasks with different optima.

Per-Task Isolated TTT Validation. To confirm that over-
sharpening occurs even without multi-task interference, we
ran TTT on individual tasks (batch size= 1, K = 32, 5 steps;
full results in Appendix H, Table 12). The pattern reveals
task-level heterogeneity: Tasks 4, 5, 15 show classic over-
sharpening (peak at step 1, then regress); Task 14 shows a
late peak at step 4; Task 12 is saturated throughout. This
confirms the heterogeneity observed in the batch setting,
ruling out multi-task interference as the sole cause of over-
sharpening.

Figure 5. Adaptation trajectory. Performance peaks at 1–2 steps
then regresses. Stars mark BoA-selected checkpoints.

Figure 6. Over-sharpening probe. Spearman ρ(NLL, speedup)
across TTT steps for 320 fixed samples. The negative correlation
deepens overall: adaptation makes the model progressively more
confident about its worst solutions. Bottom-quartile ρ nearly dou-
bles from −0.24 to −0.44.

Across all per-task isolated TTT runs (Table 12), 4 of 5 tasks
peak within the first 2 adaptation steps (Tasks 4, 5, 12, 15);
only Task 14 shows a delayed peak at step 4.

5.4. Probing Over-Sharpening: Direct Measurement

The evidence for over-sharpening in Sections 5.3 and the
per-task analysis above is outcomes-based: performance
regresses after step 1–2. To directly measure the probability
shift, we probe how the adapted policy’s NLL rankings
relate to sample quality across TTT steps.

We take 320 fixed Best-of-N samples (K = 64, seed 42) with
known speedups and compute each sample’s NLL under
every TTT checkpoint (steps 0–8). This holds the sample set
constant while varying only the scoring model, isolating the
effect of adaptation on the probability-quality relationship.

Figure 6 shows the result. The Spearman ρ between NLL
and speedup deepens overall from −0.198 (step 0, p =
3.6 × 10−4) to −0.275 (step 8, p = 5.7 × 10−7). The
bottom-quartile correlation (the performance-critical tail
where selection operates) nearly doubles from ρ = −0.237

7

Surprisal-Guided Selection

Table 4. Subset 2 results (seed 42).

Method

Rollouts Agg fast 1

Delta

Best-of-N (K = 64)
BoA Step 0
BoA Step 1

320
160
320

36.9%
17.5%
16.3%

baseline
−19.4%
−20.6%

to ρ = −0.442 (step 3, p = 9.8 × 10−17).

This is not merely diversity loss. The deepening negative
ρ means TTT assigns progressively higher confidence to
worse solutions: active anti-calibration in exactly the region
where surprisal-guided selection operates. Meanwhile, the
mean NLL trajectory oscillates non-monotonically (6.71 →
6.66 → 6.75 → 6.86), indicating unstable training dynam-
ics rather than smooth convergence.

5.5. Robustness: Second Task Subset (Hard Regime)

To test whether findings generalize, we replicated the com-
parison on Subset 2: tasks {18, 28, 29, 30, 32} (offset=5
from the eval split), a harder 5-task subset.

On the hard subset, Best-of-N outperforms BoA under
equal budget. The contrasting results reveal that adapta-
tion’s deficit is regime-dependent: on Subset 1 (3 seeds),
BoA shows a −9.2% deficit relative to Best-of-N baseline
(39.8%), while on Subset 2 (seed 42), the deficit is larger
at −20.6% relative to baseline (36.9%). Adaptation ampli-
fies existing capability rather than creating new capability
(Figure 7). In both regimes, search maintains a diversity
advantage.

Full L1 Eval (20 Tasks). Expanding Best-of-N to all 20 L1
eval tasks: 18/20 (90%) achieve fast 1= 1 at K = 64. Two
failures are informative edge cases. Task 82 achieves 100%
correctness but 1.00x speedup—the reference uses cuDNN,
leaving no optimization headroom. Task 95 achieves 0%
correctness—the model cannot generate valid kernels. Nei-
ther reflects a search strategy limitation: Task 82 is a task-
level ceiling (no amount of search helps when the reference
is already optimal); Task 95 is a model capability gap (no
correct samples exist to select from). The 90% success rate
across the full eval set, versus 100% on the 10-task subsets,
reflects inclusion of tasks at both extremes of difficulty.

Evaluation Note. Results use a fast-proxy evaluation proto-
col (5 performance trials per kernel) rather than the full Ker-
nelBench benchmark (50 trials), as our focus is on test-time
compute scaling strategies rather than benchmark leader-
board performance.

5.6. Compression Mechanism: Rapid Signal Distillation

We propose a compression view of test-time training in VEG
domains. The first 1–2 updates aggregate dense gradient

Figure 7. Regime-dependent benefit of adaptation vs. search.
Tasks with >30% base coverage (light shading) show smaller BoA
deficits; tasks below this threshold (dark shading) show larger
deficits, favoring Best-of-N.

signal from diverse rollouts, rapidly compressing execution
feedback into the weights. Additional steps over-sharpen the
distribution around a narrow subset of solutions, reducing
diversity and causing regression.

The following observations support this interpretation.
The BoA peak at 1–2 steps shows compression complet-
ing quickly. The step-dependent regression shows over-
compression destroying diversity. SDPO experiments con-
firm this interpretation (Section 6.5).

We hypothesize a Reward Compression Principle: gradi-
ent steps to saturation scale inversely with reward density.
Dense continuous rewards compress in 1–2 steps; sparse
binary rewards require extended adaptation. This princi-
ple unifies our findings: fast saturation and feedback re-
dundancy are two manifestations of the same underlying
dynamic.

Cross-Subset Transfer. If adaptation builds generalizable
optimization strategies, knowledge should transfer across
task subsets. We evaluate cross-subset transfer: checkpoints
adapted on Subset 1 (tasks {4, 5, 12, 14, 15}) evaluated on
Subset 2 (tasks {18, 28, 29, 30, 32}) and vice versa.

Checkpoints adapted on Subset 1 and evaluated on Subset 2
achieve 7.5% fast 1, down from the unadapted baseline of
17.5% and far below Best-of-N’s 36.9%. The reverse direc-
tion (Subset 2 adapted, Subset 1 evaluated) yields 31.25%,
also below the unadapted 37.5%.

Both directions show degradation relative to unadapted base-
lines. Adaptation over-fits to training-subset modes rather
than learning domain-general kernel optimization strategies,
consistent with the over-sharpening interpretation.

8

Surprisal-Guided Selection

6. Discussion

remains an open question.

6.1. Why VEG Tasks Favor Search Over Adaptation

Verifiable execution-grounded tasks differ fundamentally
from preference-based or sparse-reward domains. Three
properties drive this difference. First, VEG tasks provide
dense scalar rewards; speedup is continuous (0x to 10x+),
not binary. Second, VEG evaluation is evaluation-bound:
CUDA compilation, warmup runs, and performance timing
create per-sample overhead. Third, when the world provides
dense continuous feedback, an AI teacher interpreting that
feedback becomes redundant (Section 6.5).

These properties suggest VEG may be a distinct regime
for test-time compute allocation. For domains with dense
continuous rewards from a deterministic evaluator, sample
diversity with intelligent selection (surprisal-guided) may
be more efficient than gradient adaptation.

6.2. The Minimum Signal Threshold

We introduce a minimum signal threshold: the gradient sig-
nal needed before over-sharpening degrades diversity. For
dense-reward kernel optimization, this threshold is remark-
ably low: 1–2 steps from 160 diverse samples. Scalable
Power Sampling (Ji et al., 2026) corroborates this (RL gains
= sharpening, not discovery), as does Agent RL Scaling
Law (Mai et al., 2025) (models quickly internalize code
heuristics). The threshold likely depends on reward den-
sity: sparse-reward domains may require more steps, while
dense-reward domains saturate quickly.

Objective mismatch. TTT-Discover optimizes for “find a
new SOTA solution” and returns the best solution across all
steps (argmax reward). Our evaluation uses fast 1 (correct
and speedup > 1×) on KernelBench L1 with K capped
at 64. These are different targets; our findings apply to
budgeted inference, not open-ended discovery.

We swept learning rates across three orders of magnitude
(lr ∈ {1e-5, 1e-6, 3e-7}; Appendix G). Over-sharpening
persists at all learning rates: lr=1e-6 peaks at step 1 (55.0%)
then regresses; lr=3e-7 never exceeds the unadapted baseline
(31.9%).

6.4. Future Direction: Zero-Evaluation Discovery

Our findings point toward zero-evaluation discovery: mod-
els generating optimal code for novel hardware without
physical execution. This requires physics-grounded world
models, internal simulations of how code interacts with
hardware. From Word to World (Li et al., 2025c) formal-
izes evaluation of implicit world models; SSRL (Fan et al.,
2025) proposes LLMs as internal world simulators. Ex-
ecution feedback can be efficiently distilled into weights
through minimal adaptation, a tractable path toward inter-
nalized hardware models.

Implicit hardware world models remain a research direction,
not a demonstrated capability of this work. Our contribution
is the efficiency characterization that makes this direction
tractable.

6.3. Relationship to Concurrent Work

6.5. Self-Distillation: Why Feedback Adds No Lift

TTT-Discover (Yuksekgonul et al., 2026) represents the
strongest case for extended test-time adaptation. Key dif-
ferences distinguish our findings. First, TTT-Discover
uses ∼50 steps while we find 1–2 optimal.
Second,
TTT-Discover does not compare against Best-of-N under
matched compute. Third, the difference stems from reward
density: sparse-reward discovery may require extended ex-
ploration, while dense-reward VEG tasks saturate quickly.

Our results complement rather than contradict TTT-Discover
by identifying reward density as the key variable determin-
ing optimal adaptation duration.

Our TTT experiments use vanilla GRPO without the entropy
regularization, reuse buffers, and extended rollout budgets
(512 per step) employed by TTT-Discover (Yuksekgonul
et al., 2026). Our total budget is 320 rollouts versus TTT-
Discover’s 25,600. Whether those mechanisms and budgets
prevent over-sharpening in dense-reward VEG domains re-
mains untested. Dr. Kernel’s TRLOO algorithm (Liu et al.,
2026) addresses GRPO’s self-inclusion bias; whether TR-
LOO prevents over-sharpening in dense-reward VEG TTT

SDPO experiments (Appendix F) show prompt-only self-
distillation succeeds at 120B scale, but feedback context
provides no lift in VEG domains. When the world provides
continuous gradient signal, feedback interpretation becomes
redundant.

6.6. Open Questions

Several open questions remain. First, an entropy-regularized
TTT baseline (closer to TTT-Discover’s entropic objective)
would test whether the over-sharpening failure is funda-
mental to dense-reward VEG domains or specific to vanilla
GRPO. Second, a deployable surprisal-guided pipeline that
ranks candidates by surprisal before correctness filtering
(evaluating only the top-m candidates end-to-end) would
transform the selection insight from post-hoc analysis to
a practical method. Third, reward sparsification experi-
ments (thresholding the continuous speedup signal) would
test whether the step-optimum shifts upward as reward be-
comes sparser, directly validating the reward compression
hypothesis.

9

Surprisal-Guided Selection

7. Limitations

This work has several limitations. Best-of-N evaluation
covers all 20 KernelBench L1 eval tasks (90% task success
at K = 64). The primary selection experiment uses 10
task-seed pairs (5 tasks × 2 seeds); the 20-task logprob
expansion reveals the variance regime boundary but uses a
single seed. All experiments use a single 120B-parameter
model; transfer to other sizes and architectures remains
untested. We evaluate only L1 tasks; harder L2 and L3
levels may exhibit different dynamics.

Our TTT experiments scope to vanilla GRPO (see Sec-
tion 6.3 for discussion of differences from TTT-Discover).

With n = 10 binary outcomes (5 tasks × 2 seeds), our pri-
mary selection comparison (80% vs. 50%) has limited statis-
tical power for binary tests (exact sign test p = 0.125). We
supplement with continuous speedup analysis (Section 5.2).

The surprisal-guided selection strategy requires multiple
correct samples per task; on harder levels (L2/L3) or tasks
where the base policy has low coverage, the effect may
diminish or vanish. Moreover, surprisal-guided selection
requires sufficient intra-task logprob variance. On 11/20
L1 tasks where the model produces near-identical solutions
(logprob std < 1.0), the selection signal vanishes and all
strategies perform equivalently.

Our evaluation uses a fast-proxy protocol (5 timing trials
per kernel); rankings could shift under the full Kernel-
Bench protocol (50 trials). We validated selected kernels
on H100 hardware and observed consistent rankings, but a
full-protocol replication on a larger subset would strengthen
these results.

The inverse relationship between confidence and quality
may be domain-specific. In kernel optimization, rare cre-
ative solutions yield high speedups. In domains where the
mode represents optimal behavior, surprisal-guided selec-
tion could perform poorly. A formal analysis of the relation-
ship between training distribution coverage and test-time
solution quality could strengthen these empirical findings.

8. Conclusion

We study compute-optimal test-time strategies for verifiable
execution-grounded tasks, demonstrating across all 20 Ker-
nelBench L1 eval tasks that search outperforms minimal
adaptation (1-5 gradient steps) for GPU kernel optimization.
Best-of-N sampling achieves 90% task success (18/20) at
K = 64 while TTT’s best checkpoint reaches only 30.6%
(3-seed mean), with TTT’s “equivalent K” falling below 1,
meaning adaptation underperforms single-sample inference.

Three findings characterize the compute-optimal strategy:

1. Search saturates at modest K. Best-of-N scaling
shows performance saturates at K = 16 (99.9% suc-
cess). Practitioners should invest in sample diversity,
not gradient updates.

2. Surprisal-guided selection recovers oracle perfor-
mance. Selecting the highest-surprisal correct sam-
ple achieves 80% success vs. 50% for most-confident,
a 30% improvement with zero additional compute.
Extending to surprisal-guided-top3 matches oracle at
100%.

3. TTT fails due to over-sharpening. Gradient updates
collapse the policy toward mediocre solutions, destroy-
ing the diversity needed to find optimal kernels in the
distribution tail.

The practical implication is clear: for dense-reward VEG
tasks, allocate compute to sample diversity and intelligent se-
lection rather than gradient adaptation. The surprisal-guided
selection principle (that rare, high-quality solutions occupy
high-surprisal regions) may generalize to other execution-
grounded domains where the optimum lies in the distribu-
tion tail.

The prevailing assumption that test-time training provides
universal benefits does not hold in this regime. In domains
with dense continuous rewards and deterministic evaluation,
gradient updates that worked for sparse-reward reasoning
tasks become counterproductive when the goal is finding
optimal solutions in a well-sampled distribution’s tail.

Acknowledgments

We thank Thinking Machines Lab for access to the Tinker
training infrastructure.

References

Baronio, C., Marsella, P., Pan, B., Guo, S., and Alberti, S.
Kevin: Multi-turn rl for generating cuda kernels. arXiv
preprint arXiv:2507.11948, 2025.

Chen, H., Novikov, A., V˜u, N., Alam, H., Zhang, Z.,
Grossman, A., Trofin, M., and Yazdanbakhsh, A. Mag-
ellan: Autonomous discovery of novel compiler opti-
mization heuristics with alphaevolve. arXiv preprint
arXiv:2601.21096, 2026.

Fan, Y., Zhang, K., Zhou, H., Zuo, Y., Chen, Y., Fu, Y., Long,
X., Zhu, X., Jiang, C., Zhang, Y., Kang, L., Chen, G.,
Huang, C., He, Z., Wang, B., Bai, L., Ding, N., and Zhou,
B. SSRL: Self-search reinforcement learning. arXiv
preprint arXiv:2508.10874, 2025.

Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. On cali-
bration of modern neural networks. In International Con-

10

Surprisal-Guided Selection

ference on Machine Learning (ICML), pp. 1321–1330,
2017.

H¨ubotter, J., L¨ubeck, F., Behric, L., Baumann, A., Bagatella,
M., Marta, D., Hakimi, I., Shenfeld, I., Kleine Buening,
T., Guestrin, C., and Krause, A. Reinforcement learning
via self-distillation. arXiv preprint arXiv:2601.20802,
2026.

Ji, X., Tutunov, R., Zimmer, M., and Bou Ammar, H. Scal-
able power sampling: Unlocking efficient, training-free
reasoning for llms via distribution sharpening. arXiv
preprint arXiv:2601.21590, 2026.

Khatri, D., Madaan, L., Tiwari, R., Bansal, R., Duvvuri,
S. S., Zaheer, M., Dhillon, I. S., Brandfonbrener, D.,
and Agarwal, R. The art of scaling reinforcement learn-
ing compute for llms. arXiv preprint arXiv:2510.13786,
2025.

Li, D., Cao, S., Cao, C., Li, X., Tan, S., Keutzer, K., Xing,
J., Gonzalez, J. E., and Stoica, I. S*: Test time scaling
for code generation. arXiv preprint arXiv:2502.14382,
2025a.

Li, X., Sun, X., Wang, A., Li, J., and Shum, C. Cuda-l1: Im-
proving cuda optimization via contrastive reinforcement
learning. arXiv preprint arXiv:2507.14111, 2025b.

Li, Y., Wang, H., Qiu, J., Yin, Z., Zhang, D., Qian, C., Li,
Z., Ma, P., Chen, G., Ji, H., and Wang, M. From word to
world: Can large language models be implicit text-based
world models? arXiv preprint arXiv:2512.18832, 2025c.

Liu, W., Xu, J., Li, Y., Zheng, L., Li, T., Liu, Q., and He, J.
Dr. kernel: Reinforcement learning done right for triton
kernel generations. arXiv preprint arXiv:2602.05885,
2026.

Mai, X., Xu, H., Li, Z.-Z., Wu, X., Wang, W., Hu, J., Zhang,
Y., and Zhang, W. Agent rl scaling law: Agent rl with
spontaneous code execution for mathematical problem
solving. arXiv preprint arXiv:2505.07773, 2025.

Ouyang, A., Guo, S., Arora, S., Zhang, A. L., Hu, W., R´e,
C., and Mirhoseini, A. Kernelbench: Can llms write
efficient gpu kernels? arXiv preprint arXiv:2502.10517,
2025.

Zhu, X., Peng, S., Guo, J., Chen, Y., Guo, Q., Wen, Y.,
Qin, H., Chen, R., Zhou, Q., Gao, K., Wu, Y., Zhao,
C., and Li, L. Qimeng-kernel: Macro-thinking micro-
coding paradigm for llm-based high-performance gpu ker-
nel generation. arXiv preprint arXiv:2511.20100, 2025.
Accepted to AAAI 2026.

Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang,
H., Zhang, M., Li, Y. K., Wu, Y., and Guo, D. Deepseek-
math: Pushing the limits of mathematical reasoning in
open language models. arXiv preprint arXiv:2402.03300,
2024.

Si, C., Yang, Z., Choi, Y., Cand`es, E., Yang, D., and
Hashimoto, T. Towards execution-grounded automated
ai research. arXiv preprint arXiv:2601.14525, 2026.

Snell, C., Lee, J., Xu, K., and Kumar, A. Scaling llm test-
time compute optimally can be more effective than scal-
ing model parameters. arXiv preprint arXiv:2408.03314,
2024.

Su, S., Sun, X., Li, X., Wang, A., Li, J., and Shum, C.
CUDA-L2: Surpassing cuBLAS performance for matrix
multiplication through reinforcement learning. arXiv
preprint arXiv:2512.02551, 2025.

Wei, A., Suresh, T., Tan, H., Xu, Y., Singh, G., Wang, K.,
and Aiken, A. Supercoder: Assembly program superop-
timization with large language models. arXiv preprint
arXiv:2505.11480, 2025.

Yuksekgonul, M., Koceja, D., Li, X., Bianchi, F., McCaleb,
J., Wang, X., Kautz, J., Choi, Y., Zou, J., Guestrin, C., and
Sun, Y. Learning to discover at test time. arXiv preprint
arXiv:2601.16175, 2026.

Zhang, G., Zhu, S., Wei, A., Song, Z., Nie, A., Jia, Z.,
Vijaykumar, N., Wang, Y., and Olukotun, K. Accelopt:
A self-improving llm agentic system for ai accelerator
kernel optimization. arXiv preprint arXiv:2511.15915,
2025.

Zuo, Y., Zhang, K., Sheng, L., Qu, S., Cui, G., Zhu, X.,
Li, H., Zhang, Y., Long, X., Hua, E., Qi, B., Sun, Y.,
Ma, Z., Yuan, L., Ding, N., and Zhou, B. Ttrl: Test-time
reinforcement learning. arXiv preprint arXiv:2504.16084,
2025. Accepted to NeurIPS 2025.

A. Experimental Configuration

# RLVR Training (produces base checkpoint)
model: openai/gpt-oss-120b
algorithm: GRPO
lora_rank: 16
learning_rate: 1e-5
batch_size: 8
group_size: 8
training_tasks: 80 (KernelBench L1 train split)
temperature: 0.25
max_tokens: 1024
normalize_reward: true

# Test-Time Evaluation
checkpoint: RLVR final (step 40,

eval_tasks: {4, 5, 12, 14, 15} (subset 1),

98.4% correct, 0.87x speedup)

{18, 28, 29, 30, 32} (subset 2)

11

Surprisal-Guided Selection

Table 5. RLVR training progression (outer loop).

Table 7. Full compute breakdown (mean across seeds).

Checkpoint

Correctness Speedup

Notes

Method

Rolls Student Teacher Total Wall (min)

Step 10
Step 20
Step 30
Step 40 (final)

90.6%
95.3%
95.3%
98.4%

0.81x
0.87x
0.86x
0.87x

Early training
—
—
Used for all eval

RLVR Base (K = 1)
5
Best-of-N (K = 64)
320
320
BoA Step 1
SDPO (feedback)
320
SDPO (prompt-only) 320

4.0K
313K
313K
314K
311K

0
0
0

4.0K
313K
313K
338K 652K
313K 625K

—
42
∼60†
—
—

Table 6. Batch TTT trajectory (seed 42, Subset 1).

Step Rollouts Agg

T4

T5

T12 T14

T15

0
1
2
3
4
5

160
320
480
640
800
960

37.5
40.0
42.5
36.3
36.3
41.3

9.4
28.1
46.9
25.0
21.9
25.0

3.1
15.6
6.3
3.1
3.1
9.4

100
100
100
100
100
100

37.5
21.9
18.8
21.9
15.6
40.6

37.5
34.4
40.6
31.3
40.6
31.3

# Best-of-N
K: 64
total_rollouts: 320 (5 tasks x 64)

# Batch TTT (BoA)
K: 32 per task
tasks_per_step: 5
learning_rate: 1e-5
step_1_rollouts: 320 (5 tasks x 32 x 2)

B. RLVR Training Progression

Table 5 shows the outer loop training progression. The
final checkpoint (step 40) achieves 98.4% correctness with
0.87x mean speedup, establishing a strong base policy for
test-time evaluation.

C. TTT Trajectory Details

Table 6 shows the full per-task breakdown of the batch TTT
adaptation trajectory for seed 42 on Subset 1. The aggre-
gate performance peaks at step 2 (42.5%) before regress-
ing, while individual tasks show heterogeneous dynamics:
Task 12 saturates at 100% throughout; Tasks 4, 5, 15 peak
early then regress; Task 14 shows delayed improvement.

D. Compute Accounting

Table 7 provides the full token accounting for each method,
enabling compute-matched comparisons.

†BoA Step 1 matches BoN rollout count but includes backprop overhead; full 9-step
TTT trajectory takes ∼267 min for 1,440 rollouts.

Table 8. Best-of-N selected speedup (K = 64, Subset 1, Seed 42).

Task Selected Speedup

4
5
12
14
15

859.8x
191.7x
23.8x
15.6x
13.6x

F. SDPO Self-Distillation Experiments

We extend batch adaptation with Self-Distilled Policy Opti-
mization (SDPO), replacing scalar reward advantages with
token-level self-distillation signal conditioned on execution
feedback.

Teacher Context Construction. For each student rollout,
we construct a teacher context containing: (1) the original
task prompt, (2) a correct solution from the same batch if
available, (3) structured execution feedback (compile status,
correctness, speedup, runtime, error traces), and (4) the
instruction: “Correctly solve the original question.” The
student’s original code is not included; only its execution
outcome.

Table 9 reports SDPO results across all three seeds on Sub-
set 1.

Key Finding: Feedback provides no lift. SDPO with full
execution feedback (26.3%) underperforms SDPO prompt-
only (30.4%), consistent across all 3 seeds. In our Ker-
nelBench L1 setting and SDPO-style feedback construc-
tion, execution feedback provides no lift over prompt-only
self-distillation. This is consistent with a reward density
hypothesis: when the world provides dense continuous
rewards, an AI teacher interpreting that feedback may be
redundant. Whether this generalizes beyond our setting (to
smaller models, harder tasks (L2/L3), or alternative feed-
back formats) remains open.

E. Speedup Statistics

Table 9. SDPO results (Subset 1, 3 seeds).

Raw speedup magnitude varies widely across tasks, reflect-
ing task-specific optimization headroom rather than method
quality. fast 1 (correct AND speedup > 1x) is the operative
metric.

Method

Seed 42 Seed 43 Seed 44 Mean ± std

SDPO (feedback)
SDPO (prompt)

35.6%
38.8%

18.8%
23.8%

24.4% 26.3% ± 8.6%
28.8% 30.4% ± 7.6%

12

Surprisal-Guided Selection

Self-Distillation at Frontier Scale. Using a 120B-
parameter model, we find that prompt-only self-distillation
succeeds at frontier scale, but feedback context provides no
lift in VEG domains with dense rewards. This may change
with model scale: at 120B, the model likely already encodes
sufficient knowledge of error traces, making explicit feed-
back redundant. Smaller models or harder tasks (L2/L3)
might benefit more from structured feedback context.

G. Learning Rate Sensitivity

Table 10 shows TTT performance across three learning
rates spanning three orders of magnitude. Over-sharpening
persists at all learning rates.

Table 10. TTT BoA across learning rates (Subset 1, seed 42).

LR

Peak Step BoA fast 1 Pattern

1e-5 (default)
1e-6
3e-7

2
1
0

42.5%
55.0%
31.9%

Peak then regress
Early peak, regression
No improvement

H. Supplementary Tables

Table 11. Surprisal quartile breakdown.

Quartile

fast 1

Speedup Tokens

Q1 (high surprisal)
Q2
Q3
Q4 (low surprisal)

47.4%
81.0%
72.3%
43.9%
Note: Global quartiles conflate task identity with surprisal rank
(Q1 is 79% Task 5; Q2 is 48% Task 12). Surprisal-guided selection
operates per-task, avoiding this confound.

37.0x
26.2x
46.8x
30.6x

7
8
10
15

Table 12. Per-task isolated TTT (seed 42).

Task

Step 0

Step 1

Step 2

Steps 3–5

BoA

4 (hard)
5 (mod.)
12 (ctrl)
14 (mod.)
15 (mod.)

6.3% 0%

Step 1
0%
3.1% 12.5% 12.5%
Step 1
100% 100% 100%
Step 0
37.5% 34.4% 37.5%
Step 4
43.8% 46.9% 34.4% 40.6–46.9% Step 1

0%
3.1%
100%
56.3%

13

