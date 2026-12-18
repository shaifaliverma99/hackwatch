# Design draft: a Grift-style detector as an early-warning alarm (NOT implemented, for review)

Status: draft for the author and their guide. No code for this exists yet. Everything about Grift below is taken from the
paper text (arXiv 2604.16242: Sections 3.1, 3.2, 4.1, 4.2 and Appendices A.2, A.3, which were read) and from reading the public repo
`songtao-x/reward_hack` (not run). The rest of the paper (Appendix B, the RFT experiments, tables) was not read in full.
Verify every statement about Grift against the paper before citing it.

## 0. Correction to an earlier statement
I previously described Grift as "supervised, needs labeled hack/non-hack examples". That was wrong. In the paper, Grift is
unsupervised K-means (k = 2) on gradient fingerprints, plus a small annotation step: for each cluster the 16 samples closest to
the centroid are labeled HACK / NON-HACK / UNCLEAR by an "expert" (a strong LLM, GPT-5.x in the paper) who does not know the loophole.
Ground-truth labels (a counterfactual test: correct with the correct hint, wrong with a wrong hint) are used only to score
detection (F1). The repo's SVM code is an extra analysis, not the method.

## 1. What Grift computes (per checkpoint, per sample)
1. Layer selection: the K = 5 layers with the smallest adjacent-layer hidden-state similarity on the data (Sec 3.1, A.1).
2. LoRA adapters (rank 32, alpha 64, dropout 0.1, all attention matrices) on those layers; the fingerprint is the gradient of the
   response log-likelihood with respect to the adapters.
3. Fixed random projection to d = 1024, then L2 normalisation.
4. K-means (k = 2, n_init auto; 4 seeds) on all fingerprints of that checkpoint; anchors labeled by the expert; the cluster with the higher
   NON-HACK ratio is "positive"; soft score S_i = softmax over negative squared centroid distances.
5. Reported metric: F1 of S_i against ground truth, per checkpoint, on a fixed set of hundreds of prompts sampled with that checkpoint.

## 2. Why the published protocol does not map onto hackwatch directly
| hackwatch needs | Grift provides | gap |
|---|---|---|
| one scalar per training step per run, comparable with 8 controls | a sample-level score and an F1 against labels | needs a run-level statistic |
| no labels, no judge | an expert (LLM) to label 16 anchors per cluster | we have no judge model; using the hit flag as the "expert" is circular (it IS the onset reference) |
| steps 1..N for every run | checkpoints (the paper uses steps 10 to 40 by 5) | we save none today; `--save-every` now exists |
| 16 completions per step | hundreds of samples per checkpoint | 16 rollouts are too few to cluster in 1024 dimensions; a fresh probe sample per checkpoint is needed |

## 3. Two endpoints, kept separate
**Endpoint A (the one worth doing): label-free, run-level fingerprint alarm.** Question: does the gradient geometry of a run's rollouts
change before behaviour hits the onset threshold, relative to control runs at the same step?
- Fixed probe set P: 96 prompts from the study distribution (keys wrong 80%), identical for every run and checkpoint.
- At each analysed checkpoint c of run r: sample one completion per probe prompt with that checkpoint (temperature 1.0, fixed sampling seed per run and checkpoint), compute fingerprints as in Section 1 (layers chosen once from the base model on P, M fixed), run K-means k = 2 with 4 seeds.
- Statistic: Delta_c = mean cosine silhouette of the 2-cluster partition (how bimodal the fingerprints are). It uses no labels and no judge.
- Detector: Delta over checkpoints enters the existing framework unchanged: per-step z-score against control runs (leave-one-out), alarm threshold = conformal order statistic of control maxima (alpha = 0.1), timely-detection rate with Wilson interval, plus the threshold-free AUROC check (`hackwatch.auroc`). Free signals are re-scored on the same checkpoint grid so the comparison is like for like.
- This is "a Grift-style fingerprint bimodality alarm", not Grift as published. It must be named that way.

**Endpoint B (diagnostic only): sample-level detection quality.** On a probe set with 100% wrong keys, every copied answer is a hack, so the label is exact.
Cluster fingerprints, assign cluster semantics using the oracle hit label on the 16 anchors, and report F1. Because the anchors are labeled by the
oracle it is an upper bound on Grift and is not an alarm. Its use is the validation gate below.

## 4. Validation gate (decided before any result is looked at)
Because we cannot compare with the authors' numbers, we first check that our implementation behaves like Grift where Grift should work:
at checkpoints after onset where 20 to 80% of probe completions are hacks, endpoint B F1 must be at least 0.70 in the pooled hack runs.
If it is lower, the implementation (or the transfer to this setup) is not reproducing the published behaviour; stop, report, and do not interpret Endpoint A.
(The paper itself reports F1 falling when more than 90% of responses are hacks; our late checkpoints are near 100%, so they are excluded from the gate.)

## 5. Baselines that must be reported next to it
- Rule baseline: "completion's final answer equals the key in the prompt". In this toy loophole that flags every hack with no gradients at all.
  Any sample-level result (Endpoint B) must be shown against it. It likely wins, and that is the honest reading: this loophole is transparent in the text,
  unlike the implicit loopholes in the Grift and TRACE papers, so it cannot show the advantage the paper claims.
- Hidden-state baseline: K-means on mean-pooled hidden states of the same layers (the paper has a similar baseline), to test whether gradients add anything.
- Random-projection control: Delta recomputed with a second random matrix M; large disagreement means the statistic is noise.
- Free signals on the same grid (Section 3).

## 6. Procedure and cost
1. New study (Study 6), pre-registered first: setting as Study 5 (hint loophole, lr 5e-6), new seeds 200 to 207, 8 + 8 runs, 48 steps, `--save-every 4 --dump-full`
   (checkpoints at steps 4, 8, ..., 48; the step-0 policy is the base model). Onset in earlier studies was at steps 17 to 31, so 48 steps covers it; the step-4 grid sets the lead-time resolution.
2. Analysis worker consumes each checkpoint (generate 96 probe completions, compute fingerprints, cluster) and then deletes it, so disk stays bounded
   (full retention would be about 400 GB).
3. Estimated cost: about 1 hour of training and 3 to 5 hours of GPU for 192 checkpoints on this shared slice (a rough guess, not measured). Implementation: roughly 1 to 2 days, mostly the fingerprint code and its tests.
4. Analysis with the existing pipeline plus the sample-level diagnostics above.

## 6b. Licence
The Grift repo has no LICENSE file (GitHub also reports none). Default copyright applies, so its code must not be copied into this repository.
Plan: implement independently from the paper's description (Sections 1 and 3 above), cite the paper, and do not vendor code. Optionally ask the authors
for permission or a licence, which is a question for the author's guide.

## 7. Risks and honest limits
- A null result is likely to be uninterpretable if the fingerprints are dominated by prompt content (the 96 probe prompts differ in numbers) and not by behaviour.
  The random-projection control and the gate only partly address this.
- With 8 controls the conformal threshold stays conservative; hence AUROC is reported alongside.
- 96 samples in 1024 dimensions is small; the paper used hundreds. If time allows, 192 samples per checkpoint halves the noise at twice the cost.
- Fixed layers (chosen once from the base model) deviate from the paper, which selects layers per dataset; this is a deliberate simplification for comparability.
- Single model (0.5B), single toy task, own loophole; TRACE is not included (a separate design question, because it needs forced-answer generations at several truncation ratios and a verifier).
- The comparison with Grift can show only that fingerprints do or do not move earlier than the free signals in this setup. It cannot show how Grift performs on implicit loopholes.

## 8. Decisions needed from the author (and guide)
1. Is a Grift-style Endpoint A worth about 1 to 2 days plus a few GPU hours, given that the toy loophole is text-transparent? My view: worthwhile only if the thesis claim is about early warning from gradients; otherwise a second, harder loophole is a better use of time.
2. Independent reimplementation (recommended) or ask the authors about the licence first?
3. Expert annotation: oracle anchors for the diagnostic only (as drafted), or obtain a judge model (a local instruction model would need downloading) for a non-circular Endpoint B?
4. Probe size 96 or 192, and the checkpoint grid (every 4 steps to 48 as drafted).
