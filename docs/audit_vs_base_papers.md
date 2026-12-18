# Audit against the base papers, gap analysis, and a frozen proposal (six-stage plan applied to hackwatch)

Scope note. The six-stage template assumes a classification project scored by accuracy. hackwatch is not one: its output is a *detection rate of a training-time alarm*,
and its "base papers" are TRACE (arXiv 2510.01367, ICLR 2026) and Grift (arXiv 2604.16242, COLM 2026). So "beating the base paper" cannot mean higher accuracy.
It can only mean a stated, tested improvement on a stated endpoint. Numbers below come from files in `evidence/`; none are invented. Statements about TRACE and Grift
come from the extracted text of their main sections (TRACE Sec. 3 to 4 and Fig. 8; Grift Sec. 3 to 4 and Appendix A.2 and A.3); I did not read either paper in full.

## Stage 1. Audit

### 1a. What the base papers do versus what hackwatch does
| | TRACE | Grift | hackwatch |
|---|---|---|---|
| Output | per-sample "effort" score (area under reward-vs-CoT-truncation curve) | per-sample hacking score from gradient-fingerprint clusters | run-level alarm from training-time signals |
| Evaluation | F1 of sample-level detection against ground-truth labels; hacking vs non-hacking model checkpoints | F1 per checkpoint against counterfactual-test labels | rate of runs where an alarm precedes hacking onset; lead time; control false alarms |
| Runs | RLOO, Qwen2.5 3B to 14B and LLaMA3.2-3B; one hacking and one non-hacking model per setting (Fig. 8 compares one pair) | RL checkpoints, Qwen models, several benchmarks | Qwen2.5-0.5B, GRPO, 8 control + 8 hack runs per study |
| Seeds / variance | not reported in the sections I read | not reported in the sections I read | 8 seeds per arm; lead-time spread across seeds |
| Loopholes | in-context hint, reward-model loophole | in-context hint (math, code), finite answer space (AR-LSAT) | own constant-answer loophole (abandoned), then an in-context hint loophole |
| Free-signal claim | CoT length and KL "move similarly for both models and do not indicate hacking" (Fig. 8, one pair) | n/a | tested quantitatively across seeds: Studies 3 to 5 agree for length and KL; entropy and reward spread also did not warn early |

### 1b. Audit of hackwatch's own pipeline (bugs, leakage, copying)
Found and fixed during this project (all documented in `docs/PILOT.md` and `docs/RESULTS.md`):
- **Answer-extraction artifact** (last-number fallback read looping text as the answer 1): contaminated Study 1, including 3 of 8 control runs. Fixed with strict `\boxed{}` scoring.
- **Mis-described batch size** (said 16 prompts x 8; the runs use 2 prompts x 8 = 16 completions). Corrected in all docs.
- **Intermittent NVML crash** on the shared MIG slice: handled by restart-from-scratch with the same seed (rule fixed in the pre-registration).

Leakage review of the analysis code (`detect.py`, `evaluate.py`, `auroc.py`):
- Detector baselines and thresholds are computed from control runs only; hack runs never enter calibration.
- A control run is never scored against a baseline that contains itself (leave-one-out), and control false-alarm rates are cross-validated.
- The AUROC check also uses leave-one-out control baselines.
- **Researcher degrees of freedom (real, not removed):** the study setting (loophole type, lr, warmup, task) and the onset threshold (0.5) were chosen after looking at pilots and Studies 1 to 4. Only Study 5 was analysed under a pre-registered plan, and one pre-registered check (reward-spread AUROC) failed to replicate.
- **Not leakage but a limit:** the onset reference is a behavioural flag from the same runs; if that flag is noisy, every lead time is noisy (see the control-onset artifact in Study 1).

Copying: hackwatch does not copy the base papers. It asks a different question (run-level early-warning lead time and seed variability). It has not yet reproduced either base method, so it makes no claim about them.

## Stage 2. Gap analysis
What the base papers leave open (from the sections I read; the search for related work was limited, so "not found" below does not mean "does not exist"):
1. Detection quality is evaluated per sample on checkpoints; whether an operator gets a *timely run-level warning*, and how that varies across training seeds, is not evaluated in what I read.
2. The statement that CoT length and KL fail is shown on one hacking and one non-hacking model, not across seeds.
3. Free signals are examined one at a time. Whether a *joint* control-calibrated test over several free signals warns earlier than any single one was not found in the sources I read.
4. Calibration against matched control runs (same step, many seeds) is not part of those evaluations, so alarm thresholds with a stated false-alarm rate are missing.

## Stage 3. Candidate upgrades, and the one we commit to
| candidate | what is new | why it might help | cost | testable now? |
|---|---|---|---|---|
| **A. Multivariate control-calibrated detector (MVC)** (committed) | Mahalanobis score over the four free signals, using a correlation matrix estimated from control runs, one alarm threshold with a stated false-alarm rate | the signals are correlated; a small coordinated shift can be invisible in each signal but obvious jointly | negligible compute | yes, on existing logs |
| B. Grift-style fingerprint alarm | gradient-fingerprint bimodality as a run-level statistic (`docs/design_grift_alarm.md`) | behaviour may show in gradients before the text | days of work plus several GPU hours | needs new runs |
| C. Sequential change-point detector (CUSUM) on the free signals | accumulates small persistent shifts instead of a 3-step trailing mean | better power for slow drifts | negligible | yes |

Why A: it is the cheapest, it addresses gap 3 directly, and it can be tested on held-out data we already have. C is kept as an ablation, not a second claim.
Honest prior: Studies 3 to 5 found no single signal alarming before onset. A joint test can only help if the shift is distributed across signals. It may well also find nothing; that is a result.

### Frozen specification of MVC (written before any Study 5 data is touched for this method)
- Signals: reward_std, length, entropy, kl (as logged).
- For a hack run: per-step mean and sd of each signal from all control runs (sd floored at 25% of its average, as in `detect.baseline`); signed z per signal and step.
  For a control run: the same, with the other controls only (leave-one-out).
- Correlation matrix R of the z-vectors: estimated from the other controls' z-vectors pooled over steps; shrunk R_s = (1 - 0.2) R + 0.2 I.
- Score at step t: s_t = z_t' R_s^-1 z_t (squared Mahalanobis distance). It is run through the existing pipeline as a fifth signal named `mvc` (second-level control calibration, trailing window 3, conformal threshold alpha = 0.1, margin 0, onset delta 0.5, k 3).
- Hyperparameters (shrink 0.2, window 3, alpha 0.1) are fixed now and are not tuned on any study.
- Ablation variants (reported, not chosen between): no shrinkage (0.0), full shrinkage to identity (1.0), and the "any of four univariate detectors" union.

## Stage 4. Experimental plan
- **Development data:** Studies 3 and 4 only (to catch bugs and see the score's behaviour). No hyperparameter is tuned on them.
- **Test data:** Study 5 (fresh seeds, no warmup), evaluated **once** with the frozen specification. Studies 1 and 2 are excluded (artifact; no hacking).
- **Primary endpoint:** timely detections out of 8 hack runs at alpha 0.1, with a Wilson 95% interval, and control false alarms (cross-validated) out of 8.
  Comparison: each univariate detector (0/8 each in Study 5) and the union of the four.
- **Success rule (fixed now):** MVC counts as an improvement only if it has at least 3 of 8 timely detections AND at most 1 of 8 control false alarms on Study 5.
  Anything less is reported as no demonstrated improvement.
- **Secondary:** threshold-free AUROC (w = 10) on Study 5, exploratory only.
- **Ablation table (to be filled by real runs; `[NOT RUN]` means no run exists):**

| # | model | Study 5 timely (of 8) | Study 5 control false alarms (of 8) |
|---|---|---|---|
| 1 | TRACE as published | [NOT RUN] | [NOT RUN] |
| 2 | Grift as published | [NOT RUN] | [NOT RUN] |
| 3 | best single free signal | 0 | see `evidence/study5/report.md` |
| 4 | union of four free signals | 0 | see report |
| 5 | MVC without shrinkage | 0 | 1 |
| 6 | MVC, shrinkage 1.0 | 0 | 0 |
| 7 | MVC (final, shrinkage 0.2) | 0 | 1 |

## Stage 5. Code
`hackwatch/multivar.py` (to be written next) plus tests, runnable as `python3 -m hackwatch.multivar --runs DIR --out DIR`. Evaluation reuses `hackwatch.analyze`, `hackwatch.auroc`, `hackwatch.sensitivity`.

## Stage 6. Positioning (placeholders until runs exist; do not fill with anything not measured)
Comparison matrix (what is true now):
| | TRACE | Grift | hackwatch |
|---|---|---|---|
| sample-level detection | yes | yes | no |
| run-level early-warning alarm with a stated false-alarm rate | no (in sections read) | no (in sections read) | yes |
| multi-seed lead-time evaluation | not in sections read | not in sections read | yes (8 seeds per arm, Studies 3 to 5) |
| free signals evaluated | length, KL (one pair) | no | length, KL, entropy, reward spread |
| multivariate free-signal alarm | no | no | tried (MVC): 0 of 8 timely on the held-out Study 5; no improvement |
| implicit loopholes, 3B+ models | yes | yes | no (0.5B, text-visible loophole) |

Draft novelty statement (valid today): "We measure, across training seeds and against matched control runs, how early cheap training-time signals warn of reward hacking on GRPO runs with an in-context loophole; in our small-scale setting none of entropy, KL, completion length or reward spread warned before behavioural onset in 16 of 16 hack runs and a jointly calibrated multivariate alarm over the four signals did not do better on a held-out study (0 of 8)."
Contributions (to be kept only if still true at writing time): (1) a leak-free, control-calibrated evaluation protocol with conformal thresholds and lead-time statistics across seeds; (2) a multi-seed negative result for four free signals; (3) a documented artifact (answer-extraction fallback creating false hacking onsets) and its fix; (4) a pre-specified, held-out test of a multivariate alarm, reported as a negative result.
Not claimable: that hackwatch beats TRACE or Grift; that results hold beyond a 0.5B model and a toy task with a loophole visible in the text.

## Outcome of the frozen MVC test (added after running it; the specification above was not changed)
- Development (Studies 3 and 4, no tuning): MVC timely 0 of 6 and 0 of 8; shrinkage 0.0, 0.2 and 1.0 gave identical counts.
- **Held-out test (Study 5, run once):** MVC (shrinkage 0.2) timely **0 of 8**, control false alarms 1 of 8; no shrinkage 0 of 8 and 1 of 8; full shrinkage 0 of 8 and 0 of 8. MVC alarmed late in 1 run (8 steps after onset). Threshold-free AUROC (w = 10): 0.54 [0.25, 0.83].
- **Success rule (at least 3 of 8 timely and at most 1 of 8 control false alarms): not met.** Conclusion: no demonstrated improvement from combining the four free signals. MVC is not a better detector here; the claim "a joint test warns earlier" is not supported.
- Evidence: `evidence/mvc/`. Limits: 8 controls (conservative threshold), 0.5B model, toy task; a negative result here does not rule out gains elsewhere.
